"""Shared experiment loop: start servers once per configuration, then run every
(rate, seed) on them. Finished rows are skipped, so reruns resume."""
import asyncio
import csv
import json
import os
from pathlib import Path

import pandas as pd

import settings as S
from routing import PreServe, RoundRobin, Tailor
from runner import add_class_metrics, nvml_reader, run_once
from servers import Server
from workload import Classifier, load_prompts


def load_m_seqs(path):
    with open(path) as f:
        cfg = json.load(f)
    return [cfg["SHORT"]["optimal_m_seq"], cfg["LONG"]["optimal_m_seq"]]


def preserve_predictor():
    if not S.PRESERVE_WEIGHTS.exists():
        raise SystemExit(f"PreServe weights missing: {S.PRESERVE_WEIGHTS}\n"
                         "Download them (deploy/Link.txt) or drop PRESERVE from --methods.")
    import sys
    import torch
    sys.path.insert(0, str(S.ROOT))
    from load_predictor.predictor import LoadPredictor
    pred = LoadPredictor({"req_predictor_model_path": str(S.PRESERVE_WEIGHTS)})
    pred.model.eval()

    def predict(text):
        with torch.no_grad():
            return pred.predict(text)
    predict("warm up")
    return predict


def make_router(spec, m_seqs, sm):
    kind = spec["router"]
    if kind == "rr":
        return RoundRobin()
    if kind == "preserve":
        return PreServe()
    return Tailor(m_seqs, lambda i: 0.0, sm, spec.get("params"),
                  spec.get("route_by_class", True), spec.get("load_aware", True))


def run_experiment(model, specs, rates, seeds, out_dir, server_factory=None,
                   prompts=None, classifiers=None, predict_len=None, sm=None):
    """specs: list of dicts {name, backend, m_seqs, router, clf_dir?, params?, ...}.
    The last five arguments exist so tests can run without GPUs."""
    threshold, clf_dir, quant = S.MODELS[model]
    out = Path(out_dir)
    (out / "requests").mkdir(parents=True, exist_ok=True)
    runs_csv = out / "runs.csv"
    done = set()
    if runs_csv.exists():
        done = {(r.method, float(r.rate), int(r.seed)) for r in pd.read_csv(runs_csv).itertuples()}
    prompts = prompts or load_prompts(model)
    sm = sm or nvml_reader()
    classifiers = dict(classifiers or {})
    factory = server_factory or (lambda backend, i, m: Server(
        backend, model, S.GPUS[i], S.PORTS[i], m, quant))
    if predict_len is None and any(s["router"] == "preserve" for s in specs):
        predict_len = preserve_predictor()

    for spec in specs:
        todo = [(r, s) for r in rates for s in seeds if (spec["name"], float(r), s) not in done]
        if not todo:
            continue
        cdir = spec.get("clf_dir", clf_dir)
        classify = None
        if spec["router"] == "tailor" or S.BUDGETS == "class":
            classify = classifiers.get(cdir) or classifiers.setdefault(cdir, Classifier(cdir))
        servers = [factory(spec["backend"], i, spec["m_seqs"][i]) for i in (0, 1)]
        try:
            for s in servers:
                s.start()
            for s in servers:
                s.wait_ready()
            asyncio.run(run_once(servers, RoundRobin(), prompts[:8], 8, 0, classify))  # warm-up
            for rate, seed in todo:
                print(f"{spec['name']}  rate={rate}  seed={seed}", flush=True)
                router = make_router(spec, spec["m_seqs"], sm)
                rows, summary = asyncio.run(run_once(
                    servers, router, prompts, rate, seed, classify, predict_len, sm))
                add_class_metrics(rows, summary, threshold)
                tag = f"{spec['name']}_r{rate:g}_s{seed}"
                pd.DataFrame(rows).to_csv(out / "requests" / f"{tag}.csv", index=False)
                record = {"model": model, "method": spec["name"], "backend": spec["backend"],
                          "m_seqs": "/".join(map(str, spec["m_seqs"])), "budgets": S.BUDGETS,
                          "rate": rate, "seed": seed, **summary}
                prev = pd.read_csv(runs_csv) if runs_csv.exists() else pd.DataFrame()
                pd.concat([prev, pd.DataFrame([record])]).to_csv(runs_csv, index=False)
                if summary["failed"]:
                    print(f"  WARNING: {summary['failed']} failed requests, see requests/{tag}.csv")
        finally:
            for s in servers:
                s.stop()


def add_common_args(p):
    p.add_argument("--model", required=True, choices=list(S.MODELS))
    p.add_argument("--rate", type=float)
    p.add_argument("--rate-start", type=float)
    p.add_argument("--rate-step", type=float)
    p.add_argument("--rate-end", type=float)
    p.add_argument("--seeds", default=",".join(map(str, S.SEEDS)))
    p.add_argument("--instance-cfg", default=str(S.ROOT / "instance_configs.json"),
                   help="profile of THIS model from phase2_training/knee_new.py")
    p.add_argument("--out", help="output directory (default: results/<experiment>/<model>)")


def common(args, kind):
    if args.rate is not None:
        rates = [args.rate]
    elif args.rate_start is not None:
        step = args.rate_step or 16
        rates, r = [], args.rate_start
        while r <= (args.rate_end or args.rate_start) + 1e-9:
            rates.append(r)
            r += step
    else:
        rates = S.RATES
    if (Path(args.instance_cfg) == S.ROOT / "instance_configs.json"
            and "Mistral-7B" not in args.model):
        raise SystemExit("instance_configs.json is the Mistral-7B profile. Profile this model with "
                         "phase2_training/knee_new.py and pass --instance-cfg.")
    seeds = [int(x) for x in args.seeds.split(",")]
    out = args.out or str(S.ROOT / "results" / kind / args.model.split("/")[-1])
    return rates, seeds, out
