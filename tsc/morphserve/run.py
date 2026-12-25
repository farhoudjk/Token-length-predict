"""MorphServe (MLSys'26) as a baseline: one MorphServe server per GPU, requests spread round-robin.

  python run.py mistral7b smoke         100 requests at 40 req/s with every mode; checks answers and trace
  python run.py mistral7b run           3000 requests at RATES (default "8 40 72") with MODES (default "RR ACC PERF"), tag long
  python run.py mistral7b recheck       plain vLLM (STATIC_RR) again on this machine, tag recheck, against the saved result
  python run.py mistral7b report        latency, preemptions and share of tokens made with INT4 layers, next to TAILOR

Our reimplementation from the paper (see plugin/morphserve_vllm.py); the authors have not released their code.
Same vLLM, same server options, client and arrival times as every other method. The paper names three modes but gives no numbers for
them; ours differ in the most layers that may be INT4 at a time (of 32):
  MORPH_ACC 8        MORPH_RR 16 (default; the paper's static 16-layer setting met its SLO)        MORPH_PERF 32
"""
import asyncio, glob, os, sys, time
from pathlib import Path
import numpy as np, orjson, json
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent))
import harness
from harness import Servers, Run, execute, LOGS, OUT
from common import *

AWQ = {"mistral7b": "TheBloke/Mistral-7B-Instruct-v0.2-AWQ", "dsl8": "casperhansen/deepseek-r1-distill-llama-8b-awq"}
MODE = dict(RR=16, ACC=8, PERF=32)
trace = lambda model, name, rate, g: LOGS / f"morph_{model}_{name}_r{rate}_gpu{g}.jsonl"


class MServers(Servers):
    def __init__(self, model, mode, rate, tag=""):
        super().__init__(model, [640, 640]); self.env = dict(
            PYTHONPATH=str(H / "plugin"), MORPH_AWQ=AWQ[model], MORPH_MAX=str(MODE[mode]), MORPH_TRACE=str(trace(model, tag + mode, rate, "{gpu}")),
            MORPH_ORDER=",".join(map(str, json.load(open(H / f"order_{model}.json"))["order"])))
        for g in (0, 1): trace(model, tag + mode, rate, g).unlink(missing_ok=True)

    async def __aenter__(self):
        old = dict(os.environ); os.environ.update(self.env)
        try: return await super().__aenter__()
        finally: os.environ.clear(); os.environ.update(old)


class MRun(Run):
    async def handle(self, i): await self.send(i, i % 2)


def usage(model, name, rate):
    """per GPU: INT4 share of all layer-token computations, share of tokens with any INT4 layer, most layers, number of changes"""
    out = []
    for g in (0, 1):
        L = [json.loads(l) for l in open(trace(model, name, rate, g))]; k = [x for x in L if x["ev"] == "s"][-1]["tok_by_k"]
        n = sum(k.values()) or 1; ch = [x for x in L if x["ev"] in ("up", "down")]
        out.append(dict(int4=sum(int(a) * b for a, b in k.items()) / 32 / n, any=1 - k.get("0", 0) / n, most=max((x["k"] for x in ch), default=0),
                        changes=len(ch), gap=max((x["max_step_gap_ms"] for x in ch), default=0), blocks=max((x["blocks"] for x in L if "blocks" in x), default=0)))
    return out


async def smoke(model):
    out = harness.OUT; harness.OUT = WORK / "results_smoke"; harness.OUT.mkdir(exist_ok=True); reqs = load_prompts(model, "eval")[:100]; ok = True
    os.environ["MORPH_QDELAY"] = "0.001"                                   # so that the light smoke load does cause swaps
    for mode in os.environ.get("MODES", "RR ACC PERF").split():
        tag = f"smokemorph{int(time.time())}"
        async with MServers(model, mode, 40, "smoke") as sv: s = await execute(sv, model, f"MORPH_{mode}", 40, 0, tag, None, None, reqs, run=MRun)
        d = orjson.loads((harness.OUT / model / f"{tag}__MORPH_{mode}__M640-640__r40__s0.json").read_bytes())
        v = orjson.loads((OUT / model / "long__STATIC_RR__M640-640__r8__s0.json").read_bytes())["requests"][:100]
        a = np.mean([x.get("n_out", 0) for x in d["requests"]]) / np.mean([x["n_out"] for x in v]); u = usage(model, "smoke" + mode, 40)
        good = s["err"] == 0 and .7 < a < 1.4 and max(x["most"] for x in u) > 0; ok &= good
        print(mode, "OK" if good else "FAILED", f"answer length vs FP16 {a:.2f}, KV tokens {d['kv_tokens']}", u, flush=True)
    harness.OUT = out; print("MORPH SMOKE", "OK" if ok else "FAILED", flush=True)


async def recheck(model):
    """plain vLLM again on this machine: do the saved results still hold here?"""
    reqs = load_prompts(model, "eval") * 3
    for r in map(int, os.environ.get("RATES", "72 40").split()):
        async with Servers(model, [640, 640]) as sv: await execute(sv, model, "STATIC_RR", r, 0, "recheck", None, None, reqs)
        a, b = (orjson.loads((OUT / model / f"{t}__STATIC_RR__M640-640__r{r}__s0.json").read_bytes())["summary"] for t in ("long", "recheck"))
        print(f"RECHECK {r} req/s, saved -> now:", {k: (round(a[k], 2), round(b[k], 2)) for k in ("ttft50", "ttft95", "e2e95", "tps", "preempt")}, flush=True)


TAG = "here"


async def tailor(model, dry=False):
    """TAILOR on this machine, set up as in adaptive.py / bullet.py (same limits, target 0.20, 3000 requests), tag here"""
    import adaptive as A
    clf = Classifier(MODELS[model]["clf"]); reqs = load_prompts(model, "eval") * 3; C = A.CTX; prof = await A.profile(model)
    C["start"] = [prof["M_short"], prof["M_long"]]; C["tables"] = await A.lengths(model, clf); B = "TAILOR_ADAPT_LV"
    C["target"] = dict.fromkeys(["TAILOR_ADAPT", "TAILOR_ADAPT_NC", B], 0.20)
    names = os.environ.get("TAILORS", "TAILOR_ADAPT3_LV TAILOR_ADAPT2_NC TAILOR_ADAPT2").split()
    if "TAILOR_ADAPT3_LV" in names:
        C.update(live=A.Live(), model=model)
        for k in ("survival", "tables"): C[k][B] = C[k]["TAILOR_ADAPT_NC"]
    print("start limits", C["start"], "targets", C["target"], flush=True)
    if dry: return print("TAILOR SETUP OK")
    for r in map(int, os.environ.get("RATES", "72 40 8").split()):
        for m in names:
            if (OUT / model / f"{TAG}__{m}__M640-640__r{r}__s0.json").exists(): continue
            if "live" in C: C["live"] = A.Live()                       # every run starts from the same classifier
            async with Servers(model, [A.CEIL, A.CEIL]) as sv: await A.execute(sv, model, m, r, 0, TAG, clf, None, reqs)
    print("TAILOR DONE", flush=True)


async def runs(model):
    reqs = load_prompts(model, "eval") * 3
    for r in map(int, os.environ.get("RATES", "8 40 72").split()):
        for mode in os.environ.get("MODES", "RR ACC PERF").split():
            if (OUT / model / f"long__MORPH_{mode}__M640-640__r{r}__s0.json").exists(): continue
            async with MServers(model, mode, r) as sv: await execute(sv, model, f"MORPH_{mode}", r, 0, "long", None, None, reqs, run=MRun)
            print("   ", usage(model, mode, r), flush=True)
    print("MORPH DONE", flush=True)


SHOW = ("TAILOR_ADAPT2", "TAILOR_ADAPT2_NC", "TAILOR_ADAPT3_LV")


def report(model):
    for r in (8, 40, 72):
        print(f"\n{model} {r} req/s   TTFT50  TTFT95   E2E95  tokens/s  preempt  INT4 share")
        for f in sorted(glob.glob(str(OUT / model / f"long__MORPH_*__r{r}__s0.json")) + glob.glob(str(OUT / model / f"{TAG}__*__r{r}__s0.json"))):
            m = Path(f).name.split("__")[1]
            if m not in SHOW and not m.startswith("MORPH_"): continue
            s = orjson.loads(Path(f).read_bytes())["summary"]; q = ""
            if m.startswith("MORPH_"): q = " ".join(f"{100 * u['int4']:.0f}%" for u in usage(model, m[6:], r))
            print(f"{m:22} {s['ttft50']:7.2f} {s['ttft95']:7.2f} {s['e2e95']:7.1f} {s['tps']:9.0f} {s['preempt']:8.0f}  {q}")


if __name__ == "__main__":
    model, what = sys.argv[1:3]
    if what == "report": report(model)
    else: asyncio.run(dict(smoke=smoke, run=runs, tailor=tailor, dry=lambda m: tailor(m, True), recheck=recheck)[what](model))
