"""End-to-end harness tests on CPU against mock servers."""
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "phase3_evaluation"))
import experiment  # noqa: E402
import routing  # noqa: E402
import settings as S  # noqa: E402
from rq4_evaluation import build_specs  # noqa: E402
from servers import Server  # noqa: E402

MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
PROMPTS = [{"text": f"q {400 if i % 4 == 0 else 3}", "n_tokens": 2} for i in range(40)]


def factory(backend, i, m_seq):
    port = 9400 + i
    cmd = [sys.executable, str(ROOT / "tests/mock_server.py"), "--port", str(port),
           "--slots", str(m_seq), "--backend", backend]
    return Server(backend, MODEL, i, port, m_seq, cmd=cmd)


def run(tmp_path, specs, seeds=(0,)):
    experiment.run_experiment(
        MODEL, specs, [200], list(seeds), tmp_path, server_factory=factory, prompts=PROMPTS,
        classifiers={"deploy": lambda t: int(int(t.split()[-1]) > 300)},
        predict_len=lambda t: int(t.split()[-1]), sm=lambda i: 90)
    return pd.read_csv(tmp_path / "runs.csv").set_index("method")


def requests(tmp_path, name, seed=0):
    return pd.read_csv(tmp_path / "requests" / f"{name}_r200_s{seed}.csv").sort_values("i")


def test_all_methods_share_the_trace_and_report_real_metrics(tmp_path):
    runs = run(tmp_path, build_specs(["STATIC", "TAILOR", "PRESERVE", "TRTLLM"], [2, 2], [2]))
    assert (runs.failed == 0).all() and (runs.n == 40).all()
    base = requests(tmp_path, "Static-2")
    for name in runs.index:
        other = requests(tmp_path, name)
        assert (other.arrival.values == base.arrival.values).all()
        assert (other.prompt_id.values == base.prompt_id.values).all()
    assert runs.loc["Static-2", "kv_peak_0"] == pytest.approx(0.009)   # 0.9 %, not 90 %
    assert runs.loc["Static-2", "preemptions"] > 0
    assert math.isnan(runs.loc["TensorRT-LLM-2", "preemptions"])       # unknown, not zero
    assert runs.loc["TAILOR", "clf_accuracy"] == 1.0


def test_router_queue_time_is_part_of_ttft(tmp_path):
    spec = {"name": "TAILOR", "backend": "vllm", "m_seqs": [1, 1], "router": "tailor",
            "params": {"delta_kv": 0.0}}
    runs = run(tmp_path, [spec])
    r = requests(tmp_path, "TAILOR")
    assert runs.loc["TAILOR", "overflows"] > 0 and r.router_wait.max() > 0.1
    assert (r.ttft >= r.router_wait).all() and (r.e2e >= r.ttft).all()


def test_resume_skips_finished_runs(tmp_path):
    spec = build_specs(["TAILOR"], [2, 2])
    run(tmp_path, spec)
    run(tmp_path, spec, seeds=(0, 1))
    assert len(pd.read_csv(tmp_path / "runs.csv")) == 2


def test_preserve_load_is_released_per_request():
    import asyncio
    r = routing.PreServe()
    req = {"n_tokens": 10, "pred_len": 50}
    asyncio.run(r.acquire(req))
    r.on_first_token(req)
    assert sum(r.prefill) == 0
    r.on_done(req)
    assert sum(r.expected) == 0 and sum(r.prefill) == 0


def test_ablations_remove_one_component_each():
    import ablation_study as abl
    s = {v["name"]: v for v in abl.build_specs(list(abl.VARIANTS), [300, 128], 200)}
    assert list(s) == ["TAILOR", "NoKnee", "NoSplit", "Fixed500", "NoKV"]
    assert s["NoKnee"]["m_seqs"] == s["NoSplit"]["m_seqs"] == [200, 200]
    assert s["NoSplit"]["route_by_class"] is False and "route_by_class" not in s["NoKnee"]
    assert s["Fixed500"]["clf_dir"] == "deploy/ablation_t500"
    with pytest.raises(SystemExit):
        abl.build_specs(["NoKnee"], [300, 128])
    kv = lambda i: 0.5
    assert routing.Tailor([10, 10], kv, kv)._score(0) == 0.5
    assert routing.Tailor([10, 10], kv, kv, use_kv=False)._score(0) == 0.0
