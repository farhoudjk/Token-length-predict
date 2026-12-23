"""Prediction pool must sustain well over 72 req/s and be deterministic."""
import time
from common import *
from preserve import Predictor
if __name__ == "__main__":
    p = Predictor(WORK / "preserve.pth")
    P = [r["prompt"] for r in load_prompts("mistral7b", "eval")]
    a = time.perf_counter(); o = list(p.pool.map(p.predict, P)); d = time.perf_counter() - a
    print(f"pool {len(P)/d:.0f} req/s; predicted length p5/p50/p95", np.percentile(o, [5, 50, 95]))
    assert o[:50] == list(p.pool.map(p.predict, P[:50])) and len(P) / d > 72
