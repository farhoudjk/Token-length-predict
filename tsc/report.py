"""python report.py MODEL [tag] [class]  -> per-rate table, mean over finished repetitions
class: P50 and P95 split by the ACTUAL output length of each request (theta of the model), the same split for every method"""
import json, sys, glob
from collections import defaultdict
from common import *
D = defaultdict(list)
for f in glob.glob(str(WORK / "results" / sys.argv[1] / f"{sys.argv[2] if len(sys.argv) > 2 else 'main'}__*.json")):
    d = json.load(open(f)); c = d["config"]; s = dict(d["summary"])
    R = [r for r in d["requests"] if "err" not in r]
    q = [r["t_send"] - r["t_arr"] for r in R]
    s["disp95"] = float(np.percentile(q, 95)); s["e2e_mean"] = float(np.mean([r["e2e"] for r in R]))
    s["good"] = sum(r["ttft"] <= 10 and (r["e2e"] - r["ttft"]) / max(1, r["n_out"] - 1) <= .2 for r in R) / len(R)
    s["tok"] = sum(r["n_out"] for r in R)
    for nm, sel in (("S", [r for r in R if r["n_out"] <= MODELS[sys.argv[1]]["theta"]]), ("L", [r for r in R if r["n_out"] > MODELS[sys.argv[1]]["theta"]])):
        for k in ("ttft", "e2e"):
            for q_ in (50, 95): s[f"{nm}_{k}{q_}"] = float(np.percentile([r[k] for r in sel], q_)) if sel else float("nan")
    D[c["rate"], c["method"], tuple(c["mseq"])].append(s)
K = ["ttft50", "ttft95", "ttft99", "e2e50", "e2e_mean", "e2e95", "wall", "tps", "good", "kv_peak", "preempt", "disp95", "tok"]
if "class" in sys.argv[3:]: K = [f"{c}_{k}{q}" for c in "SL" for k in ("ttft", "e2e") for q in (50, 95)]
print(f"{'rate':>4} {'method':14} {'M':9} n " + " ".join(f"{k:>9}" for k in K) + "   ttft95 per rep")
last = None
for k in sorted(D):
    if last not in (None, k[0]): print()
    last = k[0]; v = D[k]
    print(f"{k[0]:>4} {k[1]:14} {k[2][0]}/{k[2][1]:<5} {len(v)} " + " ".join(f"{np.mean([x[c] for x in v]):9.2f}" for c in K)
          + "   " + " ".join(f"{x['ttft95']:.2f}" for x in v))
