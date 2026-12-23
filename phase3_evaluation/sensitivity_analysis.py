"""One-at-a-time sweep of the routing parameters, using the same router code as
the main comparison. The SHORT/LONG threshold needs a classifier retrained per
value: pass them as --thresholds 200=deploy/t200,500=deploy/ablation_t500."""
import argparse

import settings as S
from experiment import add_common_args, common, load_m_seqs, run_experiment
from summarize import summarize

GRIDS = {
    "delta_kv":    [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90],
    "class_bonus": [0.00, 0.05, 0.10, 0.15, 0.20, 0.25],
    "sm_idle":     [5, 10, 15, 20, 25, 30],
    "max_steal":   [15, 25, 35, 45, 55],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--param", choices=list(GRIDS))
    ap.add_argument("--thresholds", help="value=clf_dir,...")
    a = ap.parse_args()
    if a.rate is None and a.rate_start is None:
        a.rate = 56.0
    m_seqs = load_m_seqs(a.instance_cfg)
    base = {"backend": "vllm", "m_seqs": m_seqs, "router": "tailor"}
    specs = []
    for name in ([a.param] if a.param else [] if a.thresholds else GRIDS):
        specs += [{**base, "name": f"{name}={v}", "params": {name: v}} for v in GRIDS[name]]
    for item in (a.thresholds.split(",") if a.thresholds else []):
        value, cdir = item.split("=")
        specs.append({**base, "name": f"threshold={value}", "clf_dir": cdir})
    rates, seeds, out = common(a, "sensitivity")
    run_experiment(a.model, specs, rates, seeds, out)
    summarize(out)


if __name__ == "__main__":
    main()
