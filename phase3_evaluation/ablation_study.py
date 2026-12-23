"""TAILOR component ablations. Same traces as the main comparison."""
import argparse

from experiment import add_common_args, common, load_m_seqs, run_experiment
from summarize import summarize

VARIANTS = {
    "TAILOR":       {},
    "ABL_T500":     {"needs_t500": True},           # classifier trained at 500 tokens
    "ABL_NO_LOAD":  {"load_aware": False},          # class routing only
    "ABL_NO_CLASS": {"route_by_class": False},      # load-aware routing only
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--t500-dir", default="deploy/ablation_t500")
    a = ap.parse_args()
    m_seqs = load_m_seqs(a.instance_cfg)
    specs = []
    for name in a.variants.split(","):
        v = dict(VARIANTS[name])
        if v.pop("needs_t500", False):
            v["clf_dir"] = a.t500_dir
        specs.append({"name": name, "backend": "vllm", "m_seqs": m_seqs, "router": "tailor", **v})
    rates, seeds, out = common(a, "ablation")
    run_experiment(a.model, specs, rates, seeds, out)
    summarize(out)


if __name__ == "__main__":
    main()
