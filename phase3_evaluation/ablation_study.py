"""TAILOR component ablations. Same traces as the main comparison."""
import argparse

from experiment import add_common_args, common, load_m_seqs, run_experiment
from summarize import summarize

# Each variant removes one component of TAILOR.
VARIANTS = {
    "TAILOR":   {},
    "NoKnee":   {"mixed": True},                          # one mixed-workload M_Seq on both GPUs
    "NoSplit":  {"mixed": True, "route_by_class": False}, # no SHORT/LONG split: alternate GPUs
    "Fixed500": {"t500": True},                           # classifier threshold fixed at 500 tokens
    "NoKV":     {"use_kv": False},                        # load score without the KV term
}


def build_specs(names, m_seqs, mixed_m_seq=None, t500_dir="deploy/ablation_t500"):
    specs = []
    for name in names:
        if name not in VARIANTS:
            raise SystemExit(f"unknown variant {name!r}; choose from {', '.join(VARIANTS)}")
        v = dict(VARIANTS[name])
        limits = m_seqs
        if v.pop("mixed", False):
            if not mixed_m_seq:
                raise SystemExit(f"{name} needs --mixed-m-seq (M_Seq profiled on the mixed workload)")
            limits = [mixed_m_seq, mixed_m_seq]
        if v.pop("t500", False):
            v["clf_dir"] = t500_dir
        specs.append({"name": name, "backend": "vllm", "m_seqs": limits, "router": "tailor", **v})
    return specs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--mixed-m-seq", type=int,
                    help="M_Seq for NoKnee and NoSplit, profiled on the mixed SHORT+LONG workload")
    ap.add_argument("--t500-dir", default="deploy/ablation_t500")
    a = ap.parse_args()
    specs = build_specs(a.variants.split(","), load_m_seqs(a.instance_cfg), a.mixed_m_seq, a.t500_dir)
    rates, seeds, out = common(a, "ablation")
    run_experiment(a.model, specs, rates, seeds, out)
    summarize(out)


if __name__ == "__main__":
    main()
