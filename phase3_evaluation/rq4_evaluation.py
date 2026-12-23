"""Main comparison: static baselines, TAILOR, PreServe, TensorRT-LLM."""
import argparse

import settings as S
from experiment import add_common_args, common, load_m_seqs, run_experiment
from summarize import summarize

METHODS = ["STATIC", "TAILOR", "PRESERVE", "TRTLLM"]


def build_specs(methods, m_seqs, static_grid=S.STATIC_M_SEQS):
    specs = []
    if "STATIC" in methods:
        specs += [{"name": f"Static-{m}", "backend": "vllm", "m_seqs": [m, m], "router": "rr"}
                  for m in static_grid]
    if "TAILOR" in methods:
        specs.append({"name": "TAILOR", "backend": "vllm", "m_seqs": m_seqs, "router": "tailor"})
    if "PRESERVE" in methods:
        specs.append({"name": "PreServe", "backend": "vllm", "m_seqs": m_seqs, "router": "preserve"})
    if "TRTLLM" in methods:
        specs += [{"name": f"TensorRT-LLM-{m}", "backend": "trtllm", "m_seqs": [m, m], "router": "rr"}
                  for m in static_grid]
    return specs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--static-m-seqs", default=",".join(map(str, S.STATIC_M_SEQS)))
    a = ap.parse_args()
    methods = a.methods.upper().split(",")
    unknown = set(methods) - set(METHODS)
    if unknown:
        ap.error(f"unknown methods: {sorted(unknown)}")
    rates, seeds, out = common(a, "rq4")
    grid = [int(x) for x in a.static_m_seqs.split(",")]
    run_experiment(a.model, build_specs(methods, load_m_seqs(a.instance_cfg), grid), rates, seeds, out)
    summarize(out)


if __name__ == "__main__":
    main()
