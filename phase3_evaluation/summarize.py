"""Mean and standard deviation over seeds for every method and rate."""
import sys
from pathlib import Path

import pandas as pd


def summarize(out_dir):
    df = pd.read_csv(Path(out_dir) / "runs.csv")
    keys = ["model", "method", "rate"]
    num = df.drop(columns=["seed"]).select_dtypes("number").columns.difference(["rate"])
    g = df.groupby(keys)[list(num)]
    table = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std"))
    table["seeds"] = df.groupby(keys).size()
    table.reset_index().to_csv(Path(out_dir) / "summary.csv", index=False)
    cols = ["ttft_p95_mean", "ttft_p99_mean", "e2e_p95_mean", "output_tok_s_mean",
            "preemptions_mean", "failed_mean", "seeds"]
    print(table[cols].round(3).to_string())


if __name__ == "__main__":
    summarize(sys.argv[1])
