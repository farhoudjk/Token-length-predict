"""Evaluation pool (1000) and a DISJOINT profiling pool (800) for M_Seq profiling."""
import json, sys
from datasets import load_dataset
from transformers import AutoTokenizer
from common import MODELS, WORK, PROMPT_MAX
(WORK / "data").mkdir(exist_ok=True)
N = 418
gt = load_dataset("openai/gsm8k", "main", split="test")["question"]
gtr = load_dataset("openai/gsm8k", "main", split="train")["question"]
he = load_dataset("openai/openai_humaneval", split="test")["prompt"]
mb = load_dataset("google-research-datasets/mbpp", split="train+test")
wc = [c for c in (r["conversation"][0]["content"] for r in
      load_dataset("allenai/WildChat-1M", split="train", streaming=True).take(3000)) if c.strip()]
ev = [("gsm8k", p) for p in gt[:N]] + [("humaneval", p) for p in he] + [("wildchat", p) for p in wc[:N]]
seen = {p for _, p in ev}
wp = [p for p in dict.fromkeys(wc[N:]) if p not in seen][:335]
pr = [("gsm8k", p) for p in gtr[:335]] + [("mbpp", r["text"] + "\n" + r["test_list"][0]) for r in list(mb)[:130]] + [("wildchat", p) for p in wp]
print(len(ev), len(pr))
for k, m in MODELS.items():
    t = AutoTokenizer.from_pretrained(m["id"])
    for name, pool in (("eval", ev), ("profile", pr)):
        out = []
        for src, p in pool:
            ids = t.encode(p, truncation=True, max_length=PROMPT_MAX)
            txt = t.decode(ids, skip_special_tokens=True)
            out.append(dict(src=src, prompt=txt, n_in=len(ids)))
        json.dump(out, open(WORK / "data" / f"{k}_{name}.json", "w"))
        print(k, name, len(out), sum(o["n_in"] for o in out) / len(out))
