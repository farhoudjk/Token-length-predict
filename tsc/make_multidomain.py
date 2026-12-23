"""Multi-domain training prompts for the length classifier.
The evaluation datasets (GSM8K, HumanEval, WildChat) are excluded by design; prompts sharing a long word sequence with an
evaluation prompt are dropped as well.   python make_multidomain.py   -> data/multi/<model>_prompts.json"""
import hashlib, itertools, json, re, sys
from concurrent.futures import ThreadPoolExecutor
from datasets import load_dataset
from transformers import AutoTokenizer
from common import MODELS, WORK, PROMPT_MAX, load_prompts
PER = 600; OUTD = WORK / "data" / "multi"; OUTD.mkdir(exist_ok=True)
def ctx(c, q): return f"{c}\n\n{q}"
# name: (domain, path, config, split, row -> prompt)
S = {
 "dolly": ("general", "databricks/databricks-dolly-15k", None, "train", lambda r: ctx(r["context"], r["instruction"]) if r["context"] else r["instruction"]),
 "oasst": ("general", "OpenAssistant/oasst1", None, "train", lambda r: r["text"] if r["role"] == "prompter" and r["parent_id"] is None and r["lang"] == "en" else None),
 "alpaca": ("general", "tatsu-lab/alpaca", None, "train", lambda r: ctx(r["instruction"], r["input"]) if r["input"] else r["instruction"]),
 "math": ("math", "EleutherAI/hendrycks_math", "algebra", "train", lambda r: r["problem"]),
 "aqua": ("math", "deepmind/aqua_rat", "raw", "train", lambda r: r["question"] + "\nOptions: " + " ".join(r["options"])),
 "mbpp": ("code", "google-research-datasets/mbpp", None, "train+test+validation", lambda r: r["text"] + "\n" + r["test_list"][0]),
 "codealpaca": ("code", "sahil2801/CodeAlpaca-20k", None, "train", lambda r: ctx(r["instruction"], r["input"]) if r["input"] else r["instruction"]),
 "triviaqa": ("short_qa", "mandarjoshi/trivia_qa", "rc.nocontext", "train", lambda r: r["question"]),
 "squad": ("short_qa", "rajpurkar/squad", None, "train", lambda r: ctx(r["context"], r["question"])),
 "boolq": ("short_qa", "google/boolq", None, "train", lambda r: ctx(r["passage"], r["question"] + "?")),
 "cnn": ("summary", "abisee/cnn_dailymail", "3.0.0", "train", lambda r: "Summarize the following article.\n\n" + r["article"]),
 "xsum": ("summary", "EdinburghNLP/xsum", None, "train", lambda r: "Summarize the following article in one sentence.\n\n" + r["document"]),
 "wmt": ("translation", "wmt/wmt14", "de-en", "train", lambda r: "Translate the following text to German.\n\n" + r["translation"]["en"] if len(r["translation"]["en"]) > 40 else None),
 "writing": ("creative", "euclaise/writingprompts", None, "train", lambda r: re.sub(r"^\s*\[\s*\w+\s*\]\s*", "", r["prompt"])),
 "medqa": ("medicine", "medalpaca/medical_meadow_medical_flashcards", None, "train", lambda r: r["input"]),
 "legal": ("law", "nguha/legalbench", "contract_qa", "test", None),
 "lawqa": ("law", "dim/law_stackexchange_prompts", None, "train", lambda r: r["prompt"]),
 "finance": ("finance", "gbharti/finance-alpaca", None, "train", lambda r: ctx(r["instruction"], r["input"]) if r["input"] else r["instruction"]),
}
def grab(n):
    dom, path, cfg, split, f = S[n]
    if f is None: return n, None, "skipped"
    try:
        it = load_dataset(path, cfg, split=split, streaming=True).shuffle(seed=7, buffer_size=3000)
        out, seen = [], set()
        for r in itertools.islice(it, 20000):
            p = (f(r) or "").strip(); h = hashlib.md5(p.lower().encode()).digest()
            if len(p) < 8 or h in seen: continue
            seen.add(h); out.append(p)
            if len(out) >= PER + 60: break
        return n, out, "ok"
    except Exception as e: return n, None, repr(e)[:160]
grams = lambda p, k=12: {" ".join(w[i:i + k]) for w in [re.findall(r"\w+", p.lower())] for i in range(max(1, len(w) - k + 1))}
if __name__ == "__main__":
    with ThreadPoolExecutor(4) as ex: got = {n: (o, m) for n, o, m in ex.map(grab, S)}
    ban = set().union(*[grams(p["prompt"]) for p in load_prompts("mistral7b", "eval")])
    for k, m in MODELS.items():
        t = AutoTokenizer.from_pretrained(m["id"]); rows = []
        for n, (o, msg) in got.items():
            if not o:
                if k == "mistral7b": print("!!", n, msg)
                continue
            keep = [p for p in o if not (grams(p) & ban)][:PER]
            for p in keep:
                ids = t.encode(p, truncation=True, max_length=PROMPT_MAX)
                rows.append(dict(src=n, domain=S[n][0], prompt=t.decode(ids, skip_special_tokens=True), n_in=len(ids)))
            if k == "mistral7b": print(f"{n:11} {S[n][0]:11} {len(keep)} dropped {len(o) - len([p for p in o if not (grams(p) & ban)])}")
        json.dump(rows, open(OUTD / f"{k}_prompts.json", "w")); print(k, len(rows), "mean n_in", sum(r["n_in"] for r in rows) / len(rows))
