"""Prompts, arrival traces and the TAILOR classifier."""
import re

import numpy as np

import settings as S


def load_prompts(model_id):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    he = load_dataset("openai/openai_humaneval", split="test")
    chat = load_dataset("allenai/WildChat-1M", split="train", streaming=True).take(S.N_WILDCHAT)
    raw = (list(gsm.select(range(S.N_GSM8K))["question"])
           + list(he.select(range(min(S.N_HUMANEVAL, len(he))))["prompt"])
           + [x["conversation"][0]["content"] for x in chat])
    out = []
    for p in raw:
        ids = tok.encode(p, add_special_tokens=False)[:S.PROMPT_MAX_TOKENS]
        out.append({"text": tok.decode(ids), "n_tokens": len(ids)})
    return out


def trace(n, rate, seed):
    """Prompt order and Poisson arrival offsets. Depends only on (n, rate, seed),
    so every method replays exactly the same requests."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    arrivals = np.cumsum(rng.exponential(1.0 / rate, size=n))
    return order, arrivals


class Classifier:
    """XGBoost SHORT(0)/LONG(1) predictor. Same v13 features as training."""

    def __init__(self, clf_dir):
        import joblib
        from xgboost import XGBClassifier
        self.vec = joblib.load(S.ROOT / clf_dir / "v13_vectorizer.pkl")
        self.model = XGBClassifier()
        self.model.load_model(str(S.ROOT / clf_dir / "v13_xgb.json"))

    def __call__(self, text):
        words = len(text.split())
        low = text.lower()
        dense = [len(text), words, text.count("\n"),
                 len(re.findall(r"[,;:]", text)) / (words + 1),
                 int(bool(re.search(r"```|\bdef\b|\bclass\b", low))),
                 int("?" in low)]
        x = np.concatenate([dense, self.vec.transform([text]).toarray()[0]])
        return int(self.model.predict(x.reshape(1, -1))[0])
