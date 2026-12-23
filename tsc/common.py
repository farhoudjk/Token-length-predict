import json, os, re, zlib
from pathlib import Path
import numpy as np
import joblib
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT.parent
MODELS = {
    "mistral7b": dict(id="mistralai/Mistral-7B-Instruct-v0.2", clf="deploy", t500="deploy/ablation_t500", theta=300),
    "dsl8": dict(id="deepseek-ai/DeepSeek-R1-Distill-Llama-8B", clf="deploy/deepseek_8b_t1000",
                 t500="deploy/ablation_t500_deepseek_8b", theta=1000),
}
MAX_MODEL_LEN, PROMPT_MAX = 4096, 2000
MAX_OUT = int(os.environ.get("TSC_MAX_OUT", 2048))   # override is for smoke tests only


class Classifier:
    """Same 156 features as phase2_training, computed without pandas (checked in test_features.py)."""
    def __init__(self, d):
        self.vec = joblib.load(ROOT / d / "v13_vectorizer.pkl")
        x = XGBClassifier(); x.load_model(str(ROOT / d / "v13_xgb.json"))
        self.b = x.get_booster(); self.b.set_param({"nthread": 1})
        self.b.feature_names = None
        self.predict("warm up")

    def features(self, p):
        low = p.lower(); wc = len(p.split())
        s = [len(p), wc, p.count("\n"), len(re.findall(r"[,;:]", p)) / (wc + 1),
             int(bool(re.search(r"```|\bdef\b|\bclass\b", low))), int("?" in low)]
        return np.concatenate([np.array(s, dtype=np.float32),
                               self.vec.transform([p]).toarray()[0].astype(np.float32)])

    def predict(self, p):
        """-> P(LONG)"""
        return float(self.b.inplace_predict(self.features(p)[None])[0])


def req_seed(i, rep):
    return zlib.crc32(f"{i}-{rep}".encode()) & 0x7FFFFFFF


def load_prompts(model, pool):
    return json.load(open(WORK / "data" / f"{model}_{pool}.json"))
