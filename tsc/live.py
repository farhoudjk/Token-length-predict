"""Live length classifier: frozen DistilBERT features + logistic regression, started on the multi-domain set and refitted
while serving on the requests whose class is already known. Runs in worker processes, so the dispatcher is never blocked."""
import json, multiprocessing as mp, os, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
WORK = Path(__file__).resolve().parent.parent.parent
N_START, LIVE_WEIGHT, KEEP = 2500, 10., 400
_S = {}

def _init_embed(th):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = str(th)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""; warnings.filterwarnings("ignore")
    import torch; from transformers import AutoModel, AutoTokenizer; torch.set_num_threads(th)
    import transformers; transformers.logging.set_verbosity_error()
    n = "distilbert/distilbert-base-uncased"; _S.update(t=AutoTokenizer.from_pretrained(n), m=AutoModel.from_pretrained(n).eval(), torch=torch)

def features(p):
    """log of the six hand-made features + mean-pooled embedding of the first 256 tokens"""
    import re
    low = p.lower(); wc = len(p.split())
    h = np.log1p(np.abs(np.array([len(p), wc, p.count("\n"), len(re.findall(r"[,;:]", p)) / (wc + 1),
                                 int(bool(re.search(r"```|\bdef\b|\bclass\b", low))), int("?" in low)], np.float32)))
    with _S["torch"].inference_mode():
        b = _S["t"](p, truncation=True, max_length=256, return_tensors="pt"); e = _S["m"](**b).last_hidden_state[0].mean(0).numpy()
    return np.r_[h, e].astype(np.float32)

def _init_fit():
    os.environ["OMP_NUM_THREADS"] = "2"; d = np.load(WORK / "data/multi/start.npz"); _S.update(Z=d["Z"], y=d["y"])

def fit(Z, y):
    """-> (w, b): P(LONG) = sigmoid(z.w + b); start set plus live lessons, each live lesson counting LIVE_WEIGHT times"""
    from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler
    X, t, s = _S["Z"], _S["y"], np.ones(len(_S["y"]))
    if len(y): X, t, s = np.r_[X, Z], np.r_[t, y], np.r_[s, np.full(len(y), LIVE_WEIGHT)]
    sc = StandardScaler().fit(X); c = LogisticRegression(C=.01, max_iter=300).fit(sc.transform(X), t, sample_weight=s)
    w = c.coef_[0] / sc.scale_; return w.astype(np.float64), float(c.intercept_[0] - (sc.mean_ * w).sum())

class Live:
    def __init__(self, procs=8, threads=2):
        c = mp.get_context("spawn")
        self.emb = ProcessPoolExecutor(procs, c, _init_embed, (threads,)); self.fits = ProcessPoolExecutor(2, c, _init_fit)
        list(self.emb.map(features, ["warm up " * 40] * procs * 6)); self.start = self.fits.submit(fit, np.zeros((0, 774)), np.zeros(0)).result()

if __name__ == "__main__":       # build the start set once
    m = "mistral7b"; P = json.load(open(WORK / f"data/multi/{m}_prompts.json")); L = np.array(json.load(open(WORK / f"data/multi/{m}_lens_s501.json")))
    sel = np.random.default_rng(0).choice(len(P), N_START, replace=False)
    with ProcessPoolExecutor(3, mp.get_context("spawn"), _init_embed, (1,)) as ex: Z = np.stack(list(ex.map(features, [P[i]["prompt"] for i in sel], chunksize=16)))
    np.savez(WORK / "data/multi/start.npz", Z=Z, y=(L[sel] > 300).astype(int)); print("start set", Z.shape, (L[sel] > 300).mean())
