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

def hand6(p):
    import re
    low = p.lower(); wc = len(p.split())
    return np.log1p(np.abs(np.array([len(p), wc, p.count("\n"), len(re.findall(r"[,;:]", p)) / (wc + 1),
                                 int(bool(re.search(r"```|\bdef\b|\bclass\b", low))), int("?" in low)], np.float32)))

def features(ps):
    """for a batch of prompts: log of the six hand-made features + mean-pooled embedding of the first 256 tokens"""
    with _S["torch"].inference_mode():
        b = _S["t"](ps, truncation=True, max_length=256, padding=True, return_tensors="pt"); h = _S["m"](**b).last_hidden_state
        k = b["attention_mask"][..., None]; e = ((h * k).sum(1) / k.sum(1)).numpy()
    return np.c_[np.stack([hand6(p) for p in ps]), e].astype(np.float32)

def _init_fit():
    from threadpoolctl import threadpool_limits; import sklearn.linear_model
    _S["lim"] = threadpool_limits(1)      # numpy is already loaded here, so OMP_NUM_THREADS would come too late (64 threads otherwise)
    d = np.load(WORK / "data/multi/start.npz"); _S.update(Z=d["Z"], y=d["y"])

def fit(Z, y):
    """-> (w, b): P(LONG) = sigmoid(z.w + b); start set plus live lessons, each live lesson counting LIVE_WEIGHT times"""
    from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler
    X, t, s = _S["Z"], _S["y"], np.ones(len(_S["y"]))
    if len(y): X, t, s = np.r_[X, Z], np.r_[t, y], np.r_[s, np.full(len(y), LIVE_WEIGHT)]
    sc = StandardScaler().fit(X); c = LogisticRegression(C=.01, max_iter=300).fit(sc.transform(X), t, sample_weight=s)
    w = c.coef_[0] / sc.scale_; return w.astype(np.float64), float(c.intercept_[0] - (sc.mean_ * w).sum())

class Live:
    def __init__(self, procs=3, threads=3):
        c = mp.get_context("spawn")
        self.emb = ProcessPoolExecutor(procs, c, _init_embed, (threads,)); self.fits = ProcessPoolExecutor(2, c, _init_fit)
        list(self.emb.map(features, [["warm up " * 40] * 32] * procs * 3)); self.start = self.fits.submit(fit, np.zeros((0, 774)), np.zeros(0)).result()

if __name__ == "__main__":       # build the start set once
    m = "mistral7b"; P = json.load(open(WORK / f"data/multi/{m}_prompts.json")); L = np.array(json.load(open(WORK / f"data/multi/{m}_lens_s501.json")))
    sel = np.random.default_rng(0).choice(len(P), N_START, replace=False)
    with ProcessPoolExecutor(3, mp.get_context("spawn"), _init_embed, (1,)) as ex: Z = np.concatenate(list(ex.map(features, [[P[i]["prompt"] for i in sel[k:k + 32]] for k in range(0, len(sel), 32)])))
    np.savez(WORK / "data/multi/start.npz", Z=Z, y=(L[sel] > 300).astype(int)); print("start set", Z.shape, (L[sel] > 300).mean())
