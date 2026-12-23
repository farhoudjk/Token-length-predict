"""python train_multidomain.py MODEL  -> choose a length classifier by leave-one-domain-out on the training domains only,
then report it once on the three unseen evaluation datasets. Saves deploy/multi_<model>/."""
import glob, sys, time, warnings
import joblib, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from common import *
warnings.filterwarnings("ignore"); EMB = "distilbert/distilbert-base-uncased"

def embed(texts, bs=64):
    """mean-pooled DistilBERT, first 256 tokens"""
    import torch; from transformers import AutoModel, AutoTokenizer
    t = AutoTokenizer.from_pretrained(EMB); m = AutoModel.from_pretrained(EMB).eval(); o = np.argsort([len(x) for x in texts]); out = np.zeros((len(texts), 768), np.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; m.to(dev)
    with torch.inference_mode():
        for i in range(0, len(o), bs):
            b = t([texts[j] for j in o[i:i + bs]], truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
            h = m(**b).last_hidden_state; k = b["attention_mask"][..., None]; out[o[i:i + bs]] = ((h * k).sum(1) / k.sum(1)).cpu().numpy()
    return out

def hand(texts):
    """the six hand-made features of the original classifier"""
    c = Classifier.__new__(Classifier); c.vec = type("V", (), {"transform": lambda s, x: type("A", (), {"toarray": lambda s: np.zeros((1, 0))})()})()
    return np.stack([c.features(x) for x in texts])

def xgb(): return XGBClassifier(n_estimators=300, learning_rate=.05, max_depth=5, subsample=.8, colsample_bytree=.5, tree_method="hist", n_jobs=4, random_state=0)
def logit(): return make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=2000))

if __name__ == "__main__":
    model = sys.argv[1]; th = MODELS[model]["theta"]; D = WORK / "data" / "multi"
    P = json.load(open(D / f"{model}_prompts.json")); Y = np.array([json.load(open(D / f"{model}_lens_s{s}.json")) for s in (501, 502)])
    X = [p["prompt"] for p in P]; dom = np.array([p["domain"] for p in P]); y = Y > th; m = Y.mean(0) > th
    ev = load_prompts(model, "eval"); src = np.array([e["src"] for e in ev]); XE = [e["prompt"] for e in ev]
    L = np.array([[r["n_out"] for r in json.load(open(f))["requests"]][:1000] for f in sorted(glob.glob(str(WORK / f"results/{model}/sweep__STATIC_RR__M320-320__r*__s100.json")) + glob.glob(str(WORK / f"results/{model}/adapt__STATIC_RR__M320-320__r72__s*.json")))])
    print(f"train {len(P)} prompts, LONG share {y.mean():.2f}, same class with a new seed {np.mean(y[0] == y[1]):.2f}")
    for d in np.unique(dom): print(f"   {d:12} mean {Y[:, dom == d].mean():5.0f} LONG {y[:, dom == d].mean():.2f} same class again {np.mean(y[0] == y[1], where=dom == d):.2f}")
    PF = [q["prompt"] for q in load_prompts(model, "profile")]; HP, EP = hand(PF), embed(PF)
    H, HE = hand(X), hand(XE); E, EE = embed(X), embed(XE); LOG = lambda h: np.log1p(np.abs(h))
    def tf(tr, te, a, b):
        v = TfidfVectorizer(max_features=150, stop_words="english").fit([a[i] for i in tr]); return v.transform([a[i] for i in tr]).toarray(), v.transform(te).toarray()
    XX, yy = np.r_[0:len(P), 0:len(P)], np.r_[y[0], y[1]]                    # every prompt once per seed, so split outcomes count half
    A = {"words+xgb (old recipe)": lambda tr, te, Xt, Ht, Et: (lambda a, b: (np.c_[H[tr], a], np.c_[Ht, b], xgb()))(*tf(tr, Xt, X, None)),
         "meaning+logit": lambda tr, te, Xt, Ht, Et: (np.c_[LOG(H[tr]), E[tr]], np.c_[LOG(Ht), Et], logit()),
         "meaning+xgb": lambda tr, te, Xt, Ht, Et: (np.c_[H[tr], E[tr]], np.c_[Ht, Et], xgb())}
    sc = {}
    for n, f in A.items():
        acc = {}
        for d in np.unique(dom):
            tr, te = np.where(dom != d)[0], np.where(dom == d)[0]; a, b, c = f(tr, te, [X[i] for i in te], H[te], E[te])
            c.fit(np.r_[a, a], np.r_[y[0][tr], y[1][tr]]); q = c.predict_proba(b)[:, 1] > .5; acc[d] = np.mean([np.mean(q == y[s][te]) for s in (0, 1)])
        sc[n] = np.mean(list(acc.values())); print(f"leave-one-domain-out {n:24} mean {sc[n]:.3f}  " + " ".join(f"{k}={v:.2f}" for k, v in acc.items()), flush=True)
    base = {d: max(y[:, dom == d].mean(), 1 - y[:, dom == d].mean()) for d in np.unique(dom)}; print("   per-domain majority (knows the domain):", " ".join(f"{k}={v:.2f}" for k, v in base.items()))
    win = max(sc, key=sc.get); print("CHOSEN on training domains:", win)
    ye = L > th
    old = Classifier(MODELS[model]["clf"]); po = np.array([old.predict(x) for x in XE])
    def show(n, p):
        out = [f"{k}={np.mean([(p[s] > .5) == z[s] for z in ye]):.2f}(maj {max(ye[:, s].mean(), 1 - ye[:, s].mean()):.2f})" for k in ("gsm8k", "humaneval", "wildchat") for s in [src == k]]
        print(f"UNSEEN TEST {n:26} acc {np.mean([(p > .5) == z for z in ye]):.3f} majority {max(ye.mean(), 1 - ye.mean()):.3f} AUC {np.mean([roc_auc_score(z, p) for z in ye]):.3f} says LONG {np.mean(p > .5):.2f} | " + " ".join(out), flush=True)
    show("old classifier", po); al = np.arange(len(P)); fit = {}
    for n, f in A.items():
        a, b, c = f(al, None, XE, HE, EE); c.fit(np.r_[a, a], np.r_[y[0], y[1]]); p = c.predict_proba(b)[:, 1]; show(n + (" *" if n == win else ""), p)
        fit[n] = (c, p, c.predict_proba(f(al, None, PF, HP, EP)[1])[:, 1] if n == win else None)
    d = ROOT / "deploy" / f"multi_{model}"; d.mkdir(exist_ok=True)
    q = fit[win][1]; gain = np.mean([(q > .5) == z for z in ye]) - max(ye.mean(), 1 - ye.mean())
    joblib.dump(dict(kind=win, clf=fit[win][0]), d / "clf.joblib"); json.dump(dict(chosen=win, p_eval=[float(x) for x in q], p_profile=[float(x) for x in fit[win][2]], gain=float(gain), lodo=sc), open(d / "eval_pred.json", "w")); print(f"TRAIN DONE gain over majority on unseen data {gain:+.3f} (rule: at least +0.10)")
