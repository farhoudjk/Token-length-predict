"""The fast feature path must equal the pandas path used in training/evaluation."""
import sys, numpy as np, pandas as pd
from common import *
import importlib.util, ast
src = (ROOT / "phase2_training/train_2class_advancedfeatures.py").read_text()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "extract_v13_features")
ns = {"pd": pd}; exec(ast.unparse(fn), ns)
for k, m in MODELS.items():
    P = [r["prompt"] for r in load_prompts(k, "eval")]
    for d in (m["clf"], m["t500"]):
        c = Classifier(d)
        X, _ = ns["extract_v13_features"](pd.DataFrame({"prompt": P}), c.vec)
        F = np.stack([c.features(p) for p in P])
        bad = np.abs(F - X.values.astype(np.float32)).max(1) > 1e-6
        x = XGBClassifier(); x.load_model(str(ROOT / d / "v13_xgb.json"))
        a = x.predict(X.values); b = np.array([c.predict(p) > .5 for p in P])
        print(k, d, "feature mismatches", int(bad.sum()), "label mismatches", int((a != b).sum()), "LONG share %.3f" % b.mean())
        assert not bad.any() and (a == b).all()
