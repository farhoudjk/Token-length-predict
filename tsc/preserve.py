"""PreServe [ICSE'26] request router, integrated from two sources:
  * routing policy + load accounting: OpsPAI/PreServe (LLMServe/serve_instance/instance.py,
    policy "preserve" == get_load_5_instance with param 2)
  * predictor glue: this project's earlier integration (Tailor2/rq3_eval_final.py)
The scaler is not used: the number of GPUs is fixed for every method.

Fixed relative to the earlier integration:
  * lengths are predicted per request on arrival (in a process pool), not serially after the clock starts
  * load is released on first token / completion, not after the whole run
  * prompt lengths are model tokens, not whitespace-separated words
"""
import importlib.util, sys, types
from pathlib import Path
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import torch

PREDICT_EXTEND = 30   # same constant as the authors' code


def _load_checkpoint(path):
    """The checkpoint pickles modules by their old class paths; register aliases for them."""
    # load model.py directly: the package __init__ pulls in training-only dependencies (nltk)
    spec = importlib.util.spec_from_file_location(
        "preserve_model", Path(__file__).resolve().parent.parent / "load_predictor" / "model.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    ResponsePredictor, QuickGELUActivation = mod.ResponsePredictor, mod.QuickGELUActivation
    import transformers.models.distilbert.modeling_distilbert as dm
    for old in ("DistilBertSdpaAttention", "MultiHeadSelfAttention", "DistilBertSelfAttention"):
        if not hasattr(dm, old):
            setattr(dm, old, next(getattr(dm, c) for c in
                    ("DistilBertSelfAttention", "MultiHeadSelfAttention") if hasattr(dm, c)))
    name = "LLMServe.global_scheduler.load_predictor.model"
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        sys.modules.setdefault(".".join(parts[:i]), types.ModuleType(".".join(parts[:i])))
    sys.modules[name].QuickGELUActivation = QuickGELUActivation
    sys.modules[name].ResponsePredictor = ResponsePredictor
    return ResponsePredictor, torch.load(path, weights_only=False, map_location="cpu")


class _Model:
    def __init__(self, path, threads):
        torch.set_num_threads(threads)
        RP, ck = _load_checkpoint(path)
        m = RP()
        tgt = m.bert.transformer.layer[-1]
        sd = ck["last_layer"].state_dict()
        tgt.load_state_dict(sd, strict=True)          # keep the current library's layer code
        m.cls.load_state_dict(ck["cls"].state_dict(), strict=True)
        m.leanrable_prompts = ck["prompt"]
        m.eval()
        self.m = m
        for _ in range(3):
            self.predict("warm up")

    @torch.inference_mode()
    def predict(self, text):
        m = self.m
        enc = m.tokenizer([m.replace_str + text], truncation=True, max_length=512, return_tensors="pt")
        we = m.bert.embeddings.word_embeddings(enc.input_ids)
        we[:, 1:m.prompt_learning_length + 1] = m.leanrable_prompts
        # authors' forward(): embeddings (position + norm) applied to the prompt-tuned word
        # embeddings, then passed to DistilBERT as inputs_embeds
        emb = m.bert.embeddings(None, we)
        out = m.bert(attention_mask=enc.attention_mask, inputs_embeds=emb)
        return int(m.cls(out.last_hidden_state[:, 0, :]).item())


_model = None


def _init(path, threads):
    global _model
    _model = _Model(path, threads)


def predict(text):
    return _model.predict(text)


class Predictor:
    """Pool sized so that prediction throughput stays well above the highest arrival rate."""
    def __init__(self, path, workers=8, threads=2):
        self.pool = ProcessPoolExecutor(workers, mp.get_context("spawn"), _init, (str(path), threads))
        list(self.pool.map(predict, ["warm up"] * workers * 4))
        self.predict = predict


class InstanceLoad:
    """incoming_prefill * 2 + expected_token_usage, with the authors' +30 extension on under-prediction."""
    def __init__(self):
        self.prefill = 0
        self.expected = 0

    def load(self):
        return self.prefill * 2 + self.expected
