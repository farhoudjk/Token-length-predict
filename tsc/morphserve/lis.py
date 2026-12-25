"""MorphServe (MLSys'26), offline part: layer swapping sequence by Layer Importance Score (paper Sec. 4.2, Alg. 1).

  python lis.py MODEL [N_SEQ]        writes order_MODEL.json (swap order, scores, WikiText-2 perplexities)

LIS_p = 0.25 LTS_p + 0.25 LRS_p + 0.5 MDS_p(Q); every step quantizes the layer with the highest LIS.
A swapped layer is the whole decoder layer of the AWQ INT4 checkpoint, norms included: AWQ moves scales between a norm and
the linears behind it, so only the layer as a whole is equivalent to the FP16 one.
Not given in the paper, chosen here: cosines are averaged over tokens; the "model output" of MDS is the logits.
"""
import json, sys, time
from pathlib import Path
import torch, torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer
import copy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import MODELS
AWQ = {"mistral7b": "TheBloke/Mistral-7B-Instruct-v0.2-AWQ", "dsl8": "casperhansen/deepseek-r1-distill-llama-8b-awq"}
ORDER = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7])


def unpack(q):
    v = (q.unsqueeze(-1) >> torch.arange(0, 32, 4, device=q.device, dtype=torch.int32)) & 15
    return v[..., ORDER.to(q.device)].flatten(1)


def awq_state(path):
    """layer index -> state dict with dequantized weights"""
    T = {}
    for f in sorted(Path(path).glob("*.safetensors")):
        with safe_open(f, "pt", device="cuda") as s:
            for k in s.keys():
                if ".layers." in k: T[k] = s.get_tensor(k)
    out = {}
    for k, v in T.items():
        i, name = k.split(".layers.")[1].split(".", 1)
        if name.endswith("qweight"):
            b = k[:-7]; q, z, s = unpack(v), unpack(T[b + "qzeros"]), T[b + "scales"]
            g = q.shape[0] // s.shape[0]
            w = (q - z.repeat_interleave(g, 0)).float() * s.float().repeat_interleave(g, 0)
            out.setdefault(int(i), {})[name[:-7] + "weight"] = w.T.half().contiguous()
        elif name.endswith(".weight"): out.setdefault(int(i), {})[name] = v.half()
    return out


@torch.inference_mode()
def main(model, n_seq=4, L=2048):
    t0 = time.time(); mid = MODELS[model]["id"]
    tok = AutoTokenizer.from_pretrained(mid)
    text = lambda s: tok("\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=s)["text"]), return_tensors="pt").input_ids[0]
    cal = text("train")[:n_seq * L].view(n_seq, L).cuda(); te = text("test"); te = te[:16 * L].view(16, L).cuda()
    m = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
    fp = list(m.model.layers); Q = []
    for i, sd in sorted(awq_state(snapshot_download(AWQ[model], local_files_only=True)).items()):
        l = copy.deepcopy(fp[i]); r = l.load_state_dict(sd, strict=False)
        assert not r.missing_keys and not r.unexpected_keys, r
        Q.append(l)
    n = len(fp); assert len(Q) == n
    pos = torch.arange(L, device="cuda")[None]; rot = m.model.rotary_emb(m.model.embed_tokens(cal[:1]), pos)
    def layer(l, h):
        o = l(h, attention_mask=None, position_ids=pos, position_embeddings=rot)      # sdpa without a mask is causal
        return o[0] if isinstance(o, tuple) else o
    cos = lambda a, b: F.cosine_similarity(a.float(), b.float(), dim=-1).mean().item()
    head = lambda h: m.lm_head(m.model.norm(h))
    def ppl(q):
        nll = 0.
        for x in te:
            h = m.model.embed_tokens(x[None])
            for i in range(n): h = layer(Q[i] if i in q else fp[i], h)
            nll += F.cross_entropy(head(h)[0, :-1].float(), x[1:]).item()
        return float(torch.tensor(nll / len(te)).exp())
    ref = 0.
    for x in te: ref += m(x[None], labels=x[None]).loss.item()
    ref = float(torch.tensor(ref / len(te)).exp()); base = ppl(())
    print(f"ppl FP16 {base:.4f} (HF forward {ref:.4f})  INT4 {ppl(range(n)):.4f}  {time.time()-t0:.0f}s", flush=True)
    assert abs(ref - base) < 0.01 * ref
    # static metrics on full-precision inputs, then the greedy selection
    inp = [m.model.embed_tokens(cal)]; LTS, LRS = [], []
    for i in range(n):
        o = layer(fp[i], inp[i]); LTS.append(cos(o, inp[i])); LRS.append(cos(o, layer(Q[i], inp[i]))); inp.append(o)
    seq, score = [], []
    while len(seq) < n:
        h = [m.model.embed_tokens(cal)]
        for i in range(n): h.append(layer(Q[i] if i in seq else fp[i], h[i]))
        cur = head(h[-1]); best = None
        for j in (j for j in range(n) if j not in seq):
            x = layer(Q[j], h[j])
            for i in range(j + 1, n): x = layer(Q[i] if i in seq else fp[i], x)
            mds = sum(cos(head(a[None]), c[None]) for a, c in zip(x, cur)) / len(x)           # one sequence at a time: 128k-token vocabularies
            lis = .25 * LTS[j] + .25 * LRS[j] + .5 * mds
            if best is None or lis > best[0]: best = (lis, j, mds)
        seq.append(best[1]); score.append(best); print(f"{len(seq):2} layer {best[1]:2} LIS {best[0]:.5f} MDS {best[2]:.6f} {time.time()-t0:.0f}s", flush=True)
    F2B = list(range(n)); table = {}
    for k in (1, 2, 4, 8, 16):
        table[k] = dict(lis=ppl(seq[:k]), front=ppl(F2B[:k]), back=ppl(F2B[::-1][:k]))
        print(k, {a: round(b, 4) for a, b in table[k].items()}, flush=True)
    json.dump(dict(model=mid, awq=AWQ[model], order=seq, lis=[s[0] for s in score], lts=LTS, lrs=LRS, ppl_fp16=base,
                   ppl_int4=ppl(range(n)), ppl=table, n_seq=n_seq, seconds=time.time() - t0), open(HERE / f"order_{model}.json", "w"), indent=1)

if __name__ == "__main__": main(sys.argv[1], *map(int, sys.argv[2:3]))
