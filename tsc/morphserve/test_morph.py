"""python test_morph.py MODEL: swapping during generation must keep every request's state, and restoring must give FP16 back bit for bit."""
import json, os, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent), str(H / "plugin")]
from common import MODELS, WORK, load_prompts
m = sys.argv[1]; AWQ = {"mistral7b": "TheBloke/Mistral-7B-Instruct-v0.2-AWQ", "dsl8": "casperhansen/deepseek-r1-distill-llama-8b-awq"}
os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", MORPH_AWQ=AWQ[m], MORPH_FORCE="0", MORPH_TRACE=str(WORK / f"logs/test_morph_{m}.jsonl"))
open(os.environ["MORPH_TRACE"], "w").close()
from vllm import LLM, SamplingParams
llm = LLM(MODELS[m]["id"], max_num_seqs=64, max_model_len=4096, dtype="float16", gpu_memory_utilization=.9, enable_prefix_caching=False)
import morphserve_vllm as P
M = P.M; core = llm.llm_engine.engine_core.engine_core; pr = [x["prompt"] for x in load_prompts(m, "eval")[::40]]
free0 = M.torch.cuda.mem_get_info()[0]
def gen(k0, changes={}, n=256):
    """greedy; changes: engine step -> number of swapped layers"""
    M.force = k0
    while M.job or len(M.sw) != k0: M.tick(); time.sleep(.002)
    for i, p in enumerate(pr): llm.llm_engine.add_request(str(i), p, SamplingParams(temperature=0, max_tokens=n, ignore_eos=True, logprobs=0))
    out = {}; s = 0; t = time.time()
    while llm.llm_engine.has_unfinished_requests():
        if s in changes: M.force = changes[s]
        for o in llm.llm_engine.step():
            if o.finished: out[int(o.request_id)] = list(o.outputs[0].token_ids)
        s += 1
    return [out[i] for i in range(len(pr))], time.time() - t
def same(a, b): return sum(x == y for x, y in zip(a, b))
def prefix(a, b): return sorted(next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), len(x)) for x, y in zip(a, b))
N = len(pr); L = len(M.fp)
ref, t_c = gen(0); ref2, _ = gen(0)
free1 = []
print("graph FP16 vs itself:", same(ref, ref2), "/", N)
int4, t_q = gen(L); print(f"all INT4: blocks {M.kv0} -> {M.bp.num_gpu_blocks} (+{100*(M.bp.num_gpu_blocks/M.kv0-1):.1f}%), identical to FP16: {same(ref, int4)}, median common prefix {prefix(ref, int4)[N//2]} tokens, {t_q:.1f}s vs {t_c:.1f}s")
back, _ = gen(0); free1 = M.torch.cuda.mem_get_info()[0]; print("after restoring all layers, identical to FP16:", same(ref, back), "/", N, "| blocks", M.bp.num_gpu_blocks)
mid, _ = gen(0, {60: 16, 160: 0}); pm = prefix(ref, mid); print("16 layers swapped at step 60, restored from 160: common prefix min/median", pm[0], pm[N//2], "(tokens before the swap must agree)")
# every KV block, new ones included, holds data that is read back correctly
M.bp.free_block_queue; M.force = 16
while M.job or len(M.sw) != 16: M.tick(); time.sleep(.002)
q = M.bp.free_block_queue; low = [b for b in M.bp.blocks if 0 < b.block_id < M.kv0 and b.ref_cnt == 0]
a16, _ = gen(16)
for b in low: q.remove(b)
b16, _ = gen(16); used_new = N * 256 // 16; q.append_n(low)
print(f"16 swapped, only the {M.bp.num_gpu_blocks - M.kv0} new blocks usable vs old blocks: identical {same(a16, b16)} / {N}")
end, _ = gen(0); print("end: FP16 again identical", same(ref, end), "/", N, "| GPU memory: first use", (free0 - free1) >> 20, "MiB, growth after that", (free1 - M.torch.cuda.mem_get_info()[0]) >> 20, "MiB")
ok = same(ref, back) == N == same(ref, end) and pm[0] >= 55 and same(a16, b16) >= N - 1 and same(ref, int4) < N and M.bp.num_gpu_blocks == M.kv0
print("MORPH TEST", "OK" if ok else "FAILED")
