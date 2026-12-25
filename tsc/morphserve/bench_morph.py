"""python bench_morph.py MODEL: decode step time by batch size: FP16, 16 layers INT4, all layers INT4, and the last without CUDA graphs."""
import os, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent), str(H / "plugin")]
from common import MODELS
m = sys.argv[1]; AWQ = {"mistral7b": "TheBloke/Mistral-7B-Instruct-v0.2-AWQ", "dsl8": "casperhansen/deepseek-r1-distill-llama-8b-awq"}
os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", MORPH_AWQ=AWQ[m], MORPH_FORCE="0", MORPH_MAX="32", MORPH_STEP="16", MORPH_TRACE="/root/tailor-tsc/logs/bench_morph.jsonl")
from vllm import LLM, SamplingParams
llm = LLM(MODELS[m]["id"], max_num_seqs=640, max_model_len=4096, dtype="float16", gpu_memory_utilization=.9, enable_prefix_caching=False)
import morphserve_vllm as P
M = P.M; e = llm.llm_engine; L = len(M.fp); rid = 0
def step_ms(k, eager, n, steps=60):
    global rid
    M.force = k
    while M.job or len(M.sw) != k: M.tick(); time.sleep(.002)
    M.eager = eager; M.inner.do_not_compile = bool(k) or eager
    for _ in range(n): e.add_request(str(rid), dict(prompt_token_ids=[1] + [1000 + (rid * 7 + j) % 9000 for j in range(200)]), SamplingParams(temperature=0, max_tokens=10**3, ignore_eos=True)); rid += 1
    ids = [str(i) for i in range(rid - n, rid)]
    while len(M.sched.running) < n or any(r.num_output_tokens < 5 for r in M.sched.running): e.step()
    t = time.perf_counter()
    for _ in range(steps): e.step()
    t = time.perf_counter() - t; e.abort_request(ids)
    while e.has_unfinished_requests(): e.step()
    for _ in range(3): e.step()
    return 1e3 * t / steps
M.max = 32
for n in (8, 64, 256, 512):
    r = [step_ms(0, False, n, 40), step_ms(16, False, n, 40), step_ms(L, False, n, 40), step_ms(L, True, n, 40)]
    print("BENCH %s batch %4d | FP16 %.1f ms | 16 INT4 %.1f | all INT4 %.1f | all INT4 without graphs %.1f" % (m, n, *r), flush=True)
