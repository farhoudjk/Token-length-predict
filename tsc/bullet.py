"""Bullet (ASPLOS'26) as a baseline: one Bullet server per GPU, requests spread round-robin.

  python bullet.py mistral7b smoke      GPU-partition self-test, then 100 requests at 8 req/s on Bullet
  python bullet.py mistral7b run        the same 100-request check, then 3000 requests at 8, 40 and 72 req/s on Bullet
  python bullet.py mistral7b cap        3000 requests at 40 and 72 req/s on Bullet, at most CAP (240) sent to each GPU at a time;
                                        the others wait in arrival order in the client (their waiting time counts)
  python bullet.py mistral7b ours       plain SGLang against TAILOR on the same SGLang servers, at RATES (default 8)
  python bullet.py mistral7b plain      the same on plain SGLang

BULLET_RR  github.com/zejia-lin/BulletServe @ c4aa493 with the command line of its README
           (--enable-bullet-engine: prefill and decode run concurrently in two processes that share the GPU through MPS).
           The released code has no file for --predictor-param-file, the per-GPU performance model that
           --enable-bullet-full (dynamic SM partitioning) calls, so SM partitioning is NOT active here.
SGLANG_RR  the same code base and options without Bullet: separates Bullet's effect from the engine (all other
           methods run on vLLM).
Local changes (tsc/ops/bullet.patch): RTX A6000 = 42 TPCs; stream-mask offset for CUDA 13.0-13.2 drivers.
Prompt batches are limited to 2048 tokens (vLLM's default) and memory to 80%: with SGLang's 16384 tokens and 85% the Bullet
servers crash (out of memory, illegal memory access) within 12-43 s at 72 req/s.
SGLang ignores per-request seeds, so answer lengths differ slightly from the vLLM runs. Limits on running requests are
Bullet's / SGLang's own. Preemptions are SGLang's "retracted" requests, read from the server logs.
"""
import asyncio, os, re, shutil, subprocess, sys, time
import aiohttp, numpy as np, orjson
from huggingface_hub import hf_hub_download
import harness
from harness import Servers, Run, execute, PORTS, LOGS, OUT
from common import *

SRC = WORK / "ext" / "bullet"; PY = WORK / "ext" / "bullet-venv" / "bin" / "python"
MPS = SRC / "log" / "mps"
MENV = dict(CUDA_MPS_PIPE_DIRECTORY=str(MPS / "nvidia-mps"), CUDA_MPS_LOG_DIRECTORY=str(MPS / "nvidia-log"))
MEM = os.environ.get("BULLET_MEM", "0.80")


def mps(on):
    if on:
        for d in MENV.values(): os.makedirs(d, exist_ok=True)
        subprocess.run(["nvidia-cuda-mps-control"], input=b"quit\n", env=dict(os.environ, **MENV), timeout=60, capture_output=True)
        time.sleep(3)                             # one left over by an interrupted run of this script (own pipe directory)
        subprocess.run(["nvidia-cuda-mps-control", "-d"], env=dict(os.environ, **MENV), check=True)
    else:
        try: subprocess.run(["nvidia-cuda-mps-control"], input=b"quit\n", env=dict(os.environ, **MENV), timeout=30)
        except subprocess.TimeoutExpired: print("MPS did not stop in time", flush=True)


class SGServers(Servers):
    def __init__(self, model, bullet):
        super().__init__(model, [0, 0]); self.bullet = bullet; self.logs = []

    async def __aenter__(self):
        if self.bullet: mps(True)
        for g in (0, 1):
            env = {k: v for k, v in os.environ.items() if not k.startswith("CUDA_MPS")}
            env["PATH"] = f"{PY.parent}:{env['PATH']}"      # flashinfer compiles its kernels with ninja
            env["CUDA_HOME"] = str(WORK / "ext" / "cuda126")   # ... and does not link with the CUDA 13 compiler of this machine
            env.update(CUDA_VISIBLE_DEVICES=str(g), **(MENV if self.bullet else {}))
            env["BULLET_SHM_TAG"] = f"_gpu{g}_{os.getpid()}_{int(time.time())}"       # see tsc/ops/bullet.patch
            lp = LOGS / f"server_{self.model}_{'bullet' if self.bullet else 'sglang'}_gpu{g}.log"; self.logs.append(lp)
            cmd = [str(PY), "-m", "sglang.launch_server", "--model-path", os.path.dirname(hf_hub_download(MODELS[self.model]["id"], "config.json", local_files_only=True)), "--served-model-name", "m",
                   "--host", "127.0.0.1", "--port", str(PORTS[g]), "--dtype", "float16", "--context-length", str(MAX_MODEL_LEN),
                   "--mem-fraction-static", MEM, "--max-prefill-tokens", "2048", "--disable-radix-cache", "--enable-metrics", "--log-level-http", "warning",
                   "--decode-log-interval", "10"]          # SGLang refreshes its load gauges only when it logs
            if self.bullet: cmd += ["--enable-bullet-engine", "--mps-pipe-dir", MENV["CUDA_MPS_PIPE_DIRECTORY"]]
            f = open(lp, "w")
            self.procs.append(subprocess.Popen(cmd, env=env, stdout=f, stderr=f, start_new_session=True, cwd=str(LOGS)))
            await asyncio.sleep(3)                  # they pick free ports one after the other
        t0 = time.time()
        while not all("fired up" in lp.read_text(errors="replace") for lp in self.logs):
            if any(p.poll() is not None for p in self.procs) or time.time() - t0 > 240:
                await self.__aexit__(); raise RuntimeError("server failed, see " + str(self.logs[0]))
            await asyncio.sleep(1)
        await asyncio.sleep(3)
        print(f"[servers] {self.model} {'Bullet' if self.bullet else 'SGLang'} ready in {time.time()-t0:.0f}s", flush=True)
        return self

    async def __aexit__(self, *a):
        await super().__aexit__()
        if self.bullet: mps(False)

    def retracted(self, g):
        """requests thrown out of the KV cache so far; reads only what the log gained since the last call"""
        if not hasattr(self, "tail"): self.tail = [[0, 0, b""], [0, 0, b""]]
        t = self.tail[g]
        with open(self.logs[g], "rb") as f: f.seek(t[0]); new = f.read()
        t[0] += len(new); lines = (t[2] + new).split(b"\n"); t[2] = lines.pop()
        t[1] += sum(int(x) for l in lines for x in re.findall(rb"#retracted_reqs: (\d+)", l))
        return float(t[1])


CAP = 0                                       # most requests at a GPU, 0 = no limit
STATE = {}                                    # finished requests of the current run


class SGMix(Run):
    """telemetry of an SGLang server under the names the controller uses"""
    extra = {}      # min_tokens >= 1 makes this SGLang version suppress the end token for good: every answer runs to max_tokens

    async def kv_size(self):
        async with self.http.get(f"http://127.0.0.1:{PORTS[0]}/get_server_info") as r: d = await r.json(content_type=None)
        k = d.get("max_total_num_tokens") or max(s.get("memory_usage", {}).get("token_capacity", 0) for s in d["internal_states"])
        return int(k)

    async def metrics(self, g):
        async with self.http.get(f"http://127.0.0.1:{PORTS[g]}/metrics") as r: txt = await r.text()
        d = dict(kv_cache_usage_perc=0., num_requests_running=0., num_requests_waiting=0.)   # absent until the first request
        for l in txt.splitlines():
            for a, b in (("token_usage", "kv_cache_usage_perc"), ("num_running_reqs", "num_requests_running"),
                         ("num_queue_reqs", "num_requests_waiting")):
                if l.startswith(f"sglang:{a}{{"): d[b] = max(d[b], float(l.rsplit(" ", 1)[1]))
        d["num_preemptions_total"] = self.sv.retracted(g)
        # SGLang counts generated tokens only when a request ends; the controller needs them as they come
        d["generation_tokens_total"] = float(sum(n for n, r in zip(self.prog, self.rec) if r and r.get("gpu") == g))
        # gauges are refreshed only while the engine works, so they stay at the last value when it is idle
        if not hasattr(self, "t0"): d["num_requests_running"] = 0.
        return d


class SGRun(SGMix):
    async def handle(self, i):
        if CAP:
            self.rec[i]["gpu"] = i % 2          # fixed at arrival, only the sending waits
            async with STATE.setdefault("sem", [asyncio.Semaphore(CAP), asyncio.Semaphore(CAP)])[i % 2]: await self.send(i, i % 2)
        else: await self.send(i, i % 2)
        if "err" not in self.rec[i]: STATE["done"] = STATE.get("done", 0) + 1


NAME = {True: "BULLET_RR", False: "SGLANG_RR"}


def selftest():
    """Does the GPU partition library really confine a kernel to the requested part of this GPU, on this driver?"""
    for g in "01":
        p = subprocess.run([str(SRC / "csrc/build/test/libsmctrl_test_stream_mask")], capture_output=True, text=True, timeout=60,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=g))
        print(f"partition self-test gpu{g}: exit {p.returncode} | {(p.stdout + p.stderr).strip()[-300:]}", flush=True)


async def smoke(sv, model):
    """100 requests at 8 req/s; answers must be about as long as on vLLM."""
    out = harness.OUT; harness.OUT = WORK / "results_smoke"; reqs = load_prompts(model, "eval")[:100]
    async with aiohttp.ClientSession() as h, h.post(f"http://127.0.0.1:{PORTS[0]}/v1/completions", json=dict(
            model="m", prompt=reqs[0]["prompt"], max_tokens=60, temperature=0)) as q:
        print("sample answer:", repr((await q.json())["choices"][0]["text"][:200]), flush=True)
    tag = f"smokebullet{int(time.time())}"
    s = await execute(sv, model, NAME[sv.bullet], 8, 0, tag, None, None, reqs, run=SGRun)
    d = orjson.loads((harness.OUT / model / f"{tag}__{NAME[sv.bullet]}__M0-0__r8__s0.json").read_bytes())
    v = orjson.loads((OUT / model / "long__STATIC_RR__M640-640__r8__s0.json").read_bytes())["requests"]
    a, b = d["requests"], v[:100]
    harness.OUT = out
    if not s["err"]:
        print("same prompt tokens as on vLLM:", sum(x["n_in"] == y["n_in"] for x, y in zip(a, b)), "of 100; mean answer tokens",
              np.mean([x["n_out"] for x in a]), "vLLM", np.mean([y["n_out"] for y in b]), "KV tokens", d["kv_tokens"], flush=True)
    ok = s["err"] == 0 and 0.7 < np.mean([x["n_out"] for x in a]) / np.mean([y["n_out"] for y in b]) < 1.4
    print("BULLET SMOKE", "OK" if ok else "FAILED", flush=True)
    if not ok: raise SystemExit(1)


def ours(model):
    """TAILOR on SGLang: the controller of adaptive.py unchanged, only the telemetry comes from SGLang"""
    import adaptive as A
    class SGTailor(A.ARun, SGMix): pass
    return A, SGTailor


async def run_ours(model, rates):
    """plain SGLang and TAILOR on the same two SGLang servers, 3000 requests, tag longsg"""
    A, SGTailor = ours(model); clf = Classifier(MODELS[model]["clf"]); reqs = load_prompts(model, "eval") * 3; C = A.CTX
    prof = await A.profile(model); C["start"] = [prof["M_short"], prof["M_long"]]; C["tables"] = await A.lengths(model, clf)
    C["target"] = dict.fromkeys(["TAILOR_ADAPT", "TAILOR_ADAPT_NC", "TAILOR_ADAPT_LV"], 0.20); C.update(live=A.Live(), model=model)
    for k in ("survival", "tables"): C[k]["TAILOR_ADAPT_LV"] = C[k]["TAILOR_ADAPT_NC"]
    for r in rates:
        jobs = [m for m in ("SGLANG_RR", "TAILOR_ADAPT3_LV", "TAILOR_ADAPT2_NC", "TAILOR_ADAPT2")
                if not (OUT / model / f"longsg__{m}__M0-0__r{r}__s0.json").exists()]
        if not jobs: continue
        async with SGServers(model, False) as sv:
            await smoke(sv, model)
            for m in jobs:
                STATE.clear()
                try: await guarded(sv, execute(sv, model, m, r, 0, "longsg", clf, None, reqs, run=SGRun if m == "SGLANG_RR" else SGTailor))
                except Exception as e:
                    print(f"{m} on SGLang RATE {r} FAILED: {type(e).__name__} {e}", flush=True); break
    print("SGLANG DONE", flush=True)


async def crashed(sv):
    while not any(p.poll() is not None for p in sv.procs) and not any("hit an exception" in l.read_text(errors="replace") for l in sv.logs):
        await asyncio.sleep(5)


async def guarded(sv, coro):
    """Run to the end, but give up at once when a server crashes, or after 14 minutes."""
    a, b = asyncio.create_task(coro), asyncio.create_task(crashed(sv))
    try:
        done, _ = await asyncio.wait({a, b}, timeout=840, return_when=asyncio.FIRST_COMPLETED)
        if a in done: return a.result()
        raise RuntimeError("server crashed" if b in done else "stalled for 14 minutes")
    finally:
        a.cancel(); b.cancel(); await asyncio.gather(a, b, return_exceptions=True)


async def main(model, what):
    global CAP
    selftest()
    if what == "smoke":
        async with SGServers(model, True) as sv: await smoke(sv, model)
        return
    if what == "ours": return await run_ours(model, tuple(map(int, os.environ.get("RATES", "8").split())))
    reqs = load_prompts(model, "eval") * 3
    bullet = what != "plain"; name = NAME[bullet]; rates = (8, 40, 72)
    if what == "cap": cap = int(os.environ.get("CAP", 240)); name = f"BULLET_CAP{cap}"; rates = (40, 72)
    if os.environ.get("RATES"): rates = tuple(map(int, os.environ["RATES"].split()))
    for r in rates:                       # low load first; fresh servers per rate, so one failure does not spoil the next
        if (OUT / model / f"long__{name}__M0-0__r{r}__s0.json").exists(): continue
        try:
            async with SGServers(model, bullet) as sv:
                CAP = 0; await smoke(sv, model); STATE.clear()
                if what == "cap": CAP = cap
                await guarded(sv, execute(sv, model, name, r, 0, "long", None, None, reqs, run=SGRun))
        except Exception as e:                  # lost requests never return: vLLM needs 6-8 minutes for the same traffic
            print(f"{name} RATE {r} FAILED: {type(e).__name__} {e}; finished {STATE.get('done', 0)} of {len(reqs)}", flush=True)
        for g in (0, 1):                        # the next start overwrites the server logs
            shutil.copy(LOGS / f"server_{model}_{'bullet' if bullet else 'sglang'}_gpu{g}.log", LOGS / f"run_{name}_r{r}_gpu{g}.log")
    print("BULLET DONE", flush=True)

if __name__ == "__main__": asyncio.run(main(*sys.argv[1:3]))
