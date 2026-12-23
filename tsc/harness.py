"""Serving harness for the TSC revision.

Every method uses the same two vLLM servers, the same client and the same clock:
TTFT/E2E are measured from the SCHEDULED ARRIVAL of a request, so classification, prediction
and dispatcher-queue time are all included, for every method.
"""
import argparse, asyncio, json, os, signal, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import aiohttp, numpy as np, orjson
from common import *

OUT = WORK / "results"; LOGS = WORK / "logs"
OUT.mkdir(exist_ok=True); LOGS.mkdir(exist_ok=True)
PORTS = [9200, 9201]
THETA = 0.60          # overflow threshold on score = active/M_seq + kv   (value in the released code)
DELTA_KV = 0.90       # Eq. 13 KV guard
DELTA_SM = 15         # Eq. 13 SM guard (%), used by TAILOR_PAPER
N_STEAL = 45

try:
    import pynvml; pynvml.nvmlInit()
    _H = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in (0, 1)]
    def gpu_util(i): return pynvml.nvmlDeviceGetUtilizationRates(_H[i]).gpu
except Exception as e:
    raise SystemExit(f"NVML required: {e}")


# ── servers ──────────────────────────────────────────────────────────────────
class Servers:
    def __init__(self, model, mseqs):
        self.model, self.mseqs, self.procs = model, list(mseqs), []

    async def __aenter__(self):
        for g, m in enumerate(self.mseqs):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            log = open(LOGS / f"server_{self.model}_gpu{g}_m{m}.log", "w")
            cmd = [str(WORK / "venv/bin/vllm"), "serve", MODELS[self.model]["id"], "--served-model-name", "m",
                   "--port", str(PORTS[g]), "--max-num-seqs", str(m), "--max-model-len", str(MAX_MODEL_LEN),
                   "--gpu-memory-utilization", "0.90", "--dtype", "float16", "--no-enable-prefix-caching",
                   "--scheduling-policy", "priority", "--generation-config", "vllm", "--disable-uvicorn-access-log"]
            self.procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=log, start_new_session=True))
        t0 = time.time()
        async with aiohttp.ClientSession() as s:
            for g in (0, 1):
                while True:
                    if self.procs[g].poll() is not None or time.time() - t0 > 600:
                        await self.__aexit__(); raise RuntimeError(f"server {g} failed, see logs/")
                    try:
                        async with s.get(f"http://127.0.0.1:{PORTS[g]}/health") as r:
                            if r.status == 200: break
                    except aiohttp.ClientError: pass
                    await asyncio.sleep(1)
        print(f"[servers] {self.model} M={self.mseqs} ready in {time.time()-t0:.0f}s", flush=True)
        return self

    async def __aexit__(self, *a):
        for p in self.procs:                      # only process groups started above
            try: os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError: pass
        for p in self.procs:
            try: p.wait(40)
            except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); p.wait()
        await asyncio.sleep(4)


# ── one run ──────────────────────────────────────────────────────────────────
class Run:
    extra = dict(min_tokens=1)                   # no empty answers

    def __init__(self, servers, reqs, arrivals, method, rep, clf=None, preserve=None):
        self.sv, self.reqs, self.arr, self.method, self.rep = servers, reqs, arrivals, method, rep
        self.M = servers.mseqs
        self.clf, self.pre = clf, preserve
        self.active = [0, 0]; self.kv = [0., 0.]; self.kv_extra = [0., 0.]
        self.rec = [None] * len(reqs)
        self.samples = []; self.queue = asyncio.Queue(); self.steal = 0
        self.n_over = self.n_spill = 0
        self.stop = asyncio.Event(); self.all_arrived = asyncio.Event()
        self.pool = ThreadPoolExecutor(4)
        self.max_lag = 0.0
        self.prog = [0] * len(reqs)              # stream chunks received so far, per request
        if preserve:
            from preserve import InstanceLoad
            self.pl = [InstanceLoad(), InstanceLoad()]

    def now(self): return time.perf_counter() - self.t0

    async def metrics(self, g):
        for k in range(5):                       # telemetry reads are idempotent, so retry a dropped connection
            try:
                async with self.http.get(f"http://127.0.0.1:{PORTS[g]}/metrics") as r:
                    txt = await r.text()
                break
            except aiohttp.ClientError:
                if k == 4: raise
                await asyncio.sleep(0.05)
        d = {}
        for l in txt.splitlines():
            if l.startswith("vllm:"):
                k = l.split("{", 1)[0]
                if k in ("vllm:kv_cache_usage_perc", "vllm:num_requests_running", "vllm:num_requests_waiting",
                         "vllm:num_preemptions_total", "vllm:generation_tokens_total", "vllm:prompt_tokens_total",
                         "vllm:request_prefill_kv_computed_tokens_sum"):
                    d[k[5:]] = float(l.rsplit(" ", 1)[1])
        for k in ("kv_cache_usage_perc", "num_preemptions_total", "num_requests_running"):
            if k not in d: raise RuntimeError(f"telemetry missing: {k}")       # never run blind
        return d

    async def kv_size(self):
        async with self.http.get(f"http://127.0.0.1:{PORTS[0]}/metrics") as r: t = await r.text()
        return int(re.search(r'num_gpu_blocks="(\d+)"', t)[1]) * int(re.search(r'block_size="(\d+)"', t)[1])

    async def monitor(self):
        while not self.stop.is_set():
            t = self.now()
            ms = await asyncio.gather(self.metrics(0), self.metrics(1))
            for g, d in enumerate(ms):
                self.kv[g] = d["kv_cache_usage_perc"]; self.kv_extra[g] = 0.
            self.samples.append([round(t, 2)] + [[d["kv_cache_usage_perc"], d["num_requests_running"],
                                d.get("num_requests_waiting", 0), gpu_util(g), self.active[g]] for g, d in enumerate(ms)]
                                + [self.queue.qsize()])
            a = time.perf_counter(); await asyncio.sleep(0.2)
            self.max_lag = max(self.max_lag, time.perf_counter() - a - 0.2)

    async def send(self, i, g, prio=0, pred_len=None):
        q, r = self.reqs[i], self.rec[i]
        r["gpu"] = g; r["t_send"] = self.now()
        self.active[g] += 1
        body = dict(model="m", prompt=q["prompt"], max_tokens=MAX_OUT, temperature=0.7, **self.extra,
                    seed=req_seed(i, self.rep), stream=True, stream_options={"include_usage": True}, priority=prio)
        pl = self.pl[g] if pred_len is not None else None
        n = 0; budget = pred_len or 0; last = b""
        if pl: pl.prefill += q["n_in"]; pl.expected += q["n_in"] + budget
        try:
            async with self.http.post(f"http://127.0.0.1:{PORTS[g]}/v1/completions", data=orjson.dumps(body),
                                      headers={"Content-Type": "application/json"}) as resp:
                if resp.status != 200: raise RuntimeError(f"{resp.status} {(await resp.text())[:200]}")
                async for line in resp.content:
                    if not line.startswith(b"data: {"): continue
                    n += 1; last = line; self.prog[i] = n
                    if n == 1:
                        r["ttft"] = self.now() - r["t_arr"]
                        if pl: pl.prefill -= q["n_in"]
                    if pl and n > budget:
                        budget += 30; pl.expected += 30
            u = orjson.loads(last[6:])["usage"]
            r["n_out"], r["n_in"] = u["completion_tokens"], u["prompt_tokens"]
        except Exception as e:
            r["err"] = repr(e)
            if pl and n == 0: pl.prefill -= q["n_in"]
        finally:
            r["e2e"] = self.now() - r["t_arr"]
            self.active[g] -= 1
            if pl: pl.expected -= q["n_in"] + budget

    # ── TAILOR ───────────────────────────────────────────────────────────────
    def score(self, g): return self.active[g] / self.M[g] + self.kv[g]

    async def tailor(self, i, pref, load_aware=True):
        long = self.rec[i]["p_long"] > .5
        capped = self.paper and long and self.steal >= N_STEAL
        alt = 1 - pref
        if not load_aware or self.score(pref) <= self.score(alt):
            g = pref
        elif self.score(alt) < THETA and not (alt == 0 and capped):
            g = alt; self.n_spill += 1; self.rec[i]["tier"] = 2
        else:
            self.n_over += 1; self.rec[i]["tier"] = 3
            await self.queue.put(i); return
        await self.tracked(i, g)

    async def tracked(self, i, g):
        t = g == 0 and self.rec[i]["p_long"] > .5
        self.steal += t
        try: await self.send(i, g)
        finally: self.steal -= t

    def spawn(self, c): self.tasks.append(asyncio.create_task(c))

    async def drain_guarded(self):
        """Revised overflow drain: release the queue head to a worker with a free sequence slot and
        KV below DELTA_KV, lower KV first (Eq. 13 with slot occupancy in place of NVML utilisation).
        kv_extra adds the prompt tokens sent since the last telemetry sample."""
        while not (self.all_arrived.is_set() and self.queue.empty()):
            ok = [g for g in (0, 1) if self.active[g] < self.M[g] and self.kv[g] + self.kv_extra[g] < DELTA_KV]
            if self.queue.empty() or not ok:
                await asyncio.sleep(0.02); continue
            g = min(ok, key=lambda g: self.kv[g] + self.kv_extra[g])
            i = self.queue.get_nowait()
            self.kv_extra[g] += self.reqs[i]["n_in"] / self.kv_tokens
            self.spawn(self.tracked(i, g)); await asyncio.sleep(0)

    async def drain_paper(self):
        """Overflow drain as released with the FSE submission, plus the KV clause of Eq. 13."""
        while not (self.all_arrived.is_set() and self.queue.empty()):
            if self.queue.empty(): await asyncio.sleep(0.5); continue
            sm = [gpu_util(0), gpu_util(1)]
            idle = [(sm[g] < DELTA_SM and self.kv[g] < DELTA_KV) or self.all_arrived.is_set() for g in (0, 1)]
            if not any(idle): await asyncio.sleep(0.5); continue
            g = 0 if idle[0] and (not idle[1] or sm[0] <= sm[1]) else 1
            if g == 0 and self.steal >= N_STEAL:
                if idle[1]: g = 1
                else: await asyncio.sleep(0.5); continue
            self.spawn(self.tracked(self.queue.get_nowait(), g))
            await asyncio.sleep(0.15)

    # ── per-request entry ────────────────────────────────────────────────────
    async def handle(self, i):
        m, r = self.method, self.rec[i]
        loop = asyncio.get_running_loop()
        if m == "STATIC_RR": return await self.send(i, i % 2)
        if m == "LEAST_LOADED": return await self.send(i, min((0, 1), key=lambda g: self.active[g]))
        if m == "PRESERVE":
            n = await loop.run_in_executor(self.pre.pool, self.pre.predict, self.reqs[i]["prompt"])
            n = max(1, min(n, MAX_MODEL_LEN - self.reqs[i]["n_in"])); r["pred_len"] = n
            return await self.send(i, min((0, 1), key=lambda g: self.pl[g].load()), pred_len=n)
        p = await loop.run_in_executor(self.pool, self.clf.predict, self.reqs[i]["prompt"])
        r["p_long"] = p; r["t_clf"] = self.now() - r["t_arr"]; cls = int(p > .5)
        if m == "SJF": return await self.send(i, min((0, 1), key=lambda g: self.active[g]), prio=int(1000 * p))
        if m == "TAILOR_NOKV": return await self.tailor(i, cls, load_aware=False)
        if m == "TAILOR_NOSPLIT": return await self.tailor(i, i % 2)
        return await self.tailor(i, cls)          # TAILOR, TAILOR_PAPER, TAILOR_T500, TAILOR_NOKNEE

    async def go(self):
        self.tasks = []; self.paper = self.method == "TAILOR_PAPER"
        conn = aiohttp.TCPConnector(limit=0, keepalive_timeout=2)   # below uvicorn's 5 s, avoids reuse races
        async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=3600),
                                         read_bufsize=2**18) as self.http:
            m0 = [await self.metrics(g) for g in (0, 1)]
            if any(d["num_requests_running"] for d in m0): raise RuntimeError("server not idle")
            self.kv_tokens = await self.kv_size()
            self.t0 = time.perf_counter()
            mon = asyncio.create_task(self.monitor())
            dr = asyncio.create_task(self.drain_paper() if self.paper else self.drain_guarded()) \
                if self.method.startswith("TAILOR") else None
            for i, a in enumerate(self.arr):
                if (s := a - self.now()) > 0: await asyncio.sleep(s)
                self.rec[i] = dict(i=i, t_arr=float(a), disp_late=self.now() - float(a))
                self.spawn(self.handle(i))
            await asyncio.sleep(0)
            # handlers put into the queue before all_arrived is set
            while any(r.get("gpu") is None and r.get("tier") != 3 for r in self.rec): await asyncio.sleep(0.01)
            self.all_arrived.set()
            if dr: await dr
            work = asyncio.gather(*self.tasks)
            await asyncio.wait([work, mon], return_when=asyncio.FIRST_COMPLETED)
            if mon.done(): work.cancel(); mon.result(); raise RuntimeError("monitor stopped early")
            await work
            wall = self.now(); self.stop.set(); await mon
            await asyncio.sleep(0.5)
            m1 = [await self.metrics(g) for g in (0, 1)]
        return dict(wall=wall, spill=self.n_spill, overflow=self.n_over, kv_tokens=self.kv_tokens, max_lag=self.max_lag,
                    delta=[{k: b[k] - a.get(k, 0) for k in b} for a, b in zip(m0, m1)],
                    requests=self.rec, samples=self.samples)


def summarize(d):
    R = d["requests"]; ok = [r for r in R if "err" not in r]
    tt = [r["ttft"] for r in ok]; ee = [r["e2e"] for r in ok]; S = d["samples"]
    p = lambda a, q: float(np.percentile(a, q))
    return dict(n=len(R), err=len(R) - len(ok), ttft50=p(tt, 50), ttft95=p(tt, 95), ttft99=p(tt, 99), e2e50=p(ee, 50),
                e2e95=p(ee, 95), wall=d["wall"], tps=sum(r["n_out"] for r in ok) / d["wall"],
                preempt=sum(x["num_preemptions_total"] for x in d["delta"]),
                kv_peak=max(max(s[1][0], s[2][0]) for s in S), kv_mean=float(np.mean([(s[1][0] + s[2][0]) / 2 for s in S])),
                spill=d["spill"], overflow=d["overflow"], gpu0=sum(r.get("gpu") == 0 for r in ok), max_lag=d["max_lag"])


def poisson(n, rate, seed): return np.cumsum(np.random.default_rng(seed).exponential(1 / rate, n))


async def execute(sv, model, method, rate, rep, tag, clf, preserve, reqs, arrivals=None, run=None):
    f = OUT / model / f"{tag}__{method}__M{sv.mseqs[0]}-{sv.mseqs[1]}__r{rate}__s{rep}.json"
    if f.exists(): return json.load(open(f))["summary"]
    f.parent.mkdir(exist_ok=True)
    arr = poisson(len(reqs), rate, 1000 + rep) if arrivals is None else arrivals
    d = await (run or Run)(sv, reqs, arr, method, rep, clf, preserve).go()
    s = summarize(d); d["summary"] = s
    d["config"] = dict(model=model, method=method, rate=rate, rep=rep, tag=tag, mseq=sv.mseqs, theta=THETA, delta_kv=DELTA_KV)
    if s["err"]: print("  !! errors:", next(r["err"] for r in d["requests"] if "err" in r), flush=True)
    tmp = f.with_suffix(".tmp"); tmp.write_bytes(orjson.dumps(d, option=orjson.OPT_SERIALIZE_NUMPY)); tmp.rename(f)
    print(f"{time.strftime('%H:%M:%S')} {tag:8} {method:14} M={sv.mseqs} r={rate:<3} s={rep} TTFT95={s['ttft95']:.2f} "
          f"TTFT99={s['ttft99']:.2f} E2E95={s['e2e95']:.1f} wall={s['wall']:.0f} tps={s['tps']:.0f} pre={s['preempt']:.0f} "
          f"kv={s['kv_peak']:.2f} spill={s['spill']} over={s['overflow']} err={s['err']} lag={s['max_lag']:.2f}", flush=True)
    return s
