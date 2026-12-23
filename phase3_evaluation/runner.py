"""One load generator and one stopwatch for every method.

TTFT and E2E are measured from the request's scheduled arrival time, so
classifier time, router queueing and server queueing are all included.
"""
import asyncio
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import aiohttp
import numpy as np

import settings as S
from servers import Monitor
from workload import trace


def nvml_reader():
    import pynvml
    pynvml.nvmlInit()
    handles = [pynvml.nvmlDeviceGetHandleByIndex(g) for g in S.GPUS]
    return lambda i: pynvml.nvmlDeviceGetUtilizationRates(handles[i]).gpu


async def _stream(session, server, req, router, clock):
    body = {"model": server.model, "prompt": req["text"], "max_tokens": req["max_tokens"],
            "temperature": S.TEMPERATURE, "stream": True,
            "stream_options": {"include_usage": True}}
    if server.backend == "vllm":
        body["seed"] = req["seed"] * 100_000 + req["i"]
    first, tokens, finish = None, 0, None
    async with session.post(server.url + "/v1/completions", json=body) as r:
        r.raise_for_status()
        async for line in r.content:
            line = line.strip()
            if not line.startswith(b"data:") or line.endswith(b"[DONE]"):
                continue
            msg = json.loads(line[5:])
            if "error" in msg:
                raise RuntimeError(msg["error"])
            if msg.get("usage"):
                tokens = msg["usage"]["completion_tokens"]
            for c in msg.get("choices", []):
                finish = c.get("finish_reason") or finish
                if first is None and (c.get("text") or c.get("finish_reason")):
                    first = clock()
                    router.on_first_token(req)
    return first, clock(), tokens, finish


async def run_once(servers, router, prompts, rate, seed, classify=None, predict_len=None, sm=None):
    """Replay the (rate, seed) trace. Returns (per-request rows, run summary)."""
    order, arrivals = trace(len(prompts), rate, seed)
    pool = ThreadPoolExecutor(max_workers=1)
    timeout = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
        monitors = [Monitor(s, session) for s in servers]
        for mon in monitors:
            await mon.poll()
        if hasattr(router, "kv"):
            router.kv = lambda i: monitors[i].kv
        stop = asyncio.Event()
        watchers = [asyncio.create_task(m.run(stop)) for m in monitors]
        util = [[], []]

        async def sample_sm():
            while sm and not stop.is_set():
                for i in (0, 1):
                    util[i].append(sm(i))
                await asyncio.sleep(0.5)
        watchers.append(asyncio.create_task(sample_sm()))

        router.start()
        t0 = time.perf_counter()
        clock = lambda: time.perf_counter() - t0
        arrived = 0

        async def one(i, at):
            nonlocal arrived
            await asyncio.sleep(max(0.0, at - clock()))
            p = prompts[order[i]]
            req = {"i": i, "seed": seed, "prompt_id": int(order[i]), "text": p["text"],
                   "n_tokens": p["n_tokens"], "max_tokens": S.MAX_TOKENS, "arrival": at}
            row = {"i": i, "prompt_id": req["prompt_id"], "arrival": at, "error": ""}
            loop = asyncio.get_running_loop()
            try:
                if router.needs_class or S.BUDGETS == "class":
                    req["pred"] = row["pred"] = await loop.run_in_executor(pool, classify, p["text"])
                    if S.BUDGETS == "class" and req["pred"] == 0:
                        req["max_tokens"] = S.MAX_TOKENS_SHORT
                if router.needs_length:
                    n = await loop.run_in_executor(pool, predict_len, p["text"])
                    req["pred_len"] = row["pred_len"] = min(max(n, 1), S.MAX_TOKENS)
                arrived += 1
                if arrived == len(prompts) and hasattr(router, "draining"):
                    router.draining = True
                s = await router.acquire(req)
                sent = clock()
                try:
                    first, end, tokens, finish = await _stream(session, servers[s], req, router, clock)
                finally:
                    router.on_done(req)
                if first is None:
                    raise RuntimeError("no tokens returned")
                row.update(server=s, router_wait=sent - at, ttft=first - at, e2e=end - at,
                           end=end, tokens=tokens, finish=finish)
            except Exception as e:                       # recorded, never silently dropped
                row["error"] = f"{type(e).__name__}: {e}"
            return row

        rows = await asyncio.gather(*(one(i, float(a)) for i, a in enumerate(arrivals)))
        await router.close()
        stop.set()
        await asyncio.gather(*watchers)          # surfaces monitor errors
        for mon in monitors:
            await mon.poll()
    pool.shutdown()
    return rows, summarise_run(rows, monitors, router, util)


def _pct(values, q):
    return float(np.percentile(values, q)) if len(values) else math.nan


def summarise_run(rows, monitors, router, util):
    ok = [r for r in rows if not r["error"]]
    out = {"n": len(rows), "failed": len(rows) - len(ok), **router.stats}
    for key in ("ttft", "e2e", "router_wait"):
        for q in (50, 95, 99):
            out[f"{key}_p{q}"] = _pct([r[key] for r in ok], q)
    span = (max(r["end"] for r in ok) - min(r["arrival"] for r in ok)) if ok else math.nan
    out["makespan_s"] = span
    out["output_tok_s"] = sum(r["tokens"] for r in ok) / span if ok else math.nan
    out["req_s"] = len(ok) / span if ok else math.nan
    out["goodput_req_s"] = (sum(r["ttft"] <= S.SLO_TTFT_S and r["e2e"] <= S.SLO_E2E_S for r in ok) / span
                            if ok else math.nan)
    out["truncated"] = sum(r.get("finish") == "length" for r in ok)
    for i, m in enumerate(monitors):
        out[f"kv_avg_{i}"] = float(np.mean(m.samples)) if m.samples else math.nan
        out[f"kv_peak_{i}"] = float(np.max(m.samples)) if m.samples else math.nan
        out[f"sm_avg_{i}"] = float(np.mean(util[i])) if util[i] else math.nan
        out[f"n_server_{i}"] = sum(r.get("server") == i for r in ok)
    out["preemptions"] = sum(m.preemptions for m in monitors)
    return out


def add_class_metrics(rows, summary, threshold):
    """Per-class tails by ACTUAL output length, and classifier accuracy."""
    ok = [r for r in rows if not r["error"]]
    for name, is_long in (("short", False), ("long", True)):
        sub = [r for r in ok if (r["tokens"] > threshold) == is_long]
        summary[f"n_{name}"] = len(sub)
        summary[f"ttft_p95_{name}"] = _pct([r["ttft"] for r in sub], 95)
        summary[f"e2e_p95_{name}"] = _pct([r["e2e"] for r in sub], 95)
    scored = [r for r in ok if "pred" in r]
    summary["clf_accuracy"] = (float(np.mean([(r["tokens"] > threshold) == r["pred"] for r in scored]))
                               if scored else math.nan)
