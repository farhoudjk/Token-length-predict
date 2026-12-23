"""Start vLLM / TensorRT-LLM OpenAI-compatible servers and read their metrics.

KV usage and preemptions come from each engine's /metrics endpoint, never from
log text. A missing metric is an error or NaN; it is never reported as 0.
"""
import asyncio
import math
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from importlib.metadata import version

import settings as S


class Server:
    def __init__(self, backend, model, gpu, port, m_seq, quant=None, cmd=None):
        self.backend, self.model, self.gpu, self.port, self.m_seq = backend, model, gpu, port, m_seq
        self.url = f"http://127.0.0.1:{port}"
        self.cmd = cmd or (self._vllm(quant) if backend == "vllm" else self._trtllm())
        self.proc = None

    def _vllm(self, quant):
        c = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
             "--model", self.model, "--port", str(self.port),
             "--max-num-seqs", str(self.m_seq), "--dtype", "float16",
             "--max-model-len", str(S.MAX_MODEL_LEN),
             "--gpu-memory-utilization", str(S.GPU_MEM_FRACTION)]
        major, minor = (int(x) for x in version("vllm").split(".")[:2])
        if (major, minor) >= (0, 8):          # prefix caching is on by default there
            c.append("--no-enable-prefix-caching")
        if quant:
            c += ["--quantization", quant]
        return c

    def _trtllm(self):
        os.makedirs(S.ROOT / "logs", exist_ok=True)
        cfg = S.ROOT / "logs" / "trtllm_options.yml"
        cfg.write_text("enable_iter_perf_stats: true\n"
                       "kv_cache_config:\n  enable_block_reuse: false\n")
        return ["trtllm-serve", self.model, "--host", "127.0.0.1", "--port", str(self.port),
                "--max_batch_size", str(self.m_seq), "--max_seq_len", str(S.MAX_MODEL_LEN),
                "--kv_cache_free_gpu_memory_fraction", str(S.GPU_MEM_FRACTION),
                "--extra_llm_api_options", str(cfg)]

    def start(self):
        os.makedirs(S.ROOT / "logs", exist_ok=True)
        if self._healthy():
            raise RuntimeError(f"something already answers on port {self.port}; stop it first")
        log = open(S.ROOT / "logs" / f"{self.backend}_{self.port}.log", "ab")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(self.gpu))
        self.proc = subprocess.Popen(self.cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)

    def _healthy(self):
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                return r.status == 200
        except OSError:
            return False

    def wait_ready(self, timeout=1800):
        end = time.time() + timeout
        while time.time() < end:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server on port {self.port} exited; see logs/")
            if self._healthy():
                return
            time.sleep(1)
        raise TimeoutError(f"server on port {self.port} not ready")

    def stop(self):
        if self.proc is None:
            return
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                break
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
            time.sleep(1)
        self.proc = None


def _prom(text, *names):
    for name in names:
        vals = re.findall(rf"^{re.escape(name)}(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)\s*$", text, re.M)
        if vals:
            return sum(float(v) for v in vals)
    return math.nan


class Monitor:
    """Polls one server; keeps the latest KV fraction and all samples."""

    def __init__(self, server, session, period=0.1):
        self.server, self.session, self.period = server, session, period
        self.kv = 0.0
        self.samples, self.preempt_first, self.preempt_last = [], None, None

    async def poll(self):
        async with self.session.get(self.server.url + "/metrics") as r:
            r.raise_for_status()
            if self.server.backend == "vllm":
                text = await r.text()
                kv = _prom(text, "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")
                pre = _prom(text, "vllm:num_preemptions_total")
                if math.isnan(kv) or math.isnan(pre):
                    raise RuntimeError("vLLM /metrics lacks KV usage or preemption counter")
                if self.preempt_first is None:
                    self.preempt_first = pre
                self.preempt_last = pre
            else:   # TensorRT-LLM: list of per-iteration stats, cleared on read
                rows = await r.json(content_type=None)
                stats = [x["kvCacheStats"] for x in rows or [] if "kvCacheStats" in x]
                if not stats:
                    return
                kvs = [s["usedNumBlocks"] / s["maxNumBlocks"] for s in stats]
                self.samples += kvs
                self.kv = kvs[-1]
                return
        self.kv = kv                      # already a 0..1 fraction
        self.samples.append(kv)

    async def run(self, stop):
        while not stop.is_set():
            await self.poll()
            await asyncio.sleep(self.period)

    @property
    def preemptions(self):
        if self.preempt_first is None:
            return math.nan               # engine does not expose it
        return self.preempt_last - self.preempt_first
