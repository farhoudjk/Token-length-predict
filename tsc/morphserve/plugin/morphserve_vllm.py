"""MorphServe (MLSys'26) on vLLM 0.35: runtime quantized layer swapping + elastic KV cache.

The authors' repository (github.com/ds2-lab/MorphServe) holds no code yet, so this is written from the paper. It is a vLLM
plugin that does nothing unless MORPH_AWQ is set. Paper -> here:
  LayerSwapper (4.3)  every decoder layer's FP16 weights lie in one GPU address range, FP16 and INT4 copies in pinned CPU
                      memory. A swap is one asynchronous copy on its own CUDA stream while inference goes on; the layer
                      is exchanged between two forward passes. INT4 runs on vLLM's fused Marlin kernels.
  KVResizer (4.4)     the 2 MiB pages of a replaced FP16 layer are mapped behind the end of the KV cache (GPU virtual memory),
                      and the new blocks go to the block allocator. The paper maps blocks inside its attention kernels
                      because its freed memory is not contiguous; page mapping gives the same with unmodified kernels.
  Controller (4.1)    before every step: KV usage > 85 % or queueing delay > 100 ms, over several consecutive steps -> swap the
                      next layers of the LIS order. Pressure gone -> withdraw blocks, restore FP16, last swapped first.
Mapping and unmapping pages takes tens of ms per change, so a background thread does it; the engine loop only exchanges the
layers and publishes or withdraws blocks. No request is preempted, flushed or prefilled again by a change.

Environment (values marked * are not given in the paper):
  MORPH_AWQ, MORPH_ORDER   AWQ checkpoint; comma-separated swap order
  MORPH_MAX *              most layers swapped at a time          MORPH_STEP     layers per decision (2, the paper's example)
  MORPH_KV_HI 0.85, MORPH_QDELAY 0.1 s                            MORPH_KV_LO *  restore below this usage (0.70)
  MORPH_PERSIST *          consecutive steps under pressure (3)   MORPH_RELAX *  consecutive steps without (20)
  MORPH_TRACE              JSON-lines trace                       MORPH_FORCE    test only: hold this many layers swapped
vLLM's compiled graphs contain the FP16 layers and run while no layer is swapped. For every swap level (MORPH_STEP, 2 MORPH_STEP,
... MORPH_MAX layers) a second set of CUDA graphs for decode batches is recorded at start; it stays valid because no address
changes. Only some batch sizes up to 256 are recorded (smaller batches are padded), as graphs cost KV cache memory and save only
1-2 % above that. Prompt batches run uncompiled while layers are swapped, with the kernels vLLM uses in that mode.
"""
import copy, json, os, time
from concurrent.futures import ThreadPoolExecutor

E = os.environ.get
G = 2 << 20                                              # page size
SIZES = (8, 16, 32, 48, 64, 96, 128, 160, 192, 224, 256)  # batch sizes with graphs at the swap levels
M = None                                                 # the Morph of this process (engine and worker share it)


class Region:
    """Address range of one layer variant; pages come and go, addresses (and tensors on them) stay."""
    def __init__(self, drv, dev, tensors):
        import torch
        from vllm.utils.extensible_tensor import uint8_tensor_from_ptr
        self.off, n = [], 0
        for t in tensors: self.off.append(n); n += -(-t.numel() * t.element_size() // 256) * 256
        self.pages = -(-n // G); self.n = n; self.drv, self.dev = drv, dev
        self.base = drv.reserve(self.pages * G); self.view = uint8_tensor_from_ptr(self.base, n, dev); self.handles = []
        self.host = torch.empty(n, dtype=torch.uint8, pin_memory=True)
        for t, o in zip(tensors, self.off):
            self.host[o:o + t.numel() * t.element_size()].copy_(t.detach().contiguous().view(-1).view(torch.uint8))
        self.t = [self.view[o:o + t.numel() * t.element_size()].view(t.dtype).view(t.shape) for t, o in zip(tensors, self.off)]

    def map(self, handles):
        assert len(handles) == self.pages and not self.handles
        for i, h in enumerate(handles): self.drv.map(self.base + i * G, G, h)
        self.drv.set_access(self.base, self.pages * G, self.dev); self.handles = handles

    def unmap(self):
        for i in range(self.pages): self.drv.unmap(self.base + i * G, G)
        h, self.handles = self.handles, []
        return h


class Morph:
    def __init__(self, worker):
        """After the FP16 model is loaded: move its layers into page-mapped memory, load the INT4 variants to the CPU."""
        import torch
        from vllm.utils.vmm_driver import get_vmm_driver
        self.torch = torch; self.worker = worker; self.runner = worker.model_runner
        self.drv = get_vmm_driver(); self.dev = torch.cuda.current_device(); self.drv.ensure_context(self.dev)
        self.inner = self.runner.model.model; self.layers = self.inner.layers; self.fp = list(self.layers)
        t0 = time.time(); q = self.load_int4(worker.vllm_config).model.layers; self.q = list(q)
        assert len(self.q) == len(self.fp)
        self.RF, self.RQ = [], []
        self.pool = []                                   # free pages
        for f, l in zip(self.fp, self.q):
            l.self_attn.attn = f.self_attn.attn                                      # KV binding stays
            shared = [f.self_attn.attn]
            if hasattr(f.self_attn, "rotary_emb"): l.self_attn.rotary_emb = f.self_attn.rotary_emb; shared.append(f.self_attn.rotary_emb)
            skip = {id(p) for m in shared for p in (*m.parameters(), *m.buffers())}
            for mod, regs in ((l, self.RQ), (f, self.RF)):
                ps = [p for p in (*mod.parameters(), *mod.buffers()) if id(p) not in skip]
                assert all(p.is_cuda for p in ps)
                r = Region(self.drv, self.dev, ps); regs.append(r)
                for p in ps: p.data = torch.empty(0, dtype=p.dtype, device="cuda")
                if regs is self.RF:
                    torch.cuda.empty_cache(); r.map([self.drv.create(G, self.dev) for _ in range(r.pages)]); r.view.copy_(r.host)
                for p, t in zip(ps, r.t): p.data = t
        del q; torch.cuda.empty_cache()
        self.PF, self.PQ = self.RF[0].pages, self.RQ[0].pages
        assert {r.pages for r in self.RF} == {self.PF} and {r.pages for r in self.RQ} == {self.PQ}
        from vllm.model_executor.layers.quantization.utils.marlin_utils import get_marlin_workspace
        get_marlin_workspace(torch.device("cuda", self.dev))    # vLLM locks its workspaces after warmup
        self.stream = torch.cuda.Stream(); self.fut = None
        self.bg = ThreadPoolExecutor(1, initializer=lambda: (torch.cuda.set_device(self.dev), self.drv.ensure_context(self.dev)))
        self.order = [int(x) for x in E("MORPH_ORDER").split(",")] if E("MORPH_ORDER") else list(range(len(self.fp)))
        assert sorted(self.order) == list(range(len(self.fp)))
        self.max = int(E("MORPH_MAX", 16)); self.k = int(E("MORPH_STEP", 2)); self.hi = float(E("MORPH_KV_HI", .85))
        self.lo = float(E("MORPH_KV_LO", .70)); self.qd = float(E("MORPH_QDELAY", .1))
        self.persist = int(E("MORPH_PERSIST", 3)); self.relax = int(E("MORPH_RELAX", 20))
        self.force = int(E("MORPH_FORCE")) if E("MORPH_FORCE") else None
        self.pool += [self.drv.create(G, self.dev) for _ in range(self.PQ * self.k)]     # room for the INT4 layers in flight
        self.sw = []                                     # swapped layers, in order
        # compiled code expands these operators itself; without compilation vLLM's C++ kernels are the fast choice
        self.ops = [(op, (op._priority_impls, op._filter_priority_impls(["vllm_c", "native"]) if "vllm_c" in op.impls else op._priority_impls))
                    for op, _ in worker.vllm_config.kernel_config.ir_op_priority._iter_op_priorities()]
        self.G = {}                                      # swap level -> CUDA graphs
        self.eager = False                               # benchmark only: FP16 without graphs
        self.job = None; self.hot = self.cold = 0; self.sched = None
        self.t_tick = time.time(); self.gap = 0.; self.trace = open(E("MORPH_TRACE", os.devnull).replace("{gpu}", os.environ.get("CUDA_VISIBLE_DEVICES", "0")), "a", buffering=1); self.t_trace = 0.; self.by_k = {}
        self.log(ev="init", s=round(time.time() - t0, 1), fp16_pages=self.PF, int4_pages=self.PQ, max=self.max, order=self.order)

    def log(self, **d): self.trace.write(json.dumps(dict(t=time.time(), **d)) + "\n")

    def load_int4(self, cfg):
        from dataclasses import replace
        from vllm.config import ModelConfig, CompilationConfig
        from vllm.config.vllm import set_current_vllm_config
        from vllm.model_executor.model_loader import get_model_loader
        c = copy.copy(cfg); mc = cfg.model_config
        c.model_config = ModelConfig(model=E("MORPH_AWQ"), tokenizer=mc.tokenizer, dtype="float16", max_model_len=mc.max_model_len, seed=mc.seed)
        c.load_config = copy.copy(cfg.load_config)
        c.compilation_config = copy.copy(cfg.compilation_config); c.compilation_config.static_forward_context = {}
        c.compilation_config.mode = type(cfg.compilation_config.mode)(0)                # the INT4 layers are never compiled
        c.quant_config = type(cfg)._get_quantization_config(c.model_config, c.load_config)
        with set_current_vllm_config(c):
            return get_model_loader(c.load_config).load_model(vllm_config=c, model_config=c.model_config)

    # ── after vLLM has sized its KV cache ────────────────────────────────────
    def bind_kv(self, cache):
        self.kv = cache; b = cache.buffer; assert b.granularity == G
        self.kv0 = cache.num_committed_blocks; self.seg = []
        for off, st in zip(cache.segment_offsets, cache.segment_strides):
            assert off % G == 0
            self.seg.append((b.base_ptr + off, st, -(-self.kv0 * st // G)))              # address, bytes per block, pages in use
        assert len({(s, p) for _, s, p in self.seg}) == 1
        self.st, self.p0 = self.seg[0][1:]; self.units = []                              # one unit = one more page per KV segment
        self.cap = cache.capacity_blocks
        self.warm()

    def total(self, u): return self.kv0 if not u else min((self.p0 + u) * G // self.st, self.cap)

    def warm(self):
        """Load the INT4 kernels and the uncompiled path now, not under load (the paper precompiles its kernels too)."""
        l = self.order[0]; t = self.torch; sizes = []
        for _ in range(2):
            t.cuda.synchronize(); a = time.perf_counter()
            self.start_copy(self.RQ, l); self.ev.synchronize(); b = time.perf_counter()
            self.set_layer(l, True); self.worker.execute_dummy_batch(); t.cuda.synchronize()
            self.set_layer(l, False); c = time.perf_counter(); self.pool += self.RQ[l].unmap(); d = time.perf_counter()
            sizes = dict(int4_in_ms=round(1e3 * (b - a), 2), int4_unmap_ms=round(1e3 * (d - c), 2))
        self.log(ev="warm", kv_blocks=self.kv0, cap=self.cap, block_bytes=self.st * len(self.seg), segs=len(self.seg), **sizes)

    def capture(self, mgr, old, a, k):
        """decode graphs for every swap level, before the KV cache is sized, so that it pays for their memory"""
        from vllm.config.compilation import CUDAGraphMode as C
        import vllm.v1.worker.gpu.cudagraph_utils as U
        t0 = time.time(); keep = mgr.graphs, mgr._capture_descs, mgr.cudagraph_mode; sync = self.torch.cuda.synchronize
        if C.FULL not in mgr._capture_descs: return
        descs = [d for d in keep[1][C.FULL] if d.num_reqs in SIZES]
        free = self.torch.cuda.mem_get_info()[0]; sets = {0: mgr.graphs}
        gc = U.graph_capture; stream = mgr.capture_stream
        U.graph_capture = lambda dev, _=None: gc(dev, stream)       # same stream: the new graphs reuse the memory pool of the first ones
        for n in range(self.k, self.max + 1, self.k):
            for l in self.order[n - self.k:n]:
                self.start_copy(self.RQ, l); sync(); self.set_layer(l, True); self.pool += self.RF[l].unmap()
            mgr.graphs, mgr._capture_descs, mgr.cudagraph_mode = {}, {C.FULL: descs}, C.FULL_DECODE_ONLY
            try: old(mgr, *a, **dict(k, progress_bar_desc=f"MorphServe, {n} INT4 layers"))
            finally: sets[n] = mgr.graphs; mgr.graphs, mgr._capture_descs, mgr.cudagraph_mode = keep
        U.graph_capture = gc; sync()
        for l in self.sw[::-1]:
            self.pool += self.RQ[l].unmap(); self.start_copy(self.RF, l); sync(); self.set_layer(l, False)
        self.G = sets
        self.log(ev="graphs", levels=sorted(sets), each=len(descs), s=round(time.time() - t0, 1), mib=(free - self.torch.cuda.mem_get_info()[0]) >> 20)

    # ── primitives ───────────────────────────────────────────────────────────
    def start_copy(self, regs, l):
        r = regs[l]; h = [self.pool.pop() for _ in range(r.pages)]; r.map(h)
        with self.torch.cuda.stream(self.stream): r.view.copy_(r.host, non_blocking=True)
        self.ev = self.stream.record_event()

    def set_layer(self, l, quant):
        self.layers[l] = self.q[l] if quant else self.fp[l]
        (self.sw.append if quant else self.sw.remove)(l)
        off = bool(self.sw) or self.eager; self.inner.do_not_compile = off
        for op, pr in self.ops: op._priority_impls = pr[off]
        if self.G: self.runner.cudagraph_manager.graphs = self.G.get(len(self.sw), {})

    def fence(self): self.ev = self.torch.cuda.current_stream().record_event()           # done = all launched steps are done

    # KV blocks: the allocator only ever sees blocks that have pages behind them
    def grow_pages(self):
        while len(self.pool) >= len(self.seg) + self.PQ * self.k and self.total(len(self.units) + 1) > self.total(len(self.units)):
            u = len(self.units); hs = [self.pool.pop() for _ in self.seg]
            for (a, _, n), h in zip(self.seg, hs):
                x = a + (n + u) * G; self.drv.map(x, G, h); self.drv.set_access(x, G, self.dev)
            self.units.append(hs)

    def grow_blocks(self):
        p = self.bp; new = []
        from vllm.v1.core.kv_cache_utils import KVCacheBlock
        for i in range(len(p.blocks), self.total(len(self.units))): b = KVCacheBlock(i, pool=p._weak_self); p.blocks.append(b); new.append(b)
        p.num_gpu_blocks += len(new); p.free_block_queue.append_n(new)

    def withdraw(self):
        """take back free blocks at the end of the cache; True when none of them is in use any more"""
        p = self.bp; q = p.free_block_queue; left = 0
        for b in p.blocks[self.job["keep"]:]:
            if b.block_id in self.job["held"]: continue
            if b.ref_cnt == 0 and b.next_free_block is not None:
                q.remove(b); self.job["held"].add(b.block_id); p.num_gpu_blocks -= 1
            else: left += 1
        return left == 0

    def give_back(self):
        p = self.bp; bl = [p.blocks[i] for i in sorted(self.job["held"])]; p.num_gpu_blocks += len(bl); p.free_block_queue.append_n(bl)

    def shrink_pages(self, u):
        for i in range(u, len(self.units)):
            for (a, _, n), h in zip(self.seg, self.units[i]): self.drv.unmap(a + (n + i) * G, G); self.pool.append(h)
        del self.units[u:]

    def copy_in(self, regs, layers):
        for l in layers: self.start_copy(regs, l)

    def retire(self, regs, layers):
        for l in layers: self.pool += regs[l].unmap()
        self.grow_pages()

    # ── controller, once before every engine step ────────────────────────────
    def attach(self, engine):
        self.sched = engine.scheduler; self.bp = self.sched.kv_cache_manager.block_pool
        assert len(self.bp.blocks) == self.kv0 and not self.bp.enable_caching

    def busy(self): return bool(self.sched and (self.sw or self.job) and self.force is None)

    def load(self):
        s, p = self.sched, self.bp; tot = p.num_gpu_blocks - 1; used = tot - p.get_num_free_blocks()
        w = [q.peek_request().arrival_time for q in (s.waiting, s.kv_holding_waiting, s.async_kv_waiting) if q]
        return used, used / tot, (time.time() - min(w)) if w else 0.

    def tick(self):
        used, kv, delay = self.load(); now = time.time(); n = len(self.sw); gap = now - self.t_tick; self.t_tick = now
        if self.job: self.job["gap"] = max(self.job["gap"], gap)
        else: self.gap = .9 * self.gap + .1 * gap
        self.by_k[n] = self.by_k.get(n, 0) + len(self.sched.running)
        if now - self.t_trace > .5:
            self.t_trace = now
            self.log(ev="s", k=n, blocks=self.bp.num_gpu_blocks, used=used, delay=round(delay, 2), run=len(self.sched.running), tok_by_k=self.by_k)
        press = kv > self.hi or delay > self.qd
        self.hot = self.hot + 1 if press else 0; self.cold = 0 if press or delay else self.cold + 1
        want = self.force
        up = self.hot >= self.persist if want is None else n < want
        down = self.cold >= self.relax if want is None else n > want
        if self.job is None:
            if up and n < (self.max if want is None else want):
                todo = [l for l in self.order if l not in self.sw][:min(self.k, (self.max if want is None else want) - n)]
                self.job = dict(kind="down", todo=todo, st="copy", t=now, gap=0., gap0=self.gap); self.hot = 0
            elif down and n:
                k = min(self.k, n); u = len(self.units); need = k * self.PF - (len(self.pool) - 0)
                u -= max(0, -(-need // len(self.seg))); u = max(u, 0); keep = self.total(u)
                if want is not None or used < self.lo * (keep - 1):
                    self.job = dict(kind="up", todo=self.sw[::-1][:k], st="drain", keep=keep, u=u, held=set(), t=now, gap=0., gap0=self.gap); self.cold = 0
        elif self.job["kind"] == "up" and self.job["st"] == "drain" and want is None and self.hot >= self.persist:
            self.give_back(); self.log(ev="cancel", k=n); self.job = None
        while self.job and self.advance(): pass

    def advance(self):
        """one state change if the work it waits for is finished; never waits"""
        j = self.job; st = j["st"]; down = j["kind"] == "down"; new, old = (self.RQ, self.RF) if down else (self.RF, self.RQ)
        if self.fut:
            if not self.fut.done(): return False
            self.fut.result(); self.fut = None
        if st in ("copying", "retire", "unmapkv") and not self.ev.query(): return False
        a = time.perf_counter(); do = self.bg.submit
        if st == "copy": self.fut = do(self.copy_in, new, j["todo"]); j["st"] = "copying"
        elif st == "drain":
            if not self.withdraw(): return False
            self.runner.block_tables.clear_input_block_tables(); self.fence(); j["st"] = "unmapkv"
        elif st == "unmapkv": del self.bp.blocks[j["keep"]:]; self.fut = do(self.shrink_pages, j["u"]); j["st"] = "copy"
        elif st == "copying":
            for l in j["todo"]: self.set_layer(l, down)
            self.fence(); j["st"] = "retire"; j["t_in"] = round(time.time() - j["t"], 3)
        elif st == "retire": self.fut = do(self.retire, old, j["todo"]); j["st"] = "add"
        else: self.grow_blocks(); self.job = None
        j["loop_ms"] = round(j.get("loop_ms", 0) + 1e3 * (time.perf_counter() - a), 2)        # time taken from the engine loop
        if self.job is None: self.finish(j)
        return self.job is not None

    def finish(self, j):
        self.log(ev=j["kind"], k=len(self.sw), layers=j["todo"], blocks=self.bp.num_gpu_blocks, took=round(time.time() - j["t"], 3),
                 layers_in=j["t_in"], loop_ms=j["loop_ms"], max_step_gap_ms=round(1e3 * j["gap"], 1), usual_gap_ms=round(1e3 * j["gap0"], 1))


def register():
    if not E("MORPH_AWQ") or getattr(register, "done", False): return
    register.done = True
    from vllm.v1.engine.core import EngineCore, EngineCoreProc
    from vllm.v1.worker.gpu_worker import Worker
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager, ModelCudaGraphManager
    from vllm.v1.worker.gpu.attn_utils import bind_kv_caches

    def wrap(cls, name):
        def deco(f):
            old = getattr(cls, name)
            setattr(cls, name, lambda self, *a, **k: f(old, self, *a, **k))
        return deco

    @wrap(Worker, "load_model")
    def _(old, self, *a, **k):
        global M
        r = old(self, *a, **k); M = Morph(self); return r

    @wrap(Worker, "determine_available_memory")
    def _(old, self):                                    # address space for the largest cache; its size is measured after warmup
        assert self.cache_config.enable_extensible_kv_cache
        return old(self) + len(M.fp) * (M.PF - M.PQ) * G

    @wrap(Worker, "extend_kv_cache")
    def _(old, self, n):
        r = self.model_runner; views = dict(r.kv_caches_by_layer); old(self, n)
        groups = [g for gs in r.attn_groups for g in gs]    # vLLM narrows its views to the committed blocks: undo, same addresses
        r.kv_caches_by_layer = bind_kv_caches(views, r.compilation_config.static_forward_context, r.kv_cache_config, r.vllm_config, groups)
        r.kv_caches = list(r.kv_caches_by_layer.values()); M.bind_kv(r.extensible_kv_cache)

    @wrap(ModelCudaGraphManager, "capture")
    def _(old, self, *a, **k):
        old(self, *a, **k)
        if self._max_full_descs_to_capture is None and self._capture_mem_samples is None: M.capture(self, old, a, k)   # not when vLLM only measures

    @wrap(CudaGraphManager, "dispatch")
    def _(old, self, *a, **k):
        if M is None or not (M.sw or M.eager): return old(self, *a, **k)
        if not M.eager and len(M.sw) in M.G:
            d = old(self, *a, **k)
            if d in self.graphs: return d
            if d.cg_mode == CUDAGraphMode.FULL:
                d = min((g for g in self.graphs if g.num_reqs >= d.num_reqs), key=lambda g: g.num_reqs, default=None)
                if d: return d
        c, self._graphs_captured = self._graphs_captured, False
        try: return old(self, *a, **k)
        finally: self._graphs_captured = c

    @wrap(EngineCore, "_initialize_effective_attention_block_size")
    def _(old, self): old(self); M.attach(self)

    for n in ("step", "step_with_batch_queue"):
        @wrap(EngineCore, n)
        def _(old, self): M.tick(); return old(self)

    @wrap(EngineCoreProc, "has_work")
    def _(old, self): return old(self) or M.busy()       # goes on restoring FP16 when the last request has left
