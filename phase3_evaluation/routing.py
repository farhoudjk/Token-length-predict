"""Routers. Each one only decides where a request goes and when; the client,
the servers and the clock are shared by all methods (see runner.py)."""
import asyncio

import settings as S


class Router:
    needs_class = False
    needs_length = False

    def __init__(self):
        self.stats = {"spillovers": 0, "overflows": 0, "steals": 0}

    async def acquire(self, req):
        """Return the server index for this request (may wait)."""
        raise NotImplementedError

    def on_first_token(self, req):
        pass

    def on_done(self, req):
        pass

    def start(self):
        pass

    async def close(self):
        pass


class RoundRobin(Router):
    async def acquire(self, req):
        return req["i"] % 2


class Tailor(Router):
    """Class-matched routing, spillover, overflow queue and SM work stealing.
    route_by_class / load_aware are the ablation switches."""
    needs_class = True

    def __init__(self, m_seqs, kv, sm, params=None, route_by_class=True, load_aware=True):
        super().__init__()
        self.m_seqs, self.kv, self.sm = m_seqs, kv, sm     # kv(i), sm(i) are callables
        self.p = dict(S.ROUTING, **(params or {}))
        self.route_by_class, self.load_aware = route_by_class, load_aware
        self.active = [0, 0]
        self.long_on_short = 0
        self.queue = asyncio.Queue()
        self.task = None

    def _score(self, s):
        return self.active[s] / self.m_seqs[s] + self.kv(s)

    def _capped(self, s, req):
        return s == 0 and req["pred"] == 1 and self.long_on_short >= self.p["max_steal"]

    def _assign(self, s, req):
        self.active[s] += 1
        if s == 0 and req["pred"] == 1:
            self.long_on_short += 1
        req["server"] = s
        return s

    async def acquire(self, req):
        pref = req["pred"] if self.route_by_class else req["i"] % 2
        alt = 1 - pref
        if not self.load_aware:
            return self._assign(pref, req)
        if self._score(pref) <= self._score(alt) + self.p["class_bonus"]:
            return self._assign(pref, req)
        if self._score(alt) < self.p["delta_kv"] and not self._capped(alt, req):
            self.stats["spillovers"] += 1
            return self._assign(alt, req)
        self.stats["overflows"] += 1
        fut = asyncio.get_running_loop().create_future()
        self.queue.put_nowait((req, fut))
        return await fut

    async def _steal(self):
        while True:
            req, fut = await self.queue.get()
            while True:
                idle = [s for s in (0, 1)
                        if (self.sm(s) < self.p["sm_idle"] or self.draining)
                        and not self._capped(s, req)]
                if idle:
                    break
                await asyncio.sleep(self.p["steal_poll_s"])
            s = min(idle, key=self.sm)
            self.stats["steals"] += 1
            fut.set_result(self._assign(s, req))
            await asyncio.sleep(self.p["steal_gap_s"])

    def start(self):
        self.draining = False                 # set once all requests have arrived
        self.task = asyncio.create_task(self._steal())

    def on_done(self, req):
        self.active[req["server"]] -= 1
        if req["server"] == 0 and req["pred"] == 1:
            self.long_on_short -= 1

    async def close(self):
        self.task.cancel()


class PreServe(Router):
    """PreServe-style baseline: mLSTM length prediction + least load_5 routing.
    Implements the routing tier only (no instance scaling)."""
    needs_length = True

    def __init__(self, p=2):
        super().__init__()
        self.p = p
        self.prefill = [0, 0]
        self.expected = [0, 0]

    async def acquire(self, req):
        s = min((0, 1), key=lambda j: self.prefill[j] * self.p + self.expected[j])
        req["server"] = s
        req["pending_prefill"] = req["n_tokens"]
        self.prefill[s] += req["n_tokens"]
        self.expected[s] += req["n_tokens"] + req["pred_len"]
        return s

    def on_first_token(self, req):
        self.prefill[req["server"]] -= req.pop("pending_prefill", 0)

    def on_done(self, req):
        self.on_first_token(req)
        self.expected[req["server"]] -= req["n_tokens"] + req["pred_len"]
