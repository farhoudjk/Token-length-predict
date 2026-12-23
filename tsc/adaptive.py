"""Adaptive knees: TAILOR whose per-GPU admission limits move at run time.

python adaptive.py MODEL [smoke|quick|long|fixq|night|fix2|first|contrib|md|live]     (resumable: finished runs are skipped)
quick = rates 40 and 72, one repetition; the full study then reuses those runs
fix2  = whole-answer forecast (TAILOR_ADAPT2*): 1000-request check, then 3000 requests against the fixed limits
live  = class-first with the live classifier at 72 and 40 req/s, 3000 requests; its inference time is part of the latency
md    = multi-domain classifier (train_multidomain.py) in ADAPT2 and ADAPT3; its predictions are computed beforehand, so its
        inference time is not part of the latency
contrib = 3000 requests: which part gives what (limits, queue, forecast, class-first stealing); repetitions 1 and 2 for the
          methods that carry the comparison
first = class-first stealing (TAILOR_ADAPT3*), 3000 requests at 72 req/s
night = whole comparison at rates 40 and 72 for a further model, controller constants unchanged (target 0.20 as chosen on
        Mistral-7B, no per-model tuning), so 1000 requests per run, three repetitions
long  = 3000 requests (evaluation pool three times, every copy with its own seed), so load outlasts the KV fill-up;
        uses the targets already chosen by the tuning runs

Every PERIOD, per GPU:
  CUT   limit x0.8   if KV >= 0.90 or a preemption happened   (then wait COOLDOWN)
  HOLD               if time per token > target, or KV forecast HORIZON seconds ahead >= 0.90
  RAISE limit +STEP  if requests wait in the dispatcher queue and the limit is what blocks them
The forecast adds, for every running request, the tokens it is expected to still produce within HORIZON,
using the length distribution of its class measured on the profiling pool (never the evaluation pool).

TAILOR_ADAPT     classes from the TAILOR classifier
TAILOR_ADAPT_NC  same controller and start, no classes (round-robin preference, one length distribution)
TAILOR_ADAPT2*   same three variants, whole-answer forecast: the expected KV peak while the running requests finish, from the
                 class length distribution. While that peak is >= 0.90 nothing is admitted (the limit is
                 kept STEP below the active count); CUT and the speed HOLD are unchanged.
TAILOR_ADAPT3*   ADAPT2 with class-first stealing: a GPU with room takes the oldest waiting request of its own class
                 (GPU 0 SHORT, GPU 1 LONG) and steals the oldest of the other class only if its own has none waiting.
                 ADAPT2 takes the oldest waiting request whatever its class.
TAILOR_ADAPT2_RND  ADAPT2 with labels taken from other prompts: same LONG share, no information. Placebo for the classifier.
TAILOR_ADAPT3_LV ADAPT3 whose classifier keeps learning (live.py): started on the multi-domain set, refitted on requests whose
                 class is known (finished, or already past theta), waiting requests are then classified again. Classes only
                 decide the order; the forecast uses one length distribution. Two models, each prompt is judged by the one
                 that never learned from that prompt (the 3000 requests repeat 1000 prompts).
TAILOR_FIXQ      no classes, same shared queue, but the limits never move: separates the queue from the adaptation
TAILOR_ADAPT_OR  same, reference classes: outcome of separate rep-100 generations of the same prompt. Not deployable, and not
                 perfect: length varies between generations, so the label is wrong for part of the requests.
TAILOR_*_OR2     the same labels with a forecast that knows they can be wrong. The first _OR runs used the lengths of truly
                 SHORT requests for the SHORT label, so a mislabelled request past that maximum counted as finished.
"""
from collections import deque
import harness
from harness import *
from campaign import RATES, STATIC, burst, profile
from preserve import Predictor
from live import Live, features, fit, KEEP

CEIL, FLOOR, PERIOD, STEP, CUT, COOLDOWN, HORIZON = 640, 64, 0.5, 16, 0.8, 5.0, 10.0
WIDE = [400, 500, 640]
TARGETS = [0.10, 0.125, 0.15, 0.20]       # s per token; chosen on rep 100 only
CTX = {}                                  # start knees, target, length tables, oracle classes


def remaining_table(lens):
    """E[further tokens | already produced n] for n = 0..MAX_OUT"""
    L = np.sort(np.asarray(lens)); out = np.zeros(MAX_OUT + 2)
    for n in range(MAX_OUT + 2):
        t = L[L > n]; out[n] = (t - n).mean() if len(t) else 0
    return out


class ClassLine:
    """Waiting line with one FIFO per class; same calls as the asyncio.Queue it replaces."""
    def __init__(self, cls): self.cls, self.q = cls, (deque(), deque())
    async def put(self, i): self.q[self.cls(i)].append(i)
    def qsize(self): return len(self.q[0]) + len(self.q[1])
    def empty(self): return not self.qsize()
    def take(self, own): return (self.q[own] or self.q[1 - own]).popleft()


class ARun(Run):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.fixed = self.method == "TAILOR_FIXQ"; self.first = "ADAPT3" in self.method
        self.whole = self.first or "ADAPT2" in self.method
        self.base = self.method.replace("ADAPT2", "ADAPT").replace("ADAPT3", "ADAPT").replace("_OR2", "_OR")
        if self.base == "TAILOR_ADAPT_LV": self.Z = {}; self.lm = [CTX["live"].start] * 2; self.learned = []; self.need = []
        if self.first: self.queue = ClassLine(lambda i: int(self.rec[i]["p_long"] > .5))
        self.adapt = self.fixed or self.method.startswith("TAILOR_ADAPT"); self.trace = []; self.last = [None, None]
        if self.adapt:
            self.M = list(CTX["fix"] if self.fixed else CTX["start"]); self.on = [set(), set()]
            self.tab = CTX["tables"]["TAILOR_ADAPT_NC" if self.fixed else self.base]
            if self.whole: self.surv = CTX["survival"]["OR2" if self.method.endswith("_OR2") else self.base]

    async def metrics(self, g):
        d = await super().metrics(g); self.last[g] = (time.perf_counter(), d); return d

    async def send(self, i, g, prio=0, pred_len=None):
        if not self.adapt: return await super().send(i, g, prio, pred_len)
        self.on[g].add(i)
        try: await super().send(i, g, prio, pred_len)
        finally: self.on[g].discard(i)

    async def handle(self, i):
        if self.base in ("TAILOR_ADAPT_NC", "TAILOR_FIXQ"):
            self.rec[i]["p_long"] = 0.; return await self.tailor(i, i % 2)
        if self.base == "TAILOR_ADAPT_LV":
            self.need.append(i); self.rec[i]["p_long"] = 1.          # not classified yet: LONG until the classifier has read it
            return await self.tailor(i, min((0, 1), key=self.score))   # nobody waits for the classifier
        if self.base == "TAILOR_ADAPT_RND":         # placebo: the classifier's answer for some other prompt
            p = self.clf.predict(self.reqs[CTX["perm"][i]]["prompt"]); self.rec[i]["p_long"] = p; return await self.tailor(i, int(p > .5))
        if self.base == "TAILOR_ADAPT_MD":
            p = CTX["md"][i % 1000]; self.rec[i]["p_long"] = p; return await self.tailor(i, int(p > .5))
        if self.base == "TAILOR_ADAPT_OR":
            c = CTX["oracle"][i]; self.rec[i]["p_long"] = float(c); return await self.tailor(i, c)
        await super().handle(i)

    async def tailor(self, i, pref, load_aware=True):
        if not self.adapt: return await super().tailor(i, pref, load_aware)
        alt = 1 - pref; g = None
        if self.score(pref) <= self.score(alt): g = pref
        elif self.score(alt) < THETA: g = alt
        # the limit is enforced here (the server allows CEIL), and nobody overtakes the queue
        if g is None or self.active[g] >= self.M[g] or not self.queue.empty():
            self.n_over += 1; self.rec[i]["tier"] = 3; await self.queue.put(i); return
        if g == alt: self.n_spill += 1; self.rec[i]["tier"] = 2
        await self.tracked(i, g)

    def forecast(self, g, itl):
        if self.whole:
            on = list(self.on[g])
            return kv_peak(np.array([self.reqs[i]["n_in"] for i in on]), np.array([self.prog[i] for i in on], int),
                           np.array([self.rec[i]["p_long"] > .5 for i in on], int), self.surv) / self.kv_tokens
        can = HORIZON / itl if itl else 0
        grow = sum(min(can, self.tab[int(self.rec[i]["p_long"] > .5)][min(self.prog[i], MAX_OUT)]) for i in self.on[g])
        return self.kv[g] + grow / self.kv_tokens

    async def control(self):
        hist = [[], []]; cool = [0., 0.]; pre = [self.last[g][1]["num_preemptions_total"] for g in (0, 1)]
        while True:
            await asyncio.sleep(PERIOD); now = self.now()
            for g in (0, 1):
                t, d = self.last[g]; h = hist[g]
                h.append((t, d["generation_tokens_total"], d["num_requests_running"])); del h[:-7]      # 3 s window, smooths prefill spikes
                dt, dn = h[-1][0] - h[0][0], h[-1][1] - h[0][1]
                itl = float(np.mean([x[2] for x in h])) * dt / dn if dn > 0 else 0.
                fut = self.forecast(g, itl); p = d["num_preemptions_total"]; act = "-"
                if (p > pre[g] or self.kv[g] >= DELTA_KV):
                    if now >= cool[g]:
                        self.M[g] = max(FLOOR, int(CUT * min(self.M[g], self.active[g]))); cool[g] = now + COOLDOWN; act = "cut"
                elif itl > CTX["target"][self.base] and not (self.whole and fut >= DELTA_KV): act = "hold_speed"
                elif fut >= DELTA_KV:
                    act = "hold_kv"
                    if self.whole: self.M[g] = min(self.M[g], max(FLOOR, self.active[g] - STEP))   # below active: no refill
                elif not self.queue.empty() and self.active[g] >= .95 * self.M[g] and self.M[g] < CEIL and now >= cool[g]:
                    self.M[g] = min(CEIL, self.M[g] + STEP); act = "raise"
                pre[g] = p
                self.trace.append([round(now, 2), g, self.M[g], self.active[g], round(itl, 4), round(self.kv[g], 3),
                                   round(fut, 3), self.queue.qsize(), act])

    async def drain_guarded(self):
        if not self.adapt: return await super().drain_guarded()
        if self.fixed: return await super().drain_guarded()
        c = asyncio.create_task(self.control())
        lv = [asyncio.create_task(x) for x in (self.learn(), self.read(), self.read(), self.read())] if self.base == "TAILOR_ADAPT_LV" else []
        await (self.drain_class_first() if self.first else super().drain_guarded())
        for t in lv:
            if t.done(): t.result()
            t.cancel()
        if c.done(): c.result()                    # surface a controller crash: the run is then not saved
        c.cancel()

    def judge(self, i):
        w, b = self.lm[i % 1000 % 2]; return float(1 / (1 + np.exp(-(self.Z[i] @ w + b))))

    def resort(self):
        """classify everybody who waits (and has been read) with the current models; order inside a class stays arrival order"""
        W = sorted([*self.queue.q[0], *self.queue.q[1]]); ch = 0
        for i in W:
            if i in self.Z: p = self.judge(i); ch += (p > .5) != (self.rec[i]["p_long"] > .5); self.rec[i]["p_long"] = p
        self.queue.q = (deque(i for i in W if self.rec[i]["p_long"] <= .5), deque(i for i in W if self.rec[i]["p_long"] > .5))
        return len(W), ch

    async def read(self):
        """one of several readers: takes up to 32 new requests at a time"""
        loop = asyncio.get_running_loop()
        while True:
            if not self.need: await asyncio.sleep(0.02); continue
            I, self.need = self.need[:32], self.need[32:]
            Z = await loop.run_in_executor(CTX["live"].emb, features, [self.reqs[i]["prompt"] for i in I])
            for i, z in zip(I, Z):
                self.Z[i] = z; self.rec[i]["p_first"] = self.judge(i); self.rec[i]["t_clf"] = self.now() - self.rec[i]["t_arr"]
            self.resort()

    async def learn(self):
        """refit on what is known so far, then classify everybody who still waits again"""
        loop = asyncio.get_running_loop(); th = MODELS[CTX["model"]]["theta"]; known = {}; used = 0
        while True:
            await asyncio.sleep(0.5)
            # in order of start, up to the first request whose class is still open: otherwise the first lessons are all SHORT
            for i in sorted((i for i in self.Z if i not in known and "t_send" in self.rec[i]), key=lambda i: self.rec[i]["t_send"]):
                n = self.rec[i].get("n_out")
                if n is not None: known[i] = int(n > th)
                elif self.prog[i] > th: known[i] = 1
                elif "err" not in self.rec[i]: break
            if len(known) < used + 20: continue
            used = len(known); t = self.now(); jobs = []
            for f in (0, 1):                       # model f judges prompts of fold f and learns from the other fold only
                I = [i for i in known if i % 1000 % 2 != f][-KEEP:]
                jobs.append(loop.run_in_executor(CTX["live"].fits, fit, np.stack([self.Z[i] for i in I]) if I else np.zeros((0, 774)),
                                                 np.array([known[i] for i in I], int)))
            self.lm = list(await asyncio.gather(*jobs)); w, ch = self.resort()
            self.learned.append([round(t, 1), used, sum(known.values()), w, ch, round(self.now() - t, 2)])

    async def drain_class_first(self):
        """drain_guarded with one difference: which waiting request the chosen GPU takes"""
        self.n_steal = 0
        while not (self.all_arrived.is_set() and self.queue.empty()):
            ok = [g for g in (0, 1) if self.active[g] < self.M[g] and self.kv[g] + self.kv_extra[g] < DELTA_KV]
            if self.queue.empty() or not ok:
                await asyncio.sleep(0.02); continue
            g = min(ok, key=lambda g: self.kv[g] + self.kv_extra[g])
            i = self.queue.take(g); self.n_steal += self.queue.cls(i) != g
            self.kv_extra[g] += self.reqs[i]["n_in"] / self.kv_tokens
            self.spawn(self.tracked(i, g)); await asyncio.sleep(0)

    async def go(self):
        d = await super().go()
        if self.adapt:
            d["trace"] = self.trace
            if self.first: d["stolen"] = self.n_steal
            if self.base == "TAILOR_ADAPT_LV": d["learned"] = self.learned
            d["ctl"] = dict(start=CTX["fix"] if self.fixed else CTX["start"], target=CTX["target"].get(self.base), ceil=CEIL, step=STEP, cut=CUT,
                            period=PERIOD, cooldown=COOLDOWN, horizon=HORIZON)
        return d


harness.Run = ARun                                 # execute() builds this class


def load(model, tag, meth, M, rate, rep):
    return json.load(open(OUT / model / f"{tag}__{meth}__M{M[0]}-{M[1]}__r{rate}__s{rep}.json"))


AHEAD = np.array([0, 32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048])     # tokens ahead, all requests advance together


def survival(lens):
    """P(length > n) for n = 0..2*MAX_OUT+1"""
    L = np.sort(np.asarray(lens)); return 1 - np.searchsorted(L, np.arange(2 * MAX_OUT + 2), side="right") / len(L)


def kv_peak(n_in, n, cls, surv):
    """Largest expected number of KV tokens held by requests with n_in prompt and n produced tokens, if none is added."""
    if not len(n): return 0.
    n = np.minimum(n, MAX_OUT)[:, None]; k = n + AHEAD; S = surv[cls]                # (requests, lengths)
    now = np.take_along_axis(S, n, 1); p = np.where(now > 0, np.take_along_axis(S, k, 1) / np.maximum(now, 1e-9), AHEAD == 0)
    return float((p * (n_in[:, None] + k)).sum(0).max())


def pick(c):
    """key with the lowest sum of normalised ttft95, ttft99, e2e95 (same rule as the static baseline)"""
    K = ("ttft95", "ttft99", "e2e95"); mn = {k: min(v[k] for v in c.values()) for k in K}
    return min(c, key=lambda m: sum(c[m][k] / mn[k] for k in K))


async def lengths(model, clf):
    """Output lengths of the profiling pool, split by predicted and by true class."""
    f = OUT / model / "profile_lens.json"; P = load_prompts(model, "profile")
    if not f.exists():
        async with Servers(model, [CEIL, CEIL]) as sv:
            (_, a), (_, b) = await asyncio.gather(burst(sv, 0, P[::2]), burst(sv, 1, P[1::2]))
        L = [0] * len(P); L[::2] = a; L[1::2] = b; json.dump(L, open(f, "w"))
    L = np.array(json.load(open(f))); pl = np.array([clf.predict(p["prompt"]) > .5 for p in P]); tl = L > MODELS[model]["theta"]
    print(f"profile pool: classifier accuracy {np.mean(pl == tl):.2f} (always-majority {max(tl.mean(), 1 - tl.mean()):.2f}); "
          f"mean tokens predicted S/L {L[~pl].mean():.0f}/{L[pl].mean():.0f}, true S/L {L[~tl].mean():.0f}/{L[tl].mean():.0f}", flush=True)
    T = remaining_table; V = lambda a, b: np.stack([survival(a), survival(b)])
    CTX["survival"] = {"TAILOR_ADAPT": V(L[~pl], L[pl]), "TAILOR_ADAPT_NC": V(L, L), "TAILOR_ADAPT_OR": V(L[~tl], L[tl])}
    return {"TAILOR_ADAPT": (T(L[~pl]), T(L[pl])), "TAILOR_ADAPT_NC": (T(L), T(L)), "TAILOR_ADAPT_OR": (T(L[~tl]), T(L[tl]))}


async def main(model, smoke, quick=False, long=False, fixq=False, night=False, fix2=False, first=False, contrib=False, md=False, live=False):
    clf = Classifier(MODELS[model]["clf"]); reqs = load_prompts(model, "eval"); prof = await profile(model)
    CTX["start"] = [prof["M_short"], prof["M_long"]]; CTX["tables"] = await lengths(model, clf)
    AD = ["TAILOR_ADAPT", "TAILOR_ADAPT_NC", "TAILOR_ADAPT_OR"]; CTX["target"] = dict.fromkeys(AD, 0.15)

    async def batch(M, jobs):
        todo = [j for j in jobs if not (OUT / model / f"{j[0]}__{j[1]}__M{M[0]}-{M[1]}__r{j[2]}__s{j[3]}.json").exists()]
        if not todo: return
        async with Servers(model, M) as sv:
            for tag, meth, rate, rep, *tg in todo:
                if tg: CTX["target"][meth] = tg[0]
                for attempt in range(2):
                    try: await execute(sv, model, meth, rate, rep, tag, clf, CTX.get("pre") if meth == "PRESERVE" else None, reqs); break
                    except (RuntimeError, aiohttp.ClientError) as e:
                        print("  !! run failed", tag, meth, rate, rep, repr(e), flush=True); await asyncio.sleep(20)

    C = [CEIL, CEIL]
    def oracle():
        n = [[r["n_out"] for r in load(model, "sweep", "STATIC_RR", [m, m], r, 100)["requests"]] for m in STATIC for r in RATES]
        # rep-100 runs share request seeds across M and rate but diverge through batching; none is a reported run
        return [int(x) for x in np.median(np.array(n), 0) > MODELS[model]["theta"]]
    if smoke:
        CTX["oracle"] = oracle()
        harness.OUT = WORK / "results_smoke"
        async with Servers(model, C) as sv:
            for m in AD: await execute(sv, model, m, 72, 0, "smokeA", clf, None, reqs)
        return
    if night:
        FIX = [180, 240, 320, 500, 640]; R2 = [40, 72]
        for M in FIX: await batch([M, M], [("sweep", "STATIC_RR", r, 100) for r in R2])
        n = [[q["n_out"] for q in load(model, "sweep", "STATIC_RR", [M, M], r, 100)["requests"]] for M in FIX for r in R2]
        CTX["oracle"] = [int(x) for x in np.median(np.array(n), 0) > MODELS[model]["theta"]]
        CTX["target"] = dict.fromkeys(AD, 0.20)
        print("starting knees", CTX["start"], "true LONG share", np.mean(CTX["oracle"]), flush=True)
        for rep in range(3):
            await batch(C, [("adapt", m, r, rep) for r in R2 for m in AD + ["TAILOR", "STATIC_RR"]])
            for m in (240, 180):
                CTX["fix"] = [m, m]; await batch(C, [(f"adaptfix{m}", "TAILOR_FIXQ", r, rep) for r in R2])
            for M in FIX[:-1]: await batch([M, M], [("adapt", "STATIC_RR", r, rep) for r in R2])
            print(f"NIGHT REP {rep} DONE", flush=True)
        return
    if live:
        B = "TAILOR_ADAPT_LV"; CTX.update(live=Live(), model=model); CTX["target"][B] = 0.20; reqs = reqs * 3
        for k in ("survival", "tables"): CTX[k][B] = CTX[k]["TAILOR_ADAPT_NC"]
        for r in (72, 40): await batch(C, [("long", "TAILOR_ADAPT3_LV", r, 0)])
        print("LIVE DONE", flush=True); return
    if md:
        M = json.load(open(ROOT / "deploy" / f"multi_{model}" / "eval_pred.json")); CTX["md"] = M["p_eval"]
        L = np.array(json.load(open(OUT / model / "profile_lens.json"))); q = np.array(M["p_profile"]) > .5; B = "TAILOR_ADAPT_MD"
        CTX["survival"][B] = np.stack([survival(L[~q]), survival(L[q])]); CTX["tables"][B] = (remaining_table(L[~q]), remaining_table(L[q]))
        CTX["target"][B] = 0.20; reqs = reqs * 3
        for r in (72, 40): await batch(C, [("long", m, r, 0) for m in ("TAILOR_ADAPT3_MD", "TAILOR_ADAPT2_MD")])
        print("MD DONE", flush=True); return
    if contrib:
        from glob import glob
        CTX["target"] = dict.fromkeys(AD, 0.20); reqs = reqs * 3
        n = [[q["n_out"] for q in json.load(open(f))["requests"]] for f in glob(str(OUT / model / "sweep__STATIC_RR__*__s100.json"))]
        CTX["oracle"] = [int(x) for x in np.median(np.array(n), 0) > MODELS[model]["theta"]] * 3
        q = np.array([x["n_out"] for x in load(model, "long", "TAILOR_ADAPT_NC", C, 72, 0)["requests"]]); lab = np.array(CTX["oracle"]) > 0
        CTX["survival"]["OR2"] = np.stack([survival(q[~lab]), survival(q[lab])])
        B = "TAILOR_ADAPT_RND"; CTX["perm"] = np.random.default_rng(11).permutation(len(reqs)); CTX["target"][B] = 0.20
        CTX["survival"][B] = CTX["survival"]["TAILOR_ADAPT"]; CTX["tables"][B] = CTX["tables"]["TAILOR_ADAPT"]
        NEW = ["TAILOR_ADAPT2", "TAILOR_ADAPT2_NC", "TAILOR_ADAPT3", "TAILOR_ADAPT3_OR2"]
        CTX["pre"] = Predictor(WORK / "preserve.pth")
        B = "TAILOR_ADAPT_LV"; CTX.update(live=Live(), model=model); CTX["target"][B] = 0.20
        for k in ("survival", "tables"): CTX[k][B] = CTX[k]["TAILOR_ADAPT_NC"]
        # rep 0: class-first placebo (is it the class information or the stealing order?), then the missing baselines
        for r in (72, 40): await batch(C, [("long", "TAILOR_ADAPT3_RND", r, 0)])
        for r in (72, 40): await batch([240, 240], [("long", m, r, 0) for m in ("PRESERVE", "LEAST_LOADED", "SJF")])
        for r in (72, 8, 40): await batch(C, [("long", m, r, 0) for m in NEW + ["TAILOR_ADAPT2_OR2", "TAILOR_ADAPT2_RND", "STATIC_RR"]])
        print("CONTRIB REP 0 DONE", flush=True)
        for rep in (1, 2):                                    # main comparison first at both rates, then everything else
            for r in (72, 40):
                await batch(C, [("long", m, r, rep) for m in ("TAILOR_ADAPT3_LV", "TAILOR_ADAPT2_NC", "TAILOR_ADAPT2")])
                CTX["fix"] = [240, 240]; await batch(C, [("longfix240", "TAILOR_FIXQ", r, rep)])
                await batch([240, 240], [("long", "STATIC_RR", r, rep)])
                print(f"CONTRIB REP {rep} RATE {r} MAIN DONE", flush=True)
            for r in (72, 40):
                await batch(C, [("long", m, r, rep) for m in ("TAILOR_ADAPT3_RND", "TAILOR_ADAPT3", "TAILOR_ADAPT3_OR2", "STATIC_RR")])
                await batch([240, 240], [("long", m, r, rep) for m in ("PRESERVE", "LEAST_LOADED", "SJF")])
                await batch([180, 180], [("long", "STATIC_RR", r, rep)])
                print(f"CONTRIB REP {rep} RATE {r} DONE", flush=True)
        return
    if fix2 or first:
        A2 = ["TAILOR_ADAPT2", "TAILOR_ADAPT2_NC", "TAILOR_ADAPT2_OR"]; CTX["target"] = dict.fromkeys(AD, 0.20)
        from glob import glob
        n = [[q["n_out"] for q in json.load(open(f))["requests"]] for f in glob(str(OUT / model / "sweep__STATIC_RR__*__s100.json"))]
        CTX["oracle"] = [int(x) for x in np.median(np.array(n), 0) > MODELS[model]["theta"]] * 3
        q = [x["n_out"] for x in load(model, "long", "TAILOR_ADAPT2_NC", C, 72, 0)["requests"]] if model == "dsl8" else None
        if q:                                      # lengths of other generations, grouped by the (imperfect) label
            q, lab = np.array(q), np.array(CTX["oracle"]) > 0
            CTX["survival"]["OR2"] = np.stack([survival(q[~lab]), survival(q[lab])])
            A2 = A2[:2] + ["TAILOR_ADAPT2_OR2", "TAILOR_ADAPT3_OR2"]
        if not first: await batch(C, [("adapt", m, 72, 0) for m in A2[:2]]); print("CHECK DONE", flush=True)
        reqs = reqs * 3
        if first:
            await batch(C, [("long", m, 72, 0) for m in ("TAILOR_ADAPT3", "TAILOR_ADAPT3_OR")]); print("FIRST DONE", flush=True)
            return
        for r in (72, 40):
            await batch(C, [("long", m, r, 0) for m in A2 + ["STATIC_RR"]])
            CTX["fix"] = [180, 180]; await batch(C, [("longfix180", "TAILOR_FIXQ", r, 0)])
            CTX["fix"] = [240, 240]; await batch(C, [("longfix240", "TAILOR_FIXQ", r, 0)])
            for M in (180, 240, 320, 500): await batch([M, M], [("long", "STATIC_RR", r, 0)])
            print(f"FIX2 RATE {r} DONE", flush=True)
        return
    if fixq:
        reqs = reqs * 3
        async with Servers(model, C) as sv:
            for m in (240, 180):
                CTX["fix"] = [m, m]
                for r in (40, 72): await execute(sv, model, "TAILOR_FIXQ", r, 0, f"longfix{m}", clf, None, reqs)
        return
    if not quick:                                  # low fixed limits under sustained load, where adaptive settles
        short_reqs, reqs = reqs, reqs * 3
        for M in (240, 180): await batch([M, M], [("long", "STATIC_RR", r, 0) for r in (40, 72)])
        reqs = short_reqs; print("LOW STATIC DONE", flush=True)
    rates = [40, 72] if quick else RATES
    if long:
        CTX["oracle"] = oracle() * 3; CTX["target"] = json.load(open(OUT / model / "adapt_target.json"))
        reqs = reqs * 3
        for r in (40, 72):
            await batch(C, [("long", m, r, 0) for m in ["STATIC_RR"] + AD])
            for m in (500, 320): await batch([m, m], [("long", "STATIC_RR", r, 0)])
        return
    for m in STATIC + WIDE: await batch([m, m], [("sweep", "STATIC_RR", r, 100) for r in rates])
    CTX["oracle"] = oracle()
    B = {r: pick({m: load(model, "sweep", "STATIC_RR", [m, m], r, 100)["summary"] for m in STATIC + WIDE}) for r in rates}
    print("best static M, wide range", B, flush=True); json.dump(B, open(OUT / model / "best_static_wide.json", "w"))
    await batch(C, [(f"tune{int(t * 1000)}", m, 56, 100, t) for m in AD[:2] for t in TARGETS])
    tg = {m: pick({t: load(model, f"tune{int(t * 1000)}", m, C, 56, 100)["summary"] for t in TARGETS}) for m in AD[:2]}
    tg["TAILOR_ADAPT_OR"] = tg["TAILOR_ADAPT"]; CTX["target"] = tg
    print("time-per-token targets", tg, flush=True); json.dump(tg, open(OUT / model / "adapt_target.json", "w"))
    HI = [r for r in rates if r > 8]               # at 8 req/s nothing waits, so the limits never move
    for rep in range(1 if quick else 3):
        await batch(C, [("adapt", m, r, rep) for r in HI for m in AD + ["TAILOR", "STATIC_RR"]])
        # a deployed static limit cannot follow the load: every fixed value runs at every rate.
        # The per-rate best (B) is only an upper bound for static, not a deployable baseline.
        for M in (500, 320, 240): await batch([M, M], [("adapt", "STATIC_RR", r, rep) for r in HI])
        print(f"REP {rep} DONE", flush=True)

if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], "smoke" in sys.argv[2:], "quick" in sys.argv[2:], "long" in sys.argv[2:], "fixq" in sys.argv[2:], "night" in sys.argv[2:], "fix2" in sys.argv[2:], "first" in sys.argv[2:], "contrib" in sys.argv[2:], "md" in sys.argv[2:], "live" in sys.argv[2:]))
