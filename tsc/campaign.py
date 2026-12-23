"""python campaign.py MODEL STAGE   stages: profile, sweep, main, ablation  (resumable: finished runs are skipped)"""
import asyncio, sys
from harness import *
from preserve import Predictor

RATES = [8, 24, 40, 56, 72]
STATIC = [100, 140, 180, 240, 300, 320]
SG, LG = [128, 180, 220, 256, 300], [96, 128, 140, 180, 220]


async def burst(sv, g, reqs):
    """Replay reqs as one burst on GPU g -> (tokens/s, per-request output lengths)."""
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=3600)) as s:
        async def one(i, q):
            b = dict(model="m", prompt=q["prompt"], max_tokens=MAX_OUT, temperature=0.7, seed=req_seed(i, 77))
            async with s.post(f"http://127.0.0.1:{PORTS[g]}/v1/completions", json=b) as r:
                r.raise_for_status(); return (await r.json())["usage"]["completion_tokens"]
        t = time.perf_counter(); n = await asyncio.gather(*[one(i, q) for i, q in enumerate(reqs)])
        return sum(n) / (time.perf_counter() - t), n


async def profile(model):
    out = OUT / model / "profile.json"; out.parent.mkdir(exist_ok=True)
    if out.exists(): return json.load(open(out))
    P = load_prompts(model, "profile"); th = MODELS[model]["theta"]
    res = dict(short={}, long={}, mixed={})
    lens = None
    for ms, ml in zip(SG[::-1], LG[::-1]):
        async with Servers(model, [ms, ml]) as sv:
            if lens is None:                     # label the profiling prompts by measured length
                (_, a), (_, b) = await asyncio.gather(burst(sv, 0, P[::2]), burst(sv, 1, P[1::2]))
                lens = [0] * len(P); lens[::2] = a; lens[1::2] = b
                S = [p for p, n in zip(P, lens) if n <= th]; L = [p for p, n in zip(P, lens) if n > th]
                k = min(len(S), len(L), 300); S, L = S[:k], L[:k]
                res["n_short"], res["n_long"], res["k"] = sum(n <= th for n in lens), sum(n > th for n in lens), k
                print("profile labels", res["n_short"], res["n_long"], "using", k, "per class", flush=True)
            (ts, _), (tl, _) = await asyncio.gather(burst(sv, 0, S), burst(sv, 1, L))
            mix = [x for pr in zip(S, L) for x in pr][:k]
            (t0, _), (t1, _) = await asyncio.gather(burst(sv, 0, mix), burst(sv, 1, mix))
            res["short"][ms], res["long"][ml] = ts, tl
            for m, t in ((ms, t0), (ml, t1)): res["mixed"].setdefault(m, []).append(t)
            print(f"profile M={ms}/{ml} short={ts:.0f} long={tl:.0f} mixed={t0:.0f}/{t1:.0f} tok/s", flush=True)
    res["mixed"] = {m: float(np.mean(v)) for m, v in res["mixed"].items()}
    best = lambda d: max(d, key=d.get)
    res["M_short"], res["M_long"], res["M_mixed"] = best(res["short"]), best(res["long"]), best(res["mixed"])
    json.dump(res, open(out, "w"), indent=1)
    print("PROFILE", {k: res[k] for k in ("M_short", "M_long", "M_mixed")}, flush=True)
    return res


async def main(model, stages):
    clf, t500 = Classifier(MODELS[model]["clf"]), Classifier(MODELS[model]["t500"])
    pre = Predictor(WORK / "preserve.pth"); reqs = load_prompts(model, "eval")
    prof = await profile(model)
    ms, ml, mm = prof["M_short"], prof["M_long"], prof["M_mixed"]

    async def batch(M, jobs):          # jobs: (tag, method, rate, rep); one server launch per M
        todo = [j for j in jobs if not (OUT / model / f"{j[0]}__{j[1]}__M{M[0]}-{M[1]}__r{j[2]}__s{j[3]}.json").exists()]
        if not todo: return
        async with Servers(model, M) as sv:
            for tag, meth, rate, rep in todo:
                for attempt in range(2):
                    try:
                        await execute(sv, model, meth, rate, rep, tag, t500 if meth == "TAILOR_T500" else clf, pre, reqs); break
                    except (RuntimeError, aiohttp.ClientError) as e:
                        print("  !! run failed", tag, meth, rate, rep, repr(e), flush=True); await asyncio.sleep(20)

    if "sweep" in stages:              # selection uses its own seed (rep 100), never the reported ones
        for m in STATIC: await batch([m, m], [("sweep", "STATIC_RR", r, 100) for r in RATES])
    def best(rate):
        c = {m: json.load(open(OUT / model / f"sweep__STATIC_RR__M{m}-{m}__r{rate}__s100.json"))["summary"] for m in STATIC}
        mins = {k: min(v[k] for v in c.values()) for k in ("ttft95", "ttft99", "e2e95")}
        return min(c, key=lambda m: sum(c[m][k] / mins[k] for k in mins))     # lowest mean normalised tail
    if "main" in stages:
        B = {r: best(r) for r in RATES}; print("best static M per rate", B, flush=True)
        json.dump(B, open(OUT / model / "best_static.json", "w"))
        for rep in range(3):
            await batch([ms, ml], [("main", m, r, rep) for r in RATES for m in ("TAILOR", "TAILOR_PAPER")])
            for m in sorted(set(B.values())):
                await batch([m, m], [("main", x, r, rep) for r in RATES if B[r] == m
                                     for x in ("STATIC_RR", "LEAST_LOADED", "SJF", "PRESERVE")])
    if "ablation" in stages:
        for rep in range(3):
            await batch([ms, ml], [("abl", m, r, rep) for r in RATES for m in ("TAILOR_NOKV", "TAILOR_T500")])
            await batch([mm, mm], [("abl", m, r, rep) for r in RATES for m in ("TAILOR_NOKNEE", "TAILOR_NOSPLIT")])

if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2].split(",")))
