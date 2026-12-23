"""python label_multidomain.py MODEL [n]  -> data/multi/<model>_lens_s<seed>.json : output length of every training prompt, two seeds.
Same sampling settings and 2048-token limit as serving. Resumable per chunk."""
from harness import *
from campaign import PORTS
SEEDS, CH = (501, 502), 2550
async def main(model, n=None):
    D = WORK / "data" / "multi"; P = json.load(open(D / f"{model}_prompts.json"))[: n and int(n)]
    order = np.random.default_rng(3).permutation(len(P)); sfx = f"_n{n}" if n else ""
    files = {s: D / f"{model}_lens_s{s}{sfx}.json" for s in SEEDS}
    if all(f.exists() for f in files.values()): return print("labels exist")
    async with Servers(model, [256, 256]) as sv, aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=1200, keepalive_timeout=2),
                                                                     timeout=aiohttp.ClientTimeout(total=7200)) as http:
        async def one(i, g, s):
            b = dict(model="m", prompt=P[i]["prompt"], max_tokens=MAX_OUT, min_tokens=1, temperature=0.7, seed=req_seed(int(i), s))
            async with http.post(f"http://127.0.0.1:{PORTS[g]}/v1/completions", json=b) as r:
                r.raise_for_status(); return (await r.json())["usage"]["completion_tokens"]
        for s, f in files.items():
            part = f.with_suffix(".part"); L = json.load(open(part)) if part.exists() else {}
            for c in range(0, len(P), CH):
                ids = [int(i) for i in order[c:c + CH] if str(i) not in L]
                if not ids: continue
                t = time.time(); r = await asyncio.gather(*[one(i, k % 2, s) for k, i in enumerate(ids)])
                L.update({str(i): x for i, x in zip(ids, r)}); part.write_text(json.dumps(L))
                print(f"{time.strftime('%H:%M:%S')} seed {s} {len(L)}/{len(P)} {time.time()-t:.0f}s mean {np.mean(r):.0f} tokens", flush=True)
            f.write_text(json.dumps([L[str(i)] for i in range(len(P))])); part.unlink()
    print("LABELS DONE", flush=True)
if __name__ == "__main__": asyncio.run(main(*sys.argv[1:]))
