"""CPU stand-in for a vLLM or TensorRT-LLM server (tests only)."""
import argparse
import asyncio
import json

from aiohttp import web


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int)
    ap.add_argument("--slots", type=int)
    ap.add_argument("--backend", default="vllm")
    a = ap.parse_args()
    state = {"running": 0, "preempt": 0}
    slots = asyncio.Semaphore(a.slots)

    async def health(_):
        return web.Response()

    async def metrics(_):
        if a.backend == "trtllm":
            return web.json_response([{"kvCacheStats": {"usedNumBlocks": 9, "maxNumBlocks": 1000}}])
        return web.Response(text='vllm:gpu_cache_usage_perc{model_name="m"} 0.009\n'
                                 f'vllm:num_preemptions_total{{model_name="m"}} {state["preempt"]}.0\n')

    async def completions(request):
        body = await request.json()
        n = min(int(body["prompt"].split()[-1]), body["max_tokens"])   # prompt ends in its length
        resp = web.StreamResponse()
        await resp.prepare(request)

        async def send(obj):
            await resp.write(f"data: {json.dumps(obj)}\n\n".encode())
        async with slots:
            if n > 5:
                state["preempt"] += 1
            for i in range(n):
                await asyncio.sleep(0.005)
                await send({"choices": [{"text": "x", "finish_reason": "stop" if i == n - 1 else None}]})
        await send({"choices": [], "usage": {"completion_tokens": n}})
        await resp.write(b"data: [DONE]\n\n")
        return resp

    app = web.Application()
    app.add_routes([web.get("/health", health), web.get("/metrics", metrics),
                    web.post("/v1/completions", completions)])
    web.run_app(app, host="127.0.0.1", port=a.port, print=None)


if __name__ == "__main__":
    main()
