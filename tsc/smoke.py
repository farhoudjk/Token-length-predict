import asyncio, sys
from harness import *
from preserve import Predictor
async def main(model, n, methods, M, rate):
    clf = Classifier(MODELS[model]["clf"]); t5 = Classifier(MODELS[model]["t500"])
    pre = Predictor(str(WORK / "preserve.pth"))
    reqs = load_prompts(model, "eval")[:: max(1, 1000 // n)]
    async with Servers(model, M) as sv:
        for m in methods:
            await execute(sv, model, m, rate, 0, "smoke", t5 if m == "TAILOR_T500" else clf, pre, reqs)
if __name__ == "__main__":
  a = sys.argv
  asyncio.run(main(a[1], int(a[2]), a[3].split(","), [int(x) for x in a[4].split(",")], float(a[5])))
