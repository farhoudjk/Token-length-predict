# TAILOR, TSC revision: status and how to continue

Written 2026-12-23 (Toronto time), before the pod maintenance of 17:45-23:45 the same day.

## Where things are
- `harness.py` servers, client, dispatchers, telemetry. All latency is measured from the scheduled arrival, for every method.
- `campaign.py` profile, static sweep, main comparison (TAILOR, paper drain, least-loaded, SJF, PreServe), ablations.
- `adaptive.py` adaptive knees and its controls. Modes: `quick`, `long`, `fixq`, `night`, `fix2`, or none for the full study.
- `results_archive/*.tar.xz` one JSON per run (per-request timings, telemetry, controller trace). `RESULTS.md` has the tables.
- `ops/` run scripts, logs, package versions, checksums of the prompt files.

## Continue on a fresh pod (2x RTX A6000)
1. Work in `/root/tailor-tsc`, clone this branch into `repo`. Run on a persistent volume if there is one.
2. `python -m venv venv && venv/bin/pip install -r repo/tsc/ops/requirements-lock.txt`
3. `mkdir -p results logs; for m in mistral7b dsl8; do tar -C results -xJf repo/tsc/results_archive/$m.tar.xz; done`
4. `venv/bin/python repo/tsc/make_prompts.py`, then `(cd data && sha256sum -c ../repo/tsc/ops/data.sha256)`.
   If a checksum differs, the prompts are not the same and new runs must not be mixed with old ones.
5. PreServe weights: copy the model file from the OpsPAI/PreServe repository's `saved_model` to `/root/tailor-tsc/preserve.pth`.
6. Rerun the last command, e.g. `venv/bin/python -u repo/tsc/adaptive.py dsl8 fix2`. Finished runs are skipped.

## Findings so far
- The FSE code cut predicted-SHORT answers at 512 tokens (all methods, following the classifier). Fixed on this branch: 2048 for
  every request. The older `ablation_results*.csv` were made with the cut. All runs under `tsc/` always used 2048 for everyone.
- Released overflow drain (GPU utilisation < 15 %) dominates TAILOR's TTFT tail; the revised drain removes most of it.
- Classifier on the Mistral-7B evaluation prompts: 51 % accuracy, AUC 0.57. On the profiling prompts: 55 % (majority 54 %)
  for Mistral-7B, 57 % (majority 65 %) for DeepSeek-R1-Distill-Llama-8B. Class-free variants match or beat it.
- Mistral-7B, 1000 requests, 3 repetitions: fixed M_Seq 500/640 has the best TTFT P95; E2E P95 is about equal. KV never fills.
- Mistral-7B, 3000 requests, 1 repetition: adaptive knees have the lowest E2E P95, 8-11 % below a shared queue with fixed
  limits. Their TTFT P95 is about equal to that shared queue, so the TTFT gain is due to the queue, not to adaptation.
- DeepSeek, 1000 requests, 1 repetition: the first adaptive rule (10 s forecast) loses to fixed 640. It admits everyone
  before the KV cache fills.
- Whole-answer forecast (`TAILOR_ADAPT2*`), DeepSeek, 1000 requests at 72 req/s, 1 repetition: E2E P95 324-328 s against
  335 s for the best fixed limit, but TTFT P95 about 150 s against 3 s for fixed 640.

- Output length varies between generations of the same prompt: a second seed gives the same class in 69 % (DeepSeek) and
  75 % (Mistral-7B) of cases, so no prompt-only classifier can be near-perfect. The `_OR` labels match 68 % / 77 %.
- The first `_OR` runs with the whole-answer forecast (ADAPT2_OR, ADAPT3_OR) have a forecast error: do not use. `_OR2` replaces them.
- The slowest 5 % are all LONG, and most of their time is waiting. In a backlog, order can hardly change when they start.
- Sustained load, Mistral-7B, 3000 requests, repetition 0 (tables in RESULTS.md, tag `long`), 72 and 40 req/s:
  - The new adaptive knees (ADAPT2_NC) beat every fixed limit, SJF, least-loaded and PreServe on TTFT P95, E2E P50 and E2E P95.
    Only TTFT P50 of fixed 640 at 40 req/s is lower.
  - Random labels (ADAPT2_RND) equal the released classifier: class knowledge does not help the choice of GPU.
  - Class-first (ADAPT3) with the live-learning classifier (ADAPT3_LV, accuracy 66-69 % on requests that waited) against
    class-first with random labels (ADAPT3_RND): TTFT P95 7-8 % lower, SHORT (actual length) TTFT P95 36-38 % lower,
    E2E P50 equal, E2E P95 1-2 % higher. With the released classifier class-first gives SHORT nothing.
- Classifier trained on 17 other datasets: 54.9 % on the unseen evaluation prompts, below the preset bar. Not served.
- Bullet (`bullet.py`, `ops/BULLET_SETUP.md`): the public code lacks the performance model for dynamic SM partitioning (their
  issue 2, open), so only the README mode runs. At 72 req/s it crashes with 16384- and 4096-token prompt batches. With 2048 tokens
  and 80 % memory it runs until the KV cache fills, then it stalls: about 730 of 3000 requests never finished, about the number
  it had retracted (732), and 41 % of the KV cache stayed occupied with nothing running. No Bullet result exists yet.

## Decision rule for the whole-answer forecast (set before the runs)
It works if, with 3000 requests on DeepSeek at both 40 and 72 req/s, E2E P95 is below every fixed limit and TTFT P95 is at
most 5 % worse than the best one. Then run the same on Mistral-7B; otherwise stop and look at why.

## Still to do
- Three repetitions of the 3000-request runs (`adaptive.py mistral7b contrib`). PreServe, SJF and least-loaded at the wider limits.
- Bullet with a limit on running requests low enough that nothing is retracted, or with the retraction defect repaired;
  then `bullet.py mistral7b plain` (SGLang without Bullet) for comparison.
- DeepSeek: fixed limits with 3000 requests (`adaptive.py dsl8 fix2`).
- Not in this repository: prompt files (rebuild with `make_prompts.py`) and model weights.
