# MorphServe (MLSys'26) against TAILOR: results so far

MorphServe here is **our reimplementation from the paper** on vLLM 0.35; the authors have not released their code. It uses the same
engine, server options, client, prompts and arrival times as TAILOR (two RTX A6000, at most 640 requests per GPU, 3000 requests).

- Every setting was run once. Small differences are not evidence.
- The paper gives no numbers for its modes. Ours limit the INT4 layers (of 32) to 8 (`MORPH_ACC`), 16 (`MORPH_RR`, default) or 32
  (`MORPH_PERF`). The restore thresholds are also our choice (see `plugin/morphserve_vllm.py`).
- "INT4 share" is the part of the layer work done by INT4 layers, per GPU. TAILOR always runs FP16. Answer quality was not measured.
- MorphServe starts with a slightly smaller KV cache than plain vLLM (2.7 % in the default mode on Mistral-7B); it grows with swaps.
- Tag `here`: TAILOR rerun on the machine that ran MorphServe. Tag `long`: MorphServe there, but **TAILOR from an earlier machine**.
  Plain vLLM repeated on the new machine (tag `recheck`) gave the same E2E P95 within 1 %, but TTFT P95 at 72 req/s was
  236.8 s instead of 274.9 s, so compare TTFT only within one machine.
- `TAILOR_ADAPT3_LV` was not run on DeepSeek: its classifier starts from labels made for Mistral-7B.

Times in seconds. Raw results and swap traces: `../results_archive/morphserve.tar.xz` (unpack in the directory above the repository).
Still running when this was written: DeepSeek `MORPH_ACC`, and TAILOR on Mistral-7B (tag `here`).

## Mistral-7B, 8 req/s

| Method | Tag | TTFT P50 | TTFT P95 | TTFT P99 | E2E P50 | E2E P95 | Tokens/s | Preemptions | INT4 share |
|---|---|---|---|---|---|---|---|---|---|
| MORPH_ACC | long | 0.27 | 0.51 | 0.70 | 23.6 | 141.9 | 3140 | 0 | 3 % / 4 % |
| MORPH_PERF | long | 0.28 | 0.54 | 0.76 | 25.5 | 152.2 | 3173 | 0 | 25 % / 8 % |
| MORPH_RR | long | 0.28 | 0.51 | 0.73 | 24.9 | 147.4 | 3147 | 0 | 15 % / 4 % |
| TAILOR_ADAPT2_NC | long | 0.28 | 0.52 | 0.71 | 23.7 | 138.0 | 3131 | 0 | 0 |
| TAILOR_ADAPT2 | long | 0.28 | 0.53 | 0.74 | 21.3 | 129.9 | 3196 | 0 | 0 |

## Mistral-7B, 40 req/s

| Method | Tag | TTFT P50 | TTFT P95 | TTFT P99 | E2E P50 | E2E P95 | Tokens/s | Preemptions | INT4 share |
|---|---|---|---|---|---|---|---|---|---|
| MORPH_ACC | long | 1.88 | 195.42 | 278.81 | 109.7 | 331.6 | 3422 | 3064 | 24 % / 24 % |
| MORPH_PERF | long | 1.83 | 132.81 | 239.79 | 105.9 | 328.1 | 3775 | 1148 | 95 % / 94 % |
| MORPH_RR | long | 1.88 | 151.62 | 225.00 | 111.5 | 332.3 | 3407 | 2175 | 48 % / 48 % |
| TAILOR_ADAPT2_NC | long | 3.61 | 175.64 | 179.87 | 87.0 | 231.6 | 4021 | 4 | 0 |
| TAILOR_ADAPT2 | long | 2.85 | 174.12 | 175.67 | 86.2 | 227.9 | 4230 | 0 | 0 |
| TAILOR_ADAPT3_LV | long | 3.20 | 161.16 | 165.05 | 77.7 | 237.4 | 4054 | 0 | 0 |

## Mistral-7B, 72 req/s

| Method | Tag | TTFT P50 | TTFT P95 | TTFT P99 | E2E P50 | E2E P95 | Tokens/s | Preemptions | INT4 share |
|---|---|---|---|---|---|---|---|---|---|
| MORPH_ACC | long | 18.53 | 242.83 | 302.39 | 127.9 | 341.3 | 3492 | 2689 | 25 % / 25 % |
| MORPH_PERF | long | 20.53 | 157.34 | 208.41 | 123.9 | 334.2 | 4032 | 939 | 96 % / 96 % |
| MORPH_RR | long | 19.24 | 197.25 | 244.47 | 127.7 | 355.2 | 3486 | 2310 | 49 % / 49 % |
| TAILOR_ADAPT2_NC | long | 17.44 | 205.56 | 207.73 | 99.6 | 252.6 | 4182 | 8 | 0 |
| TAILOR_ADAPT2 | long | 17.41 | 204.78 | 208.50 | 96.4 | 254.8 | 4132 | 20 | 0 |
| TAILOR_ADAPT3_LV | long | 18.29 | 186.92 | 193.51 | 89.6 | 256.9 | 4083 | 3 | 0 |

## DeepSeek-R1-Distill-Llama-8B, 8 req/s

| Method | Tag | TTFT P50 | TTFT P95 | TTFT P99 | E2E P50 | E2E P95 | Tokens/s | Preemptions | INT4 share |
|---|---|---|---|---|---|---|---|---|---|
| TAILOR_ADAPT2_NC | here | 209.67 | 500.64 | 549.57 | 354.0 | 650.9 | 3694 | 698 | 0 |
| TAILOR_ADAPT2 | here | 228.16 | 513.57 | 601.10 | 366.8 | 650.7 | 3751 | 619 | 0 |
| MORPH_PERF | long | 184.21 | 445.60 | 672.22 | 511.8 | 875.0 | 3280 | 5002 | 90 % / 90 % |
| MORPH_RR | long | 161.26 | 560.39 | 572.03 | 474.1 | 867.2 | 3182 | 6260 | 45 % / 45 % |
