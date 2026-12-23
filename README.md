# TAILOR: Tail-Aware Inference with Length-Oriented Routing

TAILOR reduces tail latency (TTFT and E2E P95/P99) in LLM serving by predicting whether a
request's output is short or long (XGBoost) and routing it, using live KV-cache usage,
across two vLLM workers (MAPE-K loop).

## Repository structure

```
├── tailor_ui.py                  Interactive launcher
├── phase1_corpus/                Corpus creation (prompt -> output length)
├── phase2_training/              Classifier training and concurrency profiling
├── phase3_evaluation/
│   ├── rq4_evaluation.py         Static, TAILOR, PreServe, TensorRT-LLM
│   ├── ablation_study.py         Component ablations
│   ├── sensitivity_analysis.py   Routing-parameter sweeps
│   ├── summarize.py              Mean ± std over seeds
│   ├── settings.py               Every experiment parameter
│   ├── workload.py               Prompts, arrival traces, classifier
│   ├── servers.py                Server processes and /metrics
│   ├── routing.py                The routers
│   ├── runner.py                 Load generator and timing
│   └── experiment.py             Shared run loop (resumable)
├── load_predictor/               PreServe mLSTM predictor
├── deploy/                       Trained classifiers, per model
├── tests/                        CPU tests with mock servers
└── instance_configs.json         Mistral-7B concurrency profile
```

## Setup

```bash
pip install -r requirements.txt
pytest -q tests                      # no GPU needed
```

* **PreServe:** put `1_claases-1_prompt-1_resample.pth` in `deploy/` (link in `deploy/Link.txt`).
* **TensorRT-LLM:** needs an Ampere or newer GPU (not V100) and its own environment
  (`requirements-trtllm.txt`). Run it there with `--methods TRTLLM`. Run **all** methods on
  the same GPU type before comparing them.
* **Data:** classifier training expects the corpus CSVs in `data/` (same link).

## Run

```bash
M=mistralai/Mistral-7B-Instruct-v0.2
python phase3_evaluation/rq4_evaluation.py --model $M --rate 56 --seeds 0 --methods STATIC,TAILOR   # smoke run
python phase3_evaluation/rq4_evaluation.py --model $M --methods STATIC,TAILOR,PRESERVE              # 5 rates x 5 seeds
python phase3_evaluation/ablation_study.py --model $M --mixed-m-seq <N>   # N: see Ablations
python phase3_evaluation/sensitivity_analysis.py --model $M
```

Other models need their own profile: `--instance-cfg profiles/<model>/instance_configs.json`
(`run_profiled_ablations.sh` does this for every model).

Output in `results/<experiment>/<model>/`:
`runs.csv` (one row per method, rate, seed), `summary.csv`, `requests/*.csv` (one row per request).

## Measurement rules

* TTFT and E2E start at the scheduled arrival, so classifier and router queue time count.
* Every method replays the same trace: prompt order and Poisson arrivals depend only on rate and seed.
* Prompts are shuffled, so request types are mixed throughout a run.
* KV usage and preemptions come from `/metrics`. Unavailable values are NaN (TensorRT-LLM has no
  preemption counter here).
* Output caps are the same for all methods (`BUDGETS` in `settings.py`; default: 2048 for everyone).
* Failed requests are counted and reported.

## Baselines

* **Static-M:** two vLLM workers, round-robin, M in {20, 40, 64, 100, 140, 180, 240, 300}.
* **PreServe (routing tier only):** mLSTM length prediction and least-`load_5` routing; no instance scaling.
* **TensorRT-LLM-M:** two `trtllm-serve` workers, round-robin, `max_batch_size` M. Its KV memory
  fraction is defined differently from vLLM's; state this in the paper.

## Ablations

| Variant | What is removed | Per-GPU M_Seq |
|---|---|---|
| `TAILOR` | nothing | SHORT / LONG knees |
| `NoKnee` | per-class knees | N / N |
| `NoSplit` | SHORT/LONG split (GPUs alternate) | N / N |
| `Fixed500` | per-model threshold (classifier trained at 500) | SHORT / LONG knees |
| `NoKV` | KV term of the load score (in-flight count stays) | SHORT / LONG knees |

N is one M_Seq profiled on the mixed SHORT+LONG workload. `knee_new.py` does not produce it, so pass
it as `--mixed-m-seq` (or write it to `profiles/<model>/mixed_m_seq` for the run script).

## Changes from the `FSE_Run` code

Results produced with the old code are not comparable and must be rerun.

1. Router overflow-queue time is now included in TAILOR's latency.
2. KV usage and preemptions are read from `/metrics`, not parsed from logs.
3. PreServe load is released when each request finishes.
4. One client times all methods (before: static and TAILOR were timed differently).
5. vLLM runs as its OpenAI-compatible server instead of in-process.
6. TF-IDF is fitted on the training split only. **Retrain the classifiers** to apply this; the files
   in `deploy/` were fitted on all data.
7. Sensitivity analysis uses the real router with the real default (`delta_kv` 0.60, was 0.80).
   The old threshold sweep relabelled by prompt length; it now takes retrained classifiers.
8. Default output cap is 2048 for every request (before: 512 for predicted-SHORT).
