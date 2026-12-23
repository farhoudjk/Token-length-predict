"""All experiment parameters. Values here are the ones reported in the paper."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# model id -> (SHORT/LONG output-token threshold, classifier dir, vLLM quantization)
MODELS = {
    "mistralai/Mistral-7B-Instruct-v0.1":       (300,  "deploy", None),
    "mistralai/Mistral-7B-Instruct-v0.2":       (300,  "deploy", None),
    "mistralai/Mistral-Nemo-Instruct-2407":     (300,  "deploy/nemo_t300", None),
    "TheBloke/Llama-2-7B-Chat-AWQ":             (200,  "deploy/llama2_7b_t200", None),
    "TheBloke/Llama-2-13B-chat-AWQ":            (200,  "deploy/llama2_13b_t200", None),
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": (1000, "deploy/deepseek_8b_t1000", None),
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": (600,  "deploy/deepseek_14b_t600", "fp8"),
}

# Workload: 418 + 164 (all of HumanEval) + 418 = 1000 prompts
N_GSM8K, N_HUMANEVAL, N_WILDCHAT = 418, 164, 418
PROMPT_MAX_TOKENS = 2000
MAX_MODEL_LEN = 4096
RATES = [8, 24, 40, 56, 72]
SEEDS = [0, 1, 2, 3, 4]

# Output caps, applied identically to every method.
#   "uniform": every request may generate MAX_TOKENS (no class-based truncation)
#   "class"  : predicted SHORT is capped at MAX_TOKENS_SHORT
BUDGETS = "uniform"
MAX_TOKENS = 2048
MAX_TOKENS_SHORT = 512
TEMPERATURE = 0.7

GPUS = [0, 1]                 # GPUS[0] = SHORT worker, GPUS[1] = LONG worker
PORTS = [9200, 9201]
GPU_MEM_FRACTION = 0.90

STATIC_M_SEQS = [20, 40, 64, 100, 140, 180, 240, 300]

# TAILOR routing parameters
ROUTING = {
    "class_bonus": 0.0,       # theta
    "delta_kv": 0.60,         # load score above which the alternate server is not used
    "sm_idle": 15,            # delta_SM, % utilisation
    "max_steal": 45,          # N_steal^max
    "steal_poll_s": 0.5,
    "steal_gap_s": 0.15,
}

PRESERVE_WEIGHTS = ROOT / "deploy" / "1_claases-1_prompt-1_resample.pth"
SLO_TTFT_S, SLO_E2E_S = 1.0, 60.0     # used for goodput; report the values you choose
