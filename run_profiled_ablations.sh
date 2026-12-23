#!/usr/bin/env bash
# Profile each model, then run its comparison and ablations with its own profile.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p profiles
# HF model id | threshold | weight GiB | quantization
MODELS=(
  "mistralai/Mistral-7B-Instruct-v0.2|300|13.5|-"
  "mistralai/Mistral-Nemo-Instruct-2407|300|23|-"
  "TheBloke/Llama-2-7B-Chat-AWQ|200|3.67|-"
  "TheBloke/Llama-2-13B-chat-AWQ|200|6.82|-"
  "deepseek-ai/DeepSeek-R1-Distill-Llama-8B|1000|15.0|-"
  "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B|600|15.4|fp8"
)
for entry in "${MODELS[@]}"; do
  IFS='|' read -r model thr gib quant <<< "$entry"
  tag="${model##*/}"
  q=(); [[ "$quant" != "-" ]] && q=(--quantization "$quant")
  if [[ ! -f "profiles/$tag/instance_configs.json" ]]; then
    mkdir -p "profiles/$tag"
    ( cd "profiles/$tag" && CUDA_VISIBLE_DEVICES=0 python ../../phase2_training/knee_new.py \
        --model "$model" --threshold "$thr" --gpu_gib 32 --weight_gib "$gib" --max_model_len 4096 \
        --short_configs 40,64,128,180,220,256,300 --long_configs 20,40,64,96,128,140,180,220 "${q[@]}" )
  fi
  python phase3_evaluation/rq4_evaluation.py --model "$model" --instance-cfg "profiles/$tag/instance_configs.json" \
    --methods STATIC,TAILOR,PRESERVE
  # NoKnee and NoSplit need the M_Seq profiled on the mixed workload, one number in this file.
  abl=(--variants TAILOR,Fixed500,NoKV)
  if [[ -f "profiles/$tag/mixed_m_seq" ]]; then
    abl=(--mixed-m-seq "$(<"profiles/$tag/mixed_m_seq")")
  else
    echo "$tag: profiles/$tag/mixed_m_seq missing, skipping NoKnee and NoSplit" >&2
  fi
  python phase3_evaluation/ablation_study.py --model "$model" --instance-cfg "profiles/$tag/instance_configs.json" "${abl[@]}" \
    --t500-dir "deploy/ablation_t500$(case $tag in *Nemo*) echo _nemo;; *Llama-2-7B*) echo _llama2_7b;; *13B*) echo _llama2_13b;; *Llama-8B*) echo _deepseek_8b;; *14B*) echo _deepseek_14b;; esac)"
done
