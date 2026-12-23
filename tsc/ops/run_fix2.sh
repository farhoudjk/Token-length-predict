#!/bin/bash
# let the static-500 runs of the first DeepSeek repetition finish, stop that job, then test the whole-answer forecast
cd /root/tailor-tsc; export OMP_WAIT_POLICY=passive HF_HUB_OFFLINE=1
OLD=$(cat dsl8.pid)
until [ -e results/dsl8/adapt__STATIC_RR__M500-500__r72__s0.json ] || ! kill -0 $OLD 2>/dev/null; do sleep 1; done
S=$(pgrep -f "^/root/tailor-tsc/venv/bin/python /root/tailor-tsc/venv/bin/vllm serve deepseek")
kill -TERM -- -$OLD 2>/dev/null; sleep 2
for p in $S; do kill -TERM -- -$p 2>/dev/null; done; sleep 25
S=$(pgrep -f "^/root/tailor-tsc/venv/bin/python /root/tailor-tsc/venv/bin/vllm serve deepseek"); for p in $S; do kill -TERM -- -$p; done; [ -n "$S" ] && sleep 25
nvidia-smi --query-gpu=memory.used --format=csv,noheader
for try in 1 2 3; do venv/bin/python -u repo/tsc/adaptive.py dsl8 fix2 && { echo "FIX2 DONE"; exit 0; }; echo "try $try ended early"; sleep 60; done; echo "GAVE UP"
