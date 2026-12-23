#!/bin/bash
# after the last fixed limit at 72 req/s: restart the DeepSeek study with the corrected reference-class runs (finished runs are skipped)
cd /root/tailor-tsc; export OMP_WAIT_POLICY=passive HF_HUB_OFFLINE=1
until [ -e results/dsl8/long__STATIC_RR__M500-500__r72__s0.json ] || ! kill -0 312148 2>/dev/null; do sleep 1; done
srv() { pgrep -f "^/root/tailor-tsc/venv/bin/python /root/tailor-tsc/venv/bin/vllm serve deepseek"; }
S=$(srv); kill -TERM -- -312148 2>/dev/null; sleep 2
for p in $S; do kill -TERM -- -$p 2>/dev/null; done; sleep 25
for p in $(srv); do kill -TERM -- -$p; sleep 12; done
for try in 1 2 3; do venv/bin/python -u repo/tsc/adaptive.py dsl8 fix2 && break; echo "try $try ended early"; sleep 60; done; echo "FIX2 DONE"
