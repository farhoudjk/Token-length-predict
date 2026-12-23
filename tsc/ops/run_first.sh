#!/bin/bash
# after the running true-class run: pause the DeepSeek study, test class-first stealing, then resume the study (finished runs are skipped)
cd /root/tailor-tsc; export OMP_WAIT_POLICY=passive HF_HUB_OFFLINE=1
until [ -e results/dsl8/long__TAILOR_ADAPT2_OR__M640-640__r72__s0.json ] || ! kill -0 290475 2>/dev/null; do sleep 1; done
srv() { pgrep -f "^/root/tailor-tsc/venv/bin/python /root/tailor-tsc/venv/bin/vllm serve deepseek"; }
S=$(srv); kill -TERM -- -290475 2>/dev/null; sleep 2
for p in $S; do kill -TERM -- -$p 2>/dev/null; done; sleep 25
for p in $(srv); do kill -TERM -- -$p; sleep 12; done
for mode in first fix2; do for try in 1 2 3; do
  venv/bin/python -u repo/tsc/adaptive.py dsl8 $mode && { echo "MODE $mode DONE"; break; }; echo "try $try ended early"; sleep 60
done; done; echo "FIX2 DONE"
