#!/bin/bash
# after ADAPT2_OR2 at 40 req/s: class-first with the live classifier at 72 and 40 req/s, then the rest of the contribution study
cd /root/tailor-tsc; export OMP_WAIT_POLICY=passive TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
until [ -e results/mistral7b/long__TAILOR_ADAPT2_RND__M640-640__r40__s0.json ] || ! kill -0 403081 2>/dev/null; do sleep 1; done
until [ -e live_ok ]; do sleep 1; done
srv() { pgrep -f "^/root/tailor-tsc/venv/bin/python /root/tailor-tsc/venv/bin/vllm serve mistralai"; }
S=$(srv); kill -TERM -- -403081 2>/dev/null; sleep 2
for p in $S; do kill -TERM -- -$p 2>/dev/null; done; sleep 25
for p in $(srv); do kill -TERM -- -$p; sleep 12; done
venv/bin/python -u -W ignore repo/tsc/adaptive.py mistral7b live || echo "LIVE FAILED"
exec ./run_contrib.sh
