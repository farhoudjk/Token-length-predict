#!/bin/bash
# after the missing baselines of repetition 0: Bullet (smoke test, then 72 and 40 req/s, then plain SGLang), then the contribution study goes on
cd /root/tailor-tsc; export OMP_WAIT_POLICY=passive TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
OLD=$1; until [ -e results/mistral7b/long__SJF__M240-240__r40__s0.json ] || ! kill -0 $OLD 2>/dev/null; do sleep 1; done
srv() { pgrep -f "^/root/tailor-tsc/venv/bin/python /root/tailor-tsc/venv/bin/vllm serve"; }
S=$(srv); kill -TERM -- -$OLD 2>/dev/null; sleep 2
for p in $S; do kill -TERM -- -$p 2>/dev/null; done; sleep 25
for p in $(srv); do kill -TERM -- -$p; sleep 12; done
PY="venv/bin/python -u repo/tsc/bullet.py mistral7b"
if $PY smoke; then $PY run || echo "BULLET FAILED"; else echo "BULLET SMOKE FAILED"; fi
exec ./run_contrib.sh
