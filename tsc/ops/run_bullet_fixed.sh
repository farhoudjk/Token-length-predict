#!/bin/bash
# Bullet after the shared-memory and retraction fixes; TAILOR on SGLang at 8 req/s; then the contribution study goes on
cd /root/tailor-tsc; export OMP_WAIT_POLICY=passive TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
PY="venv/bin/python -u repo/tsc/bullet.py mistral7b"
RATES="40" $PY run || echo "BULLET FAILED"
RATES="8" $PY run || echo "BULLET FAILED"
RATES="8" $PY ours || echo "SGLANG FAILED"
RATES="72 24" $PY run || echo "BULLET FAILED"
exec ./run_contrib.sh
