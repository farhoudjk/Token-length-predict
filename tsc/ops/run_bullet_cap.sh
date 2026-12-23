#!/bin/bash
# Bullet at 24 req/s without a limit, then with at most 240 requests per GPU (24, 40, 72 req/s), then the contribution study goes on
cd /root/tailor-tsc; export OMP_WAIT_POLICY=passive TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
RATES="24" venv/bin/python -u repo/tsc/bullet.py mistral7b run || echo "BULLET FAILED"
RATES="24 40 72" venv/bin/python -u repo/tsc/bullet.py mistral7b cap || echo "BULLET FAILED"
exec ./run_contrib.sh
