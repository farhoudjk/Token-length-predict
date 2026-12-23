#!/bin/bash
# quick answer first, then the full study. Finished runs are skipped. Stop: kill the group in adaptive.pid, then its vllm servers
cd /root/tailor-tsc; export OMP_WAIT_POLICY=passive HF_HUB_OFFLINE=1
venv/bin/python -u repo/tsc/adaptive.py mistral7b quick && echo "QUICK DONE" && venv/bin/python -u repo/tsc/adaptive.py mistral7b && echo "ADAPTIVE DONE"
