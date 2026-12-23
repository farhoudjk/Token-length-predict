#!/bin/bash
# waits for the quick study already running, then the 3000-request test, then the full study
cd /root/tailor-tsc; export OMP_WAIT_POLICY=passive HF_HUB_OFFLINE=1
while kill -0 94017 2>/dev/null; do sleep 3; done; sleep 5
[ -e results/mistral7b/adapt_target.json ] || { echo "Traceback: quick study did not finish"; exit 1; }
echo "QUICK DONE"
venv/bin/python -u repo/tsc/adaptive.py mistral7b long && echo "LONG DONE" && venv/bin/python -u repo/tsc/adaptive.py mistral7b && echo "ADAPTIVE DONE"
