#!/bin/bash
cd /root/tailor-tsc; export OMP_WAIT_POLICY=passive HF_HUB_OFFLINE=1
while kill -0 102351 2>/dev/null; do sleep 5; done; sleep 5
venv/bin/python -u repo/tsc/adaptive.py mistral7b fixq && echo "FIXQ DONE"
