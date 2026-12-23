#!/bin/bash
# DeepSeek after everything on Mistral. Finished runs are skipped, so a crash costs at most one run
cd /root/tailor-tsc; export OMP_WAIT_POLICY=passive HF_HUB_OFFLINE=1
while kill -0 145448 2>/dev/null; do sleep 5; done; sleep 10
for try in 1 2 3; do
  venv/bin/python -u repo/tsc/adaptive.py dsl8 night && { echo "DSL8 DONE"; exit 0; }
  echo "try $try ended early"; sleep 60
done; echo "DSL8 GAVE UP"
