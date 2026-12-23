#!/bin/bash
# Mistral-7B contribution study; the DeepSeek study continues afterwards. Finished runs are skipped.
cd /root/tailor-tsc; export OMP_WAIT_POLICY=passive HF_HUB_OFFLINE=1
for job in "mistral7b contrib" "dsl8 fix2"; do for try in 1 2 3; do
  venv/bin/python -u repo/tsc/adaptive.py $job && { echo "JOB $job DONE"; break; }; echo "try $try ended early"; sleep 60
done; done; echo "ALL DONE"
