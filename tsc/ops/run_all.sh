#!/bin/bash
# resumable: finished runs are skipped. Stop: kill the process group in campaign.pid
cd /root/tailor-tsc; export OMP_WAIT_POLICY=passive HF_HUB_OFFLINE=1
for st in profile,sweep,main ablation; do for m in mistral7b dsl8; do
  echo "#### $(date +%F\ %T) $m $st"; venv/bin/python -u repo/tsc/campaign.py $m $st; done; done
echo "#### $(date +%F\ %T) CAMPAIGN DONE"
