#!/bin/bash
# after 8 req/s: label the multi-domain prompts, train, serve with the new classifier if it passes the rule, then continue the contribution study
cd /root/tailor-tsc; export OMP_WAIT_POLICY=passive TOKENIZERS_PARALLELISM=false
until grep -q "CONTRIB REP 0 RATE 8 DONE" logs/contrib.log || ! kill -0 335693 2>/dev/null; do sleep 1; done
srv() { pgrep -f "^/root/tailor-tsc/venv/bin/python /root/tailor-tsc/venv/bin/vllm serve mistralai"; }
S=$(srv); kill -TERM -- -335693 2>/dev/null; sleep 2
for p in $S; do kill -TERM -- -$p 2>/dev/null; done; sleep 25
for p in $(srv); do kill -TERM -- -$p; sleep 12; done
export HF_HUB_OFFLINE=1
for try in 1 2 3; do venv/bin/python -u repo/tsc/label_multidomain.py mistral7b && break; echo "labels: try $try ended early"; sleep 30; done
OMP_NUM_THREADS=8 venv/bin/python -u repo/tsc/train_multidomain.py mistral7b 2>&1 | tee logs/train_md.log
venv/bin/python -c "import json,sys; sys.exit(json.load(open('repo/deploy/multi_mistral7b/eval_pred.json'))['gain'] < .10)"   && venv/bin/python -u repo/tsc/adaptive.py mistral7b md || echo "MD SKIPPED"
exec ./run_contrib.sh
