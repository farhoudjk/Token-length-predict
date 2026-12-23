#!/bin/bash
# after repetition 0 at 72 req/s: restart the contribution study with 8 req/s included (finished runs are skipped)
cd /root/tailor-tsc
until grep -q "CONTRIB REP 0 RATE 72 DONE" logs/contrib.log || ! kill -0 332089 2>/dev/null; do sleep 1; done
srv() { pgrep -f "^/root/tailor-tsc/venv/bin/python /root/tailor-tsc/venv/bin/vllm serve mistralai"; }
S=$(srv); kill -TERM -- -332089 2>/dev/null; sleep 2
for p in $S; do kill -TERM -- -$p 2>/dev/null; done; sleep 25
for p in $(srv); do kill -TERM -- -$p; sleep 12; done
exec ./run_contrib.sh
