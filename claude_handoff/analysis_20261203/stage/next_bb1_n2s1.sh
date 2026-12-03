#!/usr/bin/env bash
# bigboy GPU 1 (RTX 6000 Ada), written 2026-12-03 (D8-98 appendix 18): lease 128 OMSG-W-N2-s342101, the partner of lease 127 on GPU 0.
# Run by a follower once the D8-99 extraction on this GPU is over. Waits (at most 40 min) for the marker that next_bb0_n2s1.sh writes
# after its plan; without the marker nothing is started here (the 3090 then runs lease 128 as scheduled in appendix 15).
set -u
W=$HOME/claude-sheaf-gbp/llm; cd "$W" || exit 1
export W PY=$W/venv/bin/python HF=$W/hf/hub TAG=bigboy MIN_FREE_MB=3000 GPU=1
A="用户 2026-12-03 约 00:50 UTC：5090 和 bigboy 都可以用；请你自动推进"
say() { echo "$(date -u +%FT%TZ) OMSG-N2-s342101 [bigboy gpu1]: $*" | tee -a runs/l8/chain.log; }
CAP=12600
t=0
while [ ! -e runs/l8/N2_S1_ELSEWHERE ]; do
  [ "$t" -ge 2400 ] && { say "no marker after $t s; lease 128 NOT started here"; exit 0; }
  sleep 30; t=$((t + 30))
done
[ -e runs/l8/OMSG-W-N2-s342101 ] && { say "the W run of seed 342101 already exists; nothing started"; exit 0; }
PL=$("$PY" -I -B -c "import json; p = json.load(open('runs/l8/omsg_plan_bb0_n2.json')); assert p['ok']; print(int(p['steps']), int(p['soft_s']))" 2>> runs/l8/chain.log) || PL=""
read -r STEPS SOFT <<< "$PL"
if [ -z "${STEPS:-}" ] || [ -z "${SOFT:-}" ]; then say "no plan; lease 128 NOT started here"; exit 0; fi
n2() { echo "--n-agents 2 --train hotpot/splits_l7/train7_N2.jsonl --val hotpot/splits_l1/val.jsonl --fresh hotpot/splits_l1/fresh.jsonl --tsend-from runs/l7/TSEND-N2-s$1 --trecv-from runs/l7/TRECV-N2-s$1 --seed $1 --b0-from runs/l1/B0-hetero-s$1 --ptr-layer $2"; }
cat > runs/l8/queue_bb1_g.txt <<Q
128 | OMSG-W-N2-s342101 | $CAP | $SOFT | l8_msg.py | --msg w $(n2 342101 20) --steps $STEPS --keep-preds
Q
say "lease 128 queued: $STEPS steps, soft stop $SOFT s (cap $CAP s)"
bash scripts/l8_queue.sh runs/l8/queue_bb1_g.txt D8-98 "$A" > runs/l8/queue_bb1_g.out 2>&1
say "stage finished"
