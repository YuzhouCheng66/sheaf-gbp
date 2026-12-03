#!/usr/bin/env bash
# bigboy GPU 0 (RTX 6000 Ada), written 2026-12-03 (D8-98 appendices 10, 15 and 18): OMSG at N=2, seed 342101, moved off the 3090.
#   queue_bb0_t2: lease 136 OMSG-TIME-N2-s342101 (arm wi, 40 steps, 32 questions: timing of this GPU, no statistics)
#   plan        : omsg_plan.py with the cap of appendix 15 (12,600 s) -> runs/l8/omsg_plan_bb0_n2.json
#   only when the plan gives the SAME number of steps as the 3090 plan (runs/l8/omsg_plan_bb2_n2.json):
#     runs/l8/N2_S1_ELSEWHERE is written (next_bb2_n2.sh then skips leases 127 / 128 on the 3090)
#     queue_bb0_g: lease 127 OMSG-WI-N2-s342101 on this GPU; lease 128 (arm w) is started on GPU 1 by next_bb1_n2s1.sh
#   otherwise nothing is moved: the 3090 runs 127 / 128 as scheduled in appendix 15.
set -u
W=$HOME/claude-sheaf-gbp/llm; cd "$W" || exit 1
export W PY=$W/venv/bin/python HF=$W/hf/hub TAG=bigboy MIN_FREE_MB=3000 GPU=0
A="用户 2026-12-03 约 00:50 UTC：5090 和 bigboy 都可以用；请你自动推进"
say() { echo "$(date -u +%FT%TZ) OMSG-N2-s342101 [bigboy gpu0]: $*" | tee -a runs/l8/chain.log; }
CAP=12600
[ -e runs/l8/N2_S1_ELSEWHERE ] && { say "runs/l8/N2_S1_ELSEWHERE already exists; nothing started"; exit 0; }
[ -e runs/l8/OMSG-WI-N2-s342101 ] && { say "the WI run of seed 342101 already exists; nothing started"; exit 0; }
REF=$("$PY" -I -B -c "import json; print(int(json.load(open('runs/l8/omsg_plan_bb2_n2.json'))['steps']))" 2>> runs/l8/chain.log) || REF=""
[ -z "$REF" ] && { say "no 3090 plan; nothing started"; exit 0; }
n2() { echo "--n-agents 2 --train hotpot/splits_l7/train7_N2.jsonl --val hotpot/splits_l1/val.jsonl --fresh hotpot/splits_l1/fresh.jsonl --tsend-from runs/l7/TSEND-N2-s$1 --trecv-from runs/l7/TRECV-N2-s$1 --seed $1 --b0-from runs/l1/B0-hetero-s$1 --ptr-layer $2"; }
cat > runs/l8/queue_bb0_t2.txt <<Q
136 | OMSG-TIME-N2-s342101 | 1500 | 0 | l8_msg.py | --msg wi $(n2 342101 20) --steps 40 --log-every 10 --limit-eval 32 --pre-n 0
Q
bash scripts/l8_queue.sh runs/l8/queue_bb0_t2.txt D8-98 "$A" > runs/l8/queue_bb0_t2.out 2>&1
PLAN=$("$PY" -I -B runs/stage/v3/omsg_plan.py runs/l8/OMSG-TIME-N2-s342101 "$CAP" runs/l8/omsg_plan_bb0_n2.json 2>> runs/l8/chain.log) || PLAN=""
read -r STEPS SOFT <<< "$PLAN"
if [ -z "${STEPS:-}" ] || [ -z "${SOFT:-}" ]; then say "no plan from the timing lease; seed 342101 stays on the 3090"; exit 0; fi
if [ "$STEPS" != "$REF" ]; then say "plan gives $STEPS steps, the 3090 plan $REF; seed 342101 stays on the 3090"; exit 0; fi
[ -e runs/l8/OMSG-WI-N2-s342101 ] && { say "the WI run of seed 342101 appeared meanwhile; nothing moved"; exit 0; }
echo "$(date -u +%FT%TZ) leases 127 / 128 run on GPUs 0 / 1 (appendix 18): $STEPS steps, soft stop $SOFT s, cap $CAP s" > runs/l8/N2_S1_ELSEWHERE
say "plan: $STEPS steps (= the 3090 plan), soft stop $SOFT s after the lease start (cap $CAP s); marker written"
cat > runs/l8/queue_bb0_g.txt <<Q
127 | OMSG-WI-N2-s342101 | $CAP | $SOFT | l8_msg.py | --msg wi $(n2 342101 20) --steps $STEPS --keep-preds
Q
bash scripts/l8_queue.sh runs/l8/queue_bb0_g.txt D8-98 "$A" > runs/l8/queue_bb0_g.out 2>&1
say "stage finished"
