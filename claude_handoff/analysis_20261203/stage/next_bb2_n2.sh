#!/usr/bin/env bash
# bigboy GPU 2 (RTX 3090), written 2026-12-03 (D8-98 appendices 10 and 15): OMSG at N=2, both arms of both seeds on this one GPU.
#   pins      : l8_ptr.py and l8_onset.py -> the versions pinned for OMSG on the two 5090s; l8_msg.py added
#   queue_bb2_t: lease 135 OMSG-TIME-N2-s342202 (arm wi, 40 steps, 32 questions: timing of this GPU, no statistics)
#   plan      : omsg_plan.py picks the steps of all four runs by the rule of appendices 10 / 11 (cap 12,600 s) -> runs/l8/omsg_plan_bb2_n2.json
#   queue_bb2_e: leases 129 OMSG-WI-N2-s342202, 130 OMSG-W-N2-s342202 (pointer layer 16)
#   queue_bb2_f: leases 127 OMSG-WI-N2-s342101, 128 OMSG-W-N2-s342101 (pointer layer 20); skipped when runs/l8/N2_S1_ELSEWHERE exists
set -u
W=$HOME/claude-sheaf-gbp/llm; cd "$W" || exit 1
export W PY=$W/venv/bin/python HF=$W/hf/hub TAG=bigboy MIN_FREE_MB=3000 GPU=2
A="用户 2026-12-03 约 00:50 UTC：5090 和 bigboy 都可以用；请你自动推进"
say() { echo "$(date -u +%FT%TZ) OMSG-N2 [bigboy gpu2]: $*" | tee -a runs/l8/chain.log; }
CAP=12600
bash runs/stage/v2/swap_pins.sh l8_ptr.py 388345248a4e8eeef287e3cb9f02418b0749043dffde56c73b814bdbe7644426 || { say "l8_ptr.py not swapped; nothing started"; exit 1; }
bash runs/stage/v2/swap_pins.sh l8_onset.py 6635d3da470e7d7e5fb5f2c8c93eac8f888cd8821c130b5c4cb28cc180fa7920 || { say "l8_onset.py not swapped; nothing started"; exit 1; }
bash runs/stage/v3/add_pin.sh l8_msg.py bf8bdd4f0a809118a85708de62e66fdce548fe8f1d90c1229be9778178b646fa || { say "l8_msg.py not installed; nothing started"; exit 1; }
n2() { echo "--n-agents 2 --train hotpot/splits_l7/train7_N2.jsonl --val hotpot/splits_l1/val.jsonl --fresh hotpot/splits_l1/fresh.jsonl --tsend-from runs/l7/TSEND-N2-s$1 --trecv-from runs/l7/TRECV-N2-s$1 --seed $1 --b0-from runs/l1/B0-hetero-s$1 --ptr-layer $2"; }
cat > runs/l8/queue_bb2_t.txt <<Q
135 | OMSG-TIME-N2-s342202 | 1500 | 0 | l8_msg.py | --msg wi $(n2 342202 16) --steps 40 --log-every 10 --limit-eval 32 --pre-n 0
Q
bash scripts/l8_queue.sh runs/l8/queue_bb2_t.txt D8-98 "$A" > runs/l8/queue_bb2_t.out 2>&1
PLAN=$("$PY" -I -B runs/stage/v3/omsg_plan.py runs/l8/OMSG-TIME-N2-s342202 "$CAP" runs/l8/omsg_plan_bb2_n2.json 2>> runs/l8/chain.log) || PLAN=""
read -r STEPS SOFT <<< "$PLAN"
if [ -z "${STEPS:-}" ] || [ -z "${SOFT:-}" ]; then say "no plan from the timing lease; leases 127 - 130 NOT started"; exit 0; fi
say "plan: $STEPS steps for both arms of both seeds, soft stop $SOFT s after the lease start (cap $CAP s)"
cat > runs/l8/queue_bb2_e.txt <<Q
129 | OMSG-WI-N2-s342202 | $CAP | $SOFT | l8_msg.py | --msg wi $(n2 342202 16) --steps $STEPS --keep-preds
130 | OMSG-W-N2-s342202 | $CAP | $SOFT | l8_msg.py | --msg w $(n2 342202 16) --steps $STEPS --keep-preds
Q
bash scripts/l8_queue.sh runs/l8/queue_bb2_e.txt D8-98 "$A" > runs/l8/queue_bb2_e.out 2>&1
if [ -e runs/l8/N2_S1_ELSEWHERE ]; then say "runs/l8/N2_S1_ELSEWHERE exists: leases 127 / 128 are not started here"; exit 0; fi
cat > runs/l8/queue_bb2_f.txt <<Q
127 | OMSG-WI-N2-s342101 | $CAP | $SOFT | l8_msg.py | --msg wi $(n2 342101 20) --steps $STEPS --keep-preds
128 | OMSG-W-N2-s342101 | $CAP | $SOFT | l8_msg.py | --msg w $(n2 342101 20) --steps $STEPS --keep-preds
Q
bash scripts/l8_queue.sh runs/l8/queue_bb2_f.txt D8-98 "$A" > runs/l8/queue_bb2_f.out 2>&1
say "stage finished"
