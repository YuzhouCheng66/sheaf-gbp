#!/usr/bin/env bash
# bigboy, written 2026-12-03 (D8-98 appendices 29 and 30): the BSP leases of one seed on one RTX 6000 Ada, one after another. Nothing is trained.
#   1  s2t/g            VAL + fresh   (the primary configuration)
#   2  w64/a, s2t/o     VAL           (diagnostic A: the anchor and the oracle-gated sentence pointer)
#   3  s2t/a            VAL + fresh
#   4  w64/o, s2t/n     VAL           (diagnostic B)
# usage: bsp_stage.sh <gpu> <seed> <lease 1> <lease 2> <lease 3> <lease 4> <sha256 of l8_bsp.py> <lease to wait for, or 0>
# Waits until runs/l8/lease_end_<wait>.json exists (the queue that holds this GPU), then pins l8_bsp.py (add_pin.sh, serialised by a lock;
# the second caller finds it pinned). Nothing is started when a run directory exists, a checkpoint directory or data file is missing, or
# the pin fails. Every lease is launched by l8_lease.sh through l8_queue.sh (pins checked, GPU must be idle, 7,200 s cap, never resumed).
set -u
W=$HOME/claude-sheaf-gbp/llm; cd "$W" || exit 1
GPU=$1; SEED=$2; L1=$3; L2=$4; L3=$5; L4=$6; SHA=$7; WAIT=$8
export W PY=$W/venv/bin/python HF=$W/hf/hub TAG=bigboy MIN_FREE_MB=3000 GPU
A="用户 2026-12-03 约 00:50 UTC：5090 和 bigboy 都可以用；请你自动推进"
say() { echo "$(date -u +%FT%TZ) BSP-s$SEED [bigboy gpu$GPU]: $*" | tee -a runs/l8/chain.log; }
if [ "$WAIT" != 0 ]; then
  say "waiting for lease $WAIT to end"
  while [ ! -e "runs/l8/lease_end_$WAIT.json" ]; do sleep 30; done
  sleep 20
fi
for n in s2tg dA s2ta dB; do
  [ -e "runs/l8/BSP-$n-s$SEED" ] && { say "runs/l8/BSP-$n-s$SEED already exists; nothing started"; exit 0; }
done
for d in "runs/l1/B0-hetero-s$SEED" "runs/l7/TSEND-N4-s$SEED" "runs/l7/RECV-N4-s$SEED" "runs/l7/VER-N4-s$SEED"; do
  [ -d "$d" ] || { say "$d missing; nothing started"; exit 0; }
done
for f in hotpot/splits_l7/val_N4.jsonl hotpot/splits_l7/fresh_N4.jsonl hotpot/splits_l7/train7_N4.jsonl; do
  [ -s "$f" ] || { say "$f missing; nothing started"; exit 0; }
done
flock runs/l8/addpin.lock bash runs/stage/v3/add_pin.sh l8_bsp.py "$SHA" >> runs/l8/chain.log 2>&1 || { say "l8_bsp.py could not be pinned; nothing started"; exit 0; }
D="--n-agents 4 --seed $SEED --val hotpot/splits_l7/val_N4.jsonl --fresh hotpot/splits_l7/fresh_N4.jsonl --train hotpot/splits_l7/train7_N4.jsonl"
O="--b0-from runs/l1/B0-hetero-s$SEED --tsend-from runs/l7/TSEND-N4-s$SEED --recv-from runs/l7/RECV-N4-s$SEED --verify-from runs/l7/VER-N4-s$SEED --keep-preds"
Q=runs/l8/queue_bb${GPU}_s.txt
[ -e "$Q" ] && { say "$Q already exists; nothing started"; exit 0; }
cat > "$Q" <<EOF
$L1 | BSP-s2tg-s$SEED | 7200 | 0 | l8_bsp.py | $D $O --configs s2t/g --splits val,fresh
$L2 | BSP-dA-s$SEED | 7200 | 0 | l8_bsp.py | $D $O --configs w64/a,s2t/o --splits val
$L3 | BSP-s2ta-s$SEED | 7200 | 0 | l8_bsp.py | $D $O --configs s2t/a --splits val,fresh
$L4 | BSP-dB-s$SEED | 7200 | 0 | l8_bsp.py | $D $O --configs w64/o,s2t/n --splits val
EOF
say "leases $L1 $L2 $L3 $L4 queued"
bash scripts/l8_queue.sh "$Q" D8-98 "$A" > "runs/l8/queue_bb${GPU}_s.out" 2>&1
say "stage finished"
