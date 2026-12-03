#!/usr/bin/env bash
# bigboy, written 2026-12-03 (D8-98 appendices 24 and 25): the CEIL leases of one seed on one RTX 6000 Ada, one after another:
#   read (the centralized reader B4q on 5 document sets), orw/tsup and orw/gold (B-PTR with oracle windows). Nothing is trained.
# usage: ceil_stage.sh <gpu> <seed> <lease read> <lease tsup> <lease gold> <sha256 of l8_ceil.py>
# Pins l8_ceil.py first (add_pin.sh, serialised by a lock; the second caller finds it pinned). Nothing is started when a run directory
# exists, a checkpoint directory is missing, or the pin fails.
set -u
W=$HOME/claude-sheaf-gbp/llm; cd "$W" || exit 1
GPU=$1; SEED=$2; L1=$3; L2=$4; L3=$5; SHA=$6
export W PY=$W/venv/bin/python HF=$W/hf/hub TAG=bigboy MIN_FREE_MB=3000 GPU
A="用户 2026-12-03 约 00:50 UTC：5090 和 bigboy 都可以用；请你自动推进"
say() { echo "$(date -u +%FT%TZ) CEIL-s$SEED [bigboy gpu$GPU]: $*" | tee -a runs/l8/chain.log; }
for n in READ ORW-tsup ORW-gold; do
  [ -e "runs/l8/CEIL-$n-s$SEED" ] && { say "runs/l8/CEIL-$n-s$SEED already exists; nothing started"; exit 0; }
done
for d in "runs/l1/B0-hetero-s$SEED" "runs/l1/B4q-hetero-s$SEED" "runs/l7/RECV-N4-s$SEED" "runs/l7/VER-N4-s$SEED"; do
  [ -d "$d" ] || { say "$d missing; nothing started"; exit 0; }
done
flock runs/l8/addpin.lock bash runs/stage/v3/add_pin.sh l8_ceil.py "$SHA" >> runs/l8/chain.log 2>&1 || { say "l8_ceil.py could not be pinned; nothing started"; exit 0; }
D="--n-agents 4 --seed $SEED --val hotpot/splits_l7/val_N4.jsonl --fresh hotpot/splits_l7/fresh_N4.jsonl"
O="--b0-from runs/l1/B0-hetero-s$SEED --recv-from runs/l7/RECV-N4-s$SEED --verify-from runs/l7/VER-N4-s$SEED --keep-preds"
Q=runs/l8/queue_bb${GPU}_c.txt
cat > "$Q" <<EOF
$L1 | CEIL-READ-s$SEED | 3600 | 0 | l8_ceil.py | --job read $D --reader-from runs/l1/B4q-hetero-s$SEED
$L2 | CEIL-ORW-tsup-s$SEED | 7200 | 0 | l8_ceil.py | --job orw --kinds tsup $D $O
$L3 | CEIL-ORW-gold-s$SEED | 7200 | 0 | l8_ceil.py | --job orw --kinds gold $D $O
EOF
say "leases $L1 $L2 $L3 queued"
bash scripts/l8_queue.sh "$Q" D8-98 "$A" > "runs/l8/queue_bb${GPU}_c.out" 2>&1
say "stage finished"
