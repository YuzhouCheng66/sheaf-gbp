#!/usr/bin/env bash
# bigboy GPU 1 (RTX 6000 Ada), written 2026-12-03 (D8-98 appendices 20 and 21): lease 138 MV-N4-s342202 (zero training:
# B-PTR ptr/k64 round 1, candidate union extended by the saved answers of the views b0 / ptrn / own, the D8-97 verifier scores all of it).
# Run by a follower once the OMSG N=2 queue of this GPU is over. Pins l8_mv.py first (add_pin.sh, serialised by a lock; the second caller
# finds it pinned). Nothing is started when the run directory exists, a view file is missing, or the pin fails.
set -u
W=$HOME/claude-sheaf-gbp/llm; cd "$W" || exit 1
export W PY=$W/venv/bin/python HF=$W/hf/hub TAG=bigboy MIN_FREE_MB=3000 GPU=1
A="用户 2026-12-03 约 00:50 UTC：5090 和 bigboy 都可以用；请你自动推进"
LEASE=138; SEED=342202; SHA=e271b0a578a0032db11dc54b4b20a78597190c200879c962308fb90ebd171095; CAP=12600
say() { echo "$(date -u +%FT%TZ) MV-N4-s$SEED [bigboy gpu$GPU]: $*" | tee -a runs/l8/chain.log; }
[ -e "runs/l8/MV-N4-s$SEED" ] && { say "the run directory already exists; nothing started"; exit 0; }
V=runs/l8_views
for s in val fresh; do
  for f in "$V/VER-N4-s$SEED/preds_$s.json" "$V/BPTR-N4-s$SEED/preds_${s}_ptrn_k64.json" "$V/BPTR-N4-s$SEED/preds_${s}_ptr_k64.json"; do
    [ -s "$f" ] || { say "view file $f missing; lease $LEASE NOT started"; exit 0; }
  done
done
for d in "runs/l1/B0-hetero-s$SEED" "runs/l7/TSEND-N4-s$SEED" "runs/l7/RECV-N4-s$SEED" "runs/l7/VER-N4-s$SEED"; do
  [ -d "$d" ] || { say "$d missing; lease $LEASE NOT started"; exit 0; }
done
flock runs/l8/addpin.lock bash runs/stage/v3/add_pin.sh l8_mv.py "$SHA" >> runs/l8/chain.log 2>&1 || { say "l8_mv.py could not be pinned; lease $LEASE NOT started"; exit 0; }
VIEWS="b0=$V/VER-N4-s$SEED/preds_{split}.json:cands,ptrn=$V/BPTR-N4-s$SEED/preds_{split}_ptrn_k64.json:cands,own=$V/BPTR-N4-s$SEED/preds_{split}_ptr_k64.json:own_cands"
cat > runs/l8/queue_bb1_m.txt <<Q
$LEASE | MV-N4-s$SEED | $CAP | 0 | l8_mv.py | --n-agents 4 --seed $SEED --val hotpot/splits_l7/val_N4.jsonl --fresh hotpot/splits_l7/fresh_N4.jsonl --b0-from runs/l1/B0-hetero-s$SEED --tsend-from runs/l7/TSEND-N4-s$SEED --recv-from runs/l7/RECV-N4-s$SEED --verify-from runs/l7/VER-N4-s$SEED --ptr-layer 16 --k-win 64 --keep-preds --views $VIEWS --ref $V/BPTR-N4-s$SEED/preds_{split}_ptr_k64.json
Q
say "lease $LEASE queued (cap $CAP s)"
bash scripts/l8_queue.sh runs/l8/queue_bb1_m.txt D8-98 "$A" > runs/l8/queue_bb1_m.out 2>&1
say "stage finished"
