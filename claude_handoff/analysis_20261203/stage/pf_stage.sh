#!/usr/bin/env bash
# written 2026-12-03 (D8-98 appendix 34): PF leases of one seed on one GPU of one machine, one after another. Nothing is trained.
#   kind P  par/gp          VAL + fresh   (the primary configuration)
#   kind A  s2/g, par/g     VAL           (the in-batch baseline = BSP's s2t/g on another code path; the content alone)
#   kind B  s2/gp, par/o    VAL           (the pairwise factor under the 2-sentence content; the oracle-gated paragraph)
# usage: pf_stage.sh <machine: uk | ic | bb> <gpu> <seed> <queue tag> <wait: a file to wait for, or 0> <sha256 of l8_pf.py> <lease>:<kind> [...]
# Waits until the file exists, then pins l8_ceil.py, l8_bsp.py, l8_ssh.py (the versions pinned on bigboy) and l8_pf.py (add_pin.sh under
# a lock; a file already pinned with the same sha256 is left alone). Nothing is started when a run directory or the queue file exists, a
# checkpoint directory or data file is missing, or a pin fails. Every lease is launched by l8_lease.sh through l8_queue.sh (pins checked,
# GPU must be idle, never resumed).
set -u
MACH=$1; GPU=$2; SEED=$3; QT=$4; WAIT=$5; SHA=$6; shift 6
case "$MACH" in
  uk) W=/mnt/datasets/yuzhou-sheaf-gbp-research/claude-diag-20261021
      export PY=/home/yuzhou/anaconda3/envs/jax-gpu/bin/python HF=/mnt/datasets/yuzhou-sheaf-gbp-research/hf-cache/hub TAG=uk-linux RUNS_SUB=l8
      A="用户 2026-12-03 约 00:50 UTC：5090 和 bigboy 都可以用；随后：两块 5090 分别训练用，请你自动推进"; CAP=7150 ;;
  ic) B=/dev/shm/claude-l8; W=$B/work
      export PY=$HOME/project/nano-world-model/.venv/bin/python HF=$B/hf/hub PYTHONPATH=$B/pylib TAG=ic RUNS_SUB=l8 MIN_FREE_MB=400 RUN_MIN_FREE_MB=250
      A="用户 2026-12-03 约 00:50 UTC：5090 和 bigboy 都可以用；随后：两块 5090 分别训练用（ssh uk-linux、ssh ic），请你自动推进"; CAP=7150 ;;
  bb) W=$HOME/claude-sheaf-gbp/llm
      export PY=$W/venv/bin/python HF=$W/hf/hub TAG=bigboy MIN_FREE_MB=3000
      A="用户 2026-12-03 约 00:50 UTC：5090 和 bigboy 都可以用；请你自动推进"; CAP=7200 ;;
  *) echo "machine $MACH?"; exit 1 ;;
esac
cd "$W" || exit 1
export W GPU
say() { echo "$(date -u +%FT%TZ) PF-s$SEED [$MACH gpu$GPU]: $*" | tee -a runs/l8/chain.log; }
[ $# -ge 1 ] || { say "no leases given"; exit 1; }
if [ "$WAIT" != 0 ]; then
  say "waiting for $WAIT"
  while [ ! -e "$WAIT" ]; do sleep 30; done
  sleep 20
fi
Q=runs/l8/queue_${MACH}${GPU}_pf_$QT.txt
[ -e "$Q" ] && { say "$Q already exists; nothing started"; exit 0; }
LINES=""
for item in "$@"; do
  L=${item%%:*}; K=${item##*:}
  case "$K" in
    P) NAME=PF-pargp-s$SEED; CF="--configs par/gp --splits val,fresh" ;;
    A) NAME=PF-fA-s$SEED; CF="--configs s2/g,par/g --splits val" ;;
    B) NAME=PF-fB-s$SEED; CF="--configs s2/gp,par/o --splits val" ;;
    *) say "kind $K?"; exit 1 ;;
  esac
  [ -e "runs/l8/$NAME" ] && { say "runs/l8/$NAME already exists; nothing started"; exit 0; }
  [ -e "runs/l8/lease_end_$L.json" ] && { say "lease $L was already used; nothing started"; exit 0; }
  LINES="$LINES$L | $NAME | $CAP | 0 | l8_pf.py | __D__ $CF
"
done
for d in "runs/l1/B0-hetero-s$SEED" "runs/l7/TSEND-N4-s$SEED" "runs/l7/RECV-N4-s$SEED" "runs/l7/VER-N4-s$SEED"; do
  [ -d "$d" ] || { say "$d missing; nothing started"; exit 0; }
done
for f in hotpot/splits_l7/val_N4.jsonl hotpot/splits_l7/fresh_N4.jsonl hotpot/splits_l7/train7_N4.jsonl; do
  [ -s "$f" ] || { say "$f missing; nothing started"; exit 0; }
done
for pin in "l8_ceil.py 14767d807bdeec90d58b1be420b059f7224e16658da71e41d104b29f288838f8" "l8_bsp.py 7c8a092935875d02fa696a7950a369b1524536fa4df059ef16c3c0078a9f8248" \
           "l8_ssh.py b04a60b21843392398ab627731337f5fb01dc267580d0c9557a0e2b0beddec03" "l8_pf.py $SHA"; do
  set -- $pin
  flock runs/l8/addpin.lock bash runs/stage/v3/add_pin.sh "$1" "$2" >> runs/l8/chain.log 2>&1 || { say "$1 could not be pinned; nothing started"; exit 0; }
done
D="--n-agents 4 --seed $SEED --val hotpot/splits_l7/val_N4.jsonl --fresh hotpot/splits_l7/fresh_N4.jsonl --train hotpot/splits_l7/train7_N4.jsonl --b0-from runs/l1/B0-hetero-s$SEED --tsend-from runs/l7/TSEND-N4-s$SEED --recv-from runs/l7/RECV-N4-s$SEED --verify-from runs/l7/VER-N4-s$SEED --keep-preds"
printf '%s' "$LINES" | sed "s|__D__|$D|" > "$Q"
say "queued: $(cut -d'|' -f1,2 "$Q" | tr '\n' ';')"
bash scripts/l8_queue.sh "$Q" D8-98 "$A" > "${Q%.txt}.out" 2>&1
say "stage $QT finished"
date -u +%FT%TZ > "runs/l8/PF_STAGE_DONE_${MACH}${GPU}_$QT.txt"
