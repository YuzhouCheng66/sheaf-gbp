#!/usr/bin/env bash
# bigboy, written 2026-12-03 (D8-98 appendix 31): SSH, the evaluation lease of one seed on one RTX 6000 Ada. Nothing is trained.
#   lease  SSH-N4-s<seed>   l8_ssh.py --job eval   VAL + fresh, configuration `ssh` (the head of runs/l8/SSHF-N4-s<seed>)
# usage: ssh_eval_stage.sh <gpu> <seed> <lease> <sha256 of l8_ssh.py> <done marker to wait for, or 0>
# Waits until the marker file exists (the queue that holds this GPU). Nothing is started when the launch gate of the fit is false, the run
# directory exists, a checkpoint directory, the head or a data file is missing, or the pinned l8_ssh.py is not the given one. The lease is
# launched by l8_lease.sh through l8_queue.sh (pins checked, GPU must be idle, 7,200 s cap, never resumed). The run itself stops with exit 4
# when the dev exact-set rate recomputed on this GPU differs from the fit by more than 1 point (appendix 31).
set -u
W=$HOME/claude-sheaf-gbp/llm; cd "$W" || exit 1
GPU=$1; SEED=$2; L=$3; SHA=$4; WAIT=$5
export W PY=$W/venv/bin/python HF=$W/hf/hub TAG=bigboy MIN_FREE_MB=3000 GPU
A="用户 2026-12-03 约 00:50 UTC：5090 和 bigboy 都可以用；请你自动推进"
say() { echo "$(date -u +%FT%TZ) SSH-eval-s$SEED [bigboy gpu$GPU]: $*" | tee -a runs/l8/chain.log; }
if [ "$WAIT" != 0 ]; then
  say "waiting for $WAIT"
  while [ ! -e "$WAIT" ]; do sleep 30; done
  sleep 20
fi
F=runs/l8/SSHF-N4-s$SEED
[ -e "runs/l8/SSH-N4-s$SEED" ] && { say "runs/l8/SSH-N4-s$SEED already exists; nothing started"; exit 0; }
[ -s "$F/summary.json" ] && [ -s "$F/head.npz" ] || { say "$F has no summary.json / head.npz; nothing started"; exit 0; }
"$PY" -B -c "import json,sys; s=json.load(open(sys.argv[1])); sys.exit(0 if s.get('job')=='ssh-fit' and s.get('launch_gate') is True and int(s['seed'])==int(sys.argv[2]) else 1)" "$F/summary.json" "$SEED" \
  || { say "the fit of seed $SEED does not pass the launch gate (or is not the fit of this seed); nothing started"; exit 0; }
for d in "runs/l1/B0-hetero-s$SEED" "runs/l7/TSEND-N4-s$SEED" "runs/l7/RECV-N4-s$SEED" "runs/l7/VER-N4-s$SEED"; do
  [ -d "$d" ] || { say "$d missing; nothing started"; exit 0; }
done
for f in hotpot/splits_l7/val_N4.jsonl hotpot/splits_l7/fresh_N4.jsonl hotpot/splits_l7/train7_N4.jsonl hotpot/splits_l9/heads_N4.jsonl; do
  [ -s "$f" ] || { say "$f missing; nothing started"; exit 0; }
done
flock runs/l8/addpin.lock bash runs/stage/v3/add_pin.sh l8_ssh.py "$SHA" >> runs/l8/chain.log 2>&1 || { say "scripts/l8_ssh.py is not pinned as $SHA; nothing started"; exit 0; }
Q=runs/l8/queue_bb${GPU}_e.txt
[ -e "$Q" ] && { say "$Q already exists; nothing started"; exit 0; }
echo "$L | SSH-N4-s$SEED | 7200 | 0 | l8_ssh.py | --job eval --n-agents 4 --seed $SEED --val hotpot/splits_l7/val_N4.jsonl --fresh hotpot/splits_l7/fresh_N4.jsonl --train hotpot/splits_l7/train7_N4.jsonl --heads hotpot/splits_l9/heads_N4.jsonl --b0-from runs/l1/B0-hetero-s$SEED --tsend-from runs/l7/TSEND-N4-s$SEED --recv-from runs/l7/RECV-N4-s$SEED --verify-from runs/l7/VER-N4-s$SEED --head $F --splits val,fresh --keep-preds" > "$Q"
say "lease $L queued"
bash scripts/l8_queue.sh "$Q" D8-98 "$A" > "runs/l8/queue_bb${GPU}_e.out" 2>&1
say "stage finished"
