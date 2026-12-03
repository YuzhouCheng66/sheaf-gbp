#!/usr/bin/env bash
# bigboy, written 2026-12-03 (D8-98 appendix 31): SSH, the feature extraction of both seeds on one GPU (one lease each) and the head fit
# on the CPU after each. The large model is not trained; only the head (CPU) is.
#   lease A  SSHX-N4-s342101  l8_ssh.py --job ext   ->  SSHF-N4-s342101  l8_ssh.py --job fit  (CPU, no lease, in the background)
#   lease B  SSHX-N4-s342202  l8_ssh.py --job ext   ->  SSHF-N4-s342202  l8_ssh.py --job fit
# usage: ssh_ext_stage.sh <gpu> <lease A> <lease B> <sha256 of l8_ssh.py>
# Pins l8_ssh.py (add_pin.sh, serialised by a lock). Nothing is started when a run directory exists, a checkpoint directory or data file is
# missing, or the pin fails. Every lease is launched by l8_lease.sh through l8_queue.sh (pins checked, GPU must be idle, never resumed).
set -u
W=$HOME/claude-sheaf-gbp/llm; cd "$W" || exit 1
GPU=$1; LA=$2; LB=$3; SHA=$4
export W PY=$W/venv/bin/python HF=$W/hf/hub TAG=bigboy MIN_FREE_MB=3000 GPU
A="用户 2026-12-03 约 00:50 UTC：5090 和 bigboy 都可以用；请你自动推进"
say() { echo "$(date -u +%FT%TZ) SSH-ext [bigboy gpu$GPU]: $*" | tee -a runs/l8/chain.log; }
for S in 342101 342202; do
  for n in SSHX SSHF; do
    [ -e "runs/l8/$n-N4-s$S" ] && { say "runs/l8/$n-N4-s$S already exists; nothing started"; exit 0; }
  done
  for d in "runs/l1/B0-hetero-s$S" "runs/l7/TSEND-N4-s$S"; do
    [ -d "$d" ] || { say "$d missing; nothing started"; exit 0; }
  done
done
for f in hotpot/splits_l9/heads_N4.jsonl hotpot/splits_l7/train7_N4.jsonl; do
  [ -s "$f" ] || { say "$f missing; nothing started"; exit 0; }
done
flock runs/l8/addpin.lock bash runs/stage/v3/add_pin.sh l8_ssh.py "$SHA" >> runs/l8/chain.log 2>&1 || { say "l8_ssh.py could not be pinned; nothing started"; exit 0; }
k=0
for S in 342101 342202; do
  k=$((k + 1))
  L=$LA; [ "$k" = 2 ] && L=$LB
  Q=runs/l8/queue_bb${GPU}_x$k.txt
  [ -e "$Q" ] && { say "$Q already exists; stopping"; exit 0; }
  echo "$L | SSHX-N4-s$S | 3600 | 0 | l8_ssh.py | --job ext --n-agents 4 --seed $S --heads hotpot/splits_l9/heads_N4.jsonl --train hotpot/splits_l7/train7_N4.jsonl --b0-from runs/l1/B0-hetero-s$S --tsend-from runs/l7/TSEND-N4-s$S" > "$Q"
  say "lease $L queued (seed $S)"
  bash scripts/l8_queue.sh "$Q" D8-98 "$A" > "runs/l8/queue_bb${GPU}_x$k.out" 2>&1
  if [ -s "runs/l8/SSHX-N4-s$S/summary.json" ]; then
    say "fit of seed $S starts on the CPU"
    ( CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 nice -n 5 "$PY" -B scripts/l8_ssh.py --job fit --seed "$S" --feats "runs/l8/SSHX-N4-s$S" --out "runs/l8/SSHF-N4-s$S" \
        > "runs/l8/SSHF-N4-s$S.log" 2>&1; echo "$(date -u +%FT%TZ) SSH-ext: fit of seed $S exit $?: $(tail -n 1 "runs/l8/SSHF-N4-s$S.log" | cut -c1-400)" >> runs/l8/chain.log ) &
  else
    say "seed $S: no summary.json of the ext run; no fit"
  fi
done
wait
say "stage finished"
date -u +%FT%TZ > runs/l8/SSH_EXT_STAGE_DONE.txt
