#!/usr/bin/env bash
# 2026-12-03 (D8-98 appendix 36): the EXPLORATORY probe LF on bigboy (dev questions of the head-training set only; nothing is trained;
# it writes under runs/probe_lf/ only). Not a lease: it refuses a GPU that is in use.
# usage: lf_probe_run.sh <gpu> <seed> <limit: 0 = all 600 dev questions> <out name> <sandbox dir with every script and lf_probe.py>
set -u
GPU=$1; SEED=$2; LIM=$3; NAME=$4; BOX=$5
W=$HOME/claude-sheaf-gbp/llm; PY=$W/venv/bin/python; HF=$W/hf/hub
cd "$W" || exit 1
D=runs/probe_lf/$NAME
[ -e "$D" ] && { echo "$D exists"; exit 1; }
[ -f "$BOX/lf_probe.py" ] && [ -f "$BOX/l8_pf.py" ] || { echo "$BOX is not a sandbox with lf_probe.py"; exit 1; }
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")
[ "$USED" -gt 600 ] && { echo "GPU $GPU is in use ($USED MiB)"; exit 1; }
mkdir -p runs/probe_lf
export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
"$PY" -B "$BOX/lf_probe.py" --heads hotpot/splits_l9/heads_N4.jsonl --dev-n 600 --cond-ctx 1100 --limit "$LIM" --out "$D" --scripts "$BOX" -- \
  --n-agents 4 --seed "$SEED" --train hotpot/splits_l7/train7_N4.jsonl --b0-from "runs/l1/B0-hetero-s$SEED" --tsend-from "runs/l7/TSEND-N4-s$SEED" \
  --recv-from "runs/l7/RECV-N4-s$SEED" --verify-from "runs/l7/VER-N4-s$SEED" --hf-cache "$HF" --host-tag bigboy-probe > "$D.out" 2>&1
echo "lf exit $?" >> "$D.out"
