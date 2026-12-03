#!/usr/bin/env bash
# bigboy, 2026-12-03 (D8-98 appendix 31): real-model smoke of l8_ssh.py from a sandbox on an idle GPU: ext -> fit -> eval on a few rows.
# Not a formal run: the head is fitted on a handful of questions and the evaluation reads a handful of VAL questions.
# usage: smoke_ssh.sh <gpu> <seed> <limit heads> <fit n> <dev n> <limit eval> <out name> <sandbox dir>
set -u
W=$HOME/claude-sheaf-gbp/llm; cd "$W" || exit 1
GPU=$1; SEED=$2; LH=$3; FITN=$4; DEVN=$5; LIM=$6; NAME=$7; BOX=$8
D=runs/smoke_ssh/$NAME
[ -e "$D" ] && { echo "$D exists"; exit 1; }
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")
[ "$USED" -gt 500 ] && { echo "GPU $GPU is in use ($USED MiB)"; exit 1; }
mkdir -p "$D"
export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
COMMON="--n-agents 4 --seed $SEED --heads hotpot/splits_l9/heads_N4.jsonl --train hotpot/splits_l7/train7_N4.jsonl --limit-heads $LH --b0-from runs/l1/B0-hetero-s$SEED --tsend-from runs/l7/TSEND-N4-s$SEED --hf-cache hf/hub --host-tag bigboy-smoke"
{
  venv/bin/python -B "$BOX/l8_ssh.py" --job ext $COMMON --out "$D/ext"; echo "ext exit $?"
  CUDA_VISIBLE_DEVICES= venv/bin/python -B "$BOX/l8_ssh.py" --job fit --seed "$SEED" --feats "$D/ext" --fit-n "$FITN" --dev-n "$DEVN" --out "$D/fit"; echo "fit exit $?"
  venv/bin/python -B "$BOX/l8_ssh.py" --job eval $COMMON --val hotpot/splits_l7/val_N4.jsonl --fresh hotpot/splits_l7/fresh_N4.jsonl --recv-from "runs/l7/RECV-N4-s$SEED" --verify-from "runs/l7/VER-N4-s$SEED" \
    --head "$D/fit" --splits val --limit-eval "$LIM" --keep-preds --out "$D/eval"; echo "eval exit $?"
} > "$D.out" 2>&1
