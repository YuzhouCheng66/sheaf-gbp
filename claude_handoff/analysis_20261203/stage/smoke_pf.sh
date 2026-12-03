#!/usr/bin/env bash
# 2026-12-03 (D8-98 appendix 34): real-model smoke of l8_pf.py from a sandbox on an idle GPU: every configuration on a few VAL / fresh
# questions. Not a formal run (no statistics); it writes under runs/smoke_pf/ only.
# usage: smoke_pf.sh <machine: uk | ic | bb> <gpu> <seed> <limit eval> <out name> <sandbox dir with every script>
set -u
MACH=$1; GPU=$2; SEED=$3; LIM=$4; NAME=$5; BOX=$6
case "$MACH" in
  uk) W=/mnt/datasets/yuzhou-sheaf-gbp-research/claude-diag-20261021; PY=/home/yuzhou/anaconda3/envs/jax-gpu/bin/python; HF=/mnt/datasets/yuzhou-sheaf-gbp-research/hf-cache/hub ;;
  ic) B=/dev/shm/claude-l8; W=$B/work; PY=$HOME/project/nano-world-model/.venv/bin/python; HF=$B/hf/hub; export PYTHONPATH=$B/pylib ;;
  bb) W=$HOME/claude-sheaf-gbp/llm; PY=$W/venv/bin/python; HF=$W/hf/hub ;;
  *) echo "machine $MACH?"; exit 1 ;;
esac
cd "$W" || exit 1
D=runs/smoke_pf/$NAME
[ -e "$D" ] && { echo "$D exists"; exit 1; }
[ -f "$BOX/l8_pf.py" ] || { echo "$BOX/l8_pf.py missing"; exit 1; }
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")
[ "$USED" -gt 600 ] && { echo "GPU $GPU is in use ($USED MiB)"; exit 1; }
mkdir -p runs/smoke_pf
export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
"$PY" -B "$BOX/l8_pf.py" --n-agents 4 --seed "$SEED" --val hotpot/splits_l7/val_N4.jsonl --fresh hotpot/splits_l7/fresh_N4.jsonl --train hotpot/splits_l7/train7_N4.jsonl \
  --b0-from "runs/l1/B0-hetero-s$SEED" --tsend-from "runs/l7/TSEND-N4-s$SEED" --recv-from "runs/l7/RECV-N4-s$SEED" --verify-from "runs/l7/VER-N4-s$SEED" --hf-cache "$HF" --host-tag "$MACH-smoke" \
  --configs s2/g,s2/gp,par/g,par/gp,par/o --splits val,fresh --limit-eval "$LIM" --keep-preds --out "$D" > "$D.out" 2>&1
echo "pf exit $?" >> "$D.out"
