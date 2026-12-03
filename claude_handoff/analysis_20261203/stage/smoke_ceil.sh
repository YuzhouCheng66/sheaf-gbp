#!/usr/bin/env bash
# CEIL smoke (D8-98 appendix 24): 64 questions per split, no statistics; staged code runs/stage/<v>; usage: smoke_ceil.sh <gpu> <seed> [<v>]
set -u
W=$HOME/claude-sheaf-gbp/llm; cd "$W" || exit 1
PY=$W/venv/bin/python; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=$1
S=$2; V=${3:-v7}; D=hotpot/splits_l7
mkdir -p runs/smoke_ceil
echo "start $(date -u +%FT%TZ) gpu $1: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader -i $1)"
sha256sum runs/stage/$V/l8_ceil.py
$PY -B runs/stage/$V/l8_ceil.py --job read --seed $S --n-agents 4 --val $D/val_N4.jsonl --fresh $D/fresh_N4.jsonl --reader-from runs/l1/B4q-hetero-s$S --limit-eval 64 --out runs/smoke_ceil/read-s$S-$V --hf-cache $W/hf/hub --host-tag bigboy-smoke
echo "read exit $? $(date -u +%FT%TZ)"
$PY -B runs/stage/$V/l8_ceil.py --job orw --seed $S --n-agents 4 --val $D/val_N4.jsonl --fresh $D/fresh_N4.jsonl --b0-from runs/l1/B0-hetero-s$S --recv-from runs/l7/RECV-N4-s$S --verify-from runs/l7/VER-N4-s$S --keep-preds --limit-eval 64 --out runs/smoke_ceil/orw-s$S-$V --hf-cache $W/hf/hub --host-tag bigboy-smoke
echo "orw exit $? $(date -u +%FT%TZ)"
