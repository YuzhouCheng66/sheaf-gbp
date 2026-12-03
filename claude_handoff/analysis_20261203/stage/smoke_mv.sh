#!/usr/bin/env bash
# MV smoke (D8-98 appendix 20; 64 questions, no statistics): l8_mv.py from runs/stage/v5 next to copies of the pinned scripts.
# N=4, seed 342101. usage: smoke_mv.sh <gpu> <tag>   (the GPU is shared with a running lease in its training phase; nothing waits for it)
cd ~/claude-sheaf-gbp/llm || exit 1
G="$1"; TAG="$2"
export CUDA_VISIBLE_DEVICES=$G HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
PY=venv/bin/python
V=runs/l8_views
C="--n-agents 4 --seed 342101 --val hotpot/splits_l7/val_N4.jsonl --fresh hotpot/splits_l7/fresh_N4.jsonl --b0-from runs/l1/B0-hetero-s342101 --tsend-from runs/l7/TSEND-N4-s342101 --recv-from runs/l7/RECV-N4-s342101 --verify-from runs/l7/VER-N4-s342101 --ptr-layer 16 --k-win 64 --hf-cache hf/hub --host-tag bigboy-smoke --limit-eval 64 --keep-preds --ref $V/BPTR-N4-s342101/preds_{split}_ptr_k64.json"
VIEWS="b0=$V/VER-N4-s342101/preds_{split}.json:cands,ptrn=$V/BPTR-N4-s342101/preds_{split}_ptrn_k64.json:cands,own=$V/BPTR-N4-s342101/preds_{split}_ptr_k64.json:own_cands"
date -u
$PY -B runs/stage/v5/l8_mv.py --out runs/smoke_mv/$TAG-noviews $C
echo "noviews exit $? $(date -u +%FT%TZ)"
$PY -B runs/stage/v5/l8_mv.py --out runs/smoke_mv/$TAG-views $C --views "$VIEWS"
echo "views exit $? $(date -u +%FT%TZ)"
