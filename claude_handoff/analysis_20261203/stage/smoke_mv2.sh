#!/usr/bin/env bash
# MV smoke, part 2 (64 questions, no statistics): the pinned l8_bptr.py on the same card and the same questions, so that the base part of l8_mv.py
# can be compared with it on equal hardware. usage: smoke_mv2.sh <gpu> <tag> <pid to wait for>
cd ~/claude-sheaf-gbp/llm || exit 1
G="$1"; TAG="$2"; WAITPID="$3"
while [ -n "$WAITPID" ] && kill -0 "$WAITPID" 2>/dev/null; do sleep 10; done
export CUDA_VISIBLE_DEVICES=$G HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
PY=venv/bin/python
V=runs/l8_views
C="--n-agents 4 --seed 342101 --val hotpot/splits_l7/val_N4.jsonl --fresh hotpot/splits_l7/fresh_N4.jsonl --b0-from runs/l1/B0-hetero-s342101 --tsend-from runs/l7/TSEND-N4-s342101 --recv-from runs/l7/RECV-N4-s342101 --verify-from runs/l7/VER-N4-s342101 --ptr-layer 16 --hf-cache hf/hub --host-tag bigboy-smoke --limit-eval 64 --keep-preds"
date -u
$PY -B runs/stage/v5/l8_bptr.py --out runs/smoke_mv/$TAG-bptr $C --configs ptr/64
echo "bptr exit $? $(date -u +%FT%TZ)"
for s in val fresh; do
  echo "== $s: mv-noviews vs bptr on this card"
  CUDA_VISIBLE_DEVICES="" $PY -B runs/stage/cmp_preds.py runs/smoke_mv/$TAG-noviews/preds_${s}_mv_k64.json runs/smoke_mv/$TAG-bptr/preds_${s}_ptr_k64.json
  echo "== $s: mv-noviews vs saved B-PTR (other machine)"
  CUDA_VISIBLE_DEVICES="" $PY -B runs/stage/cmp_preds.py runs/smoke_mv/$TAG-noviews/preds_${s}_mv_k64.json $V/BPTR-N4-s342101/preds_${s}_ptr_k64.json
  echo "== $s: mv-views (base part) vs bptr on this card"
  CUDA_VISIBLE_DEVICES="" $PY -B runs/stage/cmp_preds.py runs/smoke_mv/$TAG-views/preds_${s}_mv_k64.json runs/smoke_mv/$TAG-bptr/preds_${s}_ptr_k64.json
done
echo "smoke2 done $(date -u +%FT%TZ)"
