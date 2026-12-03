#!/usr/bin/env bash
# MV smoke, part 3 (64 questions, no statistics): the l8_mv.py revised after the review (runs/stage/v6) with the three views, on the same
# card and questions as part 1, compared record by record with part 1. usage: smoke_mv3.sh <gpu> <tag> <pid to wait for>
cd ~/claude-sheaf-gbp/llm || exit 1
G="$1"; TAG="$2"; WAITPID="$3"
while [ -n "$WAITPID" ] && kill -0 "$WAITPID" 2>/dev/null; do sleep 10; done
export CUDA_VISIBLE_DEVICES=$G HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
PY=venv/bin/python
V=runs/l8_views
C="--n-agents 4 --seed 342101 --val hotpot/splits_l7/val_N4.jsonl --fresh hotpot/splits_l7/fresh_N4.jsonl --b0-from runs/l1/B0-hetero-s342101 --tsend-from runs/l7/TSEND-N4-s342101 --recv-from runs/l7/RECV-N4-s342101 --verify-from runs/l7/VER-N4-s342101 --ptr-layer 16 --k-win 64 --hf-cache hf/hub --host-tag bigboy-smoke --limit-eval 64 --keep-preds --ref $V/BPTR-N4-s342101/preds_{split}_ptr_k64.json"
VIEWS="b0=$V/VER-N4-s342101/preds_{split}.json:cands,ptrn=$V/BPTR-N4-s342101/preds_{split}_ptrn_k64.json:cands,own=$V/BPTR-N4-s342101/preds_{split}_ptr_k64.json:own_cands"
date -u
sha256sum runs/stage/v6/l8_mv.py
$PY -B runs/stage/v6/l8_mv.py --out runs/smoke_mv/$TAG-views-v6 $C --views "$VIEWS"
echo "views-v6 exit $? $(date -u +%FT%TZ)"
for s in val fresh; do
  echo "== $s: v6 views vs v5 views"
  CUDA_VISIBLE_DEVICES="" $PY -B runs/stage/cmp_mv.py runs/smoke_mv/$TAG-views-v6/preds_${s}_mv_k64.json runs/smoke_mv/$TAG-views/preds_${s}_mv_k64.json
  echo "== $s: v6 views (base part) vs bptr on this card"
  CUDA_VISIBLE_DEVICES="" $PY -B runs/stage/cmp_preds.py runs/smoke_mv/$TAG-views-v6/preds_${s}_mv_k64.json runs/smoke_mv/$TAG-bptr/preds_${s}_ptr_k64.json
  ls -la runs/smoke_mv/$TAG-views-v6/preds_${s}_mv_k64.raw.json | cut -c1-120
done
echo "smoke3 done $(date -u +%FT%TZ)"
