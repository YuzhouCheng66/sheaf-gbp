#!/usr/bin/env bash
# 2026-12-03 (D8-98 appendix 38 / 39): real-model smoke of l8_pa.py from a sandbox on an idle GPU. Not a formal run (no statistics); it
# writes under runs/smoke_pa/<name>/ only.
#   M   the hyper-parameters of the formal recv / ver jobs against the D8-97 checkpoints (--match-from; CPU, no model)
#   E0  eval, the D8-97 reader: par/a, par/k2, par/o on a few VAL questions
#   R   recv on par/a, a few steps (does it move? s/step)      G  gen on the first rows      V  ver, a few steps
#   E1  eval with R / V: par/a, par/n
#   RK  recv on the D8-97 windows (arm RK), a few steps
# usage: smoke_pa.sh <machine: uk | ic | bb> <gpu> <seed> <limit eval> <recv steps> <out name> <sandbox dir with every script>
set -u
MACH=$1; GPU=$2; SEED=$3; LIM=$4; STEPS=$5; NAME=$6; BOX=$7
case "$MACH" in
  uk) W=/mnt/datasets/yuzhou-sheaf-gbp-research/claude-diag-20261021; PY=/home/yuzhou/anaconda3/envs/jax-gpu/bin/python; HF=/mnt/datasets/yuzhou-sheaf-gbp-research/hf-cache/hub ;;
  ic) B=/dev/shm/claude-l8; W=$B/work; PY=$HOME/project/nano-world-model/.venv/bin/python; HF=$B/hf/hub; export PYTHONPATH=$B/pylib ;;
  bb) W=$HOME/claude-sheaf-gbp/llm; PY=$W/venv/bin/python; HF=$W/hf/hub ;;
  *) echo "machine $MACH?"; exit 1 ;;
esac
cd "$W" || exit 1
D=runs/smoke_pa/$NAME
[ -e "$D" ] && { echo "$D exists"; exit 1; }
[ -f "$BOX/l8_pa.py" ] || { echo "$BOX/l8_pa.py missing"; exit 1; }
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")
[ "$USED" -gt 600 ] && { echo "GPU $GPU is in use ($USED MiB)"; exit 1; }
mkdir -p "$D"
export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
DATA="--n-agents 4 --seed $SEED --val hotpot/splits_l7/val_N4.jsonl --fresh hotpot/splits_l7/fresh_N4.jsonl --b0-from runs/l1/B0-hetero-s$SEED --hf-cache $HF --host-tag $MACH-smoke"
TR="--train hotpot/splits_l7/train7_N4.jsonl"
TS="--tsend-from runs/l7/TSEND-N4-s$SEED"
OLD="--recv-from runs/l7/RECV-N4-s$SEED --verify-from runs/l7/VER-N4-s$SEED"
run() { tag=$1; shift; "$PY" -B "$BOX/l8_pa.py" "$@" > "$D/$tag.out" 2>&1; echo "$tag exit $?" | tee -a "$D/exits.txt"; }
CUDA_VISIBLE_DEVICES= "$PY" -B - "$BOX" "$SEED" > "$D/M.out" 2>&1 <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import l8_pa as PA
seed = sys.argv[2]
a = PA.build_parser().parse_args(['--steps', '2500', '--batch', '4'])
print('recv', PA.check_match(a, 'recv', f'runs/l7/RECV-N4-s{seed}')['sha256'][:12])
a = PA.build_parser().parse_args(['--steps', '0', '--batch', '16'])
print('ver', PA.check_match(a, 'ver', f'runs/l7/VER-N4-s{seed}')['sha256'][:12])
PY
echo "M exit $?" | tee -a "$D/exits.txt"
run E0 --job eval $DATA $TS $OLD --configs par/a,par/k2,par/o --splits val --limit-eval "$LIM" --keep-preds --out "$D/E0"
run R --job recv $DATA $TR $TS --msg par/a --steps "$STEPS" --batch 4 --val-n "$LIM" --out "$D/R"
run G --job gen $DATA $TR $TS --msg par/a --recv-from "$D/R" --row-from 0 --row-to 64 --out "$D/G"
run V --job ver $DATA $TR $TS --msg par/a --recv-from "$D/R" --cands-from "$D/G/cands_train.json" --steps 20 --batch 16 --out "$D/V"
run E1 --job eval $DATA $TS --recv-from "$D/R" --verify-from "$D/V" --configs par/a,par/n --splits val --limit-eval "$LIM" --keep-preds --out "$D/E1"
run RK --job recv $DATA $TR --msg k32 --steps "$STEPS" --batch 4 --val-n "$LIM" --out "$D/RK"
date -u +%FT%TZ > "$D/DONE.txt"
