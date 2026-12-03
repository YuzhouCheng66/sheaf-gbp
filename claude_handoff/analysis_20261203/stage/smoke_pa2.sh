#!/usr/bin/env bash
# 2026-12-03 (D8-98 appendix 38 / 39, after the review): real-model smoke of the final l8_pa.py from a sandbox on an idle GPU. Not a
# formal run (no statistics, --smoke); it writes under runs/smoke_pa/<name>/ only.
#   M   the arguments of the formal recv / ver jobs against the D8-97 checkpoints (--match-from), and the D8-97 reader / verifier pair
#       (CPU, no model)
#   E0  eval, the D8-97 reader and verifier (arm Z): par/a, par/k2 on a few VAL questions
#   R   recv on par/a, <recv steps> steps (>= 60: the watch looks at step 50)     G  gen on the first 64 rows
#   V   ver, <ver steps> steps (>= 60)                                           E1 eval with R / V: par/a, par/n
#   X   the refusals on the real files: gen with other messages than the reader's, ver without all rows, eval with a verifier of
#       another reader, a formal recv without --match-from, gen from the D8-97 reader (each must exit non-zero)
# usage: smoke_pa2.sh <machine: uk | ic | bb> <gpu> <seed> <limit eval> <recv steps> <ver steps> <out name> <sandbox dir with every script>
set -u
MACH=$1; GPU=$2; SEED=$3; LIM=$4; STEPS=$5; VSTEPS=$6; NAME=$7; BOX=$8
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
sha256sum "$BOX/l8_pa.py" > "$D/sha.txt"
date -u +%FT%TZ > "$D/START.txt"
export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
TRF=hotpot/splits_l7/train7_N4.jsonl
DATA="--n-agents 4 --seed $SEED --val hotpot/splits_l7/val_N4.jsonl --fresh hotpot/splits_l7/fresh_N4.jsonl --b0-from runs/l1/B0-hetero-s$SEED --hf-cache $HF --host-tag $MACH-smoke"
TR="--train $TRF"
TS="--tsend-from runs/l7/TSEND-N4-s$SEED"
OLD="--recv-from runs/l7/RECV-N4-s$SEED --verify-from runs/l7/VER-N4-s$SEED"
run() { tag=$1; shift; "$PY" -B "$BOX/l8_pa.py" "$@" > "$D/$tag.out" 2>&1; echo "$tag exit $?" | tee -a "$D/exits.txt"; }
CUDA_VISIBLE_DEVICES= "$PY" -B - "$BOX" "$SEED" "$TRF" > "$D/M.out" 2>&1 <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import l8_pa as PA
seed, trf = sys.argv[2], sys.argv[3]
common = ['--seed', seed, '--n-agents', '4', '--train', trf]
a = PA.build_parser().parse_args(['--steps', '2500', '--batch', '4'] + common)
m = PA.check_match(a, 'recv', f'runs/l7/RECV-N4-s{seed}')
print('recv', m['sha256'][:12], m['steps_planned'])
a = PA.build_parser().parse_args(['--steps', '0', '--batch', '16'] + common)
m = PA.check_match(a, 'ver', f'runs/l7/VER-N4-s{seed}')
print('ver', m['sha256'][:12], m['steps_planned'])
print('pair', PA.check_pair(f'runs/l7/RECV-N4-s{seed}', f'runs/l7/VER-N4-s{seed}'))
PY
echo "M exit $?" | tee -a "$D/exits.txt"
run E0 --job eval $DATA $TS $OLD --configs par/a,par/k2 --splits val --limit-eval "$LIM" --keep-preds --out "$D/E0"
run R --job recv $DATA $TR $TS --msg par/a --steps "$STEPS" --batch 4 --val-n "$LIM" --smoke --out "$D/R"
run G --job gen $DATA $TR $TS --msg par/a --recv-from "$D/R" --row-from 0 --row-to 64 --out "$D/G"
run V --job ver $DATA $TR $TS --msg par/a --recv-from "$D/R" --cands-from "$D/G/cands_train.json" --steps "$VSTEPS" --batch 16 --smoke --out "$D/V"
run E1 --job eval $DATA $TS --recv-from "$D/R" --verify-from "$D/V" --configs par/a,par/n --splits val --limit-eval "$LIM" --keep-preds --out "$D/E1"
# the refusals (each must exit non-zero; X2 after the model is loaded, the others before)
run X1 --job gen $DATA $TR $TS --msg par/k2 --recv-from "$D/R" --row-from 0 --row-to 8 --out "$D/X1"
run X2 --job ver $DATA $TR $TS --msg par/a --recv-from "$D/R" --cands-from "$D/G/cands_train.json" --steps 0 --batch 16 --match-from "runs/l7/VER-N4-s$SEED" --out "$D/X2"
run X3 --job eval $DATA $TS --recv-from "$D/R" --verify-from "runs/l7/VER-N4-s$SEED" --configs par/a --splits val --limit-eval 4 --out "$D/X3"
run X4 --job recv $DATA $TR $TS --msg par/a --steps 2500 --batch 4 --out "$D/X4"
run X5 --job gen $DATA $TR $TS --msg par/a --recv-from "runs/l7/RECV-N4-s$SEED" --row-from 0 --row-to 8 --out "$D/X5"
date -u +%FT%TZ > "$D/DONE.txt"
