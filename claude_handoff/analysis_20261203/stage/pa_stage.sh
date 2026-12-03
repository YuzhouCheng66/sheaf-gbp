#!/usr/bin/env bash
# written 2026-12-03 (D8-98 appendix 38 / 39): the PA leases of one seed on one GPU of one machine, one after another.
#   L      Z     eval, the D8-97 reader (= B0) and verifier: par/a, par/k2   VAL + fresh
#   L+2    RECV  the reader trained on the par/a windows (2,500 steps, batch 4; the values of the D8-97 recv job, --match-from)
#   L+4    GEN1  candidates of the training rows [0, 10000)       (after RECV)
#   L+6    GEN2  candidates of the training rows [10000, 20000)   (after GEN1)
#   L+8    VER   the verifier, one pass over the 20,000 rows, batch 16 (the values of the D8-97 ver job)   (after GEN2)
#   L+10   RTa   eval, the new reader and verifier: par/a   VAL + fresh   (after VER)
#   L+12   RTr   eval, readouts: par/k2, par/o, par/n       VAL           (after VER)
# usage: pa_stage.sh <machine: uk | ic> <gpu> <seed> <queue tag> <wait: a file to wait for, or 0> <sha256 of l8_pa.py> <first lease L>
# Waits until the file exists, then pins l8_pa.py (add_pin.sh under a lock; the scripts it imports must already be pinned). Nothing is
# started when a run directory, a used lease or the queue file exists, a checkpoint directory or data file is missing, or the pin fails.
# Every lease is launched by l8_lease.sh through l8_queue.sh (pins checked, GPU must be idle, never resumed). A lease whose
# predecessor has no summary.json is skipped by the queue.
set -u
MACH=$1; GPU=$2; SEED=$3; QT=$4; WAIT=$5; SHA=$6; L=$7
SOFT=6300
case "$MACH" in
  uk) W=/mnt/datasets/yuzhou-sheaf-gbp-research/claude-diag-20261021
      export PY=/home/yuzhou/anaconda3/envs/jax-gpu/bin/python HF=/mnt/datasets/yuzhou-sheaf-gbp-research/hf-cache/hub TAG=uk-linux RUNS_SUB=l8
      A="用户 2026-12-03 约 00:50 UTC：5090 和 bigboy 都可以用；随后：两块 5090 分别训练用，请你自动推进"; CAP=7150 ;;
  ic) B=/dev/shm/claude-l8; W=$B/work
      export PY=$HOME/project/nano-world-model/.venv/bin/python HF=$B/hf/hub PYTHONPATH=$B/pylib TAG=ic RUNS_SUB=l8 MIN_FREE_MB=400 RUN_MIN_FREE_MB=250
      A="用户 2026-12-03 约 00:50 UTC：5090 和 bigboy 都可以用；随后：两块 5090 分别训练用（ssh uk-linux、ssh ic），请你自动推进"; CAP=7150 ;;
  *) echo "machine $MACH?"; exit 1 ;;
esac
cd "$W" || exit 1
export W GPU
say() { echo "$(date -u +%FT%TZ) PA-s$SEED [$MACH gpu$GPU]: $*" | tee -a runs/l8/chain.log; }
case "$L" in ''|*[!0-9]*) say "first lease $L?"; exit 1 ;; esac
if [ "$WAIT" != 0 ]; then
  say "waiting for $WAIT"
  while [ ! -e "$WAIT" ]; do sleep 30; done
  sleep 20
fi
Q=runs/l8/queue_${MACH}${GPU}_pa_$QT.txt
[ -e "$Q" ] && { say "$Q already exists; nothing started"; exit 0; }
R=runs/l8
NZ=PA-Z-s$SEED; NR=PA-RECV-s$SEED; NG1=PA-GEN1-s$SEED; NG2=PA-GEN2-s$SEED; NV=PA-VER-s$SEED; NA=PA-RTa-s$SEED; NB=PA-RTr-s$SEED
for n in $NZ $NR $NG1 $NG2 $NV $NA $NB; do
  [ -e "$R/$n" ] && { say "$R/$n already exists; nothing started"; exit 0; }
done
for k in 0 2 4 6 8 10 12; do
  for d in runs/*/; do
    [ -e "${d}lease_$((L + k)).json" ] && { say "lease $((L + k)) was already used in $d; nothing started"; exit 0; }
  done
done
for d in "runs/l1/B0-hetero-s$SEED" "runs/l7/TSEND-N4-s$SEED" "runs/l7/RECV-N4-s$SEED" "runs/l7/VER-N4-s$SEED"; do
  [ -f "$d/trainable.pt" ] || { say "$d/trainable.pt missing; nothing started"; exit 0; }
done
for f in hotpot/splits_l7/val_N4.jsonl hotpot/splits_l7/fresh_N4.jsonl hotpot/splits_l7/train7_N4.jsonl; do
  [ -s "$f" ] || { say "$f missing; nothing started"; exit 0; }
done
[ "$(wc -l < hotpot/splits_l7/train7_N4.jsonl)" -eq 20000 ] || { say "train7_N4.jsonl does not have 20000 rows; nothing started"; exit 0; }
flock runs/l8/addpin.lock bash runs/stage/v3/add_pin.sh l8_pa.py "$SHA" >> runs/l8/chain.log 2>&1 || { say "l8_pa.py could not be pinned; nothing started"; exit 0; }
# CPU pre-flight with the pinned script (no model): the arguments of the formal recv / ver jobs repeat the D8-97 budgets, the D8-97
# reader / verifier pair of arm Z is a pair, and the statistics code of the windows runs over all 20,000 training rows
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" -B - "$SEED" >> runs/l8/chain.log 2>&1 <<'PYEOF' || { say "the pre-flight of l8_pa.py failed (see chain.log); nothing started"; exit 0; }
import sys
sys.path.insert(0, 'scripts')
import l8_pa as PA
seed, trf = sys.argv[1], 'hotpot/splits_l7/train7_N4.jsonl'
common = ['--seed', seed, '--n-agents', '4', '--train', trf]
m = PA.check_match(PA.build_parser().parse_args(['--steps', '2500', '--batch', '4'] + common), 'recv', f'runs/l7/RECV-N4-s{seed}')
assert m['steps_planned'] == 2500, m
m = PA.check_match(PA.build_parser().parse_args(['--steps', '0', '--batch', '16'] + common), 'ver', f'runs/l7/VER-N4-s{seed}')
assert m['steps_planned'] == 1250, m
pair = PA.check_pair(f'runs/l7/RECV-N4-s{seed}', f'runs/l7/VER-N4-s{seed}')
rows = PA.M.DATA.read_jsonl(trf)
assert len(rows) == 20000 and len({r['id'] for r in rows}) == 20000
PA.SS.check_rows('train', rows, 4)
n = 0
for ex in rows:
    for j in PA.BS.holders(ex):
        assert PA.PF.holder_class(ex, j) in ('direct', 'second', 'other')
        PA.BS.sup_hits(ex, j, 'x', [])
        PA.BS.sup_hits(ex, j, 'x', None)
        n += 1
print(f'PA pre-flight seed {seed}: budgets match, pair {pair["recv"][:12]} / {pair["verify"][:12]}, {len(rows)} training rows, {n} holder slots')
PYEOF
D="--n-agents 4 --seed $SEED --val hotpot/splits_l7/val_N4.jsonl --fresh hotpot/splits_l7/fresh_N4.jsonl --train hotpot/splits_l7/train7_N4.jsonl --b0-from runs/l1/B0-hetero-s$SEED --tsend-from runs/l7/TSEND-N4-s$SEED"
OLD="--recv-from runs/l7/RECV-N4-s$SEED --verify-from runs/l7/VER-N4-s$SEED"
NEW="--recv-from $R/$NR --verify-from $R/$NV"
cat > "$Q" <<EOF
$L | $NZ | $CAP | 0 | l8_pa.py | --job eval $D $OLD --configs par/a,par/k2 --splits val,fresh --keep-preds
$((L + 2)) | $NR | $CAP | $SOFT | l8_pa.py | --job recv $D --msg par/a --steps 2500 --batch 4 --match-from runs/l7/RECV-N4-s$SEED
$((L + 4)) | $NG1 | $CAP | 0 | l8_pa.py | after:$NR; --job gen $D --msg par/a --recv-from $R/$NR --row-from 0 --row-to 10000
$((L + 6)) | $NG2 | $CAP | 0 | l8_pa.py | after:$NG1; --job gen $D --msg par/a --recv-from $R/$NR --row-from 10000 --row-to 20000
$((L + 8)) | $NV | $CAP | $SOFT | l8_pa.py | after:$NG2; --job ver $D --msg par/a --recv-from $R/$NR --cands-from $R/$NG1/cands_train.json,$R/$NG2/cands_train.json --steps 0 --batch 16 --match-from runs/l7/VER-N4-s$SEED
$((L + 10)) | $NA | $CAP | 0 | l8_pa.py | after:$NV; --job eval $D $NEW --configs par/a --splits val,fresh --keep-preds
$((L + 12)) | $NB | $CAP | 0 | l8_pa.py | after:$NV; --job eval $D $NEW --configs par/k2,par/o,par/n --splits val --keep-preds
EOF
say "queued: $(cut -d'|' -f1,2 "$Q" | tr '\n' ';')"
bash scripts/l8_queue.sh "$Q" D8-98 "$A" > "${Q%.txt}.out" 2>&1
say "stage $QT finished"
date -u +%FT%TZ > "runs/l8/PA_STAGE_DONE_${MACH}${GPU}_$QT.txt"
