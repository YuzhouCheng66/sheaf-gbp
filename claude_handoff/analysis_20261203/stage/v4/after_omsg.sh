#!/usr/bin/env bash
# after_omsg.sh (Claude, 2026-12-03, D8-98 appendices 13 / 14 / 17): the WA arm of OMSG (pointer window + the sender's answer as text).
# Run by this machine's stage script after its OMSG leases (WI, W) and before PTR2, with the exported
#   W PY HF GPU TAG RUNS_SUB A OMSG_STEPS OMSG_SOFT   (ic also PYTHONPATH MIN_FREE_MB RUN_MIN_FREE_MB).
# One lease per machine: 133 OMSG-WA-N4-s342101 on uk-linux, 134 OMSG-WA-N4-s342202 on ic. Steps = the value that omsg_plan.py fixed for
# this machine's W / WI leases. Soft stop = what runs/stage/v3/wa_plan.py computes from that plan and three time ratios WA / WI measured
# on one free GPU (appendix 14; never later than the plan's soft stop: the evaluation passes with answers take longer than those of
# arm wi; a run that the soft stop shortens is flagged by appendix 13). Does nothing when there is no plan, when wa_plan.py gives no
# budget, or when l8_msga.py cannot be pinned.
# Appendix 17 (ic only): the WA lease gets its own cap (WA_CAP > 7150) so that the planned steps fit; wa_plan.py then takes the cap as
# a sixth argument and the soft stop may lie after the OMSG plan's (it must still leave the whole final evaluation before the deadline).
set -u
: "${W:?}" "${TAG:?}"
cd "$W" || exit 1
say() { echo "$(date -u +%FT%TZ) WA [$TAG]: $*" | tee -a runs/l8/chain.log; }
MSGA_SHA=3538606c2fa835a32b5ff1cf5eab1b40d80dfada8a1aa61fa13367bbdf5866c0
R_T=1.15; R_A=1.24; R_N=0.76            # WA / WI: s per step, s per question with answers, s per question without (bigboy GPU 2)
case "$TAG" in
  uk-linux) LEASE=133; SEED=342101; Q=runs/l8/queue_uk_w.txt; PLANF=runs/l8/omsg_plan_uk.json; WPLAN=runs/l8/wa_plan_uk.json; WA_CAP=7150;;
  ic)       LEASE=134; SEED=342202; Q=runs/l8/queue_ic_w.txt; PLANF=runs/l8/omsg_plan_ic.json; WPLAN=runs/l8/wa_plan_ic.json; WA_CAP=8400;;
  *) say "unknown machine tag; no lease started"; exit 0;;
esac
if [ -z "${OMSG_STEPS:-}" ] || [ -z "${OMSG_SOFT:-}" ]; then say "no OMSG plan; lease $LEASE NOT started"; exit 0; fi
if [ -e "$Q" ]; then say "$Q exists; lease $LEASE NOT started again"; exit 0; fi
CAPARG=""; [ "$WA_CAP" -gt 7150 ] && CAPARG="$WA_CAP"
WP=$("${PY:?}" -I -B runs/stage/v3/wa_plan.py "$PLANF" "$R_T" "$R_A" "$R_N" "$WPLAN" $CAPARG 2>> runs/l8/chain.log) || WP=""
read -r WA_STEPS WA_SOFT <<< "$WP"
if [ -z "${WA_STEPS:-}" ] || [ -z "${WA_SOFT:-}" ]; then say "no WA budget from $PLANF; lease $LEASE NOT started"; exit 0; fi
case "$WA_STEPS$WA_SOFT" in *[!0-9]*) say "WA budget is not numeric ($WA_STEPS / $WA_SOFT); lease $LEASE NOT started"; exit 0;; esac
SOFT_MAX="$OMSG_SOFT"; [ -n "$CAPARG" ] && SOFT_MAX=$((WA_CAP - 60 - 1200))          # with a cap of its own: at least 1,200 s left for the final evaluation
if [ "$WA_STEPS" != "$OMSG_STEPS" ] || [ "$WA_SOFT" -gt "$SOFT_MAX" ]; then say "WA budget ($WA_STEPS / $WA_SOFT) does not match the OMSG plan ($OMSG_STEPS / $OMSG_SOFT, latest soft stop $SOFT_MAX); lease $LEASE NOT started"; exit 0; fi
if ! bash runs/stage/v3/add_pin.sh l8_msga.py "$MSGA_SHA"; then say "l8_msga.py not installed; lease $LEASE NOT started"; exit 0; fi
N4="--n-agents 4 --train hotpot/splits_l7/train7_N4.jsonl --val hotpot/splits_l7/val_N4.jsonl --fresh hotpot/splits_l7/fresh_N4.jsonl --tsend-from runs/l7/TSEND-N4-s$SEED --trecv-from runs/l7/TRECV-N4-s$SEED"
cat > "$Q" <<QQ
$LEASE | OMSG-WA-N4-s$SEED | $WA_CAP | $WA_SOFT | l8_msga.py | $N4 --ptr-layer 16 --steps $OMSG_STEPS --seed $SEED --b0-from runs/l1/B0-hetero-s$SEED --keep-preds
QQ
FITS="$(grep -o '"fits_train": [a-z]*' "$WPLAN") $(grep -o '"expected_steps": [0-9]*' "$WPLAN")"
say "lease $LEASE queued: $OMSG_STEPS steps, cap $WA_CAP s, soft stop $WA_SOFT s after the lease start (OMSG plan $OMSG_SOFT; $FITS)"
bash scripts/l8_queue.sh "$Q" D8-98 "${A:-}" > "${Q%.txt}.out" 2>&1
say "queue $Q returned $?"
