#!/usr/bin/env bash
# l8_lease.sh (Claude, 2026-12-03): one lease = one job of ladder L8 (D8-98) or L9 (D8-99) on one GPU of one machine.
#
# usage: l8_lease.sh <prereg> "<user's GPU approval>" <lease no> <run name> <cap seconds> <soft-stop seconds or 0> <runner.py> [runner args ...]
# env  : W   work dir holding scripts/ runs/ hotpot/        (required)
#        PY  python interpreter                               (required)
#        HF  Hugging Face hub cache dir with the base model   (required; never downloads: HF_HUB_OFFLINE=1)
#        GPU GPU index (default 0); TAG machine tag (default hostname); MIN_FREE_MB (default 3000); RUNS_SUB (default l8)
#
# Rules kept from the earlier chains: one job per lease, a lease number is never reused, an existing run directory is never overwritten,
# scripts must match the sha pins (scripts/l8_pins.txt), the GPU must be idle (other people's jobs are never touched, only waited for),
# only our own child is ever killed (timeout), hard deadline = cap - 60 s passed to the runner, optional soft stop for the training loop.
set -u
if [ "$#" -lt 7 ]; then echo "usage: l8_lease.sh <prereg> <approval> <lease> <name> <cap_s> <soft_s> <runner.py> [args...]"; exit 2; fi
PREREG="$1"; APPROVAL="$2"; LEASE="$3"; NAME="$4"; CAP="$5"; SOFT="$6"; RUNNER="$7"; shift 7
: "${W:?W is required}" "${PY:?PY is required}" "${HF:?HF is required}"
GPU="${GPU:-0}"; TAG="${TAG:-$(hostname)}"; MIN_FREE_MB="${MIN_FREE_MB:-3000}"; RUNS_SUB="${RUNS_SUB:-l8}"
RUNS="$W/runs/$RUNS_SUB"; LOG="$RUNS/chain.log"; OUT="$RUNS/$NAME"
mkdir -p "$RUNS" || exit 2
say() { echo "$(date -u +%FT%TZ) L8 [$TAG gpu$GPU] $*" | tee -a "$LOG"; }
cd "$W" || exit 2
case "$PREREG" in D8-98|D8-99) ;; *) say "ABORT: unknown pre-registration $PREREG"; exit 2;; esac
[ -f "scripts/$RUNNER" ] || { say "ABORT lease $LEASE: scripts/$RUNNER missing"; exit 2; }
[ -f scripts/l8_pins.txt ] || { say "ABORT lease $LEASE: scripts/l8_pins.txt missing"; exit 2; }
if ! (cd scripts && sha256sum -c --quiet l8_pins.txt) >/dev/null 2>&1; then say "ABORT lease $LEASE: scripts differ from l8_pins.txt"; exit 2; fi
grep -q " $RUNNER\$" scripts/l8_pins.txt || { say "ABORT lease $LEASE: $RUNNER is not pinned"; exit 2; }
for d in "$W"/runs/*/; do [ -e "${d}lease_$LEASE.json" ] && { say "ABORT: lease $LEASE already used in $d"; exit 2; }; done
[ -e "$OUT" ] && { say "ABORT lease $LEASE: $OUT exists (never overwrite)"; exit 2; }
free=$(df -Pm "$RUNS" | awk 'NR==2 {print $4}')
[ "$free" -lt "$MIN_FREE_MB" ] && { say "ABORT lease $LEASE: only $free MB free under $RUNS (< $MIN_FREE_MB)"; exit 2; }
LOCK="$W/runs/l8.gpu$GPU.lock"
mkdir "$LOCK" 2>/dev/null || { say "ABORT lease $LEASE: $LOCK is held"; exit 2; }
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
busy() { [ "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)" -gt 0 ]; }
waited=0
while busy; do
  [ "$waited" -ge 3600 ] && { say "ABORT lease $LEASE: GPU $GPU busy for 60 min"; exit 2; }
  sleep 30; waited=$((waited + 30))
done
[ "$waited" -gt 0 ] && say "lease $LEASE waited $waited s for GPU $GPU"
if ! (cd scripts && sha256sum -c --quiet l8_pins.txt) >/dev/null 2>&1; then say "ABORT lease $LEASE: scripts changed while waiting"; exit 2; fi
START=$(date +%s); DT=$((START + CAP)); DL=$((DT - 60))
EXTRA="--deadline-epoch $DL"
[ "$SOFT" -gt 0 ] && EXTRA="$EXTRA --train-stop-epoch $((START + SOFT))"
PINS_SHA=$(sha256sum scripts/l8_pins.txt | cut -c1-16)
printf '{"lease": %s, "prereg": "%s", "name": "%s", "host": "%s", "tag": "%s", "gpu": %s, "start_utc": "%s", "start_epoch": %s, "cap_s": %s, "soft_s": %s, "runner": "%s", "pins_sha": "%s", "approval": "%s", "args": "%s"}\n' \
  "$LEASE" "$PREREG" "$NAME" "$(hostname)" "$TAG" "$GPU" "$(date -u +%FT%TZ)" "$START" "$CAP" "$SOFT" "$RUNNER" "$PINS_SHA" "$(echo "$APPROVAL" | tr '"' "'")" "$(echo "$*" | tr '"' "'")" > "$RUNS/lease_$LEASE.json"
say "lease $LEASE start $START (cap $CAP s, soft $SOFT s): $NAME"
CUDA_VISIBLE_DEVICES="$GPU" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false \
  timeout -k 30 "$CAP" "$PY" -B "scripts/$RUNNER" "$@" --out "$OUT" --hf-cache "$HF" --host-tag "$TAG" --min-free-mb 800 $EXTRA > "$RUNS/$NAME.log" 2>&1
RC=$?
END=$(date +%s)
say "lease $LEASE end: $NAME exit $RC after $((END - START)) s: $(tail -n 1 "$RUNS/$NAME.log" 2>/dev/null | cut -c1-400)"
printf '{"lease": %s, "name": "%s", "exit": %s, "end_utc": "%s", "seconds": %s}\n' "$LEASE" "$NAME" "$RC" "$(date -u +%FT%TZ)" "$((END - START))" > "$RUNS/lease_end_$LEASE.json"
exit 0
