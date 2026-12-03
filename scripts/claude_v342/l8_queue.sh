#!/usr/bin/env bash
# l8_queue.sh (Claude, 2026-12-03): run the leases listed in a queue file one after another on one GPU.
#
# usage: setsid nohup bash scripts/l8_queue.sh <queue file> <prereg> "<approval>" > runs/<sub>/queue_<tag>.out 2>&1 &
# queue file: one lease per line, fields separated by '|':   lease | run name | cap seconds | soft seconds | runner.py | runner args
#             lines starting with # are skipped. The same env as l8_lease.sh (W, PY, HF, GPU, TAG, RUNS_SUB) must be exported.
# A lease whose line starts with "after:<run name>;" only starts if that earlier run has a summary.json (otherwise it is skipped and recorded).
set -u
QF="$1"; PREREG="$2"; APPROVAL="$3"
: "${W:?}" "${PY:?}" "${HF:?}"
RUNS="$W/runs/${RUNS_SUB:-l8}"; mkdir -p "$RUNS"
HERE="$(cd "$(dirname "$0")" && pwd)"
while IFS='|' read -r LEASE NAME CAP SOFT RUNNER ARGS; do
  LEASE="$(echo "$LEASE" | xargs)"
  case "$LEASE" in ''|\#*) continue;; esac
  NAME="$(echo "$NAME" | xargs)"; CAP="$(echo "$CAP" | xargs)"; SOFT="$(echo "$SOFT" | xargs)"; RUNNER="$(echo "$RUNNER" | xargs)"
  DEP=""
  case "$ARGS" in *after:*) DEP="$(echo "$ARGS" | sed -n 's/.*after:\([^;]*\);.*/\1/p' | xargs)"; ARGS="$(echo "$ARGS" | sed 's/after:[^;]*;//')";; esac
  if [ -n "$DEP" ] && [ ! -f "$RUNS/$DEP/summary.json" ]; then
    echo "$(date -u +%FT%TZ) queue: lease $LEASE $NAME skipped ($DEP has no summary.json)" | tee -a "$RUNS/chain.log"
    echo "{\"lease\": $LEASE, \"name\": \"$NAME\", \"skipped\": \"$DEP missing\"}" > "$RUNS/lease_${LEASE}_skipped.json"
    continue
  fi
  # shellcheck disable=SC2086
  bash "$HERE/l8_lease.sh" "$PREREG" "$APPROVAL" "$LEASE" "$NAME" "$CAP" "$SOFT" "$RUNNER" $ARGS
  RC=$?
  [ "$RC" -eq 2 ] && echo "$(date -u +%FT%TZ) queue: lease $LEASE $NAME aborted before start; queue continues" | tee -a "$RUNS/chain.log"
  sleep 20
done < "$QF"
echo "$(date -u +%FT%TZ) queue done: $QF" | tee -a "$RUNS/chain.log" >> "$RUNS/QUEUE_DONE_$(basename "$QF")"
