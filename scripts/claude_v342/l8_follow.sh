#!/usr/bin/env bash
# l8_follow.sh (Claude, 2026-12-03): wait for a marker file (normally the QUEUE_DONE_<queue file> of the previous queue on this GPU),
# then run a stage script (which writes the next queue file and starts l8_queue.sh). Nothing is killed, nothing is started early.
#
# usage: setsid nohup bash scripts/l8_follow.sh <marker file> <stage script> [max wait seconds, default 43200] > runs/<sub>/follow_<tag>.out 2>&1 &
set -u
MARK="$1"; STAGE="$2"; MAXW="${3:-43200}"
t=0
while [ ! -e "$MARK" ]; do
  [ "$t" -ge "$MAXW" ] && { echo "$(date -u +%FT%TZ) follow: gave up waiting for $MARK after $t s"; exit 2; }
  sleep 30; t=$((t + 30))
done
echo "$(date -u +%FT%TZ) follow: $MARK is there after $t s; running $STAGE"
exec bash "$STAGE"
