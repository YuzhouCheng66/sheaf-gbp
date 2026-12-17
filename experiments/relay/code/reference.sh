#!/bin/bash
set -euo pipefail
mkdir -p private
curl -fLsS --retry 2 'https://raw.githubusercontent.com/canghongjian/beam_retriever/902980bfb5bd47a963569ab9c3621fd5ae81204a/results/retrieval/hotpot_pred_best_retr.json' -o private/hotpot_pred_best_retr.json
test "$(git hash-object private/hotpot_pred_best_retr.json)" = 030c5f972311b2a1b78f756c877f633fcd6563e4
echo "PASS reference blob"
