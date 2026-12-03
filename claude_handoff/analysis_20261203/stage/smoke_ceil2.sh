#!/usr/bin/env bash
# CEIL smoke 2 (D8-98 appendix 24): the script revised after the review (runs/stage/v8); read on 64 questions, orw on 16; no statistics
set -u
W=$HOME/claude-sheaf-gbp/llm; cd "$W" || exit 1
PY=$W/venv/bin/python; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=$1
S=$2; V=v8; D=hotpot/splits_l7
echo "start $(date -u +%FT%TZ) gpu $1: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader -i $1)"
sha256sum runs/stage/$V/l8_ceil.py
$PY -B runs/stage/$V/l8_ceil.py --job read --seed $S --n-agents 4 --val $D/val_N4.jsonl --fresh $D/fresh_N4.jsonl --reader-from runs/l1/B4q-hetero-s$S --limit-eval 64 --out runs/smoke_ceil/read-s$S-$V --hf-cache $W/hf/hub --host-tag bigboy-smoke
echo "read exit $? $(date -u +%FT%TZ)"
for s in val fresh; do for c in all gold2 gold2d2 sup ans1; do $PY - <<P
import json
a = json.load(open('runs/smoke_ceil/read-s$S-v7/preds_${s}_read_$c.json')); b = json.load(open('runs/smoke_ceil/read-s$S-v8/preds_${s}_read_$c.json'))
print('$s $c', len(a), len(b), 'same pred', sum(x['pred'] == y['pred'] and x['id'] == y['id'] for x, y in zip(a, b)), 'has prompt_tokens', all('prompt_tokens' in y for y in b))
P
done; done
$PY -B runs/stage/$V/l8_ceil.py --job orw --seed $S --n-agents 4 --val $D/val_N4.jsonl --fresh $D/fresh_N4.jsonl --b0-from runs/l1/B0-hetero-s$S --recv-from runs/l7/RECV-N4-s$S --verify-from runs/l7/VER-N4-s$S --keep-preds --limit-eval 16 --out runs/smoke_ceil/orw-s$S-$V --hf-cache $W/hf/hub --host-tag bigboy-smoke
echo "orw exit $? $(date -u +%FT%TZ)"
$PY - <<P
import json
for s in ('val', 'fresh'):
    for k in ('tsup', 'gold'):
        a = json.load(open(f'runs/smoke_ceil/orw-s$S-v7/preds_{s}_orw_{k}.json'))[:16]; b = json.load(open(f'runs/smoke_ceil/orw-s$S-v8/preds_{s}_orw_{k}.json'))
        print(s, k, len(b), 'same cands', sum(x['cands'] == y['cands'] for x, y in zip(a, b)), 'same pick', sum(x['picks']['ver_sum'] == y['picks']['ver_sum'] for x, y in zip(a, b)))
print(json.load(open('runs/smoke_ceil/orw-s$S-v8/summary.json'))['data'])
print(sorted(json.load(open('runs/smoke_ceil/read-s$S-v8/partial.json'))['results']['fresh']))
P
echo "smoke2 done $(date -u +%FT%TZ)"
