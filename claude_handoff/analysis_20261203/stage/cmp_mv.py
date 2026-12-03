"""cmp_mv.py <mv preds A> <mv preds B> : two l8_mv record files, question by question (no model, no statistics)"""
import json
import sys

import numpy as np

a = json.load(open(sys.argv[1], encoding='utf-8'))
b = {r['id']: r for r in json.load(open(sys.argv[2], encoding='utf-8'))}
n = 0
same = dict(union=0, cands=0, picks=0, pick_base=0, n_base=0, src=0, ok=0, ok_base=0)
dmax = 0.0
for r in a:
    q = b[r['id']]
    n += 1
    for k in same:
        same[k] += int(r[k] == q[k])
    if r['union'] == q['union']:
        dmax = max(dmax, float(np.max(np.abs(np.asarray(r['ver_scores'], dtype=float) - np.asarray(q['ver_scores'], dtype=float)))))
print(dict(n=n, same=same, max_abs_score_diff=dmax, em_a=100.0 * float(np.mean([x['ok']['ver_sum'] for x in a])), em_base_a=100.0 * float(np.mean([x['ok_base'] for x in a]))))
