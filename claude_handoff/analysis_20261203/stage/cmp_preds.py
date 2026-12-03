"""cmp_preds.py <mv preds> <b-ptr preds> : base part of an l8_mv run against l8_bptr predictions, question by question (no model, no statistics)"""
import json
import sys

import numpy as np

sys.path.insert(0, 'runs/stage/v5')
import l7_nagents as L7  # noqa: E402

a = json.load(open(sys.argv[1], encoding='utf-8'))
b = {r['id']: r for r in json.load(open(sys.argv[2], encoding='utf-8'))}
n = su = sp = so = 0
dmax = 0.0
diffs = []
for r in a:
    q = b.get(r['id'])
    if q is None:
        continue
    n += 1
    base = [L7.norm(c) for c in r['union'][:r['n_base']]]
    ref = [L7.norm(c) for c in q['union']]
    eq = base == ref
    su += int(eq)
    sp += int(L7.norm(r['pick_base']) == L7.norm(q['picks']['ver_sum']))
    f = lambda x: L7.norm(x[0] if isinstance(x, list) else x)
    so += int([f(x) for x in r['cands']] == [f(x) for x in q['cands']])
    if eq:
        A = np.asarray(r['ver_scores'], dtype=float)[:, :r['n_base']]
        dmax = max(dmax, float(np.max(np.abs(A - np.asarray(q['ver_scores'], dtype=float)))))
    else:
        diffs.append((r['id'][:8], base, ref))
print(dict(n=n, same_union=su, same_pick=sp, same_round1_answers=so, max_abs_score_diff=dmax, em_mv_base=100.0 * float(np.mean([x['ok_base'] for x in a])),
           em_ref=100.0 * float(np.mean([L7.em(b[x['id']]['picks']['ver_sum'], x['gold']) for x in a if x['id'] in b]))))
for d in diffs[:8]:
    print(d)
