"""transmission.py <run dir> [<run dir> ...]: what does an injected / sent state carry?  (reads saved VAL predictions only)
For receiver slots whose answer paragraph is held by ANOTHER agent ("other" slots, N=2: the sender is that agent), the sender's own
answer is approximated by the sender's answer in the no-injection control of the same run (it then reads only its own documents).
Reports, with injection vs without: how often the receiver's answer equals the sender's, the receiver's EM when the sender is right /
wrong, how often the receiver adopts the sender's WRONG answer, and the split by the number of words of the gold answer."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'scripts', 'claude_v342'))
import l7_nagents as L7  # noqa: E402

em = L7.em


def pct(xs):
    return (100.0 * sum(xs) / len(xs)) if xs else float('nan')


def analyse(d, main='preds_val.json', none='preds_val_none.json'):
    A = {r['id']: r for r in json.load(open(os.path.join(d, main), encoding='utf-8'))}
    Z = {r['id']: r for r in json.load(open(os.path.join(d, none), encoding='utf-8'))}
    rows = []
    for k, r in A.items():
        z = Z[k]
        N = len(r['tops'])
        if not r['owner'].startswith('agent'):
            continue
        j = int(r['owner'][5:])
        for i in range(N):
            if i == j:
                continue
            s_ans = z['tops'][j]                                               # the sender's own answer (no injection)
            rows.append(dict(gold=r['gold'], s_right=bool(em(s_ans, r['gold'])), same_inj=bool(em(r['tops'][i], s_ans)), same_none=bool(em(z['tops'][i], s_ans)),
                             em_inj=bool(em(r['tops'][i], r['gold'])), em_none=bool(em(z['tops'][i], r['gold'])), words=len(str(r['gold']).split())))
    out = dict(n=len(rows), sender_right=pct([x['s_right'] for x in rows]), same=(pct([x['same_inj'] for x in rows]), pct([x['same_none'] for x in rows])))
    R, Wr = [x for x in rows if x['s_right']], [x for x in rows if not x['s_right']]
    out['em_sender_right'] = (pct([x['em_inj'] for x in R]), pct([x['em_none'] for x in R]), len(R))
    out['em_sender_wrong'] = (pct([x['em_inj'] for x in Wr]), pct([x['em_none'] for x in Wr]), len(Wr))
    out['adopt_wrong'] = (pct([x['same_inj'] for x in Wr]), pct([x['same_none'] for x in Wr]))
    one, many = [x for x in R if x['words'] == 1], [x for x in R if x['words'] > 1]
    out['em_right_one_word'] = (pct([x['em_inj'] for x in one]), pct([x['em_none'] for x in one]), len(one))
    out['em_right_multi_word'] = (pct([x['em_inj'] for x in many]), pct([x['em_none'] for x in many]), len(many))
    return out


if __name__ == '__main__':
    for d in sys.argv[1:]:
        o = analyse(d)
        print(os.path.basename(d.rstrip('/')))
        for k, v in o.items():
            print('  ', k, tuple(round(x, 1) if isinstance(x, float) else x for x in v) if isinstance(v, tuple) else (round(v, 1) if isinstance(v, float) else v))
