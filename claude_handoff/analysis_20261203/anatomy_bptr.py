#!/usr/bin/env python
"""anatomy_bptr.py <B-PTR preds json> <all-docs reader preds json> [<split jsonl for question types>]
(Claude, 2026-12-03, D8-98 appendix 19; standard library only; offline, reads saved predictions)

Where do the errors of the belief pipeline with pointer windows sit, question by question, against the centralized reader that sees
every document (arm B4, same base model)?
  A  ver_sum exact                                   B  a candidate of the union is exact, ver_sum picked another one
  C  no candidate is exact, best candidate F1 >= 0.5  D  no candidate is exact, best candidate F1 < 0.5
crossed with: the all-docs reader exact or not; answer owner (some agent's shard / none = yes-no and similar); question type.
EM / F1 = the SQuAD normalisation (lower case, punctuation and articles removed), recomputed here and checked against the stored flags.
"""
import collections
import json
import re
import string
import sys


def norm(s):
    s = ''.join(ch for ch in str(s).lower() if ch not in set(string.punctuation))
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    return ' '.join(s.split())


def em(p, g):
    return float(norm(p) == norm(g))


def f1(p, g):
    a, b = norm(p).split(), norm(g).split()
    common = collections.Counter(a) & collections.Counter(b)
    n = sum(common.values())
    if not a or not b:
        return float(a == b)
    if n == 0:
        return 0.0
    pr, rc = n / len(a), n / len(b)
    return 2 * pr * rc / (pr + rc)


def pct(x, n):
    return f'{100.0 * x / max(1, n):5.1f}'


def main(argv):
    recs = json.load(open(argv[0], encoding='utf-8'))
    cen = {r['id']: r for r in json.load(open(argv[1], encoding='utf-8'))}
    qtype = {}
    if len(argv) > 2:
        for line in open(argv[2], encoding='utf-8'):
            ex = json.loads(line)
            qtype[ex['id']] = ex.get('type')
    n = len(recs)
    mism = 0
    rows = []
    for r in recs:
        g = r['gold']
        pick = r['picks']['ver_sum']
        ok = em(pick, g)
        mism += int(ok != float(r['ok']['ver_sum']))
        best_em = max([em(c, g) for c in r['union']] or [0.0])
        best_f1 = max([f1(c, g) for c in r['union']] or [0.0])
        c = cen[r['id']]
        cat = 'A' if ok else 'B' if best_em else 'C' if best_f1 >= 0.5 else 'D'
        rows.append(dict(cat=cat, cen=int(c['em']), cen_f1=float(c['f1']), f1=f1(pick, g), best_f1=best_f1, owner='none' if r['owner'] == 'none' else 'some',
                         type=qtype.get(r['id'], c.get('type')), same=int(norm(pick) == norm(c['pred'])), size=len(r['union']),
                         cen_in_union=int(any(norm(x) == norm(c['pred']) for x in r['union']))))
    print(f'n {n}; stored ver_sum flags that differ from the recomputed EM: {mism}')
    print(f'belief+pointer: EM {pct(sum(x["cat"] == "A" for x in rows), n)}  F1 {100 * sum(x["f1"] for x in rows) / n:5.1f} | all-docs reader: EM {pct(sum(x["cen"] for x in rows), n)}  F1 {100 * sum(x["cen_f1"] for x in rows) / n:5.1f}'
          f' | same answer string {pct(sum(x["same"] for x in rows), n)} | reader\'s answer inside the union {pct(sum(x["cen_in_union"] for x in rows), n)}')
    print('category                              n     %   reader exact  reader wrong   reader EM within')
    names = dict(A='A ver_sum exact', B='B union has it, picked another', C='C no exact, best F1 >= 0.5', D='D no exact, best F1 < 0.5')
    for k in 'ABCD':
        sub = [x for x in rows if x['cat'] == k]
        ce = sum(x['cen'] for x in sub)
        print(f'{names[k]:34s} {len(sub):5d} {pct(len(sub), n)}   {ce:10d}  {len(sub) - ce:12d}   {pct(ce, len(sub))}')
    both = sum(x['cat'] == 'A' and x['cen'] for x in rows)
    only_b = sum(x['cat'] == 'A' and not x['cen'] for x in rows)
    only_c = sum(x['cat'] != 'A' and x['cen'] for x in rows)
    neither = n - both - only_b - only_c
    print(f'2x2: both exact {both} | only belief+pointer {only_b} | only the reader {only_c} | neither {neither} | either {pct(both + only_b + only_c, n)}')
    union_or_reader = sum((x['cat'] in 'AB') or x['cen'] for x in rows)
    print(f'union exact or reader exact: {pct(union_or_reader, n)}; union exact: {pct(sum(x["cat"] in "AB" for x in rows), n)}')
    for key in ('owner', 'type'):
        for v in sorted({str(x[key]) for x in rows}):
            sub = [x for x in rows if str(x[key]) == v]
            cnt = collections.Counter(x['cat'] for x in sub)
            print(f'{key} {v:11s} n {len(sub):4d} | A {pct(cnt["A"], len(sub))} B {pct(cnt["B"], len(sub))} C {pct(cnt["C"], len(sub))} D {pct(cnt["D"], len(sub))} | reader EM {pct(sum(x["cen"] for x in sub), len(sub))}'
                  f' | reader exact where belief is not: {sum(x["cen"] and x["cat"] != "A" for x in sub)}, belief exact where reader is not: {sum((not x["cen"]) and x["cat"] == "A" for x in sub)}')
    near = [x for x in rows if x['cat'] == 'C']
    print(f'category C: mean best F1 {sum(x["best_f1"] for x in near) / max(1, len(near)):.3f}; reader exact on {pct(sum(x["cen"] for x in near), len(near))} of them')
    miss = [x for x in rows if x['cat'] == 'D']
    print(f'category D: reader exact on {pct(sum(x["cen"] for x in miss), len(miss))}, reader F1 >= 0.5 on {pct(sum(x["cen_f1"] >= 0.5 for x in miss), len(miss))}, mean union size {sum(x["size"] for x in miss) / max(1, len(miss)):.2f}')


if __name__ == '__main__':
    main(sys.argv[1:])
