#!/usr/bin/env python
"""EXPLORATORY (dev questions only; no label): gates that use the scalars log p(none) of ALL agents of a question, on the records of
lf_probe.py. Every agent broadcasts one number; who speaks is then a global decision instead of a per-agent threshold.

usage: lf_rank.py <slots.json> [...]
rules (content = whole paragraph of the unary pointer; the 192-token cap is ignored; for a slot the title rule opens, the named paragraph):
  a        everybody speaks                         g        lp <= tau (the calibrated gate)
  k2 / k3  the 2 / 3 agents with the smallest lp    g|k2     g or among the 2 smallest       g&k3   g and among the 3 smallest
  gp       g, then the title rule                   g|k2+p   (g or among the 2 smallest), then the title rule for the rest
  m<d>     lp <= (second smallest lp of the question) + d     (a margin relative to the question, no tau)
"""
import json
import sys

import numpy as np


def pct(xs):
    return round(100.0 * float(np.mean(xs)), 1) if len(xs) else None


def readout(path):
    z = json.load(open(path, encoding='utf-8'))
    tau, slots, Q = z['tau'], z['slots'], z['n_questions']
    by = {(s['q'], s['agent']): s for s in slots}
    N = 4
    rank, second = {}, {}
    for q in range(Q):
        lps = [(by[(q, j)]['lp'] if by[(q, j)]['lp'] is not None else 0.0, j) for j in range(N)]
        for r, (_v, j) in enumerate(sorted(lps)):
            rank[(q, j)] = r
        second[q] = sorted(v for v, _j in lps)[1]

    def unary_ok(s):
        return bool(s['ptr'] and s['ptr']['par_all_sup'])

    def title_ok(s):
        return bool(s['ptr'] and s['ptr']['complete'] and s['ptr']['n_sup'] > 0 and s['title_para'] is not None and s['title_para'] == s['ptr']['gold_para'])

    def lp(s):
        return s['lp'] if s['lp'] is not None else 0.0
    g = lambda s: lp(s) <= tau                                               # noqa: E731
    k = lambda n: (lambda s: rank[(s['q'], s['agent'])] < n)                 # noqa: E731
    rules = {'a': lambda s: True, 'g': g, 'k2': k(2), 'k3': k(3), 'g|k2': lambda s: g(s) or k(2)(s), 'g&k3': lambda s: g(s) and k(3)(s), 'g|k3': lambda s: g(s) or k(3)(s)}
    for d in (0.0, 0.25, 0.5, 1.0, 2.0):
        rules[f'm{d}'] = (lambda d: (lambda s: lp(s) <= second[s['q']] + d))(d)
    out = {}
    for name, f in list(rules.items()) + [('gp', None), ('g|k2+p', None), ('o', None)]:
        deliv, hs, us, nsp = [], [], [], []
        for q in range(Q):
            ok, n = True, 0
            for j in range(N):
                s = by[(q, j)]
                if name == 'o':
                    speak, good = s['informed'], unary_ok(s)
                elif name == 'gp':
                    speak = g(s) or s['title_second']
                    good = title_ok(s) if (not g(s) and s['title_second']) else unary_ok(s)
                elif name == 'g|k2+p':
                    first = g(s) or k(2)(s)
                    speak = first or s['title_second']                       # the title flags of the probe were computed after g alone: an approximation
                    good = title_ok(s) if (not first and s['title_second']) else unary_ok(s)
                else:
                    speak, good = f(s), unary_ok(s)
                n += int(speak)
                if s['informed']:
                    ok = ok and speak and good
                    hs.append(not speak)
                else:
                    us.append(not speak)
            deliv.append(ok)
            nsp.append(n)
        out[name] = dict(all_sup=pct(deliv), silent_holders=pct(hs), speaking_non_holders=round(100.0 - pct(us), 1), speakers=round(float(np.mean(nsp)), 2))
    # how well the scalar ranks the two holders first
    top2 = [sorted(rank[(q, j)] for j in range(N) if by[(q, j)]['informed']) == [0, 1] for q in range(Q)]
    gap = [sorted(lp(by[(q, j)]) for j in range(N))[2] - sorted(lp(by[(q, j)]) for j in range(N))[1] for q in range(Q)]
    return dict(seed=z['seed'], tau=tau, rules=out, holders_are_the_two_smallest=pct(top2), gap_2_3_median=round(float(np.median(gap)), 3))


def main(argv):
    for p in argv:
        r = readout(p)
        print(f"== seed {r['seed']} tau {r['tau']:.4f}: the two holders have the two smallest log p(none) in {r['holders_are_the_two_smallest']} % of questions; median gap between the 2nd and 3rd smallest {r['gap_2_3_median']}")
        for name, v in r['rules'].items():
            print(f"   {name:8s} all supporting sentences sent {v['all_sup']:5.1f} % | silent holders {v['silent_holders']:5.1f} % | non-holders that speak {v['speaking_non_holders']:5.1f} % | speakers per question {v['speakers']:.2f}")


if __name__ == '__main__':
    main(sys.argv[1:])
