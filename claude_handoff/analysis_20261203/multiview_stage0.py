#!/usr/bin/env python
"""multiview_stage0.py <name=preds json> [<name=preds json> ...] [--own <name>]
(Claude, 2026-12-03, D8-98 appendix 20 / D8-99; standard library + numpy; offline, reads saved predictions; nothing is fitted)

Several belief-pipeline runs on the SAME questions with the SAME agents but different first-round windows are different "views": each view
has its own candidate union and its own N x |union| table of verification scores. This script asks, with zero fitted parameters:
  - how often does the union over views contain the exact answer (ceiling), against each single view;
  - what do parameter-free fusions over views reach:
      POOL-SUM   score(c) = sum over views that contain c and over agents of s[v][i][c]
      POOL-MEAN  score(c) = mean over the views that contain c of sum_i s[v][i][c]
      VOTE       majority of the per-view ver_sum picks, ties by POOL-MEAN
      LS         the Gaussian factor graph with partial scoring: min sum (s_vic - theta_c - b_vi)^2 + lam0 sum theta^2 + kappa sum b^2,
                 unit precisions, lam0 = kappa = 1 (also the two limits kappa -> inf and kappa = 0.01); pick argmax theta
`--own <name>` adds the no-communication view stored inside that run's records (own_union / own_scores).
"""
import collections
import json
import re
import string
import sys

import numpy as np


def norm(s):
    s = ''.join(ch for ch in str(s).lower() if ch not in set(string.punctuation))
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    return ' '.join(s.split())


def ls_pick(tabs, cands, lam0, kappa):
    """tabs: list of (candidate index list, N x k score array); returns theta over cands"""
    K = len(cands)
    rows = [(v, i) for v, (idx, s) in enumerate(tabs) for i in range(s.shape[0])]
    R = len(rows)
    A = np.zeros((K + R, K + R)); b = np.zeros(K + R)
    A[np.arange(K), np.arange(K)] += lam0
    if np.isfinite(kappa):
        A[K + np.arange(R), K + np.arange(R)] += kappa
    for r, (v, i) in enumerate(rows):
        idx, s = tabs[v]
        for k, c in enumerate(idx):
            A[c, c] += 1.0; b[c] += s[i, k]
            if np.isfinite(kappa):
                A[K + r, K + r] += 1.0; A[c, K + r] += 1.0; A[K + r, c] += 1.0; b[K + r] += s[i, k]
    if not np.isfinite(kappa):
        return b[:K] / np.diag(A)[:K]
    return np.linalg.solve(A, b)[:K]


def main(argv):
    own = None
    if '--own' in argv:
        k = argv.index('--own'); own = argv[k + 1]; argv = argv[:k] + argv[k + 2:]
    views = collections.OrderedDict()
    for a in argv:
        name, path = a.split('=', 1)
        views[name] = {r['id']: r for r in json.load(open(path, encoding='utf-8'))}
    ids = [i for i in next(iter(views.values())) if all(i in v for v in views.values())]
    names = list(views) + (['own'] if own else [])
    n = len(ids)
    acc = collections.Counter(); sizes = []; mism = 0
    for qid in ids:
        gold = norm(views[next(iter(views))][qid]['gold'])
        per = []                                                # (name, [normalised candidates], N x k scores)
        for name, v in views.items():
            r = v[qid]
            per.append((name, [norm(c) for c in r['union']], np.asarray(r['ver_scores'], dtype=float)))
            mism += int(float(norm(r['picks']['ver_sum']) == gold) != float(r['ok']['ver_sum']))
        if own:
            r = views[own][qid]
            per.append(('own', [norm(c) for c in r['own_union']], np.asarray(r['own_scores'], dtype=float)))
        cands = list(dict.fromkeys(c for _, u, _ in per for c in u))
        pos = {c: k for k, c in enumerate(cands)}
        sizes.append(len(cands))
        picks = {}
        for name, u, s in per:
            tot = s.sum(0)
            picks[name] = u[int(np.argmax(tot))]
            acc['view ' + name] += picks[name] == gold
            acc['ceiling ' + name] += gold in u
        acc['ceiling union of views'] += gold in cands
        acc['oracle best view'] += any(p == gold for p in picks.values())
        pool = np.zeros(len(cands)); cnt = np.zeros(len(cands))
        for name, u, s in per:
            # a candidate can appear twice in one view after normalisation: keep the larger column sum
            best = {}
            for k, c in enumerate(u):
                best[c] = max(best.get(c, -1e9), float(s[:, k].sum()))
            for c, val in best.items():
                pool[pos[c]] += val; cnt[pos[c]] += 1
        acc['POOL-SUM'] += cands[int(np.argmax(pool))] == gold
        mean = pool / np.maximum(cnt, 1)
        acc['POOL-MEAN'] += cands[int(np.argmax(mean))] == gold
        votes = collections.Counter(picks.values())
        top = max(votes.values())
        tied = [c for c, x in votes.items() if x == top]
        acc['VOTE'] += max(tied, key=lambda c: mean[pos[c]]) == gold
        tabs = [([pos[c] for c in u], s) for _, u, s in per]
        for tag, kap in (('LS kappa=1', 1.0), ('LS kappa=inf', float('inf')), ('LS kappa=0.01', 0.01)):
            th = ls_pick(tabs, cands, 1.0, kap)
            acc[tag] += cands[int(np.argmax(th))] == gold
    print(f'n {n} views {names}; stored-flag mismatches {mism}; mean size of the union over views {np.mean(sizes):.2f}')
    for k in ['view ' + x for x in names] + ['ceiling ' + x for x in names] + ['ceiling union of views', 'oracle best view', 'POOL-SUM', 'POOL-MEAN', 'VOTE', 'LS kappa=1', 'LS kappa=inf', 'LS kappa=0.01']:
        print(f'  {k:28s} {100.0 * acc[k] / n:6.2f}')


if __name__ == '__main__':
    main(sys.argv[1:])
