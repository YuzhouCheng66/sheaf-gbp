#!/usr/bin/env python
"""bptr_table.py <run dir> [<run dir> ...]   (Claude, 2026-12-03, D8-98 appendix 3 readout; standard library only)

One line per (run, split, configuration) of a B-PTR run (l8_bptr.py summary.json): the second-round answers (sum of verification
scores, select_p, vote), the first round (mean agent EM, any agent correct), the candidate union, the verifier AUROC by reader
(informed / ignorant), the EM by the owner of the answer (agents pooled / none), seconds per example, wire bytes, "(none)" rate.
"""
import json
import os
import sys


def f(x, d=2):
    return '  -  ' if x is None else f'{x:.{d}f}'


def rows(run):
    s = json.load(open(os.path.join(run, 'summary.json'), encoding='utf-8'))
    name = os.path.basename(os.path.normpath(run))
    for split in ('val', 'fresh'):
        for cfg, r in s.get(split, {}).items():
            ev, r1, un = r['em_variants'], r['round1'], r['union']
            vb = r['verifier']['by_rel']
            own = r.get('em_by_owner', {})
            n_ag = sum(v['n'] for k, v in own.items() if k != 'none')
            by_owner = sum(v['n'] * v['ver_sum'] for k, v in own.items() if k != 'none') / max(1, n_ag)
            yield (f'{name:18s} {split:5s} {cfg:9s} n {r["n"]:4d} | sum {f(ev["ver_sum"])} sel_p {f(ev["select_p"])} vote {f(ev["vote"])} prior {f(ev.get("ver_prior"))} | '
                   f'round1 {f(sum(r1["em_agent"]) / len(r1["em_agent"]))} any {f(r1["either_correct"])} | union {f(un["any_correct"])} size {f(un["size_mean"])} | '
                   f'auroc inf {f((vb.get("informed") or {}).get("auroc"), 3)} ign {f((vb.get("ignorant") or {}).get("auroc"), 3)} | '
                   f'owner: some {f(by_owner)} (n {n_ag}) none {f(own.get("none", {}).get("ver_sum"))} (n {own.get("none", {}).get("n")}) | '
                   f's/ex {f(r["timing"]["total_s_per_example"], 3)} wire B {f(r["bytes"]["wire_bytes"], 0)} none {f(r.get("none_rate"), 3)} doc_ctx {r.get("doc_ctx")}')


if __name__ == '__main__':
    for run in sys.argv[1:]:
        for line in rows(run):
            print(line)
