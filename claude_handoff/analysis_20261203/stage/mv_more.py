"""mv_more.py <run dir> ... : readouts for the MV result appendix (CPU, no model): timings, pooled paired bootstrap, selection anatomy"""
import json, os, sys
import numpy as np
sys.path.insert(0, 'scripts')
import l7_nagents as L7

def boot(d, n=10000, seed=20261203):
    rng = np.random.default_rng(seed); d = np.asarray(d, float)
    m = 100.0 * d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    return round(float(np.percentile(m, 2.5)), 2), round(float(np.percentile(m, 97.5)), 2)

for run in sys.argv[1:]:
    s = json.load(open(os.path.join(run, 'summary.json')))
    print('==', run, 'total_s', round(s['timings']['total_s']), 'peak_gb', round(s['timings'].get('peak_gpu_gb', 0), 1))
    pooled = []
    for sp in ('val', 'fresh'):
        o = s[sp]['mv/k64']
        print('  ', sp, 'timing', {k: round(v, 3) for k, v in o['timing'].items()}, 'bytes', {k: (round(v, 1) if isinstance(v, float) else v) for k, v in o['mv'].items() if 'bytes' in k})
        print('  ', sp, 'em_variants', {k: round(v, 2) for k, v in o['em_variants'].items() if k in ('ver_sum', 'select_p', 'vote', 'ver_select', 'ver_prior', 'ver_informed', 'ver_owner')}, 'own', {k: (round(v, 2) if isinstance(v, float) else v) for k, v in (o.get('own') or {}).items() if not isinstance(v, (list, dict))})
        recs = json.load(open(os.path.join(run, f'preds_{sp}_mv_k64.json')))
        d = [r['ok']['ver_sum'] - r['ok_base'] for r in recs]; pooled += d
        cat = dict(no_correct=0, picked_correct=0, wrong_base=0, wrong_extra=0)
        bysize = {}
        margin_lost = []
        for r in recs:
            U = r['union']; lab = [L7.em(c, r['gold']) for c in U]
            pk = U.index(r['picks']['ver_sum'])
            if not max(lab): cat['no_correct'] += 1
            elif lab[pk]: cat['picked_correct'] += 1
            elif pk < r['n_base']: cat['wrong_base'] += 1
            else: cat['wrong_extra'] += 1
            k = min(len(U), 6); b = bysize.setdefault(k, [0, 0, 0]); b[0] += 1; b[1] += int(max(lab)); b[2] += int(lab[pk])
            if max(lab) and not lab[pk]:
                S = np.asarray(r['ver_scores'], float).sum(0); best_c = max(S[i] for i in range(len(U)) if lab[i]); margin_lost.append(float(S[pk] - best_c))
        print('  ', sp, 'anatomy', cat, '| by union size (n, any, picked right)', {k: tuple(v) for k, v in sorted(bysize.items())})
        ml = np.asarray(margin_lost)
        print('  ', sp, 'lost questions: summed-score margin of the wrong pick over the best correct candidate: median %.2f, share < 1.0: %.1f %%, share < 2.0: %.1f %%' % (np.median(ml), 100 * np.mean(ml < 1.0), 100 * np.mean(ml < 2.0)))
        # where does the correct candidate rank when it is lost
        # per-agent agreement: how many of the N agents prefer the correct candidate over the picked wrong one
        votes = []
        for r in recs:
            U = r['union']; lab = [L7.em(c, r['gold']) for c in U]; pk = U.index(r['picks']['ver_sum'])
            if max(lab) and not lab[pk]:
                S = np.asarray(r['ver_scores'], float); ci = max((i for i in range(len(U)) if lab[i]), key=lambda i: S[:, i].sum())
                votes.append(int((S[:, ci] > S[:, pk]).sum()))
        print('  ', sp, 'lost questions: number of agents (of 4) that score the correct candidate above the wrong pick:', {k: votes.count(k) for k in range(5)})
    print('   pooled VAL+fresh paired MV - base: %+.2f' % (100 * np.mean(pooled)), boot(pooled))
