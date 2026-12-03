"""mv_stage0b.py <seed> : exploratory offline readouts on the MV records (no criteria, no fitted parameter; CPU, no model):
 (1) the same-base centralized reader B4q on the questions MV loses / wins; (2) lexical support: in how many agents' shards does the
 normalised candidate string occur, and what would the parameter-free rule "arg max of ver_sum among the supported candidates" give."""
import json, sys
import numpy as np
sys.path.insert(0, 'scripts')
import l7_nagents as L7

seed = sys.argv[1]
for sp in ('val', 'fresh'):
    recs = json.load(open(f'runs/l8/MV-N4-s{seed}/preds_{sp}_mv_k64.json'))
    b4 = {r['id']: float(r['em']) for r in json.load(open(f'runs/l8_views/B4q-hetero-s{seed}/preds_{sp}_Qwen_Qwen3-1.7B.json'))}
    exs = {json.loads(l)['id']: json.loads(l) for l in open(f'hotpot/splits_l7/{sp}_N4.jsonl')}
    N = 4
    cat = {}
    sup_rows = []            # (support count, label, in base)
    rule = dict(sup=[], sup_base=[], ver=[], base=[], sup_or_yes=[])
    lost_sup = dict(n=0, corr_sup=0, pick_sup=0, corr_sup_pick_not=0, corr_not_pick_sup=0)
    yn = 0
    for r in recs:
        ex = exs[r['id']]
        shards = [L7.norm(L7.doc_parts(ex, i)[0]) for i in range(N)]
        U = r['union']; lab = [L7.em(c, r['gold']) for c in U]
        S = np.asarray(r['ver_scores'], float).sum(0)
        pk = U.index(r['picks']['ver_sum']); nb = r['n_base']
        sup = [sum(1 for s in shards if L7.norm(c) and (' ' + L7.norm(c) + ' ') in (' ' + s + ' ')) for c in U]
        isyn = L7.norm(r['gold']) in ('yes', 'no'); yn += int(isyn)
        for ci in range(len(U)):
            sup_rows.append((sup[ci], lab[ci], ci < nb, isyn))
        key = 'no_correct' if not max(lab) else ('picked_correct' if lab[pk] else 'lost')
        c = cat.setdefault(key, [0, 0.0]); c[0] += 1; c[1] += b4.get(r['id'], 0.0)
        ok = [ci for ci in range(len(U)) if sup[ci] > 0 or L7.norm(U[ci]) in ('yes', 'no')]
        p2 = max(ok, key=lambda ci: S[ci]) if ok else pk
        okb = [ci for ci in ok if ci < nb]
        p3 = max(okb, key=lambda ci: S[ci]) if okb else max(range(nb), key=lambda ci: S[ci])
        rule['sup'].append(lab[p2]); rule['sup_base'].append(lab[p3]); rule['ver'].append(lab[pk]); rule['base'].append(r['ok_base'])
        if key == 'lost':
            ci = max((i for i in range(len(U)) if lab[i]), key=lambda i: S[i])
            lost_sup['n'] += 1; lost_sup['corr_sup'] += int(sup[ci] > 0); lost_sup['pick_sup'] += int(sup[pk] > 0)
            lost_sup['corr_sup_pick_not'] += int(sup[ci] > 0 and sup[pk] == 0); lost_sup['corr_not_pick_sup'] += int(sup[ci] == 0 and sup[pk] > 0)
    A = np.asarray([(a, b) for a, b, _c, y in sup_rows if not y], float)
    print(f'== seed {seed} {sp}: n {len(recs)} (yes/no questions {yn})')
    print('   centralized reader B4q EM by MV outcome:', {k: (v[0], round(100 * v[1] / max(1, v[0]), 1)) for k, v in cat.items()}, '| all', round(100 * np.mean([b4[r['id']] for r in recs]), 2))
    print('   candidates of non-yes/no questions: supported (string occurs in >= 1 shard) %.1f %%; correct | supported %.1f %%, correct | unsupported %.1f %%; AUROC of the support count %.3f' % (
        100 * np.mean(A[:, 0] > 0), 100 * A[A[:, 0] > 0, 1].mean(), 100 * A[A[:, 0] == 0, 1].mean() if (A[:, 0] == 0).any() else float('nan'), L7.auroc(list(A[:, 0]), list(A[:, 1]))))
    print('   lost questions:', lost_sup)
    print('   EM: ver_sum (MV) %.2f | base %.2f | arg max among supported candidates (extended) %.2f | among supported base candidates %.2f' % tuple(100 * np.mean(rule[k]) for k in ('ver', 'base', 'sup', 'sup_base')))
