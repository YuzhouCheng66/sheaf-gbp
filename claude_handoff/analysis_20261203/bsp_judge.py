"""bsp_judge.py --runs <BSP run dir> [...] --tsup <CEIL-ORW-tsup s1> <s2> --read <CEIL-READ s1> <s2> [--out x.json]

The labels of D8-98 appendix 29 (BSP) from the per-question records. Written 2026-12-03 before any formal BSP run. CPU only, no model.
Every run dir holds summary.json and preds_<split>_<content>_<gate>.json; the runs of one seed are pooled (a configuration must not occur
twice per seed and split). All differences are paired by question on VAL (Σ-verifier EM, ok['ver_sum']), 10,000 bootstrap resamples.
  anchor   w64/a against the saved REF (appendix 16), reproduced when within 0.6
  primary  SENTENCE-POINTER-ADDS-BELIEF-N4   s2t/g - w64/a >= +2.0 on VAL and s2t/g on fresh >= the saved REF on fresh
           (<= -2.0: SENTENCE-POINTER-HURTS-BELIEF-N4; else SENTENCE-POINTER-NEUTRAL-BELIEF-N4)
           REAL-POINTER-BEATS-CENTRALIZED-N4 s2t/g >= read/all + 1.0 on VAL and >= read/all on fresh (read/all of the CEIL run)
  gate     CALIBRATED-GATE-ADDS-BELIEF-N4    s2t/g - s2t/a >= +2.0 (<= -2.0 HURTS, else NEUTRAL)
  gap      G = w64/o - w64/a, F = s2t/o - w64/o, R = tsup - s2t/o; the piece that is the largest and >= +2.0 names the gap
           (GAP-IS-GATE / GAP-IS-FORMAT / GAP-IS-SELECTION), else GAP-MIXED
A label holds only when both seeds give it."""
import json
import os
import sys

import numpy as np

REF = {342101: dict(val=60.10, fresh=58.20), 342202: dict(val=60.50, fresh=58.30)}
ANCHOR_TOL = 0.6
EPS = 1e-9
GAP_NAMES = dict(G='GAP-IS-GATE', F='GAP-IS-FORMAT', R='GAP-IS-SELECTION')


def boot(d, n=10000, seed=20261203):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, dtype=float)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = 100.0 * d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def three(d, name):
    if d >= 2.0 - EPS:
        return f'{name}-ADDS'
    if d <= -2.0 + EPS:
        return f'{name}-HURTS'
    return f'{name}-NEUTRAL'


def gap_label(G, F, R):
    v = dict(G=G, F=F, R=R)
    top = max(v, key=lambda k: v[k])
    if v[top] >= 2.0 - EPS and sum(1 for k in v if v[k] >= v[top] - EPS) == 1:
        return GAP_NAMES[top]
    return 'GAP-MIXED'


def load_runs(dirs):
    """-> {seed: {split: {config: {id: record}}}}, {seed: {split: {config: summary block}}}, {seed: [run info]}"""
    recs, sums, info = {}, {}, {}
    for d in dirs:
        s = json.load(open(os.path.join(d, 'summary.json'), encoding='utf-8'))
        if s.get('job') != 'bsp' or not s.get('complete'):
            raise SystemExit(f'{d}: not a complete bsp run')
        seed = int(s['seed'])
        info.setdefault(seed, []).append(dict(run=d, configs=s['configs'], splits=s['splits'], gpu=s['config'].get('gpu'), l8_bsp=s['scripts_sha']['l8_bsp.py'][:12], limit_eval=s['config']['limit_eval'],
                                              recv=s['recv']['sha256'][:12], verify=s['verify']['sha256'][:12], tsend=s['tsend']['sha256'][:12], gate_fit=s.get('gate_fit'),
                                              ptr_layer=s['config']['ptr_layer'], sel_layer=s['config']['sel_layer'], k_ev=s['config']['k_ev'], max_ctx=s['config']['max_ctx_tokens']))
        for sp in s['splits']:
            for c in s['configs']:
                content, gate = c.split('/')
                rr = json.load(open(os.path.join(d, f'preds_{sp}_{content}_{gate}.json'), encoding='utf-8'))
                slot = recs.setdefault(seed, {}).setdefault(sp, {})
                if c in slot:
                    raise SystemExit(f'seed {seed} {sp} {c}: given twice')
                slot[c] = {r['id']: r for r in rr}
                em = 100.0 * float(np.mean([r['ok']['ver_sum'] for r in rr]))
                if abs(em - s[sp][c]['em']) > 1e-9:
                    raise SystemExit(f'{d} {sp} {c}: the records do not give the summary EM')
                sums.setdefault(seed, {}).setdefault(sp, {})[c] = s[sp][c]
    return recs, sums, info


def ok_of(recs):
    return {i: float(r['ok']['ver_sum']) for i, r in recs.items()}


def paired(a, b):
    ids = sorted(a)
    if set(ids) != set(b):
        raise SystemExit('a paired comparison needs the same questions')
    d = np.asarray([a[i] - b[i] for i in ids])
    lo, hi = boot(d)
    return dict(d=100.0 * float(d.mean()), ci=(lo, hi), won=int((d > 0).sum()), lost=int((d < 0).sum()), n=len(ids))


def judge_seed(seed, recs, sums, tsup_dir, read_dir):
    out = dict(seed=seed, em={sp: {c: 100.0 * float(np.mean(list(ok_of(r).values()))) for c, r in recs[sp].items()} for sp in recs})
    V = {c: ok_of(r) for c, r in recs.get('val', {}).items()}
    read = {}
    if read_dir:
        rs = json.load(open(os.path.join(read_dir, 'summary.json'), encoding='utf-8'))
        if int(rs['seed']) != seed or rs.get('job') != 'ceil_read':
            raise SystemExit(f'{read_dir}: not the ceil_read run of seed {seed}')
        read = dict(val=rs['val']['all']['em'], fresh=rs['fresh']['all']['em'])
        types = {r['id']: str(r['type']) for r in json.load(open(os.path.join(read_dir, 'preds_val_read_all.json'), encoding='utf-8'))}
        out['read_all'] = read
    else:
        types = {}
    if tsup_dir:
        ts = json.load(open(os.path.join(tsup_dir, 'summary.json'), encoding='utf-8'))
        if int(ts['seed']) != seed or ts.get('job') != 'ceil_orw':
            raise SystemExit(f'{tsup_dir}: not the ceil_orw run of seed {seed}')
        V['tsup'] = {r['id']: float(r['ok']['ver_sum']) for r in json.load(open(os.path.join(tsup_dir, 'preds_val_orw_tsup.json'), encoding='utf-8'))}
        out['em']['val']['tsup'] = 100.0 * float(np.mean(list(V['tsup'].values())))
    if 'w64/a' in V:
        a = out['em']['val']['w64/a']
        out['anchor'] = dict(em=a, saved=REF[seed]['val'], reproduced=bool(abs(a - REF[seed]['val']) <= ANCHOR_TOL + EPS))
    cmp_ = {}
    for name, x, y in (('s2t/g - w64/a', 's2t/g', 'w64/a'), ('s2t/a - w64/a', 's2t/a', 'w64/a'), ('s2t/g - s2t/a', 's2t/g', 's2t/a'), ('s2t/n - w64/a', 's2t/n', 'w64/a'),
                       ('G = w64/o - w64/a', 'w64/o', 'w64/a'), ('F = s2t/o - w64/o', 's2t/o', 'w64/o'), ('R = tsup - s2t/o', 'tsup', 's2t/o'), ('tsup - w64/a', 'tsup', 'w64/a'),
                       ('s2t/o - s2t/g', 's2t/o', 's2t/g'), ('tsup - s2t/g', 'tsup', 's2t/g')):
        if x in V and y in V:
            cmp_[name] = paired(V[x], V[y])
            if types:
                cmp_[name]['by_type'] = {t: 100.0 * float(np.mean([V[x][i] - V[y][i] for i in V[x] if types[i] == t])) for t in sorted(set(types.values()))}
    out['paired_val'] = cmp_
    fr = out['em'].get('fresh', {})
    lab = {}
    if 's2t/g - w64/a' in cmp_ and 's2t/g' in fr:
        d = cmp_['s2t/g - w64/a']['d']
        l3 = three(d, 'SENTENCE-POINTER')
        if l3.endswith('ADDS') and fr['s2t/g'] < REF[seed]['fresh'] - EPS:
            l3 = 'SENTENCE-POINTER-NEUTRAL'                                   # the fresh condition of the primary criterion
        lab['primary'] = l3 + '-BELIEF-N4'
    if 's2t/g' in V and 's2t/g' in fr and read:
        lab['beats_centralized'] = bool(out['em']['val']['s2t/g'] >= read['val'] + 1.0 - EPS and fr['s2t/g'] >= read['fresh'] - EPS)
    if 's2t/g - s2t/a' in cmp_:
        lab['gate'] = three(cmp_['s2t/g - s2t/a']['d'], 'CALIBRATED-GATE') + '-BELIEF-N4'
    if all(k in cmp_ for k in ('G = w64/o - w64/a', 'F = s2t/o - w64/o', 'R = tsup - s2t/o')):
        lab['gap'] = gap_label(cmp_['G = w64/o - w64/a']['d'], cmp_['F = s2t/o - w64/o']['d'], cmp_['R = tsup - s2t/o']['d'])
    out['labels'] = lab
    out['windows'] = {sp: {c: sums[sp][c].get('windows') for c in sums[sp]} for sp in sums}
    out['round1'] = {sp: {c: dict(em_agent_mean=float(np.mean(sums[sp][c]['round1']['em_agent'])), union=sums[sp][c]['union']['any_correct'], select_p=sums[sp][c]['em_variants']['select_p'],
                                  vote=sums[sp][c]['em_variants']['vote'], total_s=sums[sp][c]['timing']['total_s_per_example']) for c in sums[sp]} for sp in sums}
    return out


def main(argv):
    args = dict(runs=[], tsup=[], read=[], out=None)
    cur = None
    for a in argv:
        if a in ('--runs', '--tsup', '--read', '--out'):
            cur = a[2:]
        elif cur in ('runs', 'tsup', 'read'):
            args[cur].append(a)
        elif cur == 'out':
            args['out'] = a
        else:
            raise SystemExit(__doc__)
    recs, sums, info = load_runs(args['runs'])

    def of_seed(dirs, seed):
        for d in dirs:
            if int(json.load(open(os.path.join(d, 'summary.json'), encoding='utf-8'))['seed']) == seed:
                return d
        return None
    res = dict(seeds=[], runs=info)
    for seed in sorted(recs):
        o = judge_seed(seed, recs[seed], sums[seed], of_seed(args['tsup'], seed), of_seed(args['read'], seed))
        res['seeds'].append(o)
        print(f'== seed {seed}')
        for r in info[seed]:
            print(f"   run {r['run']} ({r['gpu']}; l8_bsp {r['l8_bsp']}; limit {r['limit_eval']}; layers {r['ptr_layer']}/{r['sel_layer']} k_ev {r['k_ev']} ctx {r['max_ctx']}): {r['configs']} on {r['splits']}; "
                  f"tsend {r['tsend']} recv {r['recv']} verify {r['verify']}; gate fit {None if not r['gate_fit'] else {k: r['gate_fit'][k] for k in ('tau', 'accuracy', 'n_slots')}}")
        for sp in o['em']:
            print(f"   {sp:5s} EM: " + '  '.join(f'{c} {v:.2f}' for c, v in o['em'][sp].items()) + (f"  | read/all {o['read_all'][sp]:.2f}" if 'read_all' in o else '') + f"  | saved REF {REF[seed][sp]:.2f}")
        if 'anchor' in o:
            print(f"   anchor w64/a {o['anchor']['em']:.2f} against the saved {o['anchor']['saved']:.2f}: {'reproduced' if o['anchor']['reproduced'] else 'NOT within ' + str(ANCHOR_TOL)}")
        for name, c in o['paired_val'].items():
            print(f"   {name:18s} {c['d']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}] won {c['won']} lost {c['lost']}" + (f" | by type { {t: round(v, 2) for t, v in c['by_type'].items()} }" if 'by_type' in c else ''))
        for sp in o['windows']:
            for c, w in o['windows'][sp].items():
                print(f"   {sp:5s} {c} windows {w}")
                print(f"         round 1 {o['round1'][sp][c]}")
        print(f"   -> {o['labels']}")
    if len(res['seeds']) == 2 and {o['seed'] for o in res['seeds']} == set(REF):
        a, b = (o['labels'] for o in res['seeds'])
        both = {}
        for k in sorted(set(a) & set(b)):
            if k == 'beats_centralized':
                both[k] = bool(a[k] and b[k])
            elif k == 'gap':
                both[k] = a[k] if a[k] == b[k] else 'GAP-MIXED'
            else:
                both[k] = a[k] if a[k] == b[k] else f'no label holds on both seeds ({a[k]} / {b[k]})'
        res['both'] = both
        print(f'BOTH SEEDS: {both}')
    if args['out']:
        json.dump(res, open(args['out'], 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:])
