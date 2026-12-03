"""pf_judge.py --runs <PF run dir> [...] [--bsp <BSP run dir> ...] [--tsup <CEIL-ORW-tsup s1> <s2>] [--read <CEIL-READ s1> <s2>] [--out x.json]

The labels of D8-98 appendix 34 (PF) from the per-question records. Written 2026-12-03 before any formal PF run. CPU only, no model.
Every run dir holds summary.json and preds_<split>_<content>_<gate>.json; the runs of one seed are pooled (a configuration must not occur
twice per seed and split). All differences are paired by question on VAL (Σ-verifier EM, ok['ver_sum']), 10,000 bootstrap resamples.
  anchor    s2/g against BSP's s2t/g (the BSP run of the seed when given, else the saved 60.00 / 59.80): reproduced when within 0.6
  primary   PAIR-FACTOR-POINTER-ADDS-BELIEF-N4   par/gp - s2/g >= +2.0 on VAL and par/gp on fresh >= the saved REF on fresh (58.20 / 58.30)
            (<= -2.0: ...-HURTS-...; else ...-NEUTRAL-...)
            PAIR-FACTOR-POINTER-POSITIVE-N4      the 95 % interval of par/gp - s2/g lies above 0
            REAL-POINTER-BEATS-CENTRALIZED-N4    par/gp >= read/all + 1.0 on VAL and >= read/all on fresh
  single    PARAGRAPH-CONTENT-{ADDS,HURTS,NEUTRAL}-N4   par/g - s2/g      (threshold 2.0)
            PAIR-FACTOR-{...}-S2-N4                      s2/gp - s2/g
            PAIR-FACTOR-{...}-PAR-N4                     par/gp - par/g
  readouts  par/o; differences against BSP's w64/a, s2t/o and the oracle windows tsup (other runs, paired by question id); the paired
            difference on the questions where the sweep changed a window (on the others the two arms sent the same windows)
A label holds only when both seeds give it."""
import json
import os
import sys

import numpy as np

REF_FRESH = {342101: 58.20, 342202: 58.30}                  # B-PTR ptr/k64 on fresh (appendix 16)
BSP_S2TG = {342101: 60.00, 342202: 59.80}                   # BSP s2t/g on VAL (leases 145 / 146)
ANCHOR_TOL = 0.6
EPS = 1e-9
PAIRS = (('par/gp - s2/g', 'par/gp', 's2/g'), ('par/g - s2/g', 'par/g', 's2/g'), ('s2/gp - s2/g', 's2/gp', 's2/g'), ('par/gp - par/g', 'par/gp', 'par/g'), ('par/gp - s2/gp', 'par/gp', 's2/gp'),
         ('par/o - s2/g', 'par/o', 's2/g'), ('par/o - par/gp', 'par/o', 'par/gp'), ('par/gp - w64/a', 'par/gp', 'w64/a'), ('par/gp - s2t/g', 'par/gp', 's2t/g'), ('s2/g - s2t/g', 's2/g', 's2t/g'),
         ('par/o - s2t/o', 'par/o', 's2t/o'), ('tsup - par/gp', 'tsup', 'par/gp'), ('tsup - par/o', 'tsup', 'par/o'))


def boot(d, n=10000, seed=20261203):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, dtype=float)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = 100.0 * d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def three(d, name, tail='-N4'):
    if d >= 2.0 - EPS:
        return f'{name}-ADDS{tail}'
    if d <= -2.0 + EPS:
        return f'{name}-HURTS{tail}'
    return f'{name}-NEUTRAL{tail}'


def load_runs(dirs, job):
    """-> {seed: {split: {config: {id: record}}}}, {seed: {split: {config: summary block}}}, {seed: [run info]}"""
    recs, sums, info = {}, {}, {}
    for d in dirs:
        s = json.load(open(os.path.join(d, 'summary.json'), encoding='utf-8'))
        if s.get('job') != job or not s.get('complete'):
            raise SystemExit(f'{d}: not a complete {job} run')
        seed = int(s['seed'])
        script = 'l8_pf.py' if job == 'pf' else 'l8_bsp.py'
        info.setdefault(seed, []).append(dict(run=d, configs=s['configs'], splits=s['splits'], gpu=s['config'].get('gpu'), script=s['scripts_sha'][script][:12], limit_eval=s['config']['limit_eval'],
                                              recv=s['recv']['sha256'][:12], verify=s['verify']['sha256'][:12], tsend=s['tsend']['sha256'][:12], gate_fit=s.get('gate_fit'),
                                              ptr_layer=s['config']['ptr_layer'], sel_layer=s['config']['sel_layer'], k_ev=s['config']['k_ev'], max_ctx=s['config']['max_ctx_tokens'],
                                              peak_gpu_gb=s['timings'].get('peak_gpu_gb'), total_s=s['timings'].get('total_s')))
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


def paired(a, b, ids=None):
    if set(a) != set(b):
        raise SystemExit('a paired comparison needs the same questions')
    ids = sorted(a) if ids is None else sorted(ids)
    if not ids:
        return dict(d=None, ci=None, won=0, lost=0, n=0)
    d = np.asarray([a[i] - b[i] for i in ids])
    lo, hi = boot(d)
    return dict(d=100.0 * float(d.mean()), ci=(lo, hi), won=int((d > 0).sum()), lost=int((d < 0).sum()), n=len(ids))


def same_windows(ra, rb):
    """share of sender slots whose sent window (silence and text) is the same in two arms, and share of questions with the same verdict"""
    n = same = agree = 0
    for i in ra:
        agree += int(ra[i]['ok']['ver_sum'] == rb[i]['ok']['ver_sum'])
        for x, y in zip(ra[i]['sent'], rb[i]['sent']):
            n += 1
            same += int(x['silent'] == y['silent'] and (x['silent'] or x['text'] == y['text']))
    return dict(slots=n, same_slots=100.0 * same / max(1, n), same_verdict=100.0 * agree / max(1, len(ra)))


def first_pass(recs, info):
    """the calibrated gate of the runs of one seed: the tau every run fitted (the runs of a seed share one GPU, so it must be one value) and the
    share of VAL sender slots whose decision before the sweep (silent1) is the same in every calibrated configuration"""
    taus = sorted({float(i['gate_fit']['tau']) for i in info if i.get('gate_fit')})
    cal = [c for c in recs.get('val', {}) if c.split('/')[1] in ('g', 'gp')]
    n = same = 0
    if len(cal) > 1:
        base = recs['val'][cal[0]]
        for i, r in base.items():
            for k, x in enumerate(r['sent']):
                n += 1
                same += int(all(recs['val'][c][i]['sent'][k].get('silent1') == x.get('silent1') for c in cal[1:]))
    return dict(taus=taus, one_tau=bool(len(taus) <= 1), configs=cal, slots=n, same_first_pass=(100.0 * same / n if n else None), gpus=sorted({str(i['gpu']) for i in info}))


def judge_seed(seed, recs, sums, bsp, tsup_dir, read_dir):
    out = dict(seed=seed, em={sp: {c: 100.0 * float(np.mean(list(ok_of(r).values()))) for c, r in recs[sp].items()} for sp in recs})
    V = {c: ok_of(r) for c, r in recs.get('val', {}).items()}
    types = {}
    for r in next(iter(recs.get('val', {}).values()), {}).values():
        types[r['id']] = str(r.get('type'))
    for c, r in (bsp or {}).get('val', {}).items():
        V[c] = ok_of(r)
        out['em']['val'][c] = 100.0 * float(np.mean(list(V[c].values())))
    read = {}
    if read_dir:
        rs = json.load(open(os.path.join(read_dir, 'summary.json'), encoding='utf-8'))
        if int(rs['seed']) != seed or rs.get('job') != 'ceil_read':
            raise SystemExit(f'{read_dir}: not the ceil_read run of seed {seed}')
        read = dict(val=rs['val']['all']['em'], fresh=rs['fresh']['all']['em'])
        out['read_all'] = read
    if tsup_dir:
        ts = json.load(open(os.path.join(tsup_dir, 'summary.json'), encoding='utf-8'))
        if int(ts['seed']) != seed or ts.get('job') != 'ceil_orw':
            raise SystemExit(f'{tsup_dir}: not the ceil_orw run of seed {seed}')
        V['tsup'] = {r['id']: float(r['ok']['ver_sum']) for r in json.load(open(os.path.join(tsup_dir, 'preds_val_orw_tsup.json'), encoding='utf-8'))}
        out['em']['val']['tsup'] = 100.0 * float(np.mean(list(V['tsup'].values())))
    if 's2/g' in V:
        a = out['em']['val']['s2/g']
        ref = out['em']['val'].get('s2t/g', BSP_S2TG[seed])
        out['anchor'] = dict(em=a, bsp=ref, bsp_from=('run' if 's2t/g' in V else 'saved'), reproduced=bool(abs(a - ref) <= ANCHOR_TOL + EPS))
        if bsp and 's2t/g' in bsp.get('val', {}):
            out['anchor'].update(same_windows(recs['val']['s2/g'], bsp['val']['s2t/g']))
    cmp_ = {}
    for name, x, y in PAIRS:
        if x in V and y in V:
            cmp_[name] = paired(V[x], V[y])
            cmp_[name]['by_type'] = {t: 100.0 * float(np.mean([V[x][i] - V[y][i] for i in V[x] if types.get(i) == t])) for t in sorted(set(types.values()))}
    for gp, g in (('par/gp', 'par/g'), ('s2/gp', 's2/g')):                   # the questions where the sweep changed a window
        if gp in V and g in V:
            ch = [i for i, r in recs['val'][gp].items() if any(x['second'] for x in r['sent'])]
            rest = [i for i in V[gp] if i not in set(ch)]
            cmp_[f'{gp} - {g} | changed'] = paired(V[gp], V[g], ch)
            cmp_[f'{gp} - {g} | unchanged'] = dict(n=len(rest), differ=int(sum(V[gp][i] != V[g][i] for i in rest)), **same_windows({i: recs['val'][gp][i] for i in rest}, {i: recs['val'][g][i] for i in rest}))
    out['paired_val'] = cmp_
    fr = out['em'].get('fresh', {})
    lab = {}
    if 'par/gp - s2/g' in cmp_ and 'par/gp' in fr:
        p = cmp_['par/gp - s2/g']
        l3 = three(p['d'], 'PAIR-FACTOR-POINTER', '-BELIEF-N4')
        if 'ADDS' in l3 and fr['par/gp'] < REF_FRESH[seed] - EPS:
            l3 = 'PAIR-FACTOR-POINTER-NEUTRAL-BELIEF-N4'                      # the fresh condition of the primary criterion
        lab['primary'] = l3
        lab['positive'] = bool(p['ci'][0] > 0.0)
    if 'par/gp' in V and 'par/gp' in fr and read:
        lab['beats_centralized'] = bool(out['em']['val']['par/gp'] >= read['val'] + 1.0 - EPS and fr['par/gp'] >= read['fresh'] - EPS)
    if 'par/g - s2/g' in cmp_:
        lab['content'] = three(cmp_['par/g - s2/g']['d'], 'PARAGRAPH-CONTENT')
    if 's2/gp - s2/g' in cmp_:
        lab['pair_s2'] = three(cmp_['s2/gp - s2/g']['d'], 'PAIR-FACTOR', '-S2-N4')
    if 'par/gp - par/g' in cmp_:
        lab['pair_par'] = three(cmp_['par/gp - par/g']['d'], 'PAIR-FACTOR', '-PAR-N4')
    out['labels'] = lab
    out['windows'] = {sp: {c: sums[sp][c].get('windows') for c in sums[sp]} for sp in sums}
    out['round1'] = {sp: {c: dict(em_agent_mean=float(np.mean(sums[sp][c]['round1']['em_agent'])), union=sums[sp][c]['union']['any_correct'], select_p=sums[sp][c]['em_variants']['select_p'],
                                  vote=sums[sp][c]['em_variants']['vote'], total_s=sums[sp][c]['timing']['total_s_per_example']) for c in sums[sp]} for sp in sums}
    return out


def both(per_seed):
    seeds = sorted(per_seed)
    out = {}
    for k in ('primary', 'positive', 'beats_centralized', 'content', 'pair_s2', 'pair_par'):
        vals = [per_seed[s]['labels'].get(k) for s in seeds]
        if len(seeds) < 2 or any(v is None for v in vals):
            out[k] = None
        elif isinstance(vals[0], bool):
            out[k] = bool(all(vals))
        else:
            out[k] = vals[0] if len(set(vals)) == 1 else 'NO LABEL (the seeds disagree: ' + ' / '.join(vals) + ')'
    return out


def take(argv, flag):
    if flag not in argv:
        return [], argv
    k = argv.index(flag)
    e = k + 1
    while e < len(argv) and not argv[e].startswith('--'):
        e += 1
    return argv[k + 1:e], argv[:k] + argv[e:]


def main(argv):
    runs, argv = take(argv, '--runs')
    bsp_dirs, argv = take(argv, '--bsp')
    tsup, argv = take(argv, '--tsup')
    read, argv = take(argv, '--read')
    outp, argv = take(argv, '--out')
    if not runs or argv:
        raise SystemExit(__doc__)
    recs, sums, info = load_runs(runs, 'pf')
    brecs, _bs, binfo = load_runs(bsp_dirs, 'bsp') if bsp_dirs else ({}, {}, {})

    def of_seed(dirs, seed, job):
        for d in dirs:
            if int(json.load(open(os.path.join(d, 'summary.json'), encoding='utf-8'))['seed']) == seed:
                return d
        return None
    res = {}
    for seed in sorted(recs):
        r = judge_seed(seed, recs[seed], sums[seed], brecs.get(seed), of_seed(tsup, seed, 'ceil_orw'), of_seed(read, seed, 'ceil_read'))
        r['runs'], r['bsp_runs'] = info[seed], binfo.get(seed, [])
        r['gate'] = first_pass(recs[seed], info[seed])
        res[seed] = r
        print(f'== seed {seed}')
        for i in info[seed]:
            print(f"   run {i['run']} ({i['gpu']}; l8_pf {i['script']}; limit {i['limit_eval']}; layers {i['ptr_layer']}/{i['sel_layer']} k_ev {i['k_ev']} ctx {i['max_ctx']}; peak {i['peak_gpu_gb']} GB; {i['total_s']} s): {i['configs']} on {i['splits']}; "
                  f"tsend {i['tsend']} recv {i['recv']} verify {i['verify']}; gate fit {i['gate_fit'] and {k: i['gate_fit'][k] for k in ('tau', 'accuracy', 'n_slots')}}")
        g = r['gate']
        print(f"   gate: tau {g['taus']} ({'one value' if g['one_tau'] else 'THE RUNS DISAGREE'}); GPUs {g['gpus']}; the decision before the sweep is the same in {g['configs']} on "
              + (f"{g['same_first_pass']:.2f} % of {g['slots']} VAL slots" if g['slots'] else 'n/a'))
        for sp in sorted(r['em']):
            print(f"   {sp:5s} EM: " + '  '.join(f'{c} {v:.2f}' for c, v in r['em'][sp].items()) + (f"  | read/all {r['read_all'][sp]:.2f}" if 'read_all' in r else ''))
        if 'anchor' in r:
            a = r['anchor']
            print(f"   anchor s2/g {a['em']:.2f} against BSP s2t/g {a['bsp']:.2f} ({a['bsp_from']}): {'reproduced' if a['reproduced'] else 'NOT reproduced'}"
                  + (f"; same windows {a['same_slots']:.2f} % of {a['slots']} slots, same verdict {a['same_verdict']:.2f} % of questions" if 'slots' in a else ''))
        for name, p in r['paired_val'].items():
            if 'unchanged' in name:
                print(f"   {name:28s} n {p['n']} verdicts that differ {p['differ']} same windows {p['same_slots']:.2f} %")
            elif p['d'] is None:
                print(f"   {name:28s} n 0")
            else:
                print(f"   {name:28s} {p['d']:+6.2f} [{p['ci'][0]:+.2f}, {p['ci'][1]:+.2f}] won {p['won']} lost {p['lost']} n {p['n']}" + (f" | by type {({k: round(v, 2) for k, v in p['by_type'].items()})}" if 'by_type' in p else ''))
        for sp in sorted(r['windows']):
            for c, w in r['windows'][sp].items():
                print(f"   {sp:5s} {c} windows {w}")
                print(f"         round 1 {r['round1'][sp][c]}")
        print(f"   -> {r['labels']}")
    b = both(res)
    print('BOTH SEEDS:', b)
    if outp:
        json.dump(dict(per_seed={str(k): v for k, v in res.items()}, both=b), open(outp[0], 'w'), indent=1)
    return res, b


if __name__ == '__main__':
    main(sys.argv[1:])
