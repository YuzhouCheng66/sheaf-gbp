"""ssh_judge.py --bsp <BSP run dir> [...] --ssh <SSH eval run dir> [...] --tsup <CEIL-ORW-tsup s1> <s2> --read <CEIL-READ s1> <s2> [--out x.json]

The labels of D8-98 appendix 31 (SSH) from the per-question records. Written 2026-12-03 before any SSH evaluation. CPU only, no model.
The BSP runs are read by bsp_judge.load_runs (appendix 29); an SSH run holds summary.json (job ssh) and preds_<split>_ssh.json.
All differences are paired by question (the Σ-verifier EM, ok['ver_sum']), 10,000 bootstrap resamples.
  best      the real BSP arm of the seed with the highest VAL EM among w64/a, s2t/g, s2t/a (ties: the first in that order)
  primary   TRAINED-POINTER-ADDS-BELIEF-N4     ssh - best >= +2.0 on VAL, and ssh on fresh >= s2t/g on fresh and >= the saved REF on fresh
            (<= -2.0: TRAINED-POINTER-HURTS-BELIEF-N4; else TRAINED-POINTER-NEUTRAL-BELIEF-N4)
            TRAINED-POINTER-BEATS-CENTRALIZED-N4 ssh >= read/all + 1.0 on VAL and >= read/all on fresh
  readouts  the share of the gap that is recovered, (ssh - w64/a) / (tsup - w64/a); ssh against every BSP arm and tsup, by question type;
            the fresh differences; windows; round 1; the dev check of the run
A label holds only when both seeds give it."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bsp_judge as BJ  # noqa: E402

REAL = ('w64/a', 's2t/g', 's2t/a')
EPS = BJ.EPS


def load_ssh(dirs):
    """-> {seed: {split: {id: record}}}, {seed: summary}"""
    recs, sums = {}, {}
    for d in dirs:
        s = json.load(open(os.path.join(d, 'summary.json'), encoding='utf-8'))
        if s.get('job') != 'ssh' or not s.get('complete'):
            raise SystemExit(f'{d}: not a complete ssh run')
        seed = int(s['seed'])
        if seed in sums:
            raise SystemExit(f'seed {seed}: two ssh runs')
        sums[seed] = dict(s, run=d)
        for sp in s['splits']:
            rr = json.load(open(os.path.join(d, f'preds_{sp}_ssh.json'), encoding='utf-8'))
            em = 100.0 * float(np.mean([r['ok']['ver_sum'] for r in rr]))
            if abs(em - s[sp]['ssh']['em']) > 1e-9:
                raise SystemExit(f'{d} {sp}: the records do not give the summary EM')
            recs.setdefault(seed, {})[sp] = {r['id']: r for r in rr}
    return recs, sums


def best_arm(em_val):
    """the real BSP arm with the highest VAL EM (ties: the first of REAL); None unless all three are there"""
    if any(c not in em_val for c in REAL):
        return None
    return max(REAL, key=lambda c: (em_val[c], -REAL.index(c)))


def judge_seed(seed, bsp, ssh, ssum, tsup_dir, read_dir):
    V = {c: BJ.ok_of(r) for c, r in bsp.get('val', {}).items()}
    F = {c: BJ.ok_of(r) for c, r in bsp.get('fresh', {}).items()}
    V['ssh'] = BJ.ok_of(ssh['val'])
    if 'fresh' in ssh:
        F['ssh'] = BJ.ok_of(ssh['fresh'])
    mean = lambda d: 100.0 * float(np.mean(list(d.values())))               # noqa: E731
    out = dict(seed=seed, em=dict(val={c: mean(v) for c, v in V.items()}, fresh={c: mean(v) for c, v in F.items()}))
    read, types = {}, {r['id']: str(r.get('type')) for r in ssh['val'].values()}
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
        out['em']['val']['tsup'] = mean(V['tsup'])

    def cmp(x, y, T):
        c = BJ.paired(T[x], T[y])
        if T is V:
            c['by_type'] = {t: 100.0 * float(np.mean([T[x][i] - T[y][i] for i in T[x] if types[i] == t])) for t in sorted(set(types.values()))}
        return c
    out['paired_val'] = {f'ssh - {c}': cmp('ssh', c, V) for c in REAL + ('s2t/o', 'w64/o') if c in V}
    if 'tsup' in V:
        out['paired_val']['tsup - ssh'] = cmp('tsup', 'ssh', V)
    out['paired_fresh'] = {f'ssh - {c}': cmp('ssh', c, F) for c in REAL if c in F and 'ssh' in F}
    best = best_arm(out['em']['val'])
    out['best'] = best
    lab = {}
    fr = out['em']['fresh']
    if best is not None and 'ssh' in fr and 's2t/g' in fr:
        d = out['paired_val'][f'ssh - {best}']['d']
        l3 = BJ.three(d, 'TRAINED-POINTER')
        if l3.endswith('ADDS') and (fr['ssh'] < fr['s2t/g'] - EPS or fr['ssh'] < BJ.REF[seed]['fresh'] - EPS):
            l3 = 'TRAINED-POINTER-NEUTRAL'                                    # the fresh conditions of the primary criterion
        lab['primary'] = l3 + '-BELIEF-N4'
    if read and 'ssh' in fr:
        lab['beats_centralized'] = bool(out['em']['val']['ssh'] >= read['val'] + 1.0 - EPS and fr['ssh'] >= read['fresh'] - EPS)
    out['labels'] = lab
    if 'tsup' in V and 'w64/a' in V:
        gap = out['em']['val']['tsup'] - out['em']['val']['w64/a']
        out['closure'] = dict(gap=gap, recovered=out['em']['val']['ssh'] - out['em']['val']['w64/a'],
                              share=((out['em']['val']['ssh'] - out['em']['val']['w64/a']) / gap if abs(gap) > EPS else None))
    out['windows'] = {sp: ssum[sp]['ssh'].get('windows') for sp in ssum['splits']}
    out['round1'] = {sp: dict(em_agent_mean=float(np.mean(ssum[sp]['ssh']['round1']['em_agent'])), union=ssum[sp]['ssh']['union']['any_correct'], select_p=ssum[sp]['ssh']['em_variants']['select_p'],
                              vote=ssum[sp]['ssh']['em_variants']['vote'], total_s=ssum[sp]['ssh']['timing']['total_s_per_example']) for sp in ssum['splits']}
    out['run'] = dict(run=ssum['run'], gpu=ssum['config'].get('gpu'), l8_ssh=ssum['scripts_sha']['l8_ssh.py'][:12], limit_eval=ssum['config']['limit_eval'], head=ssum['head'], dev_check={k: ssum['dev_check'][k] for k in ('exact_here', 'exact_fit', 'diff', 'ok')},
                      recv=ssum['recv']['sha256'][:12], verify=ssum['verify']['sha256'][:12], tsend=ssum['tsend']['sha256'][:12])
    return out


def main(argv):
    args = dict(bsp=[], ssh=[], tsup=[], read=[], out=None)
    cur = None
    for a in argv:
        if a in ('--bsp', '--ssh', '--tsup', '--read', '--out'):
            cur = a[2:]
        elif cur in ('bsp', 'ssh', 'tsup', 'read'):
            args[cur].append(a)
        elif cur == 'out':
            args['out'] = a
        else:
            raise SystemExit(__doc__)
    brecs, _bsums, binfo = BJ.load_runs(args['bsp'])
    srecs, ssums = load_ssh(args['ssh'])

    def of_seed(dirs, seed):
        for d in dirs:
            if int(json.load(open(os.path.join(d, 'summary.json'), encoding='utf-8'))['seed']) == seed:
                return d
        return None
    res = dict(seeds=[], bsp_runs=binfo)
    for seed in sorted(srecs):
        o = judge_seed(seed, brecs.get(seed, {}), srecs[seed], ssums[seed], of_seed(args['tsup'], seed), of_seed(args['read'], seed))
        res['seeds'].append(o)
        print(f'== seed {seed}')
        print(f"   ssh run {o['run']}")
        for sp in ('val', 'fresh'):
            print(f"   {sp:5s} EM: " + '  '.join(f'{c} {v:.2f}' for c, v in o['em'][sp].items()) + (f"  | read/all {o['read_all'][sp]:.2f}" if 'read_all' in o else '') + f"  | saved REF {BJ.REF[seed][sp]:.2f}")
        print(f"   best real BSP arm on VAL: {o['best']}")
        for sp, tab in (('val', o['paired_val']), ('fresh', o['paired_fresh'])):
            for name, c in tab.items():
                print(f"   {sp:5s} {name:14s} {c['d']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}] won {c['won']} lost {c['lost']}" + (f" | by type { {t: round(v, 2) for t, v in c['by_type'].items()} }" if 'by_type' in c else ''))
        if 'closure' in o:
            print(f"   gap tsup - w64/a {o['closure']['gap']:+.2f}, recovered {o['closure']['recovered']:+.2f}, share {o['closure']['share']}")
        for sp in o['windows']:
            print(f"   {sp:5s} windows {o['windows'][sp]}")
            print(f"         round 1 {o['round1'][sp]}")
        print(f"   -> {o['labels']}")
    if len(res['seeds']) == 2 and {o['seed'] for o in res['seeds']} == set(BJ.REF):
        a, b = (o['labels'] for o in res['seeds'])
        both = {}
        for k in sorted(set(a) & set(b)):
            if k == 'beats_centralized':
                both[k] = bool(a[k] and b[k])
            else:
                both[k] = a[k] if a[k] == b[k] else f'no label holds on both seeds ({a[k]} / {b[k]})'
        res['both'] = both
        print(f'BOTH SEEDS: {both}')
    if args['out']:
        json.dump(res, open(args['out'], 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:])
