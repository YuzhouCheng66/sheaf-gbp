"""ceil_judge.py --read <run s1> <run s2> [--orw <run s1> <run s2>] [--b4q <dir with B4q-hetero-s<seed>/preds_<split>_*.json>] [--out x.json]

The labels of D8-98 appendix 24 (CEIL) from the per-question records. Written 2026-12-03 before any formal CEIL run. CPU only, no model.
  read: paired difference (condition - all) on the same questions of the same run, 10,000 bootstrap resamples (fixed seed);
        EVIDENCE-LEVER  gold2 - all >= +5.0 on VAL and >= +2.5 on fresh;  READER-WALL  gold2 - all < +2.0 on VAL;  else EVIDENCE-SMALL
  orw : ver_sum of orw/tsup against REF (B-PTR ptr/k64, appendix 16) and B4q (appendix 19)
        ORACLE-POINTER-HEADROOM  tsup - REF >= +3.0 on VAL;  ORACLE-POINTER-BEATS-CENTRALIZED  tsup >= B4q + 1.0 on VAL
A label holds only when both seeds give it."""
import json
import os
import sys

import numpy as np

REF = {342101: dict(val=60.10, fresh=58.20), 342202: dict(val=60.50, fresh=58.30)}
B4Q = {342101: dict(val=63.3, fresh=62.6), 342202: dict(val=63.0, fresh=61.2)}
REPRO_TOL = 0.5
EPS = 1e-9


def boot(d, n=10000, seed=20261203):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, dtype=float)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = 100.0 * d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def read_label(d_val, d_fresh):
    if d_val >= 5.0 - EPS and d_fresh >= 2.5 - EPS:
        return 'EVIDENCE-LEVER'
    if d_val < 2.0 - EPS:
        return 'READER-WALL'
    return 'EVIDENCE-SMALL'


def one_read(run, b4q_dir=None):
    s = json.load(open(os.path.join(run, 'summary.json'), encoding='utf-8'))
    if s.get('job') != 'ceil_read' or not s.get('complete'):
        raise SystemExit(f'{run}: not a complete ceil_read run')
    seed = int(s['seed'])
    out = dict(seed=seed, run=run, gpu=s['config'].get('gpu'), l8_ceil=s['scripts_sha']['l8_ceil.py'][:12], reader=s['reader']['sha256'][:12] if s.get('reader') else None, limit_eval=s['config']['limit_eval'],
               read_ctx_tokens=s['config']['read_ctx_tokens'], conds=s['conds'])
    for sp in s['splits']:
        base = {r['id']: r for r in json.load(open(os.path.join(run, f'preds_{sp}_read_all.json'), encoding='utf-8'))}
        o = dict(n=len(base), all=100.0 * float(np.mean([r['em'] for r in base.values()])), saved_b4q=B4Q[seed][sp])
        o['repro_ok'] = bool(abs(o['all'] - o['saved_b4q']) <= REPRO_TOL + EPS)
        if abs(o['all'] - s[sp]['all']['em']) > 1e-9:
            raise SystemExit(f'{run} {sp}: the records do not give the summary EM')
        if b4q_dir:
            fs = [f for f in os.listdir(os.path.join(b4q_dir, f'B4q-hetero-s{seed}')) if f.startswith(f'preds_{sp}_')]
            saved = {r['id']: r for r in json.load(open(os.path.join(b4q_dir, f'B4q-hetero-s{seed}', fs[0]), encoding='utf-8'))}
            common = [i for i in base if i in saved]
            o['vs_saved'] = dict(n=len(common), same_pred=sum(base[i]['pred'] == saved[i]['pred'] for i in common), same_em=sum(int(base[i]['em']) == int(saved[i]['em']) for i in common))
        o['conds'] = {}
        for c in s['conds']:
            if c == 'all':
                continue
            recs = json.load(open(os.path.join(run, f'preds_{sp}_read_{c}.json'), encoding='utf-8'))
            d = np.asarray([float(r['em']) - float(base[r['id']]['em']) for r in recs])
            em = 100.0 * float(np.mean([r['em'] for r in recs]))
            if abs(em - s[sp][c]['em']) > 1e-9:
                raise SystemExit(f'{run} {sp} {c}: the records do not give the summary EM')
            types = sorted({str(r['type']) for r in recs})
            o['conds'][c] = dict(n=len(recs), em=em, all_same=em - 100.0 * float(d.mean()), d=100.0 * float(d.mean()), ci=boot(d), won=int((d > 0).sum()), lost=int((d < 0).sum()),
                                 by_type={t: dict(n=sum(str(r['type']) == t for r in recs), em=100.0 * float(np.mean([r['em'] for r in recs if str(r['type']) == t])),
                                                  d=100.0 * float(np.mean([float(r['em']) - float(base[r['id']]['em']) for r in recs if str(r['type']) == t]))) for t in types},
                                 paragraphs=s[sp][c]['paragraphs_mean'], prompt_tokens=s[sp][c]['prompt_tokens_mean'], truncation=s[sp][c]['truncation'], empty_paragraphs=s[sp][c]['empty_paragraphs'])
        out[sp] = o
    if 'val' in out and 'fresh' in out and 'gold2' in out['val']['conds']:
        out['label'] = read_label(out['val']['conds']['gold2']['d'], out['fresh']['conds']['gold2']['d'])
    return out


def one_orw(run):
    s = json.load(open(os.path.join(run, 'summary.json'), encoding='utf-8'))
    if s.get('job') != 'ceil_orw' or not s.get('complete'):
        raise SystemExit(f'{run}: not a complete ceil_orw run')
    seed = int(s['seed'])
    out = dict(seed=seed, run=run, gpu=s['config'].get('gpu'), l8_ceil=s['scripts_sha']['l8_ceil.py'][:12], recv=s['recv']['sha256'][:12], verify=s['verify']['sha256'][:12], limit_eval=s['config']['limit_eval'], kinds=s['kinds'])
    for sp in s['splits']:
        o = dict(ref=REF[seed][sp], b4q=B4Q[seed][sp], kinds={})
        for k in s['kinds']:
            m = s[sp][f'orw/{k}']
            recs = json.load(open(os.path.join(run, f'preds_{sp}_orw_{k}.json'), encoding='utf-8'))
            ok = np.asarray([float(r['ok']['ver_sum']) for r in recs])
            em = 100.0 * float(ok.mean())
            if abs(em - m['em']) > 1e-9:
                raise SystemExit(f'{run} {sp} {k}: the records do not give the summary EM')
            lo, hi = boot(ok)
            o['kinds'][k] = dict(n=len(recs), ver_sum=em, ci=(lo, hi), d_ref=em - REF[seed][sp], d_b4q=em - B4Q[seed][sp], variants=m['em_variants'], round1=m['round1'], union=m['union'],
                                 verifier=m.get('verifier'), windows=m['windows'], timing=m['timing'], truncation=m.get('truncation'))
        out[sp] = o
    if 'val' in out and 'tsup' in out['val']['kinds']:
        v = out['val']['kinds']['tsup']
        out['headroom'] = bool(v['d_ref'] >= 3.0 - EPS)
        out['beats_centralized'] = bool(v['d_b4q'] >= 1.0 - EPS)
    return out


def main(argv):
    argv = list(argv)
    args = dict(read=[], orw=[], b4q=None, out=None)
    cur = None
    for a in argv:
        if a in ('--read', '--orw', '--b4q', '--out'):
            cur = a[2:]
        elif cur in ('read', 'orw'):
            args[cur].append(a)
        elif cur in ('b4q', 'out'):
            args[cur] = a
        else:
            raise SystemExit(__doc__)
    res = dict(read=[one_read(r, args['b4q']) for r in args['read']], orw=[one_orw(r) for r in args['orw']])
    for o in res['read']:
        print(f"== read seed {o['seed']} ({o['run']}; {o['gpu']}; l8_ceil {o['l8_ceil']}; reader {o['reader']}; context {o['read_ctx_tokens']}; limit {o['limit_eval']})")
        for sp in ('val', 'fresh'):
            if sp not in o:
                continue
            x = o[sp]
            print(f"   {sp:5s} n {x['n']}: all {x['all']:.2f} (saved B4q {x['saved_b4q']:.1f}: {'reproduced' if x['repro_ok'] else 'NOT within ' + str(REPRO_TOL)}; {x.get('vs_saved')})")
            for c, y in x['conds'].items():
                print(f"         {c:8s} n {y['n']:4d}: EM {y['em']:.2f} | all on the same questions {y['all_same']:.2f} | difference {y['d']:+.2f} [{y['ci'][0]:+.2f}, {y['ci'][1]:+.2f}] | won {y['won']} lost {y['lost']} | "
                      f"paragraphs {y['paragraphs']:.2f} tokens {y['prompt_tokens']:.0f} | by type { {t: (v['n'], round(v['em'], 1), round(v['d'], 1)) for t, v in y['by_type'].items()} } | truncation {y['truncation']} empty {y['empty_paragraphs']}")
        print(f"   -> {o.get('label')}")
    for o in res['orw']:
        print(f"== orw seed {o['seed']} ({o['run']}; {o['gpu']}; l8_ceil {o['l8_ceil']}; recv {o['recv']} verify {o['verify']}; limit {o['limit_eval']})")
        for sp in ('val', 'fresh'):
            if sp not in o:
                continue
            for k, y in o[sp]['kinds'].items():
                print(f"   {sp:5s} {k:5s} n {y['n']}: ver_sum {y['ver_sum']:.2f} [{y['ci'][0]:.2f}, {y['ci'][1]:.2f}] | - REF {y['d_ref']:+.2f} | - B4q {y['d_b4q']:+.2f} | variants { {a: round(b, 2) for a, b in y['variants'].items()} }")
                print(f"         round 1 {y['round1']} | union {y['union']} | windows {y['windows']} | {y['timing']}")
        print(f"   -> ORACLE-POINTER-HEADROOM {o.get('headroom')}; ORACLE-POINTER-BEATS-CENTRALIZED {o.get('beats_centralized')}")
    seeds = set(REF)
    if len(res['read']) == 2 and {o['seed'] for o in res['read']} == seeds:
        labels = [o.get('label') for o in res['read']]
        print(f"BOTH SEEDS read: {labels[0] if labels[0] == labels[1] else 'EVIDENCE-SMALL (the seeds disagree: ' + str(labels) + ')'}")
        res['read_label'] = labels[0] if labels[0] == labels[1] else 'EVIDENCE-SMALL'
    if len(res['orw']) == 2 and {o['seed'] for o in res['orw']} == seeds:
        res['orw_headroom'] = all(o.get('headroom') for o in res['orw'])
        res['orw_beats_centralized'] = all(o.get('beats_centralized') for o in res['orw'])
        print(f"BOTH SEEDS orw: ORACLE-POINTER-HEADROOM {'MET' if res['orw_headroom'] else 'not met'}; ORACLE-POINTER-BEATS-CENTRALIZED {'MET' if res['orw_beats_centralized'] else 'not met'}")
    if args['out']:
        json.dump(res, open(args['out'], 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:])
