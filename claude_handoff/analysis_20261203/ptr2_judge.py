"""ptr2_judge.py --n2 <PTR2-N2 run> <PTR2-N2 run> --n4 <PTR2-N4 run> ... [--n4b <PTR2B-N4 run> ...] [--gen4 seed=preds_val.json[,preds_fresh.json] ...] [--out x.json]

The labels of D8-98 appendices 7 and 8 (PTR2) and the corrected numbers of the appendix-1 labels, from the saved per-question answers.
Written 2026-12-03 after the N=2 runs and the first N=4 run had ended (their log lines were known); it only applies the thresholds that
appendices 1, 7 and 8 fixed before any PTR2 run. CPU only, no model.
Every run directory holds summary.json and preds_<split>.json (one record per question: id, gold, owner, tops = {config: [answer of agent i]}).
EM is recomputed from the answers (SQuAD normalisation, as l1_text.em) and must reproduce the summary. All differences are per-agent mean EM
on VAL, paired by question (the N agents of a question stay together), 10,000 bootstrap resamples; a label holds only when both seeds give it.
  N=2   SENTENCE-POINTER-ADDS-N2      ptrs/2 - ptr/64 >= +2
        text                          ptrs/2 - gen: >= +2 and fresh >= 0 POINTER-BEATS-TEXT-N2; |d| < 2 POINTER-TIES-TEXT-N2; <= -2 TEXT-BEATS-POINTER-N2
        appendix 1 (corrected runs)   POINTER-FREE ptr/64 >= gen - 2; ONSET-ATTENTION-ADDS ptr/64 - ptrq/64 >= +2; PLAN-POINTER-ADDS ptr/64 - b0win/64 >= +2
  N=4   NONE-GATE-{HURTS,HELPS,NEUTRAL}-N4       ptra/64 - ptr/64 (>= +2 the gate hurts; <= -2 it helps)
        SENTENCE-POINTER-ADDS-N4                 ptrsa/2 - ptra/64 >= +2
        text                                     ptrsa/2 - gen as above (-N4)
        CALIBRATED-GATE-{ADDS,HURTS,NEUTRAL}-N4  ptrg/64 - max(ptr/64, ptra/64)
        POINTER-G-...-N4                         ptrsg/2 - gen as above
        appendix 1 (corrected runs, from PTR2B)  ptr/64 against ptrq/64 and b0win/64 as for N=2
gen at N=4: the run that recomputes it (PTR2B of seed 342202), or saved answers given with --gen4 (a file of records with id and either
`tops` = {'gen': [...]} or `tops` = [...]); without per-question answers the D8-97 number is used and the difference has no interval."""
import json
import os
import re
import string
import sys

import numpy as np

ARTICLES = re.compile(r'\b(a|an|the)\b')
PUNCT = set(string.punctuation)
GEN4_SAVED = {342101: dict(val=52.42, fresh=52.4), 342202: dict(val=51.38, fresh=51.8)}       # D8-97 (appendix 7 uses the VAL numbers)
EPS = 1e-9


def norm(s):
    s = ''.join(ch for ch in str(s).lower() if ch not in PUNCT)
    return ' '.join(ARTICLES.sub(' ', s).split())


def load_run(d):
    s = json.load(open(os.path.join(d, 'summary.json'), encoding='utf-8'))
    if s.get('job') != 'ptr' or not s.get('complete'):
        raise SystemExit(f'{d}: not a complete l8_ptr run')
    out = dict(dir=d, seed=int(s['seed']), N=int(s['n_agents']), summary=s, em={}, owner={})
    for sp in ('val', 'fresh'):
        recs = json.load(open(os.path.join(d, f'preds_{sp}.json'), encoding='utf-8'))
        ids = [r['id'] for r in recs]
        if len(set(ids)) != len(ids):
            raise SystemExit(f'{d} {sp}: repeated ids')
        out['owner'][sp] = {r['id']: r['owner'] for r in recs}
        out['em'][sp] = {}
        for c in recs[0]['tops']:
            e = {r['id']: np.asarray([float(norm(t) == norm(r['gold'])) for t in r['tops'][c]]) for r in recs}
            out['em'][sp][c] = e
            m = 100.0 * float(np.mean([v.mean() for v in e.values()]))
            if abs(m - s[sp][c]['em']) > 1e-6:
                raise SystemExit(f'{d} {sp} {c}: recomputed EM {m:.4f} is not the summary EM {s[sp][c]["em"]:.4f}')
    return out


def mean(e):
    return 100.0 * float(np.mean([v.mean() for v in e.values()]))


def paired(a, b, owner=None, n_boot=10000, seed=20261203):
    ids = sorted(a)
    if set(ids) != set(b):
        raise SystemExit('a paired comparison needs the same questions')
    A, B = np.stack([a[i] for i in ids]), np.stack([b[i] for i in ids])
    d = (A - B).mean(1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bs = 100.0 * d[idx].mean(1)
    out = dict(d=100.0 * float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=len(ids))
    if owner is not None:
        N = A.shape[1]
        for bk in ('own', 'other', 'none'):
            m = np.asarray([[('none' if owner[i] == 'none' else ('own' if owner[i] == f'agent{k}' else 'other')) == bk for k in range(N)] for i in ids], dtype=float)
            out[bk] = dict(d=(100.0 * float(((A - B) * m).sum() / m.sum()) if m.sum() else None), a=(100.0 * float((A * m).sum() / m.sum()) if m.sum() else None), share=100.0 * float(m.mean()))
    return out


def three(d, fresh_d, up, tie, down):
    if d >= 2.0 - EPS and (fresh_d is None or fresh_d >= -EPS):
        return up
    if d <= -2.0 + EPS:
        return down
    if abs(d) < 2.0 - EPS:
        return tie
    return f'{up} on VAL but fresh < 0: no label'


def gate3(d, n):
    return f'{n}-ADDS-N4' if d >= 2.0 - EPS else (f'{n}-HURTS-N4' if d <= -2.0 + EPS else f'{n}-NEUTRAL-N4')


def load_gen(spec):
    seed, _, paths = spec.partition('=')
    out = {}
    for sp, p in zip(('val', 'fresh'), paths.split(',')):
        recs = json.load(open(p, encoding='utf-8'))
        out[sp] = {r['id']: np.asarray([float(norm(t) == norm(r['gold'])) for t in (r['tops']['gen'] if isinstance(r['tops'], dict) else r['tops'])]) for r in recs}
    return int(seed), out


def judge_n2(run):
    E, F, ow = run['em']['val'], run['em']['fresh'], run['owner']['val']
    o = dict(seed=run['seed'], N=2, run=run['dir'], em_val={c: mean(e) for c, e in E.items()}, em_fresh={c: mean(e) for c, e in F.items()}, cmp={}, labels={})
    for name, x, y in (('ptrs/2 - ptr/64', 'ptrs/k2', 'ptr/k64'), ('ptrs/2 - gen', 'ptrs/k2', 'gen'), ('ptrs/1 - gen', 'ptrs/k1', 'gen'), ('ptr/64 - gen', 'ptr/k64', 'gen'),
                       ('ptrs/1 - ptr/64', 'ptrs/k1', 'ptr/k64'), ('ptr/64 - ptrq/64', 'ptr/k64', 'ptrq/k64'), ('ptr/64 - b0win/64', 'ptr/k64', 'b0win/k64')):
        o['cmp'][name] = dict(val=paired(E[x], E[y], ow), fresh=paired(F[x], F[y]))
    c = o['cmp']
    o['labels']['sentence'] = 'SENTENCE-POINTER-ADDS-N2' if c['ptrs/2 - ptr/64']['val']['d'] >= 2.0 - EPS else 'not met'
    o['labels']['text'] = three(c['ptrs/2 - gen']['val']['d'], c['ptrs/2 - gen']['fresh']['d'], 'POINTER-BEATS-TEXT-N2', 'POINTER-TIES-TEXT-N2', 'TEXT-BEATS-POINTER-N2')
    o['labels']['pointer_free'] = bool(c['ptr/64 - gen']['val']['d'] >= -2.0 - EPS)
    o['labels']['onset_attention_adds'] = bool(c['ptr/64 - ptrq/64']['val']['d'] >= 2.0 - EPS)
    o['labels']['plan_pointer_adds'] = bool(c['ptr/64 - b0win/64']['val']['d'] >= 2.0 - EPS)
    return o


def judge_n4(run, runb, gen):
    E, F, ow = dict(run['em']['val']), dict(run['em']['fresh']), run['owner']['val']
    if runb is not None:
        for c in runb['em']['val']:
            if c not in E:
                E[c], F[c] = runb['em']['val'][c], runb['em']['fresh'][c]
    if gen is not None and 'gen' not in E:
        E['gen'], F['gen'] = gen['val'], gen.get('fresh')
    seed = run['seed']
    o = dict(seed=seed, N=4, run=run['dir'], runb=(runb or {}).get('dir'), em_val={c: mean(e) for c, e in E.items()}, em_fresh={c: mean(e) for c, e in F.items() if e is not None}, cmp={}, labels={})
    if 'gen' not in E:
        o['em_val']['gen (D8-97, saved)'], o['em_fresh']['gen (D8-97, saved)'] = GEN4_SAVED[seed]['val'], GEN4_SAVED[seed]['fresh']

    def cmp_(name, x, y):
        if x in E and y in E:
            o['cmp'][name] = dict(val=paired(E[x], E[y], ow), fresh=(paired(F[x], F[y]) if F.get(x) is not None and F.get(y) is not None else None))
        elif y == 'gen' and x in E:
            o['cmp'][name] = dict(val=dict(d=mean(E[x]) - GEN4_SAVED[seed]['val'], lo=None, hi=None, n=len(E[x])), fresh=dict(d=mean(F[x]) - GEN4_SAVED[seed]['fresh'], lo=None, hi=None))
    for name, x, y in (('ptra/64 - ptr/64', 'ptra/k64', 'ptr/k64'), ('ptrsa/2 - ptra/64', 'ptrsa/k2', 'ptra/k64'), ('ptrsa/2 - gen', 'ptrsa/k2', 'gen'), ('ptrg/64 - ptr/64', 'ptrg/k64', 'ptr/k64'),
                       ('ptrg/64 - ptra/64', 'ptrg/k64', 'ptra/k64'), ('ptrsg/2 - gen', 'ptrsg/k2', 'gen'), ('ptrsa/1 - gen', 'ptrsa/k1', 'gen'), ('ptra/64 - gen', 'ptra/k64', 'gen'),
                       ('ptr/64 - gen', 'ptr/k64', 'gen'), ('ptrsg/2 - ptrsa/2', 'ptrsg/k2', 'ptrsa/k2'), ('ptr/64 - ptrq/64', 'ptr/k64', 'ptrq/k64'), ('ptr/64 - b0win/64', 'ptr/k64', 'b0win/k64'),
                       ('ptra/64 - b0win/64', 'ptra/k64', 'b0win/k64')):
        cmp_(name, x, y)
    c = o['cmp']
    d = c['ptra/64 - ptr/64']['val']['d']
    o['labels']['none_gate'] = 'NONE-GATE-HURTS-N4' if d >= 2.0 - EPS else ('NONE-GATE-HELPS-N4' if d <= -2.0 + EPS else 'NONE-GATE-NEUTRAL-N4')
    o['labels']['sentence'] = 'SENTENCE-POINTER-ADDS-N4' if c['ptrsa/2 - ptra/64']['val']['d'] >= 2.0 - EPS else 'not met'
    fd = lambda k: (c[k]['fresh'] or {}).get('d')                                 # noqa: E731
    o['labels']['text'] = three(c['ptrsa/2 - gen']['val']['d'], fd('ptrsa/2 - gen'), 'POINTER-BEATS-TEXT-N4', 'POINTER-TIES-TEXT-N4', 'TEXT-BEATS-POINTER-N4')
    best = 'ptra/k64' if mean(E['ptra/k64']) >= mean(E['ptr/k64']) else 'ptr/k64'
    o['cmp']['ptrg/64 - max(ptr/64, ptra/64)'] = dict(val=paired(E['ptrg/k64'], E[best], ow), fresh=paired(F['ptrg/k64'], F[best]), best=best)
    o['labels']['calibrated_gate'] = gate3(o['cmp']['ptrg/64 - max(ptr/64, ptra/64)']['val']['d'], 'CALIBRATED-GATE')
    o['labels']['pointer_g'] = three(c['ptrsg/2 - gen']['val']['d'], fd('ptrsg/2 - gen'), 'POINTER-G-BEATS-TEXT-N4', 'POINTER-G-TIES-TEXT-N4', 'TEXT-BEATS-POINTER-G-N4')
    if 'ptr/64 - ptrq/64' in c:
        o['labels']['onset_attention_adds'] = bool(c['ptr/64 - ptrq/64']['val']['d'] >= 2.0 - EPS)
        o['labels']['plan_pointer_adds'] = bool(c['ptr/64 - b0win/64']['val']['d'] >= 2.0 - EPS)
    if 'ptr/64 - gen' in c:
        o['labels']['pointer_free'] = bool(c['ptr/64 - gen']['val']['d'] >= -2.0 - EPS)
    sel = run['summary'].get('selection', {})
    o['gate_fit'] = sel.get('gate')
    o['stats'] = {sp: {cfg: {k: v for k, v in run['summary'][sp][cfg].items() if k in ('none_rate', 'gold_start', 'gate', 'tokens_mean', 'bytes_mean', 'timing', 'fallback_windows', 'shortened_prompts')} for cfg in run['summary'][sp]} for sp in ('val', 'fresh')}
    return o


def show(o):
    print(f"== N={o['N']} seed {o['seed']}  {o['run']}" + (f" + {o['runb']}" if o.get('runb') else ''))
    print('   VAL   ' + '  '.join(f'{c} {v:.2f}' for c, v in o['em_val'].items()))
    print('   fresh ' + '  '.join(f'{c} {v:.2f}' for c, v in o['em_fresh'].items()))
    for name, c in o['cmp'].items():
        v, f = c['val'], c['fresh']
        iv = f"[{v['lo']:+.2f}, {v['hi']:+.2f}]" if v.get('lo') is not None else '[no interval]'
        bk = ' | ' + ' '.join(f"{b} {v[b]['d']:+.2f}" for b in ('own', 'other', 'none') if b in v and v[b]['d'] is not None) if 'own' in v else ''
        print(f"   {name:32s} VAL {v['d']:+.2f} {iv}  fresh {('%+.2f' % f['d']) if f else '  -  '}{bk}")
    print(f"   -> {o['labels']}")


def main(argv):
    args = dict(n2=[], n4=[], n4b=[], gen4=[], out=None)
    cur = None
    for a in argv:
        if a.startswith('--') and a[2:] in args:
            cur = a[2:]
        elif cur == 'out':
            args['out'] = a
        elif cur:
            args[cur].append(a)
        else:
            raise SystemExit(__doc__)
    res = dict(n2=[], n4=[])
    for d in args['n2']:
        r = load_run(d)
        if r['N'] != 2:
            raise SystemExit(f'{d}: not N=2')
        res['n2'].append(judge_n2(r))
    bs = {r['seed']: r for r in (load_run(d) for d in args['n4b'])}
    gens = dict(load_gen(g) for g in args['gen4'])
    for d in args['n4']:
        r = load_run(d)
        if r['N'] != 4:
            raise SystemExit(f'{d}: not N=4')
        res['n4'].append(judge_n4(r, bs.get(r['seed']), gens.get(r['seed'])))
    for o in res['n2'] + res['n4']:
        show(o)
    for key in ('n2', 'n4'):
        if len(res[key]) == 2 and {o['seed'] for o in res[key]} == {342101, 342202}:
            a, b = (o['labels'] for o in res[key])
            both = {k: (a[k] if a[k] == b[k] else (False if isinstance(a[k], bool) else f'no label on both seeds ({a[k]} / {b[k]})')) for k in sorted(set(a) & set(b))}
            res[f'both_{key}'] = both
            print(f'BOTH SEEDS {key.upper()}: {both}')
    if args['out']:
        def clean(x):
            if isinstance(x, dict):
                return {k: clean(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [clean(v) for v in x]
            return x.item() if isinstance(x, np.generic) else x
        json.dump(clean(res), open(args['out'], 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:])
