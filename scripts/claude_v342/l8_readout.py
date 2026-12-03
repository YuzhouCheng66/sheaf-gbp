#!/usr/bin/env python
"""L8 offline readout (CPU, numpy only): compares saved per-question predictions of one arm with those of its controls or of another arm.

Each prediction file is the list written by the L8 jobs with --keep-preds: one record per question with `id`, `gold`, `owner`, `tops` (one
answer per agent) and `em_agent`. The questions of all files given in one call must be the same set.

    python l8_readout.py --main RUN/preds_val.json --ctl shuf=RUN/preds_val_shuf.json none=RUN/preds_val_none.json [--out readout.json]

Prints, for the main file and each control: the per-agent mean EM, the difference main - control with a paired bootstrap interval over
questions (the unit that is resampled is the question; the N agents of a question stay together), and the same numbers inside buckets:
  owner   own / other / none   (from the point of view of each agent: the answer paragraph is in my shard / in another shard / in nobody's)
  words   one / multi          (number of words of the normalised gold answer; `yesno` is listed separately)
It also reports how often an answer is exactly the first word of a multi-word gold answer ("first-word answers"): a channel that carries only
the first answer token would raise this rate rather than EM.
Nothing here is a pre-registered criterion by itself; the criteria of D8-98 read the EM lines.
"""
import argparse
import json
import re
import string

import numpy as np

ARTICLES = re.compile(r'\b(a|an|the)\b')
PUNCT = set(string.punctuation)


def norm(s):
    """SQuAD-style normalisation: lower case, no punctuation, no articles, single spaces"""
    s = ''.join(ch for ch in str(s).lower() if ch not in PUNCT)
    return ' '.join(ARTICLES.sub(' ', s).split())


def load(path):
    with open(path, encoding='utf-8') as f:
        recs = json.load(f)
    return {r['id']: r for r in recs}


def agent_bucket(owner, i):
    return 'none' if owner == 'none' else ('own' if owner == f'agent{i}' else 'other')


def word_bucket(gold):
    g = norm(gold)
    if g in ('yes', 'no'):
        return 'yesno'
    return 'one' if len(g.split()) <= 1 else 'multi'


def table(recs, ids):
    """-> dict of arrays [n questions, n agents]: em, first-word answer flag, plus the bucket labels"""
    n_agents = len(recs[ids[0]]['tops'])
    em = np.array([[float(x) for x in recs[k]['em_agent']] for k in ids])
    first = np.zeros_like(em)
    owner = np.empty(em.shape, dtype=object)
    words = np.empty(em.shape, dtype=object)
    for q, k in enumerate(ids):
        g = norm(recs[k]['gold']).split()
        for i in range(n_agents):
            first[q, i] = float(len(g) > 1 and norm(recs[k]['tops'][i]) == g[0])
            owner[q, i] = agent_bucket(recs[k]['owner'], i)
            words[q, i] = word_bucket(recs[k]['gold'])
    return dict(em=em, first=first, owner=owner, words=words)


def boot_diff(a, b, mask, n_boot, rng):
    """paired bootstrap over questions of mean(a[mask]) - mean(b[mask]); a, b, mask are [n questions, n agents]"""
    sa, sb, cnt = (a * mask).sum(1), (b * mask).sum(1), mask.sum(1)
    if cnt.sum() == 0:
        return None
    point = 100.0 * (sa.sum() - sb.sum()) / cnt.sum()
    idx = rng.integers(0, len(cnt), size=(n_boot, len(cnt)))
    den = cnt[idx].sum(1)
    d = 100.0 * (sa[idx].sum(1) - sb[idx].sum(1)) / np.maximum(den, 1)
    lo, hi = np.percentile(d[den > 0], [2.5, 97.5])
    return dict(diff=float(point), lo=float(lo), hi=float(hi), n=int(cnt.sum()))


def readout(main, ctls, n_boot=10000, seed=0):
    ids = sorted(main)
    for name, c in ctls.items():
        if sorted(c) != ids:
            raise SystemExit(f'control {name}: the question ids differ from the main file')
        if any(norm(c[k]['gold']) != norm(main[k]['gold']) for k in ids):
            raise SystemExit(f'control {name}: gold answers differ from the main file')
    rng = np.random.default_rng(seed)
    T = table(main, ids)
    masks = {'all': np.ones_like(T['em'])}
    for b in ('own', 'other', 'none'):
        masks[f'owner={b}'] = (T['owner'] == b).astype(float)
    for b in ('one', 'multi', 'yesno'):
        masks[f'words={b}'] = (T['words'] == b).astype(float)
    pct = lambda x, m: (100.0 * float((x * m).sum() / m.sum())) if m.sum() else None     # noqa: E731
    out = dict(n_questions=len(ids), n_agents=int(T['em'].shape[1]), main={k: dict(n=int(m.sum()), em=pct(T['em'], m), first_word_answers=pct(T['first'], m)) for k, m in masks.items()}, controls={})
    for name, c in ctls.items():
        Tc = table(c, ids)
        out['controls'][name] = {k: dict(em=pct(Tc['em'], m), first_word_answers=pct(Tc['first'], m), em_diff=boot_diff(T['em'], Tc['em'], m, n_boot, rng),
                                         first_word_diff=boot_diff(T['first'], Tc['first'], m, n_boot, rng)) for k, m in masks.items()}
        changed = np.mean([[norm(main[k]['tops'][i]) != norm(c[k]['tops'][i]) for i in range(T['em'].shape[1])] for k in ids])
        out['controls'][name]['answers_changed_pct'] = 100.0 * float(changed)
    return out


def show(out):
    f = lambda x: '   -  ' if x is None else f'{x:6.2f}'                                # noqa: E731
    print(f'{out["n_questions"]} questions x {out["n_agents"]} agents')
    print(f'{"bucket":<14}{"n":>6}{"main EM":>9}{"1st-word":>9}')
    for k, v in out['main'].items():
        print(f'{k:<14}{v["n"]:>6}{f(v["em"]):>9}{f(v["first_word_answers"]):>9}')
    for name, c in out['controls'].items():
        print(f'\nmain - {name}   (answers that differ: {c["answers_changed_pct"]:.1f} %)')
        print(f'{"bucket":<14}{"ctl EM":>8}{"EM diff":>9}{"95 % interval":>18}{"1st-word diff":>15}')
        for k, v in c.items():
            if k == 'answers_changed_pct':
                continue
            d, w = v['em_diff'], v['first_word_diff']
            if d is None:
                continue
            print(f'{k:<14}{f(v["em"]):>8}{d["diff"]:>+9.2f}{"[%+.2f, %+.2f]" % (d["lo"], d["hi"]):>18}{w["diff"]:>+15.2f}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--main', required=True)
    ap.add_argument('--ctl', nargs='*', default=[], help='name=path pairs')
    ap.add_argument('--n-boot', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out')
    a = ap.parse_args(argv)
    ctls = {}
    for item in a.ctl:
        name, _, path = item.partition('=')
        if not path:
            raise SystemExit(f'--ctl expects name=path, got {item!r}')
        ctls[name] = load(path)
    out = readout(load(a.main), ctls, a.n_boot, a.seed)
    show(out)
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=1)
    return out


if __name__ == '__main__':
    main()
