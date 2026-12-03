"""ssh_dev_breakdown.py <scripts dir> <heads jsonl> <ext run dir> <fit run dir> [--out x.json]

EXPLORATORY readout (not pre-registered; D8-98 appendix 31 only fixes the pooled dev readouts): where on the DEV questions of the head
(never VAL / fresh) do the sentence rules succeed and fail? CPU only, no model. Every informed sender slot is put in one class by how its
gold paragraph can be found from the question alone:
  direct  the title of its gold paragraph is in the question
  second  the title is not in the question but is in the text of the OTHER gold paragraph (the second hop of a bridge question)
  other   neither
Per (question type, class) and rule (ssh, top2g, top2, top1): slots, silent rate, exact-set rate, recall of the supporting sentences,
sentences sent. Uninformed slots: silent rate per rule."""
import json
import os
import sys

import numpy as np


def main(argv):
    out = None
    if '--out' in argv:
        k = argv.index('--out')
        out = argv[k + 1]
        argv = argv[:k] + argv[k + 2:]
    scripts, heads, ext, fit = argv
    sys.path.insert(0, scripts)
    import l1_model as M
    import l7_nagents as L7
    import l8_ceil as CE
    import l8_ssh as SS
    meta = json.load(open(os.path.join(ext, 'summary.json')))
    fs = json.load(open(os.path.join(fit, 'summary.json')))
    if int(meta['seed']) != int(fs['seed']) or fs['feats']['sha256'] != meta['feats']['sha256']:
        raise SystemExit('the fit does not belong to the ext run')
    rows = M.DATA.read_jsonl(heads)[:len(meta['ids'])]
    if [r['id'] for r in rows] != meta['ids']:
        raise SystemExit('the heads rows are not the rows of the ext run')
    head, theta, L, H = SS.load_head(os.path.join(fit, 'head.npz'))
    slots = SS.unpack(SS.load_npz(os.path.join(ext, 'feats.npz')))
    _fit_r, dev_r = SS.split_rows(len(rows), int(fs['fit_n']), int(fs['dev_n']))
    tau, layer = float(fs['tau']), int(fs['ptr_layer'])
    rules = SS.RULES
    cells, unin = {}, {r: [] for r in rules}
    for s in slots:
        if s['q'] not in dev_r:
            continue
        ex = rows[s['q']]
        ch = {r: (SS.rule_choice(s, r, head=head, theta=theta, layer=layer, n_heads=H, tau=tau) if s['ok'] else None) for r in rules}
        if not s['informed']:
            for r in rules:
                if ch[r] is not None:
                    unin[r].append(len(ch[r]) == 0)
            continue
        gi = CE.gold_info(ex)
        me = next(g for g in gi if g['shard'] == s['agent'])
        ot = next(g for g in gi if g['shard'] != s['agent'])
        q = L7.norm(ex['question'])
        t = L7.norm(me['title'])
        other_text = L7.norm(' '.join(str(x) for x in ex['all_paragraphs'][ot['index']][1]))
        cls = 'direct' if (t and t in q) else ('second' if (t and t in other_text) else 'other')
        key = (str(ex.get('type')), cls)
        pos = [k for k, v in enumerate(s['label']) if v]
        for r in rules:
            c = ch[r]
            d = cells.setdefault(key, {}).setdefault(r, dict(n=0, silent=0, exact=0, tp=0, pos=0, sent=0))
            d['n'] += 1
            d['pos'] += len(pos)
            if c is None:
                continue
            d['silent'] += int(len(c) == 0)
            d['exact'] += int(s['complete'] and list(c) == pos)
            d['tp'] += len(set(c) & set(pos))
            d['sent'] += len(c)
    res = dict(seed=int(meta['seed']), kind=fs['kind'], theta=fs['theta'], dev_n=len(dev_r), cells={}, uninformed_silent={r: (100.0 * float(np.mean(v)) if v else None) for r, v in unin.items()})
    print(f"seed {res['seed']} head {res['kind']} theta {res['theta']} dev questions {res['dev_n']} | uninformed silent % " + ' '.join(f'{r} {v:.1f}' for r, v in res['uninformed_silent'].items() if v is not None))
    for key in sorted(cells):
        res['cells']['/'.join(key)] = {}
        for r in rules:
            d = cells[key][r]
            o = dict(n=d['n'], silent=100.0 * d['silent'] / d['n'], exact=100.0 * d['exact'] / d['n'], recall=(100.0 * d['tp'] / d['pos'] if d['pos'] else None), sent_mean=d['sent'] / d['n'])
            res['cells']['/'.join(key)][r] = o
            print(f"  {key[0]:10s} {key[1]:7s} {r:6s} n {o['n']:4d} silent {o['silent']:5.1f} exact {o['exact']:5.1f} recall {o['recall']:5.1f} sent {o['sent_mean']:.2f}")
    if out:
        json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:])
