"""ssh_pair_probe.py <scripts dir> <heads jsonl> <ext run dir> <fit run dir> [--out x.json]

EXPLORATORY readout (not pre-registered, written 2026-12-03 after the dev breakdown of seed 342101 showed that the holders of the second
hop are silent four times as often as the holders whose title is in the question). DEV questions of the head only (never VAL / fresh),
CPU only, no model. Question: is the information that would un-silence those holders already in what the OTHER agents send in round 1?

The simplest pairwise factor between two agents: "a sentence you sent names a title in my shard". Round 1 = one of the rules of l8_ssh
(top2g, ssh). Round 2: a slot that was silent in round 1 speaks when the normalised title (at least MIN_TITLE characters) of one of
its paragraphs occurs in the normalised text of a sentence another agent sent in round 1; it then sends the top-2 sentences (layer
score) of that paragraph (of the first such paragraph in shard order). Nothing else changes.
  r1        round 1 only
  r1+pair   round 1, then the title-match round
  r1+pairO  the same with the other holders' gold supporting sentences as what was sent (what an exact round 1 would allow)
  r1+q      control: a silent slot speaks when one of its titles occurs in the QUESTION (information every agent had in round 1)
Per rule: silent rate of the holders (all, and per class direct / second / other of ssh_dev_breakdown.py), silent rate of the
non-holders, recall of the supporting sentences, share of questions whose two holders both sent every supporting sentence."""
import json
import os
import sys

import numpy as np

MIN_TITLE = 4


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
    head, theta, _L, H = SS.load_head(os.path.join(fit, 'head.npz'))
    slots = SS.unpack(SS.load_npz(os.path.join(ext, 'feats.npz')))
    _fit_r, dev_r = SS.split_rows(len(rows), int(fs['fit_n']), int(fs['dev_n']))
    tau, layer = float(fs['tau']), int(fs['ptr_layer'])
    by_q = {}
    for s in slots:
        if s['q'] in dev_r:
            by_q.setdefault(s['q'], {})[s['agent']] = s
    stats = dict(mapped=0, unmapped=0)

    def sent_text(ex, j, s, r):
        """the text of sentence r of slot s: the r-th sentence of its paragraph when the spans of the paragraph are its sentences one
        to one, otherwise the whole paragraph"""
        p = s['para'][r]
        if p < 0:
            return ''
        body = ex['shards'][j][p][1]
        idx = [k for k, v in enumerate(s['para']) if v == p]
        if isinstance(body, (list, tuple)) and len(body) == len(idx):
            stats['mapped'] += 1
            return L7.norm(str(body[idx.index(r)]))
        stats['unmapped'] += 1
        return L7.norm(' '.join(str(x) for x in body) if isinstance(body, (list, tuple)) else str(body))

    def para_top2(s, p):
        sc = SS.layer_score(s['mass'], layer, H)
        idx = [k for k, v in enumerate(s['para']) if v == p]
        return sorted(sorted(idx, key=lambda r: (-float(sc[r]), r))[:2])

    def second_round(ex, sl, ch, texts_of):
        """ch: {agent: indices or None}; texts_of(agent) -> the normalised texts the agent sent -> the new choices"""
        new = dict(ch)
        for j, s in sl.items():
            if ch[j] is None or len(ch[j]) > 0:
                continue
            heard = [t for i in sl if i != j for t in texts_of(i)]
            for p, (title, _b) in enumerate(ex['shards'][j]):
                t = L7.norm(title)
                if len(t) >= MIN_TITLE and any(t in x for x in heard):
                    c = para_top2(s, p)
                    if c:
                        new[j] = c
                        break
        return new

    variants = []
    for r1 in ('top2g', 'ssh'):
        variants += [r1, r1 + '+pair', r1 + '+pairO', r1 + '+q']
    acc = {v: dict(sil_inf=[], sil_un=[], tp=0, pos=0, q_all=[], cls={}) for v in variants}
    for q, sl in sorted(by_q.items()):
        ex = rows[q]
        if any(not s['ok'] for s in sl.values()):
            continue
        gi = CE.gold_info(ex)
        qn = L7.norm(ex['question'])
        cls = {}
        for g in gi:
            ot = [o for o in gi if o['shard'] != g['shard']]
            t = L7.norm(g['title'])
            other_text = L7.norm(' '.join(str(x) for o in ot for x in ex['all_paragraphs'][o['index']][1]))
            cls[g['shard']] = 'direct' if (t and t in qn) else ('second' if (t and t in other_text) else 'other')
        for r1 in ('top2g', 'ssh'):
            ch = {j: SS.rule_choice(s, r1, head=head, theta=theta, layer=layer, n_heads=H, tau=tau) for j, s in sl.items()}
            sent = lambda i, ch=ch: [sent_text(ex, i, sl[i], r) for r in ch[i]]                       # noqa: E731
            gold = lambda i: [L7.norm(str(x)) for x in ex['sup'][i] if str(x).strip()]              # noqa: E731
            res = {r1: ch, r1 + '+pair': second_round(ex, sl, ch, sent), r1 + '+pairO': second_round(ex, sl, ch, gold),
                   r1 + '+q': second_round(ex, sl, ch, lambda i: [qn])}
            for v, c in res.items():
                a = acc[v]
                ok_all = True
                for j, s in sl.items():
                    pos = [k for k, x in enumerate(s['label']) if x]
                    if s['informed']:
                        a['sil_inf'].append(len(c[j]) == 0)
                        d = a['cls'].setdefault(cls.get(j, 'other'), dict(n=0, silent=0, tp=0, pos=0))
                        d['n'] += 1
                        d['silent'] += int(len(c[j]) == 0)
                        d['tp'] += len(set(c[j]) & set(pos))
                        d['pos'] += len(pos)
                        a['tp'] += len(set(c[j]) & set(pos))
                        a['pos'] += len(pos)
                        ok_all = ok_all and s['complete'] and set(pos) <= set(c[j])
                    else:
                        a['sil_un'].append(len(c[j]) == 0)
                a['q_all'].append(ok_all)
    res = dict(seed=int(meta['seed']), kind=fs['kind'], theta=fs['theta'], tau=tau, dev_n=len(dev_r), min_title=MIN_TITLE, text_map=stats, rules={})
    print(f"seed {res['seed']} dev questions {res['dev_n']} (used {len(acc['ssh']['q_all'])}) sentence texts mapped {stats['mapped']} whole-paragraph {stats['unmapped']}")
    for v in variants:
        a = acc[v]
        o = dict(silent_informed=100.0 * float(np.mean(a['sil_inf'])), silent_uninformed=100.0 * float(np.mean(a['sil_un'])), recall=100.0 * a['tp'] / max(1, a['pos']),
                 questions_all_sup_sent=100.0 * float(np.mean(a['q_all'])),
                 cls={k: dict(n=d['n'], silent=100.0 * d['silent'] / d['n'], recall=100.0 * d['tp'] / max(1, d['pos'])) for k, d in sorted(a['cls'].items())})
        res['rules'][v] = o
        print(f"  {v:12s} silent|holder {o['silent_informed']:5.1f} silent|non-holder {o['silent_uninformed']:5.1f} recall {o['recall']:5.1f} questions with all sup sent {o['questions_all_sup_sent']:5.1f} | "
              + ' '.join(f"{k} n {d['n']} silent {d['silent']:.1f} recall {d['recall']:.1f}" for k, d in o['cls'].items()))
    if out:
        json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:])
