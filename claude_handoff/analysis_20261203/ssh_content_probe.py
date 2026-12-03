"""ssh_content_probe.py <scripts dir> <heads jsonl> <ext run dir> <fit run dir> [--out x.json]

EXPLORATORY readout (not pre-registered, 2026-12-03; companion of ssh_pair_probe.py). DEV questions of the head only (never VAL /
fresh), CPU only, no model. BSP's finished leases say that EM follows the share of questions whose two holders both sent every
supporting sentence (w64/a 43.9 % -> 60.2 EM, s2t/g 54.8 -> 60.0, s2t/o 70.6 -> 62.4, oracle sentences 100 -> 65.6) and CEIL says the
whole gold paragraph (recall 100 %, low precision) is worth 63.1 / 64.1. Which content rule and which gate send every supporting
sentence most often, and at what cost in tokens?
  content  top1 | top2 | top3   the sentences with the largest layer score (the zero-training pointer)
           para                 every sentence of the paragraph with the largest summed layer score
           ssh                  the trained head's choice (its own silence counts as the gate `g`)
  gate     g      silent when log p(none) > tau (content ssh: when the head sends nothing)
           g+pair `g`, then a silent slot speaks when a title of its shard occurs in a sentence another agent sent in round 1; it
                  sends the content rule restricted to that paragraph
           o      oracle: holders speak, non-holders are silent
Per (content, gate): silent rate of holders / non-holders, sentence precision and recall, share of questions with every supporting
sentence sent, mean tokens of a non-empty message."""
import json
import os
import sys

import numpy as np

MIN_TITLE = 4
CONTENTS = ('top1', 'top2', 'top3', 'para', 'ssh')
CAPS = (128, 160, 192, 256)
TITLE_TOK = 10
GATES = ('g', 'g+pair', 'o')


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

    def sent_text(ex, j, s, r):
        p = s['para'][r]
        if p < 0:
            return ''
        body = ex['shards'][j][p][1]
        idx = [k for k, v in enumerate(s['para']) if v == p]
        if isinstance(body, (list, tuple)) and len(body) == len(idx):
            return L7.norm(str(body[idx.index(r)]))
        return L7.norm(' '.join(str(x) for x in body) if isinstance(body, (list, tuple)) else str(body))

    def content(s, c, only=None):
        """the sentences content rule c sends from slot s (restricted to paragraph `only` when given)"""
        sc = SS.layer_score(s['mass'], layer, H)
        idx = [k for k, v in enumerate(s['para']) if only is None or v == only]
        if not idx:
            return []
        if c == 'para':
            if only is None:
                tot = {}
                for k in idx:
                    tot[s['para'][k]] = tot.get(s['para'][k], 0.0) + float(sc[k])
                best = sorted(tot, key=lambda p: (-tot[p], p))[0]
                return [k for k in idx if s['para'][k] == best]
            return idx
        if c == 'ssh':
            if only is None:
                return SS.rule_choice(s, 'ssh', head=head, theta=theta, layer=layer, n_heads=H, tau=tau)
            p = SS.head_prob(head, SS.build_x(s['mass'], s['none_logp'], s['ntok']))
            return sorted(sorted(idx, key=lambda r: (-float(p[r]), r))[:1])
        m = int(c[3:])
        return sorted(sorted(idx, key=lambda r: (-float(sc[r]), r))[:m])

    acc = {(c, g): dict(sil_inf=[], sil_un=[], tp=0, fp=0, pos=0, q_all=[], toks=[]) for c in CONTENTS for g in GATES}
    capq = {(g, cap): [] for g in GATES for cap in CAPS}                    # content para: the sentences that fit in `cap` tokens (title = TITLE_TOK), in order
    over = {cap: [] for cap in CAPS}
    for q, sl in sorted(by_q.items()):
        ex = rows[q]
        if any(not s['ok'] for s in sl.values()):
            continue
        for c in CONTENTS:
            full = {j: content(s, c) for j, s in sl.items()}
            g1 = {j: ([] if (c != 'ssh' and s['none_logp'] > tau) else full[j]) for j, s in sl.items()}
            g2 = dict(g1)
            for j, s in sl.items():
                if g1[j]:
                    continue
                heard = [sent_text(ex, i, sl[i], r) for i in sl if i != j for r in g1[i]]
                for p, (title, _b) in enumerate(ex['shards'][j]):
                    t = L7.norm(title)
                    if len(t) >= MIN_TITLE and any(t in x for x in heard):
                        cc = content(s, c, only=p)
                        if cc:
                            g2[j] = cc
                            break
            go = {j: ((content(s, c) or content(s, 'top1')) if s['informed'] else []) for j, s in sl.items()}
            for g, ch in (('g', g1), ('g+pair', g2), ('o', go)):
                a = acc[(c, g)]
                ok_all = True
                for j, s in sl.items():
                    pos = set(k for k, x in enumerate(s['label']) if x)
                    got = set(ch[j])
                    if got:
                        a['toks'].append(sum(s['ntok'][k] for k in got))
                    if s['informed']:
                        a['sil_inf'].append(not got)
                        a['tp'] += len(got & pos)
                        a['pos'] += len(pos)
                        ok_all = ok_all and s['complete'] and pos <= got
                    else:
                        a['sil_un'].append(not got)
                    a['fp'] += len(got - pos)
                a['q_all'].append(ok_all)
                if c == 'para':
                    for cap in CAPS:
                        ok_c = True
                        for j, s in sl.items():
                            kept, used = set(), TITLE_TOK
                            for k in sorted(ch[j]):
                                used += s['ntok'][k]
                                if used > cap:
                                    break
                                kept.add(k)
                            if ch[j] and g == 'o':
                                over[cap].append(len(kept) < len(ch[j]))
                            if s['informed']:
                                pos = set(k for k, x in enumerate(s['label']) if x)
                                ok_c = ok_c and s['complete'] and pos <= kept
                        capq[(g, cap)].append(ok_c)
    res = dict(seed=int(meta['seed']), tau=tau, theta=fs['theta'], dev_n=len(dev_r), cells={})
    print(f"seed {res['seed']} dev questions {res['dev_n']} (used {len(acc[('top2', 'g')]['q_all'])}) tau {tau:.3f}")
    for c in CONTENTS:
        for g in GATES:
            a = acc[(c, g)]
            o = dict(silent_informed=100.0 * float(np.mean(a['sil_inf'])), silent_uninformed=100.0 * float(np.mean(a['sil_un'])), precision=100.0 * a['tp'] / max(1, a['tp'] + a['fp']),
                     recall=100.0 * a['tp'] / max(1, a['pos']), questions_all_sup_sent=100.0 * float(np.mean(a['q_all'])), tokens_mean_nonempty=float(np.mean(a['toks'])) if a['toks'] else None,
                     messages_per_question=len(a['toks']) / max(1, len(a['q_all'])))
            res['cells'][f'{c}/{g}'] = o
            print(f"  {c:5s} {g:7s} silent|holder {o['silent_informed']:5.1f} silent|non-holder {o['silent_uninformed']:5.1f} precision {o['precision']:5.1f} recall {o['recall']:5.1f} "
                  f"all-sup questions {o['questions_all_sup_sent']:5.1f} tokens {o['tokens_mean_nonempty']:6.1f} messages/question {o['messages_per_question']:.2f}")
    res['para_caps'] = {f'{g}/{cap}': 100.0 * float(np.mean(v)) for (g, cap), v in capq.items()}
    res['para_cut_share'] = {str(cap): 100.0 * float(np.mean(v)) for cap, v in over.items()}
    print('  para, all-sup questions when the message is cut at a cap (title counted as %d tokens): ' % TITLE_TOK + ' '.join(f'{k} {v:.1f}' for k, v in res['para_caps'].items()))
    print('  para (oracle gate), share of messages that a cap cuts: ' + ' '.join(f'{k} {v:.1f}' for k, v in res['para_cut_share'].items()))
    if out:
        json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:])
