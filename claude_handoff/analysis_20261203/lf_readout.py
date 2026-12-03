#!/usr/bin/env python
"""EXPLORATORY readout of lf_probe.py (D8-98 appendix 36; dev questions only; no label comes from it).

usage: lf_readout.py <slots.json> [...]
  1  log p(none) before / after hearing one window, by the class of the listener j and whether the speaker k is informed
  2  on the slots the calibrated gate silenced: does min_k lp_c (the LLM factor) separate informed from uninformed? against the title rule
  3  the conditioned pointer: does j point at its gold paragraph after hearing the other holder?
  4  questions whose supporting sentences are all sent (offline, the 192-token cap is ignored) and silence of the non-holders, per rule
"""
import json
import sys

import numpy as np


def auroc(score, pos):
    """P(score of a positive > score of a negative), ties 1/2"""
    s, y = np.asarray(score, float), np.asarray(pos, bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return None
    order = np.argsort(s, kind='mergesort')
    rank = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        rank[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((rank[y].sum() - y.sum() * (y.sum() + 1) / 2.0) / (y.sum() * (~y).sum()))


def pct(xs):
    return None if not len(xs) else round(100.0 * float(np.mean(xs)), 1)


def mean(xs):
    return None if not len(xs) else round(float(np.mean(xs)), 3)


def cls_of(s):
    return s['cls'] if s['informed'] else 'uninformed'


def best_cond(s, only_informed=None, by=None):
    """the conditioned pass with the smallest lp_c (optionally only speakers that are / are not informed)"""
    cs = [c for c in s['cond'] if only_informed is None or by[(s['q'], c['k'])]['informed'] == only_informed]
    return min(cs, key=lambda c: c['lp']) if cs else None


def readout(path):
    z = json.load(open(path, encoding='utf-8'))
    tau, slots = z['tau'], z['slots']
    by = {(s['q'], s['agent']): s for s in slots}
    out = dict(seed=z['seed'], tau=tau, n_questions=z['n_questions'], gpu=z['gpu'], hint=z['hint'], n_slots=len(slots), n_cond=sum(len(s['cond']) for s in slots),
               cond_shortened=sum(c['shortened'] for s in slots for c in s['cond']), prompt_tokens_max=max([c['n_prompt'] for s in slots for c in s['cond']] or [0]))
    # ---- 1
    t1 = {}
    for s in slots:
        if s['lp'] is None:
            continue
        for c in s['cond']:
            key = f"{cls_of(s)} <- {'informed' if by[(s['q'], c['k'])]['informed'] else 'uninformed'}"
            t1.setdefault(key, []).append((s['lp'], c['lp']))
    out['1_shift'] = {k: dict(n=len(v), lp=mean([a for a, _b in v]), lp_c=mean([b for _a, b in v]), d=mean([b - a for a, b in v]), speak_before=pct([a <= tau for a, _b in v]), speak_after=pct([b <= tau for _a, b in v]))
                      for k, v in sorted(t1.items())}
    # ---- 2
    sil = [s for s in slots if s['silent1'] and s['lp'] is not None and s['cond']]
    inf = np.asarray([s['informed'] for s in sil], bool)
    mn = np.asarray([best_cond(s)['lp'] for s in sil])
    lp = np.asarray([s['lp'] for s in sil])
    title = np.asarray([s['title_second'] for s in sil], bool)
    t2 = dict(n=len(sil), informed=int(inf.sum()), uninformed=int((~inf).sum()), silenced_without_a_speaker=sum(1 for s in slots if s['silent1'] and not s['cond']),
              auroc_min_lp_c=auroc(-mn, inf), auroc_drop=auroc(lp - mn, inf), auroc_unary_lp=auroc(-lp, inf), auroc_title=auroc(title.astype(float), inf),
              title=dict(tpr=pct(title[inf]), fpr=pct(title[~inf])), llm_at_tau=dict(tpr=pct(mn[inf] <= tau), fpr=pct(mn[~inf] <= tau)))
    for name, sc in (('min_lp_c', -mn), ('drop', lp - mn)):                  # the true-open rate of the LLM factor at the false-open rate of the title rule
        neg = np.sort(sc[~inf])[::-1]
        k = int(round(float(title[~inf].mean()) * len(neg))) if len(neg) else 0
        thr = neg[k - 1] if k > 0 else np.inf
        t2[f'{name}_tpr_at_title_fpr'] = pct(sc[inf] >= thr) if k > 0 else 0.0
    t2['by_class'] = {c: dict(n=int(sum(1 for s in sil if cls_of(s) == c)), title=pct([s['title_second'] for s in sil if cls_of(s) == c]), llm_at_tau=pct([best_cond(s)['lp'] <= tau for s in sil if cls_of(s) == c]),
                              either=pct([s['title_second'] or best_cond(s)['lp'] <= tau for s in sil if cls_of(s) == c])) for c in ('direct', 'second', 'other', 'uninformed')}
    out['2_gate'] = t2
    # ---- 3
    t3 = {}
    for s in slots:
        if not s['informed'] or not s['ptr'] or s['ptr']['gold_para'] is None:
            continue
        other = [c for c in s['cond'] if by[(s['q'], c['k'])]['informed'] and c['ptr']]
        if not other:
            continue
        c = other[0]
        for key in (s['cls'], 'all'):
            t3.setdefault(key, []).append((s['ptr']['par'] == s['ptr']['gold_para'], c['ptr']['par'] == c['ptr']['gold_para'], s['ptr']['par_all_sup'], c['ptr']['par_all_sup'], s['ptr']['s2_all_sup'], c['ptr']['s2_all_sup'],
                                           bool(s['silent1'])))
    out['3_pointer'] = {k: dict(n=len(v), gold_para_before=pct([a[0] for a in v]), gold_para_after=pct([a[1] for a in v]), par_all_sup_before=pct([a[2] for a in v]), par_all_sup_after=pct([a[3] for a in v]),
                                s2_all_sup_before=pct([a[4] for a in v]), s2_all_sup_after=pct([a[5] for a in v]), fixed=sum(1 for a in v if not a[0] and a[1]), broken=sum(1 for a in v if a[0] and not a[1]),
                                silenced=dict(n=sum(1 for a in v if a[6]), gold_para_before=pct([a[0] for a in v if a[6]]), gold_para_after=pct([a[1] for a in v if a[6]])))
                        for k, v in sorted(t3.items())}
    # ---- 4
    def unary_ok(s):
        return bool(s['ptr'] and s['ptr']['par_all_sup'])

    def title_ok(s):
        return bool(s['ptr'] and s['ptr']['complete'] and s['ptr']['n_sup'] > 0 and s['title_para'] is not None and s['title_para'] == s['ptr']['gold_para'])

    def cond_ok(s):
        c = best_cond(s)
        return bool(c and c['ptr'] and c['ptr']['par_all_sup'])

    def llm_open(s):
        c = best_cond(s)
        return bool(c and c['lp'] <= tau)
    rules = {
        'a   (always, unary pointer)': lambda s: (True, unary_ok(s)),
        'g   (calibrated gate)': lambda s: (not s['silent1'], unary_ok(s)),
        'gp  (title rule)': lambda s: ((not s['silent1']) or s['title_second'], title_ok(s) if (s['silent1'] and s['title_second']) else unary_ok(s)),
        'gL  (LLM factor at tau, unary pointer)': lambda s: ((not s['silent1']) or llm_open(s), unary_ok(s)),
        'gLc (LLM factor at tau, conditioned pointer when opened)': lambda s: ((not s['silent1']) or llm_open(s), cond_ok(s) if (s['silent1'] and llm_open(s)) else unary_ok(s)),
        'gLC (LLM factor, conditioned pointer for everyone who heard)': lambda s: ((not s['silent1']) or llm_open(s), cond_ok(s) if s['cond'] else unary_ok(s)),
        'gpL (title rule or LLM factor; conditioned pointer when opened)': lambda s: ((not s['silent1']) or s['title_second'] or llm_open(s),
                                                                                    (title_ok(s) if s['title_second'] and not llm_open(s) else cond_ok(s)) if s['silent1'] else unary_ok(s)),
        'o   (oracle gate, unary pointer)': lambda s: (s['informed'], unary_ok(s)),
        'oC  (oracle gate, conditioned pointer)': lambda s: (s['informed'], cond_ok(s) if s['cond'] else unary_ok(s)),
    }
    t4 = {}
    for name, f in rules.items():
        deliv, hs, us = [], [], []
        for q in range(z['n_questions']):
            ok = True
            for j in range(4):
                s = by[(q, j)]
                speak, good = f(s)
                if s['informed']:
                    ok = ok and speak and good
                    hs.append(not speak)
                else:
                    us.append(not speak)
            deliv.append(ok)
        t4[name] = dict(questions_all_sup_sent=pct(deliv), silent_informed=pct(hs), silent_uninformed=pct(us))
    out['4_delivery'] = t4
    return out


def main(argv):
    res = []
    for p in argv:
        r = readout(p)
        res.append(r)
        print(f"== seed {r['seed']} tau {r['tau']:.4f} ({r['gpu']}); {r['n_questions']} questions, {r['n_slots']} slots, {r['n_cond']} conditioned passes (documents shortened in {r['cond_shortened']}; longest prompt {r['prompt_tokens_max']})")
        print('   1. log p(none) before -> after hearing one window (listener <- speaker):')
        for k, v in r['1_shift'].items():
            print(f"      {k:28s} n {v['n']:5d}  lp {v['lp']:+.3f} -> {v['lp_c']:+.3f} (d {v['d']:+.3f})  would speak {v['speak_before']} % -> {v['speak_after']} %")
        g = r['2_gate']
        print(f"   2. slots the gate silenced that heard somebody: {g['n']} ({g['informed']} informed, {g['uninformed']} uninformed; silenced with nobody to hear: {g['silenced_without_a_speaker']})")
        print(f"      AUROC informed vs uninformed: min lp_c {g['auroc_min_lp_c']}, drop lp - min lp_c {g['auroc_drop']}, unary lp alone {g['auroc_unary_lp']}, title rule {g['auroc_title']}")
        print(f"      title rule: opens {g['title']['tpr']} % of the informed, {g['title']['fpr']} % of the uninformed | LLM factor at tau: {g['llm_at_tau']['tpr']} % / {g['llm_at_tau']['fpr']} % | at the title rule's false-open rate: "
              f"min lp_c {g['min_lp_c_tpr_at_title_fpr']} %, drop {g['drop_tpr_at_title_fpr']} %")
        for c, v in g['by_class'].items():
            print(f"      {c:10s} n {v['n']:4d}: title {v['title']} %  LLM at tau {v['llm_at_tau']} %  either {v['either']} %")
        print('   3. the pointer of an informed slot before -> after hearing the other holder:')
        for k, v in r['3_pointer'].items():
            print(f"      {k:7s} n {v['n']:4d}: points at its gold paragraph {v['gold_para_before']} -> {v['gold_para_after']} % (fixed {v['fixed']}, broken {v['broken']}); paragraph holds every supporting sentence {v['par_all_sup_before']} -> "
                  f"{v['par_all_sup_after']} %; top-2 sentences {v['s2_all_sup_before']} -> {v['s2_all_sup_after']} %; the silenced ones (n {v['silenced']['n']}): {v['silenced']['gold_para_before']} -> {v['silenced']['gold_para_after']} %")
        print('   4. delivery per rule (content = whole paragraph, no cap):')
        for k, v in r['4_delivery'].items():
            print(f"      {k:62s} all supporting sentences sent {v['questions_all_sup_sent']} % of questions; silent holders {v['silent_informed']} %; silent non-holders {v['silent_uninformed']} %")
    return res


if __name__ == '__main__':
    main(sys.argv[1:])
