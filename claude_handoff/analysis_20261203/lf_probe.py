#!/usr/bin/env python
"""EXPLORATORY probe LF (D8-98 appendix 36; no pre-registered criterion, dev questions of the head-training set only, never VAL / fresh).

Can the sender LLM itself give the pairwise factor between two messages? For every sender slot j of a dev question and every other agent k
that SENT a window in round 1 (content `par`, calibrated gate g: the windows of l8_pf.PfPrompter), the sender pass of j is repeated with
k's window appended to the question ("<question> (A partner found: <window>)"). Read at the answer onset of that conditioned pass:
  lp_c        log p(" (none)")            -> the conditioned gate; the factor value is  lp_unary - lp_c  (how much k's message opens j)
  score_c     layer-16 attention mass of every sentence -> the conditioned pointer (which paragraph j would send after hearing k)
Nothing is trained and nothing is fitted except tau (the first --select-n training questions, as l8_pf). Writes numbers only (no text).

usage: lf_probe.py --heads <heads jsonl> --dev-n 600 --cond-ctx 1100 --out <dir> [--limit n] -- <the arguments of l8_pf.py>
"""
import json
import os
import sys
import time

import numpy as np
import torch

HINT = '{q} (A partner found: {w})'


def take(argv, flag, default=None, cast=str):
    if flag in argv:
        k = argv.index(flag)
        v = cast(argv[k + 1])
        del argv[k:k + 2]
        return v
    return default


def main(argv):
    argv = list(argv)
    heads = take(argv, '--heads')
    dev_n = take(argv, '--dev-n', 600, int)
    cond_ctx = take(argv, '--cond-ctx', 1100, int)
    out = take(argv, '--out')
    limit = take(argv, '--limit', 0, int)
    scripts = take(argv, '--scripts')
    if '--' in argv:
        argv.remove('--')
    if not heads or not out or not scripts:
        raise SystemExit(__doc__)
    sys.path.insert(0, scripts)
    import l1_model as M
    import l7_nagents as L7
    import l8_bsp as BS
    import l8_pf as PF
    import l8_ptr as PT
    import l8_ssh as SS
    args = PF.build_parser().parse_args(argv + ['--val', heads, '--fresh', heads, '--out', out])
    if os.path.exists(os.path.join(out, 'slots.json')):
        raise SystemExit('slots.json exists (never overwrite)')
    os.makedirs(out, exist_ok=True)
    log = M.Log(os.path.join(out, 'log.txt'))
    M.seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    N = int(args.n_agents)
    rows = M.DATA.read_jsonl(heads)
    dev = rows[len(rows) - dev_n:]
    if limit:
        dev = dev[:limit]
    train = M.DATA.read_jsonl(args.train)[:max(1, args.select_n)]
    SS.check_rows('dev', dev, N)
    SS.check_rows('train', train, N)
    if {ex['id'] for ex in dev} & {ex['id'] for ex in train}:
        raise SystemExit('dev and the gate-fit questions overlap')
    t0 = time.time()
    ag, b0 = L7.build_agent(args, None, device)
    ts = L7.load_role_ckpt(ag, args.tsend_from, 'tsend', 'tsend', args.seed, N)
    log(f'lf_probe: model {ag.name}; tsend {ts["sha256"][:12]}; dev {len(dev)} questions ({dev[0]["id"]} .. {dev[-1]["id"]}); cond ctx {cond_ctx}; hint {HINT!r}')
    P0 = L7.Prompter(ag, N, args.max_ctx_tokens, args.k_ev, args.sel_layer)
    C0 = dict(args=args, ag=ag, P=P0, log=log, N=N, device=device, deadline=None, soft_stop=None)
    sc, un, ar = PT.gate_scores(C0, train, args.ptr_layer, 'select')
    tau, acc = PT.fit_gate(sc, un)
    log(f'gate: tau {tau:.4f} accuracy {acc:.3f} on {len(sc)} slots')
    # round 1 exactly as PF's par/gp (the unary features are kept by a spy on the sender pass)
    seen = {}
    real = SS.sent_features

    def spy(ag_, exs, j, max_ctx, **kw):
        items = real(ag_, exs, j, max_ctx, **kw)
        for ex, it in zip(exs, items):
            seen[(ex['id'], j)] = it
        return items
    SS.sent_features = spy
    P = PF.PfPrompter(ag, N, args.max_ctx_tokens, args.k_ev, args.sel_layer, args.ptr_layer, 'par', 'gp', tau=tau)
    B = int(args.gen_batch)
    for lo in range(0, len(dev), B):
        P.windows(dev[lo:lo + B], 0, 'dev')
    SS.sent_features = real
    log(f'round 1 done: {len(seen)} slots, {time.time() - t0:.0f} s')

    def pick(it, ex, j):
        """what the pointer of a pass says: sentence scores at the pointer layer -> the paragraph `par` would send, labels of the sentences"""
        if not it['spans']:
            return None
        score = SS.layer_score(it['mass'], args.ptr_layer, it['n_heads'])
        lab, n_sup, complete = SS.sentence_labels(ex, j, it['spans'], it['para'], it['shortened'])
        ch = PF.choose(score, it['para'], 'par')
        ch2 = PF.choose(score, it['para'], 's2')
        tot = {}
        for r, p in enumerate(it['para']):
            if p >= 0:
                tot[int(p)] = tot.get(int(p), 0.0) + float(score[r])
        gold_p = sorted({int(it['para'][r]) for r in range(len(lab)) if lab[r]})
        return dict(par=(int(it['para'][ch[0]]) if ch else None), par_all_sup=bool(complete and n_sup > 0 and all(r in ch for r in range(len(lab)) if lab[r])),
                    s2_all_sup=bool(complete and n_sup > 0 and all(r in ch2 for r in range(len(lab)) if lab[r])), n_sup=int(n_sup), complete=bool(complete),
                    gold_para=(gold_p[0] if gold_p else None), mass_by_para={str(k): round(v, 5) for k, v in tot.items()}, n_sent=len(lab))

    # the conditioned passes: slot j hears the window of one agent k that sent in round 1
    jobs = []                                                                # (question index, j, k)
    for q, ex in enumerate(dev):
        st = [P.slots[('dev', ex['id'], i)] for i in range(N)]
        for j in range(N):
            for k in range(N):
                if k != j and not st[k]['silent1']:
                    jobs.append((q, j, k))
    log(f'conditioned passes: {len(jobs)}')
    cond = {}
    for j in range(N):
        mine = [(q, k) for q, jj, k in jobs if jj == j]
        for lo in range(0, len(mine), B):
            part = mine[lo:lo + B]
            exs = []
            for q, k in part:
                ex = dev[q]
                w = ' '.join(P.slots[('dev', ex['id'], k)]['text'].split())
                exs.append(dict(ex, question=HINT.format(q=ex['question'], w=w)))
            items = real(ag, exs, j, cond_ctx)
            for (q, k), it in zip(part, items):
                cond[(q, j, k)] = dict(k=k, lp=float(it['none_logp']), argmax_none=bool(it['argmax_none']), shortened=bool(it['shortened']), n_prompt=len(it['ids']), ptr=pick(it, dev[q], j))
        log(f'agent {j}: {len(mine)} conditioned passes, {time.time() - t0:.0f} s')
    slots = []
    for q, ex in enumerate(dev):
        hold = BS.holders(ex)
        for j in range(N):
            s = P.slots[('dev', ex['id'], j)]
            it = seen[(ex['id'], j)]
            slots.append(dict(q=q, id=ex['id'], type=ex.get('type'), agent=j, informed=bool(j in hold), cls=s['cls'], lp=s['none_logp'], silent1=s['silent1'], title_second=s['second'], title_para=s['pair_para'],
                              form=s['form'], capped=s['capped'], n_tok=len(ag.ids(s['text'])), shortened=s['shortened'], sup_n=s['sup_n'], sup_hit=s['sup_hit'], ptr=pick(it, ex, j),
                              cond=[cond[(q, j, k)] for k in range(N) if (q, j, k) in cond]))
    M.jdump(dict(job='lf_probe', exploratory=True, seed=args.seed, tau=float(tau), gate_acc=acc, n_questions=len(dev), heads=dict(path=os.path.abspath(heads), sha256=M.file_sha256(heads), n=len(rows)), hint=HINT,
                 cond_ctx=cond_ctx, max_ctx=args.max_ctx_tokens, ptr_layer=args.ptr_layer, tsend=ts, gpu=(torch.cuda.get_device_name(device) if device.type == 'cuda' else None),
                 scripts_sha=M.scripts_sha(PF.SCRIPTS), total_s=time.time() - t0, slots=slots), os.path.join(out, 'slots.json'))
    log(f'lf_probe done: {len(slots)} slots, {len(cond)} conditioned passes, {time.time() - t0:.0f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
