#!/usr/bin/env python
"""L9 (D8-99): the LLM side of the factor graph over text answers.

Variables of the graph (built offline by l9_heads.py): one scalar "correctness score" per distinct candidate answer. This script produces
the factors' raw material with zero decoding steps:
  unary factor   : the D8-97 verifier (LoRA `verify`): logit(yes) - logit(no) at the last token of the verdict cue, for every (agent, candidate)
  pairwise factor: a two-candidate comparator (LoRA `cmp`, trained here from `verify`): logit(A) - logit(B) at the last token of the
                   comparison cue, for every agent, every unordered pair of candidates and both presentation orders
  control        : a budget-matched second unary evaluator (LoRA `cmpu`: same init, same rows, same steps, the unary prompt)
and the hidden state at each decision position (the heads of l9_heads.py turn it into a precision).

jobs:
  split : (CPU) a new split unseen by every adapter: HotpotQA train rows minus all ids of the given directories, resharded for N agents
  cmp   : train the comparator (--mode pair) or the control (--mode unary) on the decidable rows of the D8-97 candidate file; quick check on VAL
  ext   : for every split: round-1 answers (D8-97 pipeline), the union, verifier scores + states, prior scores, and when given the comparator /
          control scores + states; written in the cache format of l9_heads.py (index_<split>.json + feats_<split>.npz)
"""
import argparse
import json
import os
import platform
import random
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
import l1_model as M  # noqa: E402
import l7_nagents as L7  # noqa: E402

BATCH = 'L9'
PREREG = 'D8-99'
CMP_FMT = ' (A) {a} (B) {b}'
CMP_CUE = '\nWhich of the two answers, A or B, is correct? Reply A or B.\nVerdict:'
TOK_A, TOK_B = ' A', ' B'
SCRIPTS = ('l9_factor.py', 'l7_nagents.py', 'l7_data.py', 'l1_model.py', 'l1_data.py')
TINY_WORDS = dict(question=L7.TINY_WORDS['question'] + ' ( a ) ( b ) which of the two answers , a or b , is correct ? reply a or b . verdict :', answer='yes no a b')
em = L7.em


# ================================================================ the decision read-out shared by all evaluators
def pair_pieces(ag, prompt, a, b, cue):
    return (list(prompt), [], [int(t) for t in ag.ids(CMP_FMT.format(a=a, b=b))] + list(cue))


def decide(ag, pieces, toks, train=False):
    """score = logit(toks[0]) - logit(toks[1]) at the last token of every sequence (the position about to emit the verdict) -> (score (B,), state (B, d))"""
    A = ag.assemble(pieces, None, 'right')
    emb = A['embeds']
    if train and not emb.requires_grad:
        emb.requires_grad_(True)
    h = ag.decoder(inputs_embeds=emb, attention_mask=A['mask'], use_cache=False).last_hidden_state
    pos = torch.tensor([A['ans_start'][b] + len(a) - 1 for b, (_p, _s, a) in enumerate(pieces)], dtype=torch.long, device=h.device)
    hs = h[torch.arange(len(pieces), device=h.device), pos]
    logits = ag.lm_head(hs).float()
    return logits[:, toks[0]] - logits[:, toks[1]], hs


@torch.no_grad()
def decide_all(ag, pieces, toks, batch_size, want_h=True):
    ag.eval()
    sc, hs = [], []
    for lo in range(0, len(pieces), batch_size):
        s, h = decide(ag, pieces[lo:lo + batch_size], toks, train=False)
        sc.extend(float(x) for x in s.tolist())
        if want_h:
            hs.append(h.float().cpu().numpy().astype(np.float16))
    return sc, (np.concatenate(hs) if (want_h and hs) else None)


def labels_of(union, gold):
    return [em(c, gold) for c in union]


def decidable(row):
    lab = labels_of(row['union'], row['gold'])
    return bool(lab) and max(lab) == 1.0 and min(lab) == 0.0


# ================================================================ job split (CPU)
def job_split(a, log):
    import l1_data as D
    import l7_data as L7D
    excluded = set()
    for d in a.exclude_dirs.split(','):
        for fn in sorted(os.listdir(d)):
            if fn.endswith('.jsonl'):
                excluded |= {r['id'] for r in D.read_jsonl(os.path.join(d, fn))}
    rng = random.Random(a.seed)
    raw = D.load_hotpot_json(a.train_json)
    rows = []
    for ex in raw:
        sh = D.shard_example(ex, rng)
        if sh is not None and sh['id'] not in excluded:
            rows.append(sh)
    if a.n_rows > len(rows):
        raise SystemExit(f'--n-rows {a.n_rows} > {len(rows)} unseen usable rows')
    pick = rng.sample(rows, a.n_rows)
    r2 = random.Random(a.seed * 1000 + a.n_agents)
    out = [L7D.reshard_row(r, a.n_agents, r2) for r in pick]
    path = os.path.join(a.out, f'heads_N{a.n_agents}.jsonl')
    D.write_jsonl(path, out)
    meta = dict(job='split', seed=a.seed, n_agents=a.n_agents, n_rows=len(out), excluded_ids=len(excluded), unseen_pool=len(rows), file=os.path.abspath(path), sha256=M.file_sha256(path),
                stats=L7D.split_stats(out), exclude_dirs=a.exclude_dirs)
    log(f'split: {len(out)} rows of {len(rows)} unseen ({len(excluded)} ids excluded) -> {path} sha {meta["sha256"][:16]}')
    return meta


# ================================================================ job cmp: the comparator / the budget-matched unary control
def train_evaluator(C, rows, by_id, role, mode, cue, toks):
    a, ag, P, log, N = C['args'], C['ag'], C['P'], C['log'], C['N']
    n = len(rows)
    order = M.epoch_order(n, a.seed + 21)
    rng = np.random.RandomState(a.seed + 23)
    stats = dict(ok=[], n_seq=0)
    state = dict(s=0)

    def stream():
        while True:
            lo = (state['s'] * a.batch) % n
            yield [rows[order[(lo + j) % n]] for j in range(a.batch)]

    def step(batch_rows):
        state['s'] += 1
        seqs = []                                                        # (agent, text a, text b or None, label, row)
        for r in batch_rows:
            lab = labels_of(r['union'], r['gold'])
            pos = [k for k, l in enumerate(lab) if l == 1.0]
            neg = [k for k, l in enumerate(lab) if l == 0.0]
            if mode == 'pair':
                for _ in range(2):
                    p_, n_ = r['union'][pos[int(rng.randint(len(pos)))]], r['union'][neg[int(rng.randint(len(neg)))]]
                    flip = bool(rng.randint(2))
                    seqs.append((int(rng.randint(N)), n_ if flip else p_, p_ if flip else n_, 0.0 if flip else 1.0, r))
            else:
                seqs.append((int(rng.randint(N)), r['union'][pos[int(rng.randint(len(pos)))]], None, 1.0, r))
                seqs.append((int(rng.randint(N)), r['union'][neg[int(rng.randint(len(neg)))]], None, 0.0, r))
        total, cnt, loss_agent = None, 0, []
        for i in range(N):
            mine = [q for q in seqs if q[0] == i]
            if not mine:
                loss_agent.append(0.0)
                continue
            b_ex = [by_id[q[4]['id']] for q in mine]
            W = [[q[4]['wins'][j] for q in mine] for j in range(N)]
            prompts = [list(p) + list(s) for (p, s, _a) in P.span_prompt(b_ex, i, W)]
            pcs = [(pair_pieces(ag, pr, q[1], q[2], cue) if mode == 'pair' else L7.verify_pieces(ag, pr, q[1], cue)) for pr, q in zip(prompts, mine)]
            sc, _ = decide(ag, pcs, toks, train=True)
            y = torch.tensor([q[3] for q in mine], dtype=torch.float32, device=sc.device)
            li = Fn.binary_cross_entropy_with_logits(sc, y, reduction='sum')
            total = li if total is None else total + li
            cnt += len(mine)
            loss_agent.append(float(li.detach()) / len(mine))
            stats['ok'].extend(((sc.detach() > 0).float() == y).float().tolist())
            stats['n_seq'] += len(mine)
        return total / max(1, cnt), dict(loss_agent=loss_agent, acc=round(float(np.mean(stats['ok'][-1000:])), 3), seq=stats['n_seq'])

    tr = L7.train_loop(ag, role, step, stream(), a.steps, a, C['device'], log, f'{role}/{mode}/N{N}/s{a.seed}', C['deadline'], C['soft_stop'], lr=a.lr_cmp)
    tr['sequences'] = stats['n_seq']
    tr['rows'] = n
    tr['train_acc_last1000'] = float(np.mean(stats['ok'][-1000:])) if stats['ok'] else None
    return tr


@torch.no_grad()
def quick_check(C, examples, role, mode, cue, toks, vcue, yn):
    """on the decidable validation questions: how often is the correct candidate preferred to a wrong one, per agent kind and for the sum; the D8-97 verifier on the same pairs"""
    a, ag, P, N = C['args'], C['ag'], C['P'], C['N']
    wins, cands, _cids, _tm = L7.round1_answers(C, examples, 'quick', C['deadline'], None, 'quick')
    rec = dict(new=dict(informed=[], ignorant=[], fused=[]), verify=dict(informed=[], ignorant=[], fused=[]))
    n_dec = 0
    for batch in M.chunks(examples, a.gen_batch):
        Cs = [L7.union(cands[ex['id']]) for ex in batch]
        W = [[wins[ex['id']][j] for ex in batch] for j in range(N)]
        pairs = []                                                       # (b, pos text, neg text)
        for b, ex in enumerate(batch):
            lab = labels_of(Cs[b], ex['answer'])
            if lab and max(lab) == 1.0 and min(lab) == 0.0:
                n_dec += 1
                for kp, lp in enumerate(lab):
                    for kn, ln in enumerate(lab):
                        if lp == 1.0 and ln == 0.0:
                            pairs.append((b, Cs[b][kp], Cs[b][kn]))
        if not pairs:
            continue
        D_new, D_ver = np.zeros((N, len(pairs))), np.zeros((N, len(pairs)))
        for i in range(N):
            prompts = [list(p) + list(s) for (p, s, _a) in P.span_prompt(batch, i, W)]
            ag.use(role)
            if mode == 'pair':
                f, _ = decide_all(ag, [pair_pieces(ag, prompts[b], p_, n_, cue) for b, p_, n_ in pairs], toks, a.score_batch, want_h=False)
                r_, _ = decide_all(ag, [pair_pieces(ag, prompts[b], n_, p_, cue) for b, p_, n_ in pairs], toks, a.score_batch, want_h=False)
                D_new[i] = (np.asarray(f) - np.asarray(r_)) / 2.0
            else:
                sp, _ = decide_all(ag, [L7.verify_pieces(ag, prompts[b], p_, cue) for b, p_, n_ in pairs], toks, a.score_batch, want_h=False)
                sn, _ = decide_all(ag, [L7.verify_pieces(ag, prompts[b], n_, cue) for b, p_, n_ in pairs], toks, a.score_batch, want_h=False)
                D_new[i] = np.asarray(sp) - np.asarray(sn)
            ag.use('verify')
            sp, _ = decide_all(ag, [L7.verify_pieces(ag, prompts[b], p_, vcue) for b, p_, n_ in pairs], yn, a.score_batch, want_h=False)
            sn, _ = decide_all(ag, [L7.verify_pieces(ag, prompts[b], n_, vcue) for b, p_, n_ in pairs], yn, a.score_batch, want_h=False)
            D_ver[i] = np.asarray(sp) - np.asarray(sn)
        for q, (b, _p, _n) in enumerate(pairs):
            inf = L7.informed_of(batch[b])
            for name, Dm in (('new', D_new), ('verify', D_ver)):
                for i in range(N):
                    rec[name]['informed' if i in inf else 'ignorant'].append(1.0 if Dm[i, q] > 0 else (0.5 if Dm[i, q] == 0 else 0.0))
                t = Dm[:, q].sum()
                rec[name]['fused'].append(1.0 if t > 0 else (0.5 if t == 0 else 0.0))
    return dict(n_questions=len(examples), n_decidable=n_dec, pair_acc={k: {kk: (float(np.mean(v)) if v else None) for kk, v in d.items()} for k, d in rec.items()},
                n_pairs=len(rec['new']['fused']))


def job_cmp(C):
    a, ag, P, log, N = C['args'], C['ag'], C['P'], C['log'], C['N']
    role = 'cmp' if a.mode == 'pair' else 'cmpu'
    cue, toks = (C['cmp_cue'], C['ab']) if a.mode == 'pair' else (C['vcue'], C['yn'])
    cj = M.jload(os.path.join(a.cands_from, 'cands_train.json'))
    if int(cj.get('n_agents', -1)) != N or int(cj.get('seed', -1)) != a.seed or not cj.get('complete'):
        raise SystemExit(f'{a.cands_from}: candidates of N {cj.get("n_agents")} seed {cj.get("seed")} complete {cj.get("complete")}')
    by_id = {ex['id']: ex for ex in C['train']}
    rows = [r for r in cj['rows'] if r['id'] in by_id and decidable(r)]
    if a.limit_train:
        rows = rows[:a.limit_train]
    log(f'{role}: {len(rows)} decidable rows of {len(cj["rows"])} candidate rows; mode {a.mode}; adapter copied from verify: {ag.add_role(role, init_from="verify")} tensors')
    tr = train_evaluator(C, rows, by_id, role, a.mode, cue, toks)
    torch.save(dict(job='cmp', role=role, mode=a.mode, n_agents=N, seed=a.seed, state=ag.role_state(role), config=vars(a), train=dict(tr, history=None), cue=(CMP_CUE if a.mode == 'pair' else L7.VERIFY_CUE)),
               os.path.join(a.out, 'trainable.pt'))
    t0 = time.time()
    qc = quick_check(C, C['val'][:a.quick_n], role, a.mode, cue, toks, C['vcue'], C['yn'])
    log(f'quick check on {qc["n_questions"]} VAL questions ({qc["n_decidable"]} decidable, {qc["n_pairs"]} pairs): {qc["pair_acc"]}')
    return dict(train=tr, train_complete=tr['complete'], role=role, mode=a.mode, decidable_rows=len(rows), quick=qc, timings=dict(train_s=tr['seconds'], eval_s=time.time() - t0))


# ================================================================ job ext: scores and decision states for the factor graph
@torch.no_grad()
def extract_split(C, examples, name):
    a, ag, P, log, N = C['args'], C['ag'], C['P'], C['log'], C['N']
    wins, cands, _cids, tm = L7.round1_answers(C, examples, name, C['deadline'], log, name)
    rows, arr = [], dict(u_s=[], u_h=[], u0_s=[], u2_s=[], u2_h=[], p_d=[], p_h=[])
    u_off = c_off = p_off = 0
    t = dict(verify=0.0, prior=0.0, unary2=0.0, pair=0.0)
    have_u2, have_p = 'cmpu' in ag.roles, 'cmp' in ag.roles
    for bi, batch in enumerate(M.chunks(examples, a.gen_batch)):
        M.check_deadline(C['deadline'], f'extract {name} batch {bi}')
        B = len(batch)
        Cs = [L7.union(cands[ex['id']]) for ex in batch]
        W = [[wins[ex['id']][j] for ex in batch] for j in range(N)]
        Ks = [len(c) for c in Cs]
        prs = [[(x, y) for x in range(k) for y in range(x + 1, k)] for k in Ks]
        Us = [np.zeros((N, k), np.float32) for k in Ks]
        Uh = [np.zeros((N, k, ag.d_model), np.float16) for k in Ks]
        U2 = [np.zeros((N, k), np.float32) for k in Ks]
        U2h = [np.zeros((N, k, ag.d_model), np.float16) for k in Ks]
        Pd = [np.zeros((N, len(q), 2), np.float32) for q in prs]
        Ph = [np.zeros((N, len(q), 2, ag.d_model), np.float16) for q in prs]
        for i in range(N):
            prompts = [list(p) + list(s) for (p, s, _a) in P.span_prompt(batch, i, W)]
            where = [(b, c) for b in range(B) for c in range(Ks[b])]
            M.sync(ag.device); t0 = time.perf_counter()
            ag.use('verify')
            sc, hs = decide_all(ag, [L7.verify_pieces(ag, prompts[b], Cs[b][c], C['vcue']) for b, c in where], C['yn'], a.score_batch)
            for q, (b, c) in enumerate(where):
                Us[b][i, c] = sc[q]; Uh[b][i, c] = hs[q]
            M.sync(ag.device); t['verify'] += time.perf_counter() - t0
            if have_u2:
                t0 = time.perf_counter()
                ag.use('cmpu')
                sc, hs = decide_all(ag, [L7.verify_pieces(ag, prompts[b], Cs[b][c], C['vcue']) for b, c in where], C['yn'], a.score_batch)
                for q, (b, c) in enumerate(where):
                    U2[b][i, c] = sc[q]; U2h[b][i, c] = hs[q]
                M.sync(ag.device); t['unary2'] += time.perf_counter() - t0
            if have_p:
                t0 = time.perf_counter()
                ag.use('cmp')
                wp = [(b, q, o) for b in range(B) for q in range(len(prs[b])) for o in (0, 1)]
                if wp:
                    pcs = []
                    for b, q, o in wp:
                        x, y = prs[b][q]
                        pcs.append(pair_pieces(ag, prompts[b], Cs[b][x] if o == 0 else Cs[b][y], Cs[b][y] if o == 0 else Cs[b][x], C['cmp_cue']))
                    sc, hs = decide_all(ag, pcs, C['ab'], a.score_batch)
                    for k_, (b, q, o) in enumerate(wp):
                        Pd[b][i, q, o] = sc[k_]; Ph[b][i, q, o] = hs[k_]
                M.sync(ag.device); t['pair'] += time.perf_counter() - t0
        t0 = time.perf_counter()
        ag.use('verify')
        wh = [(b, c) for b in range(B) for c in range(Ks[b])]
        s0, _ = decide_all(ag, [L7.verify_pieces(ag, P.prior_prompt(batch[b]), Cs[b][c], C['vcue']) for b, c in wh], C['yn'], a.score_batch, want_h=False)
        M.sync(ag.device); t['prior'] += time.perf_counter() - t0
        k0 = 0
        for b, ex in enumerate(batch):
            K, Q = Ks[b], len(prs[b])
            idx = {L7.norm(c): k for k, c in enumerate(Cs[b])}
            rows.append(dict(id=ex['id'], gold=ex['answer'], owner=L7.owner_label(ex), informed=[int(x) for x in L7.informed_of(ex)], union=list(Cs[b]), labels=labels_of(Cs[b], ex['answer']),
                             tops=[int(idx[L7.norm(cands[ex['id']][i][0])]) for i in range(N)], K=K, u_off=u_off, c_off=c_off, pairs=[[int(x), int(y)] for x, y in prs[b]], p_off=p_off))
            arr['u_s'].append(Us[b].reshape(-1)); arr['u_h'].append(Uh[b].reshape(N * K, -1)); arr['u0_s'].append(np.asarray(s0[k0:k0 + K], np.float32))
            if have_u2:
                arr['u2_s'].append(U2[b].reshape(-1)); arr['u2_h'].append(U2h[b].reshape(N * K, -1))
            if have_p and Q:
                arr['p_d'].append(Pd[b].reshape(N * Q, 2)); arr['p_h'].append(Ph[b].reshape(N * Q, 2, -1))
            u_off += N * K; c_off += K; p_off += N * Q; k0 += K
        if (bi + 1) % 25 == 0:
            log(f'extract {name}: {len(rows)} questions; s/question verify {t["verify"] / len(rows):.3f} unary2 {t["unary2"] / len(rows):.3f} pair {t["pair"] / len(rows):.3f}')
    d = int(ag.d_model)
    fams = ['u'] + (['u2'] if have_u2 else []) + (['p'] if have_p else [])
    out = dict(u_s=np.concatenate(arr['u_s']).astype(np.float32), u_h=np.concatenate(arr['u_h']).astype(np.float16), u0_s=np.concatenate(arr['u0_s']).astype(np.float32))
    if have_u2:
        out['u2_s'] = np.concatenate(arr['u2_s']).astype(np.float32); out['u2_h'] = np.concatenate(arr['u2_h']).astype(np.float16)
    if have_p:
        out['p_d'] = (np.concatenate(arr['p_d']) if arr['p_d'] else np.zeros((0, 2))).astype(np.float32)
        out['p_h'] = (np.concatenate(arr['p_h']) if arr['p_h'] else np.zeros((0, 2, d))).astype(np.float16)
    index = dict(n_agents=N, seed=a.seed, split=name, d=d, families=fams, rows=rows)
    tmp = os.path.join(a.out, f'feats_{name}.tmp.npz')
    np.savez(tmp, **out)
    os.replace(tmp, os.path.join(a.out, f'feats_{name}.npz'))
    M.jdump(index, os.path.join(a.out, f'index_{name}.json'))
    # readouts of the current system on this split
    n = max(1, len(rows))
    ok_sum, any_c, dec = [], [], 0
    for r in rows:
        S = out['u_s'][r['u_off']:r['u_off'] + N * r['K']].reshape(N, r['K'])
        ok_sum.append(r['labels'][int(np.argmax(S.sum(0)))]); any_c.append(max(r['labels']))
        dec += int(max(r['labels']) == 1.0 and min(r['labels']) == 0.0)
    res = dict(n=len(rows), em_sum=100.0 * float(np.mean(ok_sum)), any_correct=100.0 * float(np.mean(any_c)), decidable=dec, K_mean=float(np.mean([r['K'] for r in rows])), families=fams,
               items=dict(unary=int(u_off), pairs_x_agents=int(p_off), candidates=int(c_off)), bytes=int(os.path.getsize(os.path.join(a.out, f'feats_{name}.npz'))),
               timing=dict(round1=tm, verify_s=t['verify'] / n, prior_s=t['prior'] / n, unary2_s=t['unary2'] / n, pair_s=t['pair'] / n))
    log(f'{name.upper()}: {res["n"]} questions, SUM em {res["em_sum"]:.2f}, union any {res["any_correct"]:.2f}, decidable {dec}, K {res["K_mean"]:.2f}, families {fams}, {res["bytes"] / 2 ** 20:.0f} MB | {res["timing"]}')
    return res


def job_ext(C):
    a = C['args']
    res = {}
    for name, exs in C['splits']:
        res[name] = extract_split(C, exs, name)
    return dict(splits=res, timings={})


# ================================================================ CLI
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--job', choices=('split', 'cmp', 'ext'))
    ap.add_argument('--mode', choices=('pair', 'unary'), default='pair')
    ap.add_argument('--n-agents', type=int)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--train')
    ap.add_argument('--val')
    ap.add_argument('--fresh')
    ap.add_argument('--out')
    ap.add_argument('--splits', default=None, help='ext: name=path,name=path ... (written in this order)')
    ap.add_argument('--train-json', default=None)
    ap.add_argument('--exclude-dirs', default=None)
    ap.add_argument('--n-rows', type=int, default=4000)
    ap.add_argument('--b0-from', default=None)
    ap.add_argument('--recv-from', default=None)
    ap.add_argument('--verify-from', default=None)
    ap.add_argument('--cands-from', default=None)
    ap.add_argument('--cmp-from', default=None)
    ap.add_argument('--cmpu-from', default=None)
    ap.add_argument('--sel-layer', type=int, default=18)
    ap.add_argument('--k-ev', type=int, default=L7.K_EV)
    ap.add_argument('--steps', type=int, default=1250)
    ap.add_argument('--batch', type=int, default=16, help='rows per step; every row gives 2 sequences')
    ap.add_argument('--lr-cmp', type=float, default=1e-4)
    ap.add_argument('--lr-lora', type=float, default=1e-4)
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--clip', type=float, default=1.0)
    ap.add_argument('--weight-decay', type=float, default=0.0)
    ap.add_argument('--log-every', type=int, default=50)
    ap.add_argument('--gen-batch', type=int, default=16)
    ap.add_argument('--score-batch', type=int, default=32)
    ap.add_argument('--max-new-tokens', type=int, default=M.ANSWER_MAX_NEW)
    ap.add_argument('--max-ctx-tokens', type=int, default=900)
    ap.add_argument('--quick-n', type=int, default=300)
    ap.add_argument('--limit-train', type=int, default=0)
    ap.add_argument('--limit-eval', type=int, default=0)
    ap.add_argument('--train-stop-epoch', type=float, default=0.0)
    ap.add_argument('--deadline-epoch', type=float, default=0.0)
    ap.add_argument('--min-free-mb', type=int, default=0)
    ap.add_argument('--host-tag', default='')
    ap.add_argument('--no-grad-ckpt', action='store_true')
    ap.add_argument('--layer-frac', type=float, default=M.LAYER_FRAC)
    ap.add_argument('--lora-r', type=int, default=M.LORA_R)
    ap.add_argument('--lora-alpha', type=int, default=M.LORA_ALPHA)
    ap.add_argument('--lora-dropout', type=float, default=0.0)
    ap.add_argument('--tiny', action='store_true')
    ap.add_argument('--hf-cache', default=None)
    ap.add_argument('--allow-fallback-data', action='store_true')
    return ap


def load_evaluator(ag, path, role, seed, N):
    ck = torch.load(os.path.join(path, 'trainable.pt'), map_location='cpu', weights_only=False)
    if ck.get('job') != 'cmp' or ck.get('role') != role or int(ck.get('seed', -1)) != seed or int(ck.get('n_agents', -1)) != N:
        raise SystemExit(f'{path}: not the {role} checkpoint of seed {seed} N {N}: job {ck.get("job")} role {ck.get("role")} seed {ck.get("seed")} N {ck.get("n_agents")}')
    ag.add_role(role)
    return dict(path=os.path.abspath(path), sha256=M.file_sha256(os.path.join(path, 'trainable.pt')), role=role, n_tensors=ag.load_role_state(role, ck['state']))


def main(argv=None):
    args = build_parser().parse_args(argv)
    for k in ('job', 'n_agents', 'seed', 'out'):
        if getattr(args, k) is None:
            raise SystemExit(f'--{k.replace("_", "-")} is required')
    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    sp = os.path.join(args.out, 'summary.json')
    if os.path.exists(sp):
        raise SystemExit(f'{sp} exists (never overwrite)')
    if args.min_free_mb and shutil.disk_usage(args.out).free // 2 ** 20 < args.min_free_mb:
        raise SystemExit(f'less than {args.min_free_mb} MB free under {args.out}')
    log = M.Log(os.path.join(args.out, 'log.txt'))
    log(f'l9_factor start pid {os.getpid()} host {platform.node()} tag {args.host_tag} job {args.job} mode {args.mode} N {args.n_agents} seed {args.seed} out {args.out}')
    N = int(args.n_agents)
    if args.job == 'split':
        if not args.train_json or not args.exclude_dirs:
            raise SystemExit('split needs --train-json and --exclude-dirs')
        res = job_split(args, log)
        M.jdump(dict(res, batch_name=BATCH, prereg=PREREG, complete=True, utc_end=M.utc(), scripts_sha=M.scripts_sha(SCRIPTS)), sp)
        return 0
    if M.DATA_IS_FALLBACK and not (args.tiny or args.allow_fallback_data):
        raise SystemExit('l1_data.py not importable: a formal run needs it')
    if not args.tiny and not args.b0_from:
        raise SystemExit('--b0-from is required outside --tiny')
    for k in ('recv_from', 'verify_from'):
        if getattr(args, k) is None:
            raise SystemExit(f'--{k.replace("_", "-")} is required')
    M.seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train, val, splits = [], [], []
    if args.job == 'cmp':
        for k in ('train', 'val', 'cands_from'):
            if getattr(args, k) is None:
                raise SystemExit(f'--{k.replace("_", "-")} is required for cmp')
        train, val = M.DATA.read_jsonl(args.train), M.DATA.read_jsonl(args.val)
        every = [('train', train), ('val', val)]
    else:
        if not args.splits:
            raise SystemExit('ext needs --splits name=path,...')
        for item in args.splits.split(','):
            name, path = item.split('=', 1)
            exs = M.DATA.read_jsonl(path)
            splits.append((name, exs[:args.limit_eval] if args.limit_eval else exs))
        every = splits
    for name, exs in every:
        bad = [ex.get('id') for ex in exs if len(ex.get('shards', [])) != N]
        if bad:
            raise SystemExit(f'{name}: {len(bad)} examples do not have {N} shards, e.g. {bad[:3]}')
    log('data: ' + ', '.join(f'{name} {len(exs)}' for name, exs in every))
    tiny = M.tiny_models([ex for _n, exs in every for ex in exs] + [TINY_WORDS], args.seed) if args.tiny else None
    deadline = args.deadline_epoch or None
    soft_stop = args.train_stop_epoch or None
    try:
        t0 = time.time()
        ag, b0 = L7.build_agent(args, tiny, device)
        rc = L7.load_role_ckpt(ag, args.recv_from, 'recv', 'recv', args.seed, N)
        vf = L7.load_role_ckpt(ag, args.verify_from, 'verify', 'ver', args.seed, N)
        extra = {}
        if args.job == 'ext':
            if args.cmp_from:
                extra['cmp'] = load_evaluator(ag, args.cmp_from, 'cmp', args.seed, N)
            if args.cmpu_from:
                extra['cmpu'] = load_evaluator(ag, args.cmpu_from, 'cmpu', args.seed, N)
        load_s = time.time() - t0
        P = L7.Prompter(ag, N, args.max_ctx_tokens, args.k_ev, args.sel_layer)
        yn = (int(ag.ids(L7.YES)[0]), int(ag.ids(L7.NO)[0]))
        ab = (int(ag.ids(TOK_A)[0]), int(ag.ids(TOK_B)[0]))
        if ab[0] == ab[1] and not args.tiny:
            raise SystemExit(f'the tokens of {TOK_A!r} and {TOK_B!r} coincide')
        log(f'model: {ag.name} layers {ag.n_layers} d {ag.d_model}; B0 {b0}; recv {rc["sha256"][:12]} verify {vf["sha256"][:12]} extra { {k: v["sha256"][:12] for k, v in extra.items()} }; yes/no {yn} A/B {ab}; doc ctx {P.doc_ctx}')
        C = dict(args=args, ag=ag, P=P, log=log, N=N, train=train, val=val, splits=splits, device=device, deadline=deadline, soft_stop=soft_stop, yn=yn, ab=ab,
                 vcue=[int(t) for t in ag.ids(L7.VERIFY_CUE)], cmp_cue=[int(t) for t in ag.ids(CMP_CUE)])
        res = job_cmp(C) if args.job == 'cmp' else job_ext(C)
    except M.Deadline as e:
        M.jdump(dict(incomplete=True, reason=str(e), utc=M.utc()), os.path.join(args.out, 'INCOMPLETE.json'))
        log(f'L9 INCOMPLETE: {e}')
        return 3
    summary = dict(job=args.job, n_agents=N, seed=args.seed, batch_name=BATCH, prereg=PREREG, complete=True, b0=b0, recv=rc, verify=vf, extra=extra, model=ag.name, host=platform.node(),
                   host_tag=args.host_tag, **res)
    summary['timings'] = dict(res.get('timings', {}), load_s=load_s, total_s=time.time() - t_start)
    if device.type == 'cuda':
        summary['timings']['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30
    import transformers
    summary.update(config=dict(vars(args), device=str(device), torch=torch.__version__, transformers=transformers.__version__, gpu=(torch.cuda.get_device_name(device) if device.type == 'cuda' else None)),
                   scripts_sha=M.scripts_sha(SCRIPTS), utc_end=M.utc(), pid=os.getpid())
    M.jdump(summary, sp)
    if args.job == 'cmp':
        log(f'l9_factor done: CMP-{args.mode}-N{N}-s{args.seed} train acc {res["train"]["train_acc_last1000"]} quick {res["quick"]["pair_acc"]}; total {time.time() - t_start:.0f} s')
    else:
        log(f'l9_factor done: EXT-N{N}-s{args.seed} ' + ' | '.join(f'{k} n {v["n"]} sum {v["em_sum"]:.2f}' for k, v in res['splits'].items()) + f'; total {time.time() - t_start:.0f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
