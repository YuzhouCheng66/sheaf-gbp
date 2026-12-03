#!/usr/bin/env python
"""L8 (D8-98): hidden states read at the ANSWER-ONSET position as the evidence message between N same-model agents.

The supervisor's hypothesis: earlier latent arms read the sender's hidden state in the wrong place (answer-token input positions, the
last of which only predicts the end mark); read it instead at the position that is about to emit the FIRST answer token.

One base model, N agents = N shards, LoRA roles (l7_nagents.AgentN): `default` = the frozen B0 adapter (sender of the arms onset / end /
first), `tsend` = the D8-97 text sender (sender of the arm onset_s), `lrecv` = the receiver trained here (copied from B0).
Message of sender j: hidden_states[l] at ONE position, for every l in --layers (no compression). Read position by arm:
  onset   : the last prompt token of j's own answering prompt (its output is the first answer token)
  first   : the first token of j's own greedy answer as input (the old "slot 0")
  end     : the last token of j's own greedy answer as input (its output is the end mark); an empty answer falls back to the onset position
  onset_s : the last prompt token of j's text-sender prompt under the tsend adapter (about to write the supporting sentence)
Receiver i: [own documents] HINT [(N-1) x L soft tokens] \\n [question] Answer:   with a per-layer projection (LayerNorm -> Linear, identity
init, learned scale) + layer and sender-order embeddings.

jobs: probe (E0: forward-only diagnostics of what each position holds) | recv (train the receiver of one arm, evaluate round-1 answers
      with the controls shuf / zero).
"""
import argparse
import os
import platform
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import l1_model as M  # noqa: E402
import l7_nagents as L7  # noqa: E402

BATCH = 'L8'
PREREG = 'D8-98'
ARMS = ('onset', 'end', 'first', 'onset_s')
HINT = '\nFrom the other agents:'
SLOT_POST = '\n'
SCRIPTS = ('l8_onset.py', 'l7_nagents.py', 'l7_data.py', 'l1_model.py', 'l1_data.py')
TINY_WORDS = dict(question=L7.TINY_WORDS['question'] + ' from the other agents :', answer='yes no')
em = L7.em


# ================================================================ the projection of the sender's states into soft tokens
class SlotProj(nn.Module):
    """[B, S, L, d] sender states -> [B, S*L, d] soft tokens. Per layer: LayerNorm -> Linear (identity init) -> learned scale (initial
    value = mean token-embedding norm / sqrt(d)); plus a layer embedding and a sender-order embedding (zero init). float32."""

    def __init__(self, d, n_layers, n_senders, emb_norm):
        super().__init__()
        self.d, self.L, self.S = int(d), int(n_layers), int(n_senders)
        self.ln = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_layers)])
        self.lin = nn.ModuleList([nn.Linear(d, d) for _ in range(n_layers)])
        for m in self.lin:
            with torch.no_grad():
                m.weight.copy_(torch.eye(d))
                m.bias.zero_()
        self.scale = nn.Parameter(torch.full((n_layers,), float(emb_norm) / d ** 0.5))
        self.layer_emb = nn.Parameter(torch.zeros(n_layers, d))
        self.sender_emb = nn.Parameter(torch.zeros(n_senders, d))

    def forward(self, H):
        B, S, L, d = H.shape
        if S != self.S or L != self.L or d != self.d:
            raise ValueError(f'states {tuple(H.shape)} do not match S {self.S} L {self.L} d {self.d}')
        with torch.autocast(device_type=H.device.type, enabled=False):
            H = H.float()
            out = [self.lin[l](self.ln[l](H[:, :, l])) * self.scale[l] + self.layer_emb[l] + self.sender_emb[None] for l in range(L)]
            return torch.stack(out, 2).reshape(B, S * L, d)


# ================================================================ sender: hidden states at the read position
@torch.no_grad()
def sender_states(ag, P, batch, j, arm, layers, max_new, answers=None):
    """agent j's hidden states at the arm's read position -> (H [B, L, d] float32, info). Leaves the agent in eval mode on the sender's adapter.
    answers: agent j's own greedy answers of the batch if they were computed before (job `own`); otherwise they are generated here."""
    role = 'tsend' if arm == 'onset_s' else 'default'
    ag.use(role)
    ag.eval()
    pcs = P.pieces(batch, j, 'sender' if arm == 'onset_s' else 'own')
    prompts = [list(p) + list(s) for p, s, _ in pcs]
    texts, ans = None, [[] for _ in batch]
    if arm in ('end', 'first'):
        if answers is not None:
            texts = list(answers)
        else:
            texts, _ = L7.greedy(ag, pcs, role, max_new)
        ans = [([int(t) for t in ag.ids(' ' + t_)] if t_ else []) for t_ in texts]
        ag.use(role)
    A = ag.assemble([(p, a, []) for p, a in zip(prompts, ans)], None, 'right', embeds=False)
    out = ag.decoder(input_ids=A['ids'], attention_mask=A['mask'], output_hidden_states=True, use_cache=False)
    pos = []
    for b in range(len(batch)):
        s, pl, al = int(A['start'][b]), len(prompts[b]), len(ans[b])
        if arm in ('onset', 'onset_s') or al == 0:
            pos.append(s + pl - 1)
        elif arm == 'first':
            pos.append(s + pl)
        else:
            pos.append(s + pl + al - 1)
    rows = torch.arange(len(batch), device=out.hidden_states[0].device)
    idx = torch.tensor(pos, dtype=torch.long, device=rows.device)
    H = torch.stack([out.hidden_states[int(l)][rows, idx] for l in layers], 1).float()
    return H, dict(texts=texts, n_empty=sum(1 for a in ans if not a) if arm in ('end', 'first') else 0, pos=pos, prompt_len=[len(p) for p in prompts], ans_len=[len(a) for a in ans])


def recv_pieces(ag, P, batch, i, hint_ids, post_ids, target=None):
    """receiver i: pre = [BOS] own documents + HINT ; (soft tokens go here) ; suf = newline + question ; same document budget as the window reader"""
    out = []
    for ex in batch:
        tgt = M.DATA.answer_target(ex) if target == 'answer' else None
        (pre, suf, ans), tr = L7.fit_pieces(ag, ex, i, lambda e, i=i: L7.doc_parts(e, i), P.doc_ctx, tgt)
        P._count(tr)
        out.append((list(pre) + list(hint_ids), list(post_ids) + list(suf), ans))
    return out


def stack_others(Hs, i):
    return torch.stack([h for j, h in enumerate(Hs) if j != i], 1)                # [B, N-1, L, d], senders in ascending agent order


# ================================================================ training loop (LoRA of lrecv + the projection; soft stop + hard deadline)
def train_loop8(ag, step_fn, stream, steps, args, device, log, label, deadline=None, soft_stop=None):
    ag.use('lrecv', train=True)
    ag.train()
    opt, sched, counts = M.build_optimizer(ag, args.lr_recv, args.lr_proj, steps, args.warmup, args.weight_decay)
    params = [p for g in opt.param_groups for p in g['params']]
    if counts['lora'] == 0 or counts['adapter'] == 0:
        raise RuntimeError(f'{label}: trainable params lora {counts["lora"]} projection {counts["adapter"]}')
    log(f'{label}: {steps} steps, lr lora {args.lr_recv} ({counts["lora"]:,}) projection {args.lr_proj} ({counts["adapter"]:,}), warm-up {args.warmup}, clip {args.clip}, soft stop {soft_stop}')
    use_ac = device.type == 'cuda'
    times, losses, hist = [], [], []
    t_start = time.time()
    done, stopped = 0, None
    for s in range(steps):
        M.check_deadline(deadline, f'{label} step {s}')
        if soft_stop and time.time() >= soft_stop:
            stopped = f'soft time stop at step {s}/{steps}'
            break
        batch = next(stream)
        M.sync(device)
        t0 = time.perf_counter()
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_ac):
            loss, info = step_fn(batch)
        if not torch.isfinite(loss):
            raise RuntimeError(f'{label}: non-finite loss at step {s}')
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        M.sync(device)
        times.append(time.perf_counter() - t0)
        losses.append(float(loss.detach()))
        done = s + 1
        if done % args.log_every == 0 or done == steps:
            mem = f', peak {torch.cuda.max_memory_allocated(device) / 2 ** 30:.1f} GB' if use_ac else ''
            log(f'{label} step {done}/{steps} loss {np.mean(losses[-args.log_every:]):.4f} agents {["%.3f" % x for x in info.get("loss_agent", [])]} lr {sched.get_last_lr()[0]:.2e} '
                f'gnorm {float(gn):.2f} empty {info.get("n_empty", 0)} {np.mean(times[-args.log_every:]):.3f} s/step{mem}')
            hist.append(dict(step=done, loss=float(np.mean(losses[-args.log_every:])), lr=float(sched.get_last_lr()[0])))
    if stopped:
        log(f'{label}: {stopped}')
    ag.eval()
    ag.use('lrecv', train=False)
    return dict(steps_done=done, steps_planned=steps, seconds=time.time() - t_start, step_time_s=float(np.mean(times)) if times else None,
                loss_first100=float(np.mean(losses[:100])) if losses else None, loss_last100=float(np.mean(losses[-100:])) if losses else None, history=hist, stopped=stopped,
                param_counts=counts, complete=bool(done == steps))


# ================================================================ evaluation of round-1 answers
@torch.no_grad()
def eval_round1(C, examples, label, control=None):
    """control: None | 'shuf' (every sender state comes from the question 7 places later in the list) | 'zero' (states set to zero)"""
    a, ag, P, N, proj = C['args'], C['ag'], C['P'], C['N'], C['proj']
    n = len(examples)
    tops = {}
    t_s = t_r = 0.0
    n_empty = 0
    for bi, idx in enumerate(M.chunks(list(range(n)), a.gen_batch)):
        M.check_deadline(C['deadline'], f'eval {label} batch {bi}')
        batch = [examples[k] for k in idx]
        src = [examples[(k + 7) % n] for k in idx] if control == 'shuf' else batch
        M.sync(ag.device)
        t0 = time.perf_counter()
        Hs = []
        for j in range(N):
            H, info = sender_states(ag, P, src, j, a.arm, C['layers'], a.max_new_tokens)
            n_empty += info['n_empty']
            Hs.append(torch.zeros_like(H) if control == 'zero' else H)
        M.sync(ag.device)
        t_s += time.perf_counter() - t0
        t0 = time.perf_counter()
        ag.use('lrecv')
        outs = []
        for i in range(N):
            soft = proj(stack_others(Hs, i))
            texts, _ = ag.generate(recv_pieces(ag, P, batch, i, C['hint_ids'], C['post_ids']), soft, a.max_new_tokens)
            outs.append(texts)
        M.sync(ag.device)
        t_r += time.perf_counter() - t0
        for b, ex in enumerate(batch):
            tops[ex['id']] = [outs[i][b] for i in range(N)]
        if C['log'] and (bi + 1) % 25 == 0:
            C['log'](f'eval {label}: {len(tops)} examples; s/example sender {t_s / len(tops):.3f} receiver {t_r / len(tops):.3f}')
    pct = lambda xs: (100.0 * float(np.mean(xs))) if len(xs) else None           # noqa: E731
    e = {ex['id']: [em(tops[ex['id']][i], ex['answer']) for i in range(N)] for ex in examples}
    buckets = {'own': [], 'other': [], 'none': []}
    for ex in examples:
        ow = L7.owner_label(ex)
        for i in range(N):
            buckets['none' if ow == 'none' else ('own' if ow == f'agent{i}' else 'other')].append(e[ex['id']][i])
    agree = [float(len({L7.norm(t) for t in tops[ex['id']]}) == 1) for ex in examples]
    res = dict(n=n, control=control, em=pct([x for k in e for x in e[k]]), em_agent=[pct([e[k][i] for k in e]) for i in range(N)], either_correct=pct([max(e[k]) for k in e]),
               all_correct=pct([min(e[k]) for k in e]), agree_all=pct(agree), em_by_bucket={k: dict(n=len(v), em=pct(v)) for k, v in buckets.items()},
               timing=dict(sender_s_per_example=t_s / max(1, n), receiver_s_per_example=t_r / max(1, n), total_s_per_example=(t_s + t_r) / max(1, n)), n_empty_sender_answers=n_empty)
    recs = [dict(id=ex['id'], gold=ex['answer'], owner=L7.owner_label(ex), tops=tops[ex['id']], em_agent=e[ex['id']]) for ex in examples]
    return res, recs


def job_recv(C):
    a, ag, P, log, N = C['args'], C['ag'], C['P'], C['log'], C['N']
    proj, layers = C['proj'], C['layers']
    n_copied = ag.add_role('lrecv', init_from='default')
    log(f'lrecv adapter: {n_copied} tensors copied from B0; arm {a.arm}; layers {layers}; slots per receiver {(N - 1) * len(layers)}; projection scale init {float(proj.scale[0]):.4f}')
    stats = dict(n_empty=0, n=0)

    def step(batch):
        Hs = []
        own = C.get('own_answers')
        for j in range(N):
            cached = [own[ex['id']][j] for ex in batch] if (own is not None and all(ex['id'] in own for ex in batch)) else None
            stats['cached'] = stats.get('cached', 0) + (len(batch) if cached is not None else 0)
            H, info = sender_states(ag, P, batch, j, a.arm, layers, a.max_new_tokens, answers=cached)
            stats['n_empty'] += info['n_empty']
            stats['n'] += len(batch)
            Hs.append(H)
        ag.use('lrecv', train=True)
        ag.train()
        losses = [ag.loss(recv_pieces(ag, P, batch, i, C['hint_ids'], C['post_ids'], target='answer'), proj(stack_others(Hs, i)))[0] for i in range(N)]
        return torch.stack(losses).mean(), dict(loss_agent=[float(l.detach()) for l in losses], n_empty=stats['n_empty'])

    tr = train_loop8(ag, step, M.batch_stream(C['train'], a.batch, a.seed + 3), a.steps, a, C['device'], log, f'lrecv/{a.arm}/N{N}/s{a.seed}', C['deadline'], C['soft_stop'])
    torch.save(dict(job='recv8', role='lrecv', arm=a.arm, layers=list(layers), n_agents=N, seed=a.seed, state=ag.role_state('lrecv'), proj={k: v.detach().half().cpu() for k, v in proj.state_dict().items()},
                    config=vars(a), train=dict(tr, history=None)), os.path.join(a.out, 'trainable.pt'))
    t_eval = time.time()
    out = {}
    for name, exs in (('val', C['val']), ('fresh', C['fresh'])):
        res, recs = eval_round1(C, exs, name)
        out[name] = res
        bk = {k: (v['n'], None if v['em'] is None else round(v['em'], 1)) for k, v in res['em_by_bucket'].items()}
        log(f'{name.upper()} {a.arm} round 1: em {res["em"]:.2f} agents {[round(x, 2) for x in res["em_agent"]]} either {res["either_correct"]:.2f} buckets {bk} | {res["timing"]}')
        if a.keep_preds:
            M.jdump(recs, os.path.join(a.out, f'preds_{name}.json'))
    ctl = {}
    for c in ('shuf', 'zero'):
        res, _ = eval_round1(C, C['val'], f'val/{c}', control=c)
        ctl[c] = res
        log(f'VAL control {c}: em {res["em"]:.2f} agents {[round(x, 2) for x in res["em_agent"]]} either {res["either_correct"]:.2f}')
    d = int(ag.d_model)
    eye = torch.eye(d, device=proj.lin[0].weight.device)
    return dict(train=tr, train_complete=tr['complete'], val=out['val'], fresh=out['fresh'], controls=ctl, sender_empty_rate_train=(stats['n_empty'] / max(1, stats['n'])), sender_answers_cached_rate=(stats.get('cached', 0) / max(1, stats['n'])),
                channel=dict(medium='hidden', arm=a.arm, layers=list(layers), vectors_per_sender=len(layers), dims=d, message_bytes_fp16=len(layers) * d * 2, wire_bytes_fp16=len(layers) * d * 2 * (N - 1),
                             sender_decode_steps=(0 if a.arm in ('onset', 'onset_s') else a.max_new_tokens), hint=HINT),
                proj=dict(scale=[float(x) for x in proj.scale.detach().cpu()], layer_emb_norm=[float(x) for x in proj.layer_emb.detach().norm(dim=1).cpu()],
                          lin_offdiag_norm=[float((m.weight.detach() - eye).norm().cpu()) for m in proj.lin]),
                timings=dict(train_s=tr['seconds'], eval_s=time.time() - t_eval))


# ================================================================ own greedy answers of the training questions (so that the arms end / first need no generation while training)
@torch.no_grad()
def job_own(C):
    a, ag, P, log, N = C['args'], C['ag'], C['P'], C['log'], C['N']
    ans, t = {}, 0.0
    for bi, batch in enumerate(M.chunks(C['train'], a.gen_batch)):
        M.check_deadline(C['deadline'], f'own batch {bi}')
        M.sync(ag.device)
        t0 = time.perf_counter()
        outs = [L7.greedy(ag, P.pieces(batch, j, 'own'), 'default', a.max_new_tokens)[0] for j in range(N)]
        M.sync(ag.device)
        t += time.perf_counter() - t0
        for b, ex in enumerate(batch):
            ans[ex['id']] = [outs[j][b] for j in range(N)]
        if (bi + 1) % 50 == 0:
            log(f'own: {len(ans)} questions, {t / len(ans):.3f} s/question')
    e = [em(ans[ex['id']][j], ex['answer']) for ex in C['train'] for j in range(N)]
    M.jdump(dict(job='own', n_agents=N, seed=a.seed, n=len(ans), max_new_tokens=a.max_new_tokens, b0=C.get('b0_sha'), answers=ans), os.path.join(a.out, 'own_answers.json'))
    log(f'own answers of {len(ans)} training questions: EM {100.0 * float(np.mean(e)):.2f}, empty {100.0 * float(np.mean([not x for v in ans.values() for x in v])):.2f} %')
    return dict(own=dict(n=len(ans), em=100.0 * float(np.mean(e)), s_per_question=t / max(1, len(ans))), timings=dict(gen_s=t))


# ================================================================ E0: what each position holds (forward only)
@torch.no_grad()
def job_probe(C):
    a, ag, P, log, N = C['args'], C['ag'], C['P'], C['log'], C['N']
    layers = sorted(set(list(range(0, ag.n_layers + 1, max(1, a.probe_stride))) + [ag.n_layers]))
    norm_f = getattr(ag.decoder, 'norm', None)
    exs = C['val']
    POS = ('onset', 'first', 'end')
    feats = {p: [] for p in POS}
    lab = dict(correct=[], owner_me=[], ans_len=[])
    lens = {p: dict(own=np.zeros(len(layers)), gold=np.zeros(len(layers))) for p in POS}
    n_rows = 0
    for bi, batch in enumerate(M.chunks(exs, a.gen_batch)):
        M.check_deadline(C['deadline'], f'probe batch {bi}')
        for j in range(N):
            ag.use('default')
            ag.eval()
            pcs = P.pieces(batch, j, 'own')
            prompts = [list(p) + list(s) for p, s, _ in pcs]
            texts, _ = L7.greedy(ag, pcs, 'default', a.max_new_tokens)
            ans = [([int(t) for t in ag.ids(' ' + t_)] if t_ else []) for t_ in texts]
            ag.use('default')
            A = ag.assemble([(p, x, []) for p, x in zip(prompts, ans)], None, 'right', embeds=False)
            out = ag.decoder(input_ids=A['ids'], attention_mask=A['mask'], output_hidden_states=True, use_cache=False)
            B = len(batch)
            rows = torch.arange(B, device=out.hidden_states[0].device)
            pos = dict(onset=[int(A['start'][b]) + len(prompts[b]) - 1 for b in range(B)])
            pos['first'] = [pos['onset'][b] + (1 if ans[b] else 0) for b in range(B)]
            pos['end'] = [pos['onset'][b] + len(ans[b]) for b in range(B)]
            own_first = torch.tensor([(ans[b][0] if ans[b] else -1) for b in range(B)], device=rows.device)
            g_ids = [ag.ids(M.DATA.answer_target(ex)) for ex in batch]
            gold_first = torch.tensor([(g[0] if g else -1) for g in g_ids], device=rows.device)
            for p in POS:
                idx = torch.tensor(pos[p], dtype=torch.long, device=rows.device)
                H = torch.stack([out.hidden_states[l][rows, idx] for l in layers], 1)          # [B, nL, d]
                feats[p].append(H.float().cpu().numpy().astype(np.float16))
                for li in range(len(layers)):
                    h = H[:, li]
                    # hidden_states[n_layers] has already passed the final norm (review finding 1): do not apply it twice
                    lg = ag.lm_head(norm_f(h) if (norm_f is not None and layers[li] != ag.n_layers) else h).float()
                    top = lg.argmax(-1)
                    lens[p]['own'][li] += float((top == own_first).sum())
                    lens[p]['gold'][li] += float((top == gold_first).sum())
            for b, ex in enumerate(batch):
                lab['correct'].append(em(texts[b], ex['answer']))
                lab['owner_me'].append(float(L7.owner_label(ex) == f'agent{j}'))
                lab['ans_len'].append(len(ans[b]))
            n_rows += B
        if (bi + 1) % 20 == 0:
            log(f'probe: {n_rows} rows')
    X = {p: np.concatenate(feats[p]).astype(np.float32) for p in POS}                          # [n, nL, d]
    y = {k: np.asarray(v) for k, v in lab.items()}
    res = dict(n_rows=n_rows, layers=layers, own_answer_em=100.0 * float(y['correct'].mean()), owner_me_rate=float(y['owner_me'].mean()), ans_len_mean=float(y['ans_len'].mean()),
               single_token_answers=float((y['ans_len'] == 1).mean()), empty_answers=float((y['ans_len'] == 0).mean()), positions={})
    try:
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedKFold
        have_sk = True
    except Exception as e:                                                                    # pragma: no cover
        log(f'probe: sklearn unavailable ({e}); linear probes skipped')
        have_sk = False
    rng = np.random.RandomState(a.seed)
    pairs = rng.randint(0, n_rows, size=(min(4000, 4 * n_rows), 2))
    r2 = lambda v: [None if x is None else round(x, 3) for x in v]                            # noqa: E731
    for p in POS:
        rp = dict(logit_lens_own_first=[100.0 * x / n_rows for x in lens[p]['own']], logit_lens_gold_first=[100.0 * x / n_rows for x in lens[p]['gold']], auroc_correct=[], auroc_owner_me=[],
                  mean_vec_energy=[], pair_cos=[], pair_cos_centered=[], eff_rank=[])
        for li in range(len(layers)):
            Z = X[p][:, li]
            mu = Z.mean(0)
            rp['mean_vec_energy'].append(float((mu ** 2).sum() / max(1e-12, (Z ** 2).sum(1).mean())))
            nz = Z / np.maximum(1e-9, np.linalg.norm(Z, axis=1, keepdims=True))
            rp['pair_cos'].append(float((nz[pairs[:, 0]] * nz[pairs[:, 1]]).sum(1).mean()))
            Zc = Z - mu
            nc = Zc / np.maximum(1e-9, np.linalg.norm(Zc, axis=1, keepdims=True))
            rp['pair_cos_centered'].append(float((nc[pairs[:, 0]] * nc[pairs[:, 1]]).sum(1).mean()))
            k = int(min(64, n_rows - 1, Z.shape[1]))
            if have_sk and k >= 2:
                pca = PCA(n_components=k, random_state=0).fit(Zc)
                ev = pca.explained_variance_
                rp['eff_rank'].append(float(ev.sum() ** 2 / max(1e-12, (ev ** 2).sum())))
                F = pca.transform(Zc)
                F = F / (F.std(0, keepdims=True) + 1e-6)
                for name, key in (('auroc_correct', 'correct'), ('auroc_owner_me', 'owner_me')):
                    t = y[key]
                    if t.min() == t.max() or min(t.sum(), len(t) - t.sum()) < 5:
                        rp[name].append(None)
                        continue
                    sc = np.zeros(len(t))
                    for tr_i, te_i in StratifiedKFold(5, shuffle=True, random_state=0).split(F, t):
                        sc[te_i] = LogisticRegression(C=0.5, max_iter=500).fit(F[tr_i], t[tr_i]).decision_function(F[te_i])
                    rp[name].append(float(roc_auc_score(t, sc)))
            else:
                rp['eff_rank'].append(None)
                rp['auroc_correct'].append(None)
                rp['auroc_owner_me'].append(None)
        res['positions'][p] = rp
        log(f'probe {p}: layers {layers}')
        log(f'  logit lens own first {[round(x, 1) for x in rp["logit_lens_own_first"]]}')
        log(f'  logit lens gold first {[round(x, 1) for x in rp["logit_lens_gold_first"]]}')
        log(f'  AUROC own answer correct {r2(rp["auroc_correct"])}')
        log(f'  AUROC answer in my shard {r2(rp["auroc_owner_me"])}')
        log(f'  mean-vector energy {r2(rp["mean_vec_energy"])} | centred pair cosine {r2(rp["pair_cos_centered"])} | effective rank (top 64) {r2(rp["eff_rank"])}')
    return dict(probe=res, timings={})


# ================================================================ CLI
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--job', choices=('probe', 'recv', 'own'))
    ap.add_argument('--arm', choices=ARMS, default='onset')
    ap.add_argument('--layers', default='6,12,18,24,28')
    ap.add_argument('--n-agents', type=int)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--train')
    ap.add_argument('--val')
    ap.add_argument('--fresh')
    ap.add_argument('--out')
    ap.add_argument('--b0-from', default=None)
    ap.add_argument('--tsend-from', default=None)
    ap.add_argument('--answers-from', default=None, help='run directory of the job `own` (same seed and N): the senders\' own answers of the training questions')
    ap.add_argument('--sel-layer', type=int, default=18)
    ap.add_argument('--k-ev', type=int, default=L7.K_EV, help="only sets the document budget, so that it equals the window reader's")
    ap.add_argument('--steps', type=int, default=2500)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr-recv', type=float, default=1e-4)
    ap.add_argument('--lr-proj', type=float, default=1e-3)
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--clip', type=float, default=1.0)
    ap.add_argument('--weight-decay', type=float, default=0.0)
    ap.add_argument('--log-every', type=int, default=50)
    ap.add_argument('--gen-batch', type=int, default=16)
    ap.add_argument('--max-new-tokens', type=int, default=M.ANSWER_MAX_NEW)
    ap.add_argument('--max-ctx-tokens', type=int, default=900)
    ap.add_argument('--probe-stride', type=int, default=2)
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
    ap.add_argument('--keep-preds', action='store_true')
    ap.add_argument('--allow-fallback-data', action='store_true')
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    for k in ('job', 'n_agents', 'seed', 'val', 'fresh', 'out'):
        if getattr(args, k) is None:
            raise SystemExit(f'--{k.replace("_", "-")} is required')
    if args.job in ('recv', 'own') and not args.train:
        raise SystemExit('--train is required for recv / own')
    if not args.tiny and not args.b0_from:
        raise SystemExit('--b0-from is required outside --tiny')
    if args.arm == 'onset_s' and args.job == 'recv' and not args.tsend_from:
        raise SystemExit('--tsend-from is required for the arm onset_s')
    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    sp = os.path.join(args.out, 'summary.json')
    if os.path.exists(sp):
        raise SystemExit(f'{sp} exists (never overwrite)')
    if args.min_free_mb:
        free = shutil.disk_usage(args.out).free // 2 ** 20
        if free < args.min_free_mb:
            raise SystemExit(f'only {free} MB free under {args.out} (< {args.min_free_mb})')
    log = M.Log(os.path.join(args.out, 'log.txt'))
    log(f'l8_onset start pid {os.getpid()} host {platform.node()} tag {args.host_tag} job {args.job} arm {args.arm} N {args.n_agents} seed {args.seed} out {args.out}')
    if M.DATA_IS_FALLBACK and not (args.tiny or args.allow_fallback_data):
        raise SystemExit('l1_data.py not importable: a formal run needs it')
    M.seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    N = int(args.n_agents)
    train = M.DATA.read_jsonl(args.train) if args.job in ('recv', 'own') else []
    val, fresh = M.DATA.read_jsonl(args.val), M.DATA.read_jsonl(args.fresh)
    if args.limit_train:
        train = train[:args.limit_train]
    if args.limit_eval:
        val, fresh = val[:args.limit_eval], fresh[:args.limit_eval]
    for name, exs in (('train', train), ('val', val), ('fresh', fresh)):
        bad = [ex.get('id') for ex in exs if len(ex.get('shards', [])) != N]
        if bad:
            raise SystemExit(f'{name}: {len(bad)} examples do not have {N} shards, e.g. {bad[:3]}')
    log(f'data: train {len(train)} val {len(val)} fresh {len(fresh)}; N {N}')
    tiny = M.tiny_models(train + val + fresh + [TINY_WORDS], args.seed) if args.tiny else None
    deadline = args.deadline_epoch or None
    soft_stop = args.train_stop_epoch or None
    try:
        t0 = time.time()
        ag, b0 = L7.build_agent(args, tiny, device)
        tsend = None
        if args.arm == 'onset_s' and args.job == 'recv':
            if args.tiny and not os.path.exists(os.path.join(args.tsend_from, 'trainable.pt')):
                ag.add_role('tsend')
            else:
                tsend = L7.load_role_ckpt(ag, args.tsend_from, 'tsend', 'tsend', args.seed, N)
        load_s = time.time() - t0
        layers = [int(x) for x in args.layers.split(',')]
        if max(layers) > ag.n_layers or min(layers) < 0:
            raise SystemExit(f'--layers {layers} outside 0..{ag.n_layers}')
        P = L7.Prompter(ag, N, args.max_ctx_tokens, args.k_ev, args.sel_layer)
        emb_norm = float(ag.embed.weight[:20000].detach().float().norm(dim=1).mean())
        proj = SlotProj(ag.d_model, len(layers), N - 1, emb_norm).to(device)
        ag.slot_proj = proj
        log(f'model: {ag.name} layers {ag.n_layers} d {ag.d_model} bos {ag.bos} eos {ag.eos}; B0 {b0}; tsend {tsend}; doc ctx {P.doc_ctx} (max {args.max_ctx_tokens}); embedding norm {emb_norm:.4f}')
        C = dict(args=args, ag=ag, P=P, log=log, N=N, train=train, val=val, fresh=fresh, device=device, deadline=deadline, soft_stop=soft_stop, proj=proj, layers=layers,
                 hint_ids=ag.ids(HINT), post_ids=ag.ids(SLOT_POST))
        C['b0_sha'] = (b0 or {}).get('sha256')
        if args.job == 'recv' and args.answers_from:
            oj = M.jload(os.path.join(args.answers_from, 'own_answers.json'))
            if int(oj.get('n_agents', -1)) != N or int(oj.get('seed', -1)) != args.seed or oj.get('b0') != C['b0_sha'] or int(oj.get('max_new_tokens', -1)) != args.max_new_tokens:
                raise SystemExit(f'{args.answers_from}: own answers of N {oj.get("n_agents")} seed {oj.get("seed")} b0 {str(oj.get("b0"))[:12]} max_new {oj.get("max_new_tokens")} do not match this run')
            C['own_answers'] = oj['answers']
            log(f'own answers: {len(oj["answers"])} training questions from {args.answers_from}')
        res = job_probe(C) if args.job == 'probe' else job_own(C) if args.job == 'own' else job_recv(C)
    except M.Deadline as e:
        M.jdump(dict(incomplete=True, reason=str(e), utc=M.utc()), os.path.join(args.out, 'INCOMPLETE.json'))
        log(f'L8 INCOMPLETE: {e}')
        return 3
    summary = dict(job=args.job, arm=args.arm, n_agents=N, seed=args.seed, batch_name=BATCH, prereg=PREREG, complete=True, b0=b0, tsend=tsend, model=ag.name, host=platform.node(), host_tag=args.host_tag, **res)
    summary['timings'] = dict(res.get('timings', {}), load_s=load_s, total_s=time.time() - t_start)
    if device.type == 'cuda':
        summary['timings']['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30
    import transformers
    summary.update(config=dict(vars(args), lora_targets=list(M.LORA_TARGETS), device=str(device), torch=torch.__version__, transformers=transformers.__version__,
                               gpu=(torch.cuda.get_device_name(device) if device.type == 'cuda' else None)),
                   scripts_sha=M.scripts_sha(SCRIPTS), utc_end=M.utc(), pid=os.getpid())
    M.jdump(summary, sp)
    if args.job == 'own':
        log(f'l8_onset done: OWN-N{N}-s{args.seed} {res["own"]}; total {time.time() - t_start:.0f} s')
    elif args.job == 'recv':
        v = res['val']
        log(f'l8_onset done: RECV8-{args.arm}-N{N}-s{args.seed} VAL em {v["em"]:.2f} either {v["either_correct"]:.2f} fresh {res["fresh"]["em"]:.2f} | shuf {res["controls"]["shuf"]["em"]:.2f} zero {res["controls"]["zero"]["em"]:.2f}; total {time.time() - t_start:.0f} s')
    else:
        log(f'l8_onset done: PROBE-N{N}-s{args.seed} rows {res["probe"]["n_rows"]}; total {time.time() - t_start:.0f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
