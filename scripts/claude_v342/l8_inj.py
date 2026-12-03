#!/usr/bin/env python
"""L8 (D8-98 appendix 5): SAME-LAYER INJECTION of the sender's hidden states.

The arms of l8_onset.py put the sender's layer-l states at the receiver's INPUT embedding layer through a learned projection, the least
natural interface. Here the state of layer l goes where a model with the same weights already reads layer-l states: the receiver's prompt
holds one placeholder position per (sender, layer l); at the output of block l (= hidden_states[l]) the residual stream of that position is
REPLACED by the sender's state of layer l (forward hook, multiplied by a learned per-layer gate, initial value 1). Later layers and later
positions read it natively. No projection. The receiver LoRA `lrecv` (copied from B0) is trained as in l8_onset.py.

Read position by arm (l8_onset.sender_states): onset | end | first | onset_s.   Controls at evaluation: shuf (states of another question),
none (no injection; the placeholders stay). Before training, the injection is also read once with the untrained receiver (= B0).
"""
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
import l8_onset as L8  # noqa: E402

BATCH = 'L8'
PREREG = 'D8-98'
SCRIPTS = ('l8_inj.py', 'l8_onset.py', 'l7_nagents.py', 'l7_data.py', 'l1_model.py', 'l1_data.py')
em = L7.em


class Injector:
    """forward hooks on the decoder blocks: block l - 1 outputs hidden_states[l]; at the planned positions that output is replaced by the planned vectors.
    Only a forward pass whose batch size and length equal the plan's is patched (the cached decoding steps of generation have length 1)."""

    def __init__(self, ag, layers):
        self.layers = [int(l) for l in layers]
        if min(self.layers) < 1 or max(self.layers) >= ag.n_layers:
            raise ValueError(f'injection layers {self.layers} must be within 1..{ag.n_layers - 1} (hidden_states[{ag.n_layers}] has passed the final norm)')
        blocks = ag.decoder.layers
        self.plan = None
        self.n_patched = 0
        self.handles = [blocks[l - 1].register_forward_hook(self._make(li)) for li, l in enumerate(self.layers)]

    def _make(self, li):
        def hook(_module, _inputs, output):
            pl = self.plan
            if pl is None:
                return None
            h = output[0] if isinstance(output, (tuple, list)) else output
            if h.shape[0] != pl['B'] or h.shape[1] != pl['T']:
                return None
            pos, vec = pl['pos'][:, :, li], pl['vec'][:, :, li]                     # [B, S], [B, S, d]
            B, S = pos.shape
            rows = torch.arange(B, device=h.device)[:, None].expand(B, S).reshape(-1)
            h2 = h.index_put((rows, pos.reshape(-1).to(h.device)), vec.reshape(B * S, -1).to(h.dtype))
            self.n_patched += 1
            return ((h2,) + tuple(output[1:])) if isinstance(output, (tuple, list)) else h2
        return hook

    def set(self, pos, vec, T):
        self.plan = dict(pos=pos, vec=vec, T=int(T), B=int(pos.shape[0]))

    def clear(self):
        self.plan = None

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


class InjState(nn.Module):
    """the placeholder's input embedding (initial value = the mean token embedding) and one gate per injection layer (initial value 1)"""

    def __init__(self, d, n_layers, mean_emb):
        super().__init__()
        self.ph = nn.Parameter(mean_emb.detach().float().clone().reshape(d))
        self.gate = nn.Parameter(torch.ones(n_layers))

    def soft(self, B, K):
        return self.ph[None, None, :].expand(B, K, -1)


def slot_plan(pieces, S, L, side, with_ans, device):
    """positions of the K = S * L placeholders (sender-major, then layer) in the assembled batch -> (pos [B, S, L], T)"""
    K = S * L
    lens = [len(p) + K + len(s) + (len(a) if with_ans else 0) for p, s, a in pieces]
    T = max(lens)
    pos = [[[((T - lens[b]) if side == 'left' else 0) + len(pieces[b][0]) + s * L + li for li in range(L)] for s in range(S)] for b in range(len(pieces))]
    return torch.tensor(pos, dtype=torch.long, device=device), T


def states_of(C, batch, cached=True):
    a, ag, P, N = C['args'], C['ag'], C['P'], C['N']
    own = C.get('own_answers') if cached else None
    Hs, n_empty, n_cached = [], 0, 0
    for j in range(N):
        ans = [own[ex['id']][j] for ex in batch] if (own is not None and all(ex['id'] in own for ex in batch)) else None
        if cached and own is not None and ans is None:                              # review finding F2: never fall back to live generation silently
            raise RuntimeError(f'the own-answer cache misses a training question of this batch (e.g. {[ex["id"] for ex in batch if ex["id"] not in own][:2]})')
        H, info = L8.sender_states(ag, P, batch, j, a.arm, C['layers'], a.max_new_tokens, answers=ans)
        n_empty += info['n_empty']
        n_cached += len(batch) if ans is not None else 0
        Hs.append(H)
    return Hs, n_empty, n_cached


@torch.no_grad()
def eval_inj(C, examples, label, control=None):
    """control: None | 'shuf' (states of the question 7 places later) | 'none' (no injection)"""
    a, ag, P, N, inj, st = C['args'], C['ag'], C['P'], C['N'], C['inj'], C['state']
    L, n = len(C['layers']), len(examples)
    tops, t_s, t_r, n_empty, fired = {}, 0.0, 0.0, 0, 0
    for bi, idx in enumerate(M.chunks(list(range(n)), a.gen_batch)):
        M.check_deadline(C['deadline'], f'eval {label} batch {bi}')
        batch = [examples[k] for k in idx]
        src = [examples[(k + 7) % n] for k in idx] if control == 'shuf' else batch
        M.sync(ag.device)
        t0 = time.perf_counter()
        Hs = None
        if control != 'none':
            Hs, ne, _ = states_of(C, src, cached=False)
            n_empty += ne
        M.sync(ag.device)
        t_s += time.perf_counter() - t0
        t0 = time.perf_counter()
        ag.use('lrecv')
        outs = []
        for i in range(N):
            pcs = L8.recv_pieces(ag, P, batch, i, C['hint_ids'], C['post_ids'])
            if Hs is not None:
                pos, T = slot_plan(pcs, N - 1, L, 'left', False, ag.device)
                inj.set(pos, L8.stack_others(Hs, i) * st.gate[None, None, :, None], T)
            n0 = inj.n_patched
            texts, _ = ag.generate(pcs, st.soft(len(batch), (N - 1) * L), a.max_new_tokens)
            inj.clear()
            got = inj.n_patched - n0                                                # review finding F1: every generation must be patched exactly once per layer
            if got != (L if Hs is not None else 0):
                raise RuntimeError(f'eval {label} batch {bi} receiver {i}: the injection hooks fired {got} times in one generation, expected {L if Hs is not None else 0}')
            fired += got
            outs.append(texts)
        M.sync(ag.device)
        t_r += time.perf_counter() - t0
        for b, ex in enumerate(batch):
            tops[ex['id']] = [outs[i][b] for i in range(N)]
    pct = lambda xs: (100.0 * float(np.mean(xs))) if len(xs) else None           # noqa: E731
    e = {ex['id']: [em(tops[ex['id']][i], ex['answer']) for i in range(N)] for ex in examples}
    buckets = {'own': [], 'other': [], 'none': []}
    for ex in examples:
        ow = L7.owner_label(ex)
        for i in range(N):
            buckets['none' if ow == 'none' else ('own' if ow == f'agent{i}' else 'other')].append(e[ex['id']][i])
    res = dict(n=n, control=control, em=pct([x for k in e for x in e[k]]), em_agent=[pct([e[k][i] for k in e]) for i in range(N)], either_correct=pct([max(e[k]) for k in e]),
               em_by_bucket={k: dict(n=len(v), em=pct(v)) for k, v in buckets.items()}, hooks_fired=fired, n_empty_sender_answers=n_empty,
               timing=dict(sender_s_per_example=t_s / max(1, n), receiver_s_per_example=t_r / max(1, n), total_s_per_example=(t_s + t_r) / max(1, n)))
    recs = [dict(id=ex['id'], gold=ex['answer'], owner=L7.owner_label(ex), tops=tops[ex['id']], em_agent=e[ex['id']]) for ex in examples]
    return res, recs


def train_inj(C, stream, steps, label):
    """like l8_onset.train_loop8, but every receiver's loss is back-propagated while its own injection plan is set (gradient checkpointing
    re-runs the blocks, and with them the hooks, during backward)"""
    a, ag, P, N, inj, st, log, device = C['args'], C['ag'], C['P'], C['N'], C['inj'], C['state'], C['log'], C['device']
    L = len(C['layers'])
    ag.use('lrecv', train=True)
    ag.train()
    opt, sched, counts = M.build_optimizer(ag, a.lr_recv, a.lr_proj, steps, a.warmup, a.weight_decay)
    params = [p for g in opt.param_groups for p in g['params']]
    if counts['lora'] == 0 or counts['adapter'] == 0:
        raise RuntimeError(f'{label}: trainable params lora {counts["lora"]} other {counts["adapter"]}')
    log(f'{label}: {steps} steps, lr lora {a.lr_recv} ({counts["lora"]:,}) placeholder + gates {a.lr_proj} ({counts["adapter"]:,}), warm-up {a.warmup}, clip {a.clip}, soft stop {C["soft_stop"]}')
    use_ac = device.type == 'cuda'
    times, losses, hist = [], [], []
    t_start, done, stopped, n_empty, n_cached, n_rows, fired0 = time.time(), 0, None, 0, 0, 0, inj.n_patched
    for s in range(steps):
        M.check_deadline(C['deadline'], f'{label} step {s}')
        if C['soft_stop'] and time.time() >= C['soft_stop']:
            stopped = f'soft time stop at step {s}/{steps}'
            break
        batch = next(stream)
        M.sync(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            Hs, ne, nc = states_of(C, batch)
            n_empty += ne
            n_cached += nc
            n_rows += N * len(batch)
        ag.use('lrecv', train=True)
        ag.train()
        la = []
        for i in range(N):
            pcs = L8.recv_pieces(ag, P, batch, i, C['hint_ids'], C['post_ids'], target='answer')
            pos, T = slot_plan(pcs, N - 1, L, 'right', True, device)
            n0 = inj.n_patched
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_ac):
                inj.set(pos, L8.stack_others(Hs, i) * st.gate[None, None, :, None], T)
                loss_i = ag.loss(pcs, st.soft(len(batch), (N - 1) * L))[0] / N
            if inj.n_patched - n0 != L:                                             # review finding F1: the forward pass must be patched once per layer
                raise RuntimeError(f'{label}: the injection hooks fired {inj.n_patched - n0} times in the forward pass of step {s}, expected {L}')
            if not torch.isfinite(loss_i):
                raise RuntimeError(f'{label}: non-finite loss at step {s}')
            loss_i.backward()
            inj.clear()
            la.append(float(loss_i.detach()) * N)
        gn = torch.nn.utils.clip_grad_norm_(params, a.clip)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        M.sync(device)
        times.append(time.perf_counter() - t0)
        losses.append(float(np.mean(la)))
        done = s + 1
        if done % a.log_every == 0 or done == steps:
            mem = f', peak {torch.cuda.max_memory_allocated(device) / 2 ** 30:.1f} GB' if use_ac else ''
            log(f'{label} step {done}/{steps} loss {np.mean(losses[-a.log_every:]):.4f} agents {["%.3f" % x for x in la]} lr {sched.get_last_lr()[0]:.2e} gnorm {float(gn):.2f} '
                f'gate {[round(float(x), 3) for x in st.gate.detach().cpu()]} empty {n_empty} {np.mean(times[-a.log_every:]):.3f} s/step{mem}')
            hist.append(dict(step=done, loss=float(np.mean(losses[-a.log_every:])), lr=float(sched.get_last_lr()[0])))
    if stopped:
        log(f'{label}: {stopped}')
    ag.eval()
    ag.use('lrecv', train=False)
    return dict(steps_done=done, steps_planned=steps, seconds=time.time() - t_start, step_time_s=float(np.mean(times)) if times else None,
                loss_first100=float(np.mean(losses[:100])) if losses else None, loss_last100=float(np.mean(losses[-100:])) if losses else None, history=hist, stopped=stopped,
                param_counts=counts, complete=bool(done == steps), n_empty=n_empty, hooks_fired=inj.n_patched - fired0,
                sender_answers_cached_rate=((n_cached / max(1, n_rows)) if a.arm in ('end', 'first') else None))


def job_inj(C):
    a, ag, log, N = C['args'], C['ag'], C['log'], C['N']
    n_copied = ag.add_role('lrecv', init_from='default')
    log(f'lrecv adapter: {n_copied} tensors copied from B0; arm {a.arm}; injection layers {C["layers"]}; placeholders per receiver {(N - 1) * len(C["layers"])}')
    pre = {}
    if a.pre_n:
        for c in (None, 'none'):
            r, _ = eval_inj(C, C['val'][:a.pre_n], f'pre/{c}', control=c)
            pre['inject' if c is None else 'none'] = r
        log(f'before training ({a.pre_n} VAL questions, receiver = B0): injected em {pre["inject"]["em"]:.2f} either {pre["inject"]["either_correct"]:.2f} | no injection em {pre["none"]["em"]:.2f} either {pre["none"]["either_correct"]:.2f}')
    tr = train_inj(C, M.batch_stream(C['train'], a.batch, a.seed + 3), a.steps, f'lrecv/inj-{a.arm}/N{N}/s{a.seed}')
    torch.save(dict(job='inj', role='lrecv', arm=a.arm, layers=list(C['layers']), n_agents=N, seed=a.seed, state=ag.role_state('lrecv'), inj={k: v.detach().half().cpu() for k, v in C['state'].state_dict().items()},
                    config=vars(a), train=dict(tr, history=None)), os.path.join(a.out, 'trainable.pt'))
    t_eval = time.time()
    out = {}
    for name, exs in (('val', C['val']), ('fresh', C['fresh'])):
        res, recs = eval_inj(C, exs, name)
        out[name] = res
        bk = {k: (v['n'], None if v['em'] is None else round(v['em'], 1)) for k, v in res['em_by_bucket'].items()}
        log(f'{name.upper()} inj-{a.arm}: em {res["em"]:.2f} agents {[round(x, 2) for x in res["em_agent"]]} either {res["either_correct"]:.2f} buckets {bk} | {res["timing"]}')
        if a.keep_preds:
            M.jdump(recs, os.path.join(a.out, f'preds_{name}.json'))
    ctl = {}
    for c in ('shuf', 'none'):
        res, recs = eval_inj(C, C['val'], f'val/{c}', control=c)
        ctl[c] = res
        log(f'VAL control {c}: em {res["em"]:.2f} agents {[round(x, 2) for x in res["em_agent"]]} either {res["either_correct"]:.2f}')
        if a.keep_preds:
            M.jdump(recs, os.path.join(a.out, f'preds_val_{c}.json'))
    d = int(ag.d_model)
    return dict(train=tr, train_complete=tr['complete'], pre=pre, val=out['val'], fresh=out['fresh'], controls=ctl,
                channel=dict(medium='hidden', interface='same-layer replacement', arm=a.arm, layers=list(C['layers']), vectors_per_sender=len(C['layers']), dims=d,
                             message_bytes_fp16=len(C['layers']) * d * 2, sender_decode_steps=(0 if a.arm in ('onset', 'onset_s') else a.max_new_tokens)),
                gates=[float(x) for x in C['state'].gate.detach().cpu()], hooks_fired=C['inj'].n_patched,
                hooks=dict(pre={k: v['hooks_fired'] for k, v in pre.items()}, train=tr['hooks_fired'], val=out['val']['hooks_fired'], fresh=out['fresh']['hooks_fired'],
                           shuf=ctl['shuf']['hooks_fired'], none=ctl['none']['hooks_fired']),
                lr=dict(lora=a.lr_recv, placeholder_and_gates=a.lr_proj), timings=dict(train_s=tr['seconds'], eval_s=time.time() - t_eval))


def build_parser():
    ap = L8.build_parser()
    ap.set_defaults(job='recv', layers='8,14,20,24')
    ap.add_argument('--pre-n', type=int, default=300, help='VAL questions read once before training with the untrained receiver')
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    for k in ('n_agents', 'seed', 'train', 'val', 'fresh', 'out'):
        if getattr(args, k) is None:
            raise SystemExit(f'--{k.replace("_", "-")} is required')
    if not args.tiny and not args.b0_from:
        raise SystemExit('--b0-from is required outside --tiny')
    if args.arm == 'onset_s' and not args.tsend_from:
        raise SystemExit('--tsend-from is required for the arm onset_s')
    if args.arm in ('end', 'first') and not args.answers_from:                      # review finding F2
        raise SystemExit('--answers-from (the OWN run of the same seed and machine) is required for the arms end / first')
    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    sp = os.path.join(args.out, 'summary.json')
    if os.path.exists(sp):
        raise SystemExit(f'{sp} exists (never overwrite)')
    if args.min_free_mb and shutil.disk_usage(args.out).free // 2 ** 20 < args.min_free_mb:
        raise SystemExit(f'less than {args.min_free_mb} MB free under {args.out}')
    log = M.Log(os.path.join(args.out, 'log.txt'))
    log(f'l8_inj start pid {os.getpid()} host {platform.node()} tag {args.host_tag} arm {args.arm} N {args.n_agents} seed {args.seed} out {args.out}')
    if M.DATA_IS_FALLBACK and not (args.tiny or args.allow_fallback_data):
        raise SystemExit('l1_data.py not importable: a formal run needs it')
    M.seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    N = int(args.n_agents)
    train, val, fresh = M.DATA.read_jsonl(args.train), M.DATA.read_jsonl(args.val), M.DATA.read_jsonl(args.fresh)
    if args.limit_train:
        train = train[:args.limit_train]
    if args.limit_eval:
        val, fresh = val[:args.limit_eval], fresh[:args.limit_eval]
    for name, exs in (('train', train), ('val', val), ('fresh', fresh)):
        bad = [ex.get('id') for ex in exs if len(ex.get('shards', [])) != N]
        if bad:
            raise SystemExit(f'{name}: {len(bad)} examples do not have {N} shards, e.g. {bad[:3]}')
    log(f'data: train {len(train)} val {len(val)} fresh {len(fresh)}; N {N}')
    tiny = M.tiny_models(train + val + fresh + [L8.TINY_WORDS], args.seed) if args.tiny else None
    deadline = args.deadline_epoch or None
    soft_stop = args.train_stop_epoch or None
    inj = None
    try:
        t0 = time.time()
        ag, b0 = L7.build_agent(args, tiny, device)
        tsend = None
        if args.arm == 'onset_s':
            if args.tiny and not os.path.exists(os.path.join(args.tsend_from, 'trainable.pt')):
                ag.add_role('tsend')
            else:
                tsend = L7.load_role_ckpt(ag, args.tsend_from, 'tsend', 'tsend', args.seed, N)
        load_s = time.time() - t0
        layers = [int(x) for x in args.layers.split(',')]
        P = L7.Prompter(ag, N, args.max_ctx_tokens, args.k_ev, args.sel_layer)
        state = InjState(ag.d_model, len(layers), ag.embed.weight[:20000].detach().float().mean(0)).to(device)
        ag.inj_state = state
        inj = Injector(ag, layers)
        log(f'model: {ag.name} layers {ag.n_layers} d {ag.d_model}; B0 {b0}; tsend {tsend}; doc ctx {P.doc_ctx}; injection at blocks {layers}')
        C = dict(args=args, ag=ag, P=P, log=log, N=N, train=train, val=val, fresh=fresh, device=device, deadline=deadline, soft_stop=soft_stop, layers=layers, inj=inj, state=state,
                 hint_ids=ag.ids(L8.HINT), post_ids=ag.ids(L8.SLOT_POST), b0_sha=(b0 or {}).get('sha256'))
        if args.answers_from:
            oj = M.jload(os.path.join(args.answers_from, 'own_answers.json'))
            if int(oj.get('n_agents', -1)) != N or int(oj.get('seed', -1)) != args.seed or oj.get('b0') != C['b0_sha'] or int(oj.get('max_new_tokens', -1)) != args.max_new_tokens:
                raise SystemExit(f'{args.answers_from}: own answers do not match this run')
            C['own_answers'] = oj['answers']
            log(f'own answers: {len(oj["answers"])} training questions from {args.answers_from}')
        res = job_inj(C)
    except M.Deadline as e:
        M.jdump(dict(incomplete=True, reason=str(e), utc=M.utc()), os.path.join(args.out, 'INCOMPLETE.json'))
        log(f'L8 INJ INCOMPLETE: {e}')
        return 3
    finally:
        if inj is not None:
            inj.remove()
    summary = dict(job='inj', arm=args.arm, n_agents=N, seed=args.seed, batch_name=BATCH, prereg=PREREG, complete=True, b0=b0, tsend=tsend, model=ag.name, host=platform.node(), host_tag=args.host_tag, **res)
    summary['timings'] = dict(res.get('timings', {}), load_s=load_s, total_s=time.time() - t_start)
    if device.type == 'cuda':
        summary['timings']['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30
    import transformers
    summary.update(config=dict(vars(args), device=str(device), torch=torch.__version__, transformers=transformers.__version__, gpu=(torch.cuda.get_device_name(device) if device.type == 'cuda' else None)),
                   scripts_sha=M.scripts_sha(SCRIPTS), utc_end=M.utc(), pid=os.getpid())
    M.jdump(summary, sp)
    v = res['val']
    log(f'l8_inj done: INJ-{args.arm}-N{N}-s{args.seed} VAL em {v["em"]:.2f} either {v["either_correct"]:.2f} fresh {res["fresh"]["em"]:.2f} | shuf {res["controls"]["shuf"]["em"]:.2f} none {res["controls"]["none"]["em"]:.2f}; total {time.time() - t_start:.0f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
