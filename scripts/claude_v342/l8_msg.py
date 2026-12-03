#!/usr/bin/env python
"""L8 (D8-98 appendix 10): the ONSET MESSAGE arms OMSG.

One forward pass of a sender gives two things at the answer onset: where its evidence is (the attention row: the zero-training pointer
window `ptr/k` of l8_ptr.py, sent as TEXT) and what it would answer (the hidden states of that position: INJ-ONSET of l8_inj.py).
INJ alone carries the sender's answer but no evidence; the pointer alone carries evidence but no answer. Here the receiver gets both.

arms (--msg):
  w   the receiver reads its own documents and one line "Agent j says: <window>" per other agent (the prompt format of the D8-97 text
      receiver), then K = (N - 1) * L placeholder positions whose input embedding is one learned vector; NOTHING is injected.
  wi  the same prompt; at the placeholders the residual stream is replaced, at the output of block l, by sender j's onset state of
      layer l times a learned per-layer gate (the Injector of l8_inj.py).
The receiver LoRA `lrecv` starts as a copy of the text receiver TRECV-N{N} of the same seed and is trained on the answers; the two arms
see the same batches. Single variable: the injection. Controls at evaluation (wi): shuf (states of another question, the windows stay),
none (no injection).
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
import l1_model as M  # noqa: E402
import l7_nagents as L7  # noqa: E402
import l8_inj as INJ  # noqa: E402
import l8_onset as L8  # noqa: E402
import l8_ptr as PT  # noqa: E402

BATCH = 'L8'
PREREG = 'D8-98'
MSG_ARMS = ('w', 'wi')
SCRIPTS = ('l8_msg.py', 'l8_inj.py', 'l8_ptr.py', 'l8_onset.py', 'l7_nagents.py', 'l7_data.py', 'l1_model.py', 'l1_data.py')
em = L7.em


@torch.no_grad()
def window_msgs(C, batch):
    """the zero-training pointer messages `ptr/k` of every sender (the same rule as l8_ptr.messages_from_pointer for the source ptr with
    its gate: the literal "(none)" when the most likely first token at the onset is the one of " (none)") -> (texts [N][B], gated [N][B])"""
    a, ag, P, N = C['args'], C['ag'], C['P'], C['N']
    texts, gated = [], []
    for j in range(N):
        wins, nones, _info = PT.pointer_windows(ag, batch, j, 'ptr', a.ptr_layer, a.k_win, P.max_ctx)
        texts.append([PT.NONE_TEXT.strip() if nones[b] else PT.window_text(ag, wins[b]) for b in range(len(batch))])
        gated.append([bool(x) for x in nones])
    return texts, gated


@torch.no_grad()
def onset_states(C, batch):
    """the INJ-ONSET states of every sender: B0 + own prompt, last prompt position, the injection layers -> list of N tensors [B, L, d]"""
    return [L8.sender_states(C['ag'], C['P'], batch, j, 'onset', C['layers'], C['args'].max_new_tokens)[0] for j in range(C['N'])]


def recv_pieces(C, batch, i, texts, target=None):
    """receiver i in the prompt format of the text receiver: pre = [BOS] own documents + one line per other agent ; (the K placeholders
    go here) ; suf = question + cue. The own documents are shrunk until the prompt and the K placeholders fit max_ctx."""
    ag, P, N, K = C['ag'], C['P'], C['N'], C['K']
    room = (P.max_ctx - K) if P.max_ctx else None
    out = []
    for b, ex in enumerate(batch):
        m = {j: texts[j][b] for j in range(N) if j != i}
        tgt = M.DATA.answer_target(ex) if target == 'answer' else None
        pc, tr = L7.fit_pieces(ag, ex, i, lambda e, i=i, m=m: L7.receiver_parts(e, i, m), room, tgt)
        P._count(tr)
        out.append(pc)
    return out


@torch.no_grad()
def eval_msg(C, examples, label, control=None):
    """control: None | 'shuf' (states of the question 7 places later; the windows are those of the question itself) | 'none' (no
    injection). The arm w never injects and takes no control."""
    a, ag, N, inj, st = C['args'], C['ag'], C['N'], C['inj'], C['state']
    L, K, n = len(C['layers']), C['K'], len(examples)
    if a.msg == 'w' and control is not None:
        raise ValueError('the arm w has no injection controls')
    inject = a.msg == 'wi' and control != 'none'
    tops, t_w, t_s, t_r, fired, n_gate, n_chars = {}, 0.0, 0.0, 0.0, 0, 0, []
    for bi, idx in enumerate(M.chunks(list(range(n)), a.gen_batch)):
        M.check_deadline(C['deadline'], f'eval {label} batch {bi}')
        batch = [examples[k] for k in idx]
        src = [examples[(k + 7) % n] for k in idx] if control == 'shuf' else batch
        M.sync(ag.device)
        t0 = time.perf_counter()
        texts, gated = window_msgs(C, batch)
        M.sync(ag.device)
        t_w += time.perf_counter() - t0
        n_gate += sum(sum(g) for g in gated)
        n_chars += [len(texts[j][b]) for j in range(N) for b in range(len(batch))]
        t0 = time.perf_counter()
        Hs = onset_states(C, src) if inject else None
        M.sync(ag.device)
        t_s += time.perf_counter() - t0
        t0 = time.perf_counter()
        ag.use('lrecv')
        ag.eval()
        outs = []
        for i in range(N):
            pcs = recv_pieces(C, batch, i, texts)
            if inject:
                pos, T = INJ.slot_plan(pcs, N - 1, L, 'left', False, ag.device)
                inj.set(pos, L8.stack_others(Hs, i) * st.gate[None, None, :, None], T)
            n0 = inj.n_patched
            out_t, _ = ag.generate(pcs, st.soft(len(batch), K), a.max_new_tokens)
            inj.clear()
            got = inj.n_patched - n0                                                # every generation is patched exactly once per layer, or never
            if got != (L if inject else 0):
                raise RuntimeError(f'eval {label} batch {bi} receiver {i}: the injection hooks fired {got} times in one generation, expected {L if inject else 0}')
            fired += got
            outs.append(out_t)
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
    d = int(ag.d_model)
    res = dict(n=n, control=control, injected=bool(inject), em=pct([x for k in e for x in e[k]]), em_agent=[pct([e[k][i] for k in e]) for i in range(N)],
               either_correct=pct([max(e[k]) for k in e]), em_by_bucket={k: dict(n=len(v), em=pct(v)) for k, v in buckets.items()}, hooks_fired=fired,
               message=dict(window_none_rate=n_gate / max(1, n * N), window_chars_mean=float(np.mean(n_chars)) if n_chars else None,
                            state_bytes_fp16=(L * d * 2 if inject else 0)),
               timing=dict(window_s_per_example=t_w / max(1, n), state_s_per_example=t_s / max(1, n), receiver_s_per_example=t_r / max(1, n),
                           total_s_per_example=(t_w + t_s + t_r) / max(1, n)))
    recs = [dict(id=ex['id'], gold=ex['answer'], owner=L7.owner_label(ex), tops=tops[ex['id']], em_agent=e[ex['id']]) for ex in examples]
    return res, recs


def train_msg(C, stream, steps, label):
    """the loop of l8_inj.train_inj with the window lines in the prompt; the arm w runs the same loop without an injection plan"""
    a, ag, N, inj, st, log, device = C['args'], C['ag'], C['N'], C['inj'], C['state'], C['log'], C['device']
    L, K = len(C['layers']), C['K']
    inject = a.msg == 'wi'
    st.gate.requires_grad_(inject)                                                  # w: the gates are never used
    ag.use('lrecv', train=True)
    ag.train()
    opt, sched, counts = M.build_optimizer(ag, a.lr_recv, a.lr_proj, steps, a.warmup, a.weight_decay)
    params = [p for g in opt.param_groups for p in g['params']]
    if counts['lora'] == 0 or counts['adapter'] == 0:
        raise RuntimeError(f'{label}: trainable params lora {counts["lora"]} other {counts["adapter"]}')
    log(f'{label}: {steps} steps, lr lora {a.lr_recv} ({counts["lora"]:,}) placeholder + gates {a.lr_proj} ({counts["adapter"]:,}), warm-up {a.warmup}, clip {a.clip}, '
        f'soft stop {C["soft_stop"]}, injection {inject}')
    use_ac = device.type == 'cuda'
    times, losses, hist = [], [], []
    t_start, done, stopped, fired0, n_gate, n_rows = time.time(), 0, None, inj.n_patched, 0, 0
    for s in range(steps):
        M.check_deadline(C['deadline'], f'{label} step {s}')
        if C['soft_stop'] and time.time() >= C['soft_stop']:
            stopped = f'soft time stop at step {s}/{steps}'
            break
        batch = next(stream)
        M.sync(device)
        t0 = time.perf_counter()
        texts, gated = window_msgs(C, batch)
        n_gate += sum(sum(g) for g in gated)
        n_rows += N * len(batch)
        Hs = onset_states(C, batch) if inject else None
        ag.use('lrecv', train=True)
        ag.train()
        la = []
        for i in range(N):
            pcs = recv_pieces(C, batch, i, texts, target='answer')
            n0 = inj.n_patched
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_ac):
                if inject:
                    pos, T = INJ.slot_plan(pcs, N - 1, L, 'right', True, device)
                    inj.set(pos, L8.stack_others(Hs, i) * st.gate[None, None, :, None], T)
                loss_i = ag.loss(pcs, st.soft(len(batch), K))[0] / N
            if inj.n_patched - n0 != (L if inject else 0):                          # the forward pass is patched once per layer, or never
                raise RuntimeError(f'{label}: the injection hooks fired {inj.n_patched - n0} times in the forward pass of step {s}, expected {L if inject else 0}')
            if not torch.isfinite(loss_i):
                raise RuntimeError(f'{label}: non-finite loss at step {s}')
            loss_i.backward()                                                       # gradient checkpointing re-runs the blocks (and the hooks) here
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
                f'gate {[round(float(x), 3) for x in st.gate.detach().cpu()]} window none {n_gate / max(1, n_rows):.3f} {np.mean(times[-a.log_every:]):.3f} s/step{mem}')
            hist.append(dict(step=done, loss=float(np.mean(losses[-a.log_every:])), lr=float(sched.get_last_lr()[0])))
    if stopped:
        log(f'{label}: {stopped}')
    ag.eval()
    ag.use('lrecv', train=False)
    return dict(steps_done=done, steps_planned=steps, seconds=time.time() - t_start, step_time_s=float(np.mean(times)) if times else None,
                loss_first100=float(np.mean(losses[:100])) if losses else None, loss_last100=float(np.mean(losses[-100:])) if losses else None, history=hist, stopped=stopped,
                param_counts=counts, complete=bool(done == steps), hooks_fired=inj.n_patched - fired0, window_none_rate=n_gate / max(1, n_rows))


def job_msg(C):
    a, ag, log, N = C['args'], C['ag'], C['log'], C['N']
    n_copied = ag.add_role('lrecv', init_from='trecv')
    log(f'lrecv adapter: {n_copied} tensors copied from the text receiver; arm {a.msg}; windows ptr/k{a.k_win} at layer {a.ptr_layer}; injection layers {C["layers"]}; '
        f'placeholders per receiver {C["K"]}')
    ctl_names = ('shuf', 'none') if a.msg == 'wi' else ()
    pre = {}
    if a.pre_n:
        for c in ((None, 'none') if a.msg == 'wi' else (None,)):
            r, _ = eval_msg(C, C['val'][:a.pre_n], f'pre/{c}', control=c)
            pre['inject' if (c is None and a.msg == 'wi') else 'none'] = r
        log(f'before training ({a.pre_n} VAL questions, receiver = the text receiver): ' + ' | '.join(f'{k} em {v["em"]:.2f} either {v["either_correct"]:.2f}' for k, v in pre.items()))
    tr = train_msg(C, M.batch_stream(C['train'], a.batch, a.seed + 3), a.steps, f'lrecv/omsg-{a.msg}/N{N}/s{a.seed}')
    torch.save(dict(job='omsg', role='lrecv', msg=a.msg, layers=list(C['layers']), n_agents=N, seed=a.seed, state=ag.role_state('lrecv'),
                    inj={k: v.detach().half().cpu() for k, v in C['state'].state_dict().items()}, config=vars(a), train=dict(tr, history=None)), os.path.join(a.out, 'trainable.pt'))
    t_eval = time.time()
    out = {}
    for name, exs in (('val', C['val']), ('fresh', C['fresh'])):
        res, recs = eval_msg(C, exs, name)
        out[name] = res
        bk = {k: (v['n'], None if v['em'] is None else round(v['em'], 1)) for k, v in res['em_by_bucket'].items()}
        log(f'{name.upper()} omsg-{a.msg}: em {res["em"]:.2f} agents {[round(x, 2) for x in res["em_agent"]]} either {res["either_correct"]:.2f} buckets {bk} | {res["message"]} | {res["timing"]}')
        if a.keep_preds:
            M.jdump(recs, os.path.join(a.out, f'preds_{name}.json'))
    ctl = {}
    for c in ctl_names:
        res, recs = eval_msg(C, C['val'], f'val/{c}', control=c)
        ctl[c] = res
        log(f'VAL control {c}: em {res["em"]:.2f} agents {[round(x, 2) for x in res["em_agent"]]} either {res["either_correct"]:.2f}')
        if a.keep_preds:
            M.jdump(recs, os.path.join(a.out, f'preds_val_{c}.json'))
    d = int(ag.d_model)
    inject = a.msg == 'wi'
    return dict(train=tr, train_complete=tr['complete'], pre=pre, val=out['val'], fresh=out['fresh'], controls=ctl,
                channel=dict(medium='text window' + (' + hidden' if inject else ''), window=dict(source='ptr', k=a.k_win, layer=a.ptr_layer, gate='most likely first token is " (none)"'),
                             interface=('same-layer replacement' if inject else None), layers=(list(C['layers']) if inject else []), vectors_per_sender=(len(C['layers']) if inject else 0),
                             dims=d, state_bytes_fp16=(len(C['layers']) * d * 2 if inject else 0), sender_decode_steps=0, sender_forward_passes=(2 if inject else 1)),
                gates=([float(x) for x in C['state'].gate.detach().cpu()] if inject else None), hooks_fired=C['inj'].n_patched,
                hooks=dict(pre={k: v['hooks_fired'] for k, v in pre.items()}, train=tr['hooks_fired'], val=out['val']['hooks_fired'], fresh=out['fresh']['hooks_fired'],
                           **{k: v['hooks_fired'] for k, v in ctl.items()}),
                lr=dict(lora=a.lr_recv, placeholder_and_gates=a.lr_proj), timings=dict(train_s=tr['seconds'], eval_s=time.time() - t_eval))


def build_parser():
    ap = L8.build_parser()
    ap.set_defaults(job='recv', layers='8,14,20,24', steps=1250)
    ap.add_argument('--msg', choices=MSG_ARMS, default=None)
    ap.add_argument('--trecv-from', default=None, help='the D8-97 text receiver of the same seed and N: the initial value of the receiver LoRA')
    ap.add_argument('--ptr-layer', type=int, default=None, help='attention layer of the pointer window (the layer the PTR run of this seed and N selected)')
    ap.add_argument('--k-win', type=int, default=64, help='tokens of the pointer window')
    ap.add_argument('--pre-n', type=int, default=200, help='VAL questions read once before training with the untrained receiver')
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    for k in ('msg', 'n_agents', 'seed', 'train', 'val', 'fresh', 'out', 'ptr_layer'):
        if getattr(args, k) is None:
            raise SystemExit(f'--{k.replace("_", "-")} is required')
    if not args.tiny and not (args.b0_from and args.tsend_from and args.trecv_from):
        raise SystemExit('--b0-from, --tsend-from and --trecv-from are required outside --tiny')
    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    sp = os.path.join(args.out, 'summary.json')
    if os.path.exists(sp):
        raise SystemExit(f'{sp} exists (never overwrite)')
    if args.min_free_mb and shutil.disk_usage(args.out).free // 2 ** 20 < args.min_free_mb:
        raise SystemExit(f'less than {args.min_free_mb} MB free under {args.out}')
    log = M.Log(os.path.join(args.out, 'log.txt'))
    log(f'l8_msg start pid {os.getpid()} host {platform.node()} tag {args.host_tag} arm {args.msg} N {args.n_agents} seed {args.seed} out {args.out}')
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
        tsend = trecv = None
        if args.tiny and not (args.tsend_from and os.path.exists(os.path.join(args.tsend_from, 'trainable.pt'))):
            ag.add_role('tsend')
        else:
            tsend = L7.load_role_ckpt(ag, args.tsend_from, 'tsend', 'tsend', args.seed, N)
        if args.tiny and not (args.trecv_from and os.path.exists(os.path.join(args.trecv_from, 'trainable.pt'))):
            ag.add_role('trecv')
        else:
            trecv = L7.load_role_ckpt(ag, args.trecv_from, 'trecv', 'trecv', args.seed, N)
        load_s = time.time() - t0
        layers = [int(x) for x in args.layers.split(',')]
        if not 0 <= args.ptr_layer < ag.n_layers:
            raise SystemExit(f'--ptr-layer {args.ptr_layer} is outside 0..{ag.n_layers - 1}')
        P = L7.Prompter(ag, N, args.max_ctx_tokens, args.k_ev, args.sel_layer)
        state = INJ.InjState(ag.d_model, len(layers), ag.embed.weight[:20000].detach().float().mean(0)).to(device)
        ag.inj_state = state
        inj = INJ.Injector(ag, layers)
        K = (N - 1) * len(layers)
        log(f'model: {ag.name} layers {ag.n_layers} d {ag.d_model}; B0 {b0}; tsend {tsend}; trecv {trecv}; max ctx {P.max_ctx}; injection at blocks {layers}; K {K}')
        C = dict(args=args, ag=ag, P=P, log=log, N=N, K=K, train=train, val=val, fresh=fresh, device=device, deadline=deadline, soft_stop=soft_stop, layers=layers, inj=inj, state=state,
                 b0_sha=(b0 or {}).get('sha256'))
        res = job_msg(C)
    except M.Deadline as e:
        M.jdump(dict(incomplete=True, reason=str(e), utc=M.utc()), os.path.join(args.out, 'INCOMPLETE.json'))
        log(f'L8 OMSG INCOMPLETE: {e}')
        return 3
    finally:
        if inj is not None:
            inj.remove()
    summary = dict(job='omsg', msg=args.msg, n_agents=N, seed=args.seed, batch_name=BATCH, prereg=PREREG, complete=True, b0=b0, tsend=tsend, trecv=trecv, model=ag.name, host=platform.node(),
                   host_tag=args.host_tag, **res)
    summary['timings'] = dict(res.get('timings', {}), load_s=load_s, total_s=time.time() - t_start)
    summary['truncation'] = dict(P.trunc)
    if device.type == 'cuda':
        summary['timings']['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30
    import transformers
    summary.update(config=dict(vars(args), device=str(device), torch=torch.__version__, transformers=transformers.__version__, gpu=(torch.cuda.get_device_name(device) if device.type == 'cuda' else None)),
                   scripts_sha=M.scripts_sha(SCRIPTS), utc_end=M.utc(), pid=os.getpid())
    M.jdump(summary, sp)
    v = res['val']
    ctl = ' | ' + ' '.join(f'{k} {r["em"]:.2f}' for k, r in res['controls'].items()) if res['controls'] else ''
    log(f'l8_msg done: OMSG-{args.msg}-N{N}-s{args.seed} VAL em {v["em"]:.2f} either {v["either_correct"]:.2f} fresh {res["fresh"]["em"]:.2f}{ctl}; steps {res["train"]["steps_done"]}/{res["train"]["steps_planned"]}; total {time.time() - t_start:.0f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
