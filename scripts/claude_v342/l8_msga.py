#!/usr/bin/env python
"""L8 (D8-98 appendix 13): the third ONSET MESSAGE arm, WA = pointer window + the sender's ANSWER AS TEXT.

The arm w of l8_msg.py with one more thing in every message line: after the zero-training pointer window `ptr/k` comes the sender's own
answer, "<window> Answer: <answer>". The answer is the greedy answer of B0 on the sender's own documents (at most max_new_tokens
decoding steps; the answers of the OWN job / of INJ-END). Everything else is the arm w: the receiver LoRA `lrecv` starts as a copy of the
text receiver TRECV-N{N}, the same prompt format, the same K placeholder positions with NOTHING injected, the same batches.

The loops are those of l8_msg.py (eval_msg / train_msg with msg = 'w'); only the function that builds the message texts is replaced
while they run. Controls at evaluation (on the trained weights):
  shufa  the ANSWERS are those of the question 7 places later; the windows are those of the question itself
  noa    no answers: exactly the message of the arm w
"""
import os
import platform
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402
import l1_model as M  # noqa: E402
import l7_nagents as L7  # noqa: E402
import l8_inj as INJ  # noqa: E402
import l8_msg as MSG  # noqa: E402
import l8_onset as L8  # noqa: E402

BATCH = 'L8'
PREREG = 'D8-98'
SCRIPTS = ('l8_msga.py',) + tuple(MSG.SCRIPTS)
CONTROLS = ('shufa', 'noa')
NO_ANSWER = '(none)'
WINDOW_MSGS = MSG.window_msgs                                                   # the message function of the arms w / wi (never the patched one)


@torch.no_grad()
def own_answers(C, batch):
    """every sender's own greedy answer: B0 (adapter `default`) + the own prompt -> texts [N][B].
    The N * B own prompts (sender-major order) go through the model in chunks of --gen-batch rows: ceil(N * B / gen_batch) generations
    (N=4, a training batch of 8, gen_batch 16: two per step; an evaluation batch of 16 questions: one per sender). The decoding steps
    are those the generator reports for every row (the answer tokens and the end mark, at most --max-new-tokens)."""
    a, ag, P, N, st = C['args'], C['ag'], C['P'], C['N'], C['wa']
    B = len(batch)
    rows = [p for j in range(N) for p in P.pieces(batch, j, 'own')]
    if len(rows) != N * B:
        raise RuntimeError(f'own_answers: {len(rows)} prompts for {N} senders and {B} questions')
    flat = []
    for chunk in M.chunks(rows, a.gen_batch):
        ag.use('default')
        ag.eval()                                                               # the training loop leaves the model in train mode
        texts, g = L7.greedy(ag, chunk, 'default', a.max_new_tokens)
        if len(texts) != len(chunk) or len(g['steps']) != len(chunk):
            raise RuntimeError(f'own_answers: {len(texts)} answers / {len(g["steps"])} step counts for {len(chunk)} prompts')
        for t, s in zip(texts, g['steps']):
            t = str(t).strip()
            flat.append(t)
            st['n_answers'] += 1
            st['n_empty'] += int(not t)
            st['decode_steps'] += int(s)
            st['answer_chars'] += len(t)
        st['gen_calls'] += 1
    return [flat[j * B:(j + 1) * B] for j in range(N)]


def join(window, answer):
    return f'{window} Answer: {answer if answer else NO_ANSWER}'


def messages(C, batch, mode, src_of=None):
    """the message texts of every sender for one batch -> (texts [N][B], gated [N][B]).
    mode 'a': window + own answer; 'shufa': window + the answer the same sender gave to ANOTHER question (src_of: id -> example);
    'noa': the window alone (the arm w)."""
    texts, gated = WINDOW_MSGS(C, batch)
    if mode == 'noa':
        return texts, gated
    if mode == 'shufa':
        src = [src_of[ex['id']] for ex in batch]
    elif mode == 'a':
        src = batch
    else:
        raise ValueError(f'unknown message mode {mode}')
    M.sync(C['ag'].device)
    t0 = time.perf_counter()
    ans = own_answers(C, src)
    M.sync(C['ag'].device)
    C['wa']['answer_s'] += time.perf_counter() - t0
    if C['wa'].get('sent') is not None:                                         # evaluation: keep what every sender's line said, per question
        for b, ex in enumerate(batch):
            C['wa']['sent'][ex['id']] = [ans[j][b] for j in range(C['N'])]
    return [[join(texts[j][b], ans[j][b]) for b in range(len(batch))] for j in range(C['N'])], gated


class patched:
    """while active, the loops of l8_msg build their messages with messages(C, batch, mode)"""

    def __init__(self, mode, src_of=None):
        self.mode, self.src_of = mode, src_of

    def __enter__(self):
        self.keep = MSG.window_msgs
        MSG.window_msgs = lambda C, batch: messages(C, batch, self.mode, self.src_of)
        return self

    def __exit__(self, *exc):
        MSG.window_msgs = self.keep
        return False


def new_stats():
    return dict(n_answers=0, n_empty=0, decode_steps=0, answer_chars=0, answer_s=0.0, gen_calls=0)


def eval_wa(C, examples, label, control=None):
    """control: None (window + answer) | 'shufa' | 'noa'  ->  (result dict of l8_msg.eval_msg + the answer statistics, per-question records).
    Every record gains `sent`: the answer text in the line of every sender j (index j; the receiver i never reads line i), None under noa."""
    if control not in (None,) + CONTROLS:
        raise ValueError(f'unknown control {control}')
    if C['args'].msg != 'w':
        raise ValueError('l8_msga runs the loops of the arm w')
    n = len(examples)
    src_of = {ex['id']: examples[(k + 7) % n] for k, ex in enumerate(examples)} if control == 'shufa' else None
    C['wa'] = dict(new_stats(), sent={})
    with patched(control or 'a', src_of):
        res, recs = MSG.eval_msg(C, examples, label)
    st = C['wa']
    for r in recs:
        r['sent'] = st['sent'].get(r['id'])
    res['control'] = control
    res['answers'] = dict(mode=control or 'a', n=st['n_answers'], empty_rate=st['n_empty'] / max(1, st['n_answers']),
                          decode_steps_mean=st['decode_steps'] / max(1, st['n_answers']), chars_mean=st['answer_chars'] / max(1, st['n_answers']),
                          answer_s_per_example=st['answer_s'] / max(1, n), gen_calls=st['gen_calls'])
    return res, recs


def train_wa(C, stream, steps, label):
    if C['args'].msg != 'w':
        raise ValueError('l8_msga runs the loops of the arm w')
    C['wa'] = new_stats()
    with patched('a'):
        tr = MSG.train_msg(C, stream, steps, label)
    st = C['wa']
    tr['answers'] = dict(n=st['n_answers'], empty_rate=st['n_empty'] / max(1, st['n_answers']), decode_steps_mean=st['decode_steps'] / max(1, st['n_answers']),
                         answer_s=st['answer_s'], gen_calls=st['gen_calls'])
    return tr


def job_wa(C):
    a, ag, log, N = C['args'], C['ag'], C['log'], C['N']
    n_copied = ag.add_role('lrecv', init_from='trecv')
    log(f'lrecv adapter: {n_copied} tensors copied from the text receiver; arm wa; windows ptr/k{a.k_win} at layer {a.ptr_layer}; answers of B0, at most {a.max_new_tokens} tokens; '
        f'placeholders per receiver {C["K"]} (nothing injected)')
    pre = {}
    if a.pre_n:
        for c, name in ((None, 'answer'), ('noa', 'noa')):
            r, _ = eval_wa(C, C['val'][:a.pre_n], f'pre/{name}', control=c)
            pre[name] = r
        log(f'before training ({a.pre_n} VAL questions, receiver = the text receiver): ' + ' | '.join(f'{k} em {v["em"]:.2f} either {v["either_correct"]:.2f}' for k, v in pre.items()))
    tr = train_wa(C, M.batch_stream(C['train'], a.batch, a.seed + 3), a.steps, f'lrecv/omsg-wa/N{N}/s{a.seed}')
    torch.save(dict(job='omsg', role='lrecv', msg='wa', layers=list(C['layers']), n_agents=N, seed=a.seed, state=ag.role_state('lrecv'),
                    inj={k: v.detach().half().cpu() for k, v in C['state'].state_dict().items()}, config=vars(a), train=dict(tr, history=None)), os.path.join(a.out, 'trainable.pt'))
    t_eval = time.time()
    out = {}
    for name, exs in (('val', C['val']), ('fresh', C['fresh'])):
        res, recs = eval_wa(C, exs, name)
        out[name] = res
        bk = {k: (v['n'], None if v['em'] is None else round(v['em'], 1)) for k, v in res['em_by_bucket'].items()}
        log(f'{name.upper()} omsg-wa: em {res["em"]:.2f} agents {[round(x, 2) for x in res["em_agent"]]} either {res["either_correct"]:.2f} buckets {bk} | {res["message"]} | {res["answers"]} | {res["timing"]}')
        if a.keep_preds:
            M.jdump(recs, os.path.join(a.out, f'preds_{name}.json'))
    ctl = {}
    for c in CONTROLS:
        res, recs = eval_wa(C, C['val'], f'val/{c}', control=c)
        ctl[c] = res
        log(f'VAL control {c}: em {res["em"]:.2f} agents {[round(x, 2) for x in res["em_agent"]]} either {res["either_correct"]:.2f}')
        if a.keep_preds:
            M.jdump(recs, os.path.join(a.out, f'preds_val_{c}.json'))
    return dict(train=tr, train_complete=tr['complete'], pre=pre, val=out['val'], fresh=out['fresh'], controls=ctl,
                channel=dict(medium='text window + text answer', window=dict(source='ptr', k=a.k_win, layer=a.ptr_layer, gate='most likely first token is " (none)"'),
                             answer=dict(source='B0 + own prompt, greedy', max_tokens=a.max_new_tokens, line='<window> Answer: <answer>'), interface=None, layers=[],
                             vectors_per_sender=0, state_bytes_fp16=0, sender_decode_steps=out['val']['answers']['decode_steps_mean'], sender_forward_passes=2),
                gates=None, hooks_fired=C['inj'].n_patched,
                hooks=dict(pre={k: v['hooks_fired'] for k, v in pre.items()}, train=tr['hooks_fired'], val=out['val']['hooks_fired'], fresh=out['fresh']['hooks_fired'],
                           **{k: v['hooks_fired'] for k, v in ctl.items()}),
                lr=dict(lora=a.lr_recv, placeholder_and_gates=a.lr_proj), timings=dict(train_s=tr['seconds'], eval_s=time.time() - t_eval))


def build_parser():
    ap = MSG.build_parser()
    ap.set_defaults(msg='w')                                                    # the loops of the arm w; --msg is not an option of this script
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.msg != 'w':
        raise SystemExit('l8_msga.py has one arm (wa); do not pass --msg')
    for k in ('n_agents', 'seed', 'train', 'val', 'fresh', 'out', 'ptr_layer'):
        if getattr(args, k) is None:
            raise SystemExit(f'--{k.replace("_", "-")} is required')
    if not args.tiny and not (args.b0_from and args.tsend_from and args.trecv_from):
        raise SystemExit('--b0-from, --tsend-from and --trecv-from are required outside --tiny')
    if not args.tiny and not args.keep_preds:
        raise SystemExit('--keep-preds is required outside --tiny (the per-question predictions are needed for the paired intervals)')
    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    sp = os.path.join(args.out, 'summary.json')
    if os.path.exists(sp):
        raise SystemExit(f'{sp} exists (never overwrite)')
    if args.min_free_mb and shutil.disk_usage(args.out).free // 2 ** 20 < args.min_free_mb:
        raise SystemExit(f'less than {args.min_free_mb} MB free under {args.out}')
    log = M.Log(os.path.join(args.out, 'log.txt'))
    log(f'l8_msga start pid {os.getpid()} host {platform.node()} tag {args.host_tag} arm wa N {args.n_agents} seed {args.seed} out {args.out}')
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
    if len(val) in (1, 7):
        raise SystemExit('the shufa control is the identity with 1 or 7 evaluation questions')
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
        inj = INJ.Injector(ag, layers)                                          # never armed: the placeholder positions are those of the arms w / wi
        K = (N - 1) * len(layers)
        log(f'model: {ag.name} layers {ag.n_layers} d {ag.d_model}; B0 {b0}; tsend {tsend}; trecv {trecv}; max ctx {P.max_ctx}; K {K} placeholder positions, no injection')
        C = dict(args=args, ag=ag, P=P, log=log, N=N, K=K, train=train, val=val, fresh=fresh, device=device, deadline=deadline, soft_stop=soft_stop, layers=layers, inj=inj, state=state,
                 b0_sha=(b0 or {}).get('sha256'), wa=new_stats())
        res = job_wa(C)
    except M.Deadline as e:
        M.jdump(dict(incomplete=True, reason=str(e), utc=M.utc()), os.path.join(args.out, 'INCOMPLETE.json'))
        log(f'L8 OMSG-WA INCOMPLETE: {e}')
        return 3
    finally:
        if inj is not None:
            inj.remove()
    summary = dict(job='omsg', msg='wa', n_agents=N, seed=args.seed, batch_name=BATCH, prereg=PREREG, complete=True, b0=b0, tsend=tsend, trecv=trecv, model=ag.name, host=platform.node(),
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
    ctl = ' | ' + ' '.join(f'{k} {r["em"]:.2f}' for k, r in res['controls'].items())
    log(f'l8_msga done: OMSG-wa-N{N}-s{args.seed} VAL em {v["em"]:.2f} either {v["either_correct"]:.2f} fresh {res["fresh"]["em"]:.2f}{ctl}; steps {res["train"]["steps_done"]}/{res["train"]["steps_planned"]}; '
        f'total {time.time() - t_start:.0f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
