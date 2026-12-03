#!/usr/bin/env python
"""L8 (D8-98 appendix 38, corrected by appendix 39): PA, the paragraph pointer without a threshold gate, and a reader and a verifier that
are trained on those messages.

Messages are `<content>/<gate>` of l8_pf.py with three more gates, none of which needs tau:
  a   every agent sends
  k2  the TOP_K agents of a question with the smallest onset log p(" (none)") send (ties to the lower agent index; an agent without the
      scalar comes last). Every agent broadcasts one number.
  n   nobody sends (a readout)
jobs
  eval   l8_pf.main unchanged (its evaluation path, `eval_belief` of l7_nagents) with the gates above added
  recv   the reader: a copy of B0, trained on the round-1 prompts whose peer windows are --msg (the values of l7_nagents.job_recv).
         l7_nagents.job_recv itself never trained anything (appendix 39): the window code selects another adapter, so the step here
         selects `recv` again before the loss.
  gen    l7_nagents.job_gen unchanged on the training rows [--row-from, --row-to) with the windows --msg
  ver    the verifier: a copy of the reader, l7_nagents.train_verifier unchanged on the rows of one or more candidate files (no
         evaluation inside the job)
  evalk  eval_belief with the D8-97 windows (arm RK: --msg k32 everywhere), VAL and fresh
--msg k32 = the D8-97 attention windows (l7_nagents.Prompter): arm RK, D8-97 as it was designed.
Every training job fails when the trained adapter stops changing (checked every WATCH_EVERY steps) or is identical to its start.
What ties the jobs of one arm together (checked before a model is loaded):
  recv / ver  repeat the budget of a D8-97 run (--match-from; required outside --tiny / --smoke)
  gen / ver / evalk  the reader of --recv-from was trained by this file on the same --msg, for at least USABLE of its steps
  ver         its candidates were made by that reader and are the rows of --train, each once
  eval / evalk  the verifier of --verify-from was trained from the reader of --recv-from
A reader or a verifier that stops before USABLE of its steps writes no checkpoint and no summary (INCOMPLETE.json, exit 3), and so does a
gen job that meets its deadline (its rows stay in cands_train.json, complete false).
"""
import math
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
import l8_bsp as BS  # noqa: E402
import l8_pf as PF  # noqa: E402
import l8_ptr as PT  # noqa: E402
import l8_ssh as SS  # noqa: E402

BATCH = 'L8'
PREREG = 'D8-98'
SCRIPTS = ('l8_pa.py',) + tuple(PF.SCRIPTS)
NEW_GATES = ('a', 'k2', 'n')
GATES = tuple(PF.GATES) + NEW_GATES
TOP_K = 2
JOBS = ('eval', 'recv', 'gen', 'ver', 'evalk')
MSG_K32 = 'k32'
WATCH_EVERY = 50                 # steps between two checks that the trained adapter moved
WATCH_UNTIL = 0.9                # ... during this share of the planned steps (the learning rate ends at 0)
USABLE = 0.9                     # a reader / verifier with fewer of its planned steps is not used (D8-98 appendix 38: no label below 90 %)
MATCH = dict(recv=('steps', 'batch', 'lr_recv', 'warmup', 'clip', 'weight_decay', 'lora_r', 'lora_alpha', 'lora_dropout', 'layer_frac', 'max_ctx_tokens', 'k_ev', 'sel_layer', 'no_grad_ckpt',
                   'max_new_tokens'),
             ver=('steps', 'batch', 'lr_verify', 'warmup', 'clip', 'weight_decay', 'lora_r', 'lora_alpha', 'lora_dropout', 'layer_frac', 'max_ctx_tokens', 'k_ev', 'sel_layer', 'no_grad_ckpt'))


# ================================================================ pure helpers
def silent_rule(gate, lps):
    """who is silent under a gate without a threshold; lps = the onset log p(" (none)") of the N agents of one question (None: no scalar)"""
    n = len(lps)
    if gate == 'a':
        return [False] * n
    if gate == 'n':
        return [True] * n
    if gate == 'k2':
        order = sorted(range(n), key=lambda j: (lps[j] is None, 0.0 if lps[j] is None else float(lps[j]), j))
        speak = set(order[:TOP_K])
        return [j not in speak for j in range(n)]
    raise ValueError(gate)


def parse_msg(text):
    """--msg -> (content, gate), or (None, None) for the D8-97 windows"""
    if text == MSG_K32:
        return None, None
    parts = str(text).split('/')
    if len(parts) != 2 or parts[0] not in PF.CONTENTS or parts[1] not in NEW_GATES:
        raise SystemExit(f'--msg: {text!r} is neither {MSG_K32} nor <content>/<gate> with content in {PF.CONTENTS} and gate in {NEW_GATES}')
    return parts[0], parts[1]


def state_change(before, after):
    """two adapter states (name -> tensor) -> how many tensors differ and the largest absolute difference"""
    if sorted(before) != sorted(after):
        raise ValueError('the two states do not hold the same tensors')
    d = [float((after[k].float() - before[k].float()).abs().max()) for k in sorted(before)]
    if not all(math.isfinite(x) for x in d):
        raise RuntimeError('a non-finite value in the trained adapter')
    return dict(tensors=len(d), changed=int(sum(x > 0.0 for x in d)), max_abs=(float(max(d)) if d else 0.0))


def require_trained(ch, label):
    if ch['tensors'] == 0 or ch['changed'] == 0:
        raise RuntimeError(f'{label}: the trained adapter is identical to its start ({ch}): nothing was trained')


class Undertrained(RuntimeError):
    pass


def usable(tr):
    """a training record (steps_done, steps_planned) -> were at least USABLE of the planned steps done"""
    return bool(tr) and int(tr.get('steps_planned') or 0) > 0 and int(tr.get('steps_done') or 0) >= USABLE * int(tr['steps_planned'])


def require_usable(tr, label):
    if not usable(tr):
        raise Undertrained(f'{label}: {tr.get("steps_done")}/{tr.get("steps_planned")} steps, fewer than {USABLE:.0%}: no checkpoint is written ({tr.get("stopped")})')


def fingerprint(ag, role):
    with torch.no_grad():
        return float(sum(float(p.detach().double().abs().sum()) for p in ag.roles[role]))


def watched(stream, ag, role, steps, label, every=None):
    """the batches of `stream`. Before batch n (n steps are done) with n a multiple of `every`, during the first WATCH_UNTIL of the steps:
    the adapter `role` must have moved since the last check (D8-98 appendix 39)."""
    every = int(every or WATCH_EVERY)
    last, n = fingerprint(ag, role), 0
    for batch in stream:
        if n and n % every == 0 and n <= WATCH_UNTIL * steps:
            now = fingerprint(ag, role)
            if not math.isfinite(now):
                raise RuntimeError(f'{label}: a non-finite value in the adapter {role} after {n} steps')
            if now == last:
                raise RuntimeError(f'{label}: the adapter {role} did not change in steps {n - every}..{n}: it is not being trained')
            last = now
        n += 1
        yield batch


def watched_loop(fn, *args, **kw):
    """fn(*args, **kw) with every l7_nagents.train_loop inside it reading its batches through watched()"""
    real = L7.train_loop

    def loop(ag, role, step_fn, stream, steps, *a, **k):
        return real(ag, role, step_fn, watched(stream, ag, role, steps, f'watch/{role}'), steps, *a, **k)
    L7.train_loop = loop
    try:
        return fn(*args, **kw)
    finally:
        L7.train_loop = real


def check_match(args, job, path):
    """the hyper-parameters of this job must be those of the D8-97 checkpoint in `path` (the same budget)"""
    f = os.path.join(path, 'trainable.pt')
    ck = torch.load(f, map_location='cpu', weights_only=False)
    if ck.get('job') != job:
        raise SystemExit(f'--match-from {path}: its job is {ck.get("job")}, not {job}')
    ref = ck.get('config') or {}
    bad = {k: (getattr(args, k), ref.get(k)) for k in MATCH[job] if getattr(args, k) != ref.get(k)}
    if bad:
        raise SystemExit(f'--match-from {path}: the hyper-parameters differ (here, there): {bad}')
    if int(ck.get('seed', -1)) != int(args.seed) or int(ck.get('n_agents', -1)) != int(args.n_agents):
        raise SystemExit(f'--match-from {path}: seed / N {ck.get("seed")} / {ck.get("n_agents")}, not {args.seed} / {args.n_agents}')
    there = str(ref.get('train') or '').replace(chr(92), '/').split('/')[-1]
    here = str(args.train or '').replace(chr(92), '/').split('/')[-1]
    if ref.get('limit_train') or there != here:
        raise SystemExit(f'--match-from {path}: its training rows were {there!r} (limit {ref.get("limit_train")}), here {here!r}')
    return dict(path=os.path.abspath(path), sha256=M.file_sha256(f), keys=list(MATCH[job]), steps_planned=(ck.get('train') or {}).get('steps_planned'))


def ckpt_meta(path):
    """a checkpoint (of this file or of l7_nagents) without its weights"""
    f = os.path.join(path, 'trainable.pt')
    ck = torch.load(f, map_location='cpu', weights_only=False)
    return dict(path=os.path.abspath(path), sha256=M.file_sha256(f), job=ck.get('job'), msg=ck.get('msg'), train=ck.get('train') or {}, made_from=(ck.get('recv_from') or {}).get('sha256'))


def check_reader(path, msg):
    """gen / ver / evalk: the reader was trained by this file on the messages `msg`, for at least USABLE of its steps"""
    m = ckpt_meta(path)
    if m['job'] != 'recv':
        raise SystemExit(f'--recv-from {path}: its job is {m["job"]}, not recv')
    if m['msg'] != msg:
        raise SystemExit(f'--recv-from {path}: its reader was trained on the messages {m["msg"]}, not on --msg {msg}')
    if not usable(m['train']):
        raise SystemExit(f'--recv-from {path}: {m["train"].get("steps_done")}/{m["train"].get("steps_planned")} steps, fewer than {USABLE:.0%}')
    return m


def check_pair(recv_path, verify_path, msg=None):
    """eval / evalk: the verifier was trained from this reader (and, with `msg`, both on these messages); both did at least USABLE of their steps"""
    r, v = ckpt_meta(recv_path), ckpt_meta(verify_path)
    if r['job'] != 'recv' or v['job'] != 'ver':
        raise SystemExit(f'--recv-from / --verify-from: jobs {r["job"]} / {v["job"]}, not recv / ver')
    if v['made_from'] != r['sha256']:
        raise SystemExit(f'--verify-from {verify_path}: its verifier was trained from the reader {str(v["made_from"])[:12]}, not from --recv-from {r["sha256"][:12]}')
    for name, m in (('--recv-from', r), ('--verify-from', v)):
        if not usable(m['train']):
            raise SystemExit(f'{name} {m["path"]}: {m["train"].get("steps_done")}/{m["train"].get("steps_planned")} steps, fewer than {USABLE:.0%}')
        if msg is not None and m['msg'] != msg:
            raise SystemExit(f'{name} {m["path"]}: trained on the messages {m["msg"]}, not on --msg {msg}')
    return dict(recv=r['sha256'], verify=v['sha256'], recv_msg=r['msg'], verify_msg=v['msg'])


# ================================================================ the prompter
class PaPrompter(PF.PfPrompter):
    """PfPrompter with the gates a / k2 / n. For the gates of l8_pf the parent's code runs unchanged (unless `rule` is set: a test hook that
    sends the same question through the general path below)."""

    def __init__(self, ag, n_agents, max_ctx, k_ev, sel_layer, ptr_layer, content, gate, tau=None):
        if gate in NEW_GATES:
            super().__init__(ag, n_agents, max_ctx, k_ev, sel_layer, ptr_layer, content, 'o')      # the parent knows its own gates; 'o' needs no tau
            self.gate, self.tau = gate, None
        else:
            super().__init__(ag, n_agents, max_ctx, k_ev, sel_layer, ptr_layer, content, gate, tau=tau)
        self.rule = None

    @torch.no_grad()
    def _fill(self, exs, tag):
        if self.gate not in NEW_GATES and self.rule is None:                 # (not `in PF.GATES`: run_eval extends that tuple while it runs)
            return super()._fill(exs, tag)
        rule = self.rule if self.rule is not None else (lambda ex, sts: silent_rule(self.gate, [st['none_logp'] for st in sts]))
        N = self.N
        items = [SS.sent_features(self.ag, exs, j, self.max_ctx) for j in range(N)]          # [agent][example]: one sender pass per slot
        n_heads = None
        for q, ex in enumerate(exs):
            hold = BS.holders(ex)
            sts = []
            for j in range(N):
                it = items[j][q]
                informed = j in hold
                st = dict(informed=bool(informed), cls=(PF.holder_class(ex, j) if informed else None), second=False, pair_para=None, shortened=bool(it['shortened']), picks=None)
                if it['spans']:
                    n_heads = it['n_heads']
                    st['score'] = SS.layer_score(it['mass'], self.ptr_layer, it['n_heads'])
                    chosen = PF.choose(st['score'], it['para'], self.content)
                    st['ids'], st['form'], st['picks'], st['capped'] = self._window(ex, j, it, chosen)
                    st['n_sent'], st['none_logp'], st['argmax_none'] = len(chosen), float(it['none_logp']), bool(it['argmax_none'])
                else:                                                        # no sentence spans: BSP's fallback window
                    wins, nones, info = PT.pointer_windows(self.ag, [ex], j, 'ptrs', self.ptr_layer, PT.SENT_FALLBACK_K * PF.SENT_M, self.max_ctx, sent_m=PF.SENT_M, span_cache=self.sent_cache)
                    ids = [int(t) for t in wins[0]]
                    st['ids'], st['form'], st['capped'] = ids[:PF.CAP[self.content]], 'fallback', len(ids) > PF.CAP[self.content]
                    st['n_sent'], st['none_logp'], st['argmax_none'] = 0, (None if info['none_logp'][0] is None else float(info['none_logp'][0])), bool(nones[0])
                sts.append(st)
            sil = rule(ex, sts)                                              # the gate sees the scalars of all agents of the question
            if len(sil) != N:
                raise ValueError('the gate must decide for every agent')
            for j in range(N):
                st = sts[j]
                st['silent1'] = st['silent'] = bool(sil[j])
                self._record(ex, j, st)
                lp = st['none_logp']
                if lp is not None:
                    self.g_score.append(float(lp))
                    self.g_unin.append(not st['informed'])
                    self.g_arg.append(bool(st['argmax_none']))
                    self.g_fired.append(bool(st['silent1']))
            for j in range(N):
                st = sts[j]
                ids = [] if st['silent'] else list(st['ids'])
                self.slots[(tag, ex['id'], j)] = dict(informed=st['informed'], cls=st['cls'], silent=bool(st['silent']), silent1=bool(st['silent1']), second=bool(st['second']), pair_para=st['pair_para'],
                                                      form=st['form'], capped=bool(st['capped']), shortened=st['shortened'], n_tok=len(ids), n_sent=int(st['n_sent']), none_logp=st['none_logp'],
                                                      argmax_none=st['argmax_none'], sup_n=st['sup_n'], sup_hit=st['sup_hit'], sup_start=st['sup_start'], text=st['text'])
                self.span_cache[(tag, j, ex['id'])] = ids
        return n_heads


# ================================================================ jobs
def run_eval(argv):
    """the evaluation of l8_pf.py (its main, unchanged) with the gates of this file"""
    a = PF.build_parser().parse_args(argv)
    if a.recv_from and a.verify_from:
        pair = check_pair(a.recv_from, a.verify_from)
        print(f'l8_pa eval: reader {pair["recv"][:12]} (messages {pair["recv_msg"]}) and its verifier {pair["verify"][:12]} (messages {pair["verify_msg"]})', flush=True)
    keep = (PF.PfPrompter, PF.GATES, PF.SCRIPTS)
    PF.PfPrompter, PF.GATES, PF.SCRIPTS = PaPrompter, GATES, SCRIPTS
    try:
        return PF.main(argv)
    finally:
        PF.PfPrompter, PF.GATES, PF.SCRIPTS = keep


def clone_state(ag, role):
    return {k: v.clone() for k, v in ag.role_state(role).items()}


def job_recv(C):
    a, ag, P, log, N, dev = C['args'], C['ag'], C['P'], C['log'], C['N'], C['device']
    n_copied = ag.add_role('recv', init_from='default')
    before = clone_state(ag, 'recv')
    label = f'recv/N{N}/s{a.seed}'
    log(f'recv adapter: {n_copied} tensors copied from B0; messages {a.msg}; dtypes {sorted({str(p.dtype) for p in ag.roles["recv"]})}')

    def step(batch):
        with torch.autocast(device_type=dev.type, enabled=False):            # the sender passes as in the evaluation; they select other adapters and eval mode
            W = P.all_windows(batch, 'train')
        ag.use('recv', train=True)                                           # appendix 39: without this the loss runs on another adapter
        ag.train()
        losses = [ag.loss(P.span_prompt(batch, i, W, target='answer'))[0] for i in range(N)]
        return torch.stack(losses).mean(), dict(loss_agent=[float(x.detach()) for x in losses])
    stream = watched(M.batch_stream(C['train'], a.batch, a.seed + 3), ag, 'recv', a.steps, label)
    tr = L7.train_loop(ag, 'recv', step, stream, a.steps, a, dev, log, label, C['deadline'], C['soft_stop'], lr=a.lr_recv)
    ch = state_change(before, ag.role_state('recv'))
    log(f'{label}: {tr["steps_done"]}/{tr["steps_planned"]} steps in {tr["seconds"]:.0f} s; loss first100 {tr["loss_first100"]} last100 {tr["loss_last100"]}; change {ch}; {tr["stopped"]}')
    require_trained(ch, label)
    require_usable(tr, label)
    if ch['changed'] < ch['tensors']:
        log(f'WARNING {label}: only {ch["changed"]} of {ch["tensors"]} tensors changed')
    stats = P.window_stats('train', [ex for ex in C['train'] if ('train', 0, ex['id']) in P.span_cache]) if isinstance(P, PaPrompter) else None
    P.span_cache.clear()
    torch.save(dict(job='recv', role='recv', n_agents=N, seed=a.seed, state=ag.role_state('recv'), config=vars(a), train=dict(tr, history=None), change=ch, msg=a.msg), os.path.join(a.out, 'trainable.pt'))
    v = None
    if a.val_n > 0:                                                          # a readout, not a result: round 1 on the first --val-n VAL questions
        try:
            exs = C['val'][:a.val_n]
            _w, cands, _c, tm = L7.round1_answers(C, exs, 'val', C['deadline'], log, 'val')
            e = {ex['id']: [L7.em(cands[ex['id']][i][0], ex['answer']) for i in range(N)] for ex in exs}
            pct = lambda xs: (100.0 * float(np.mean(xs))) if len(xs) else None   # noqa: E731
            v = dict(n=len(e), em_agent=[pct([e[k][i] for k in e]) for i in range(N)], either_correct=pct([max(e[k]) for k in e]), timing=tm)
            log(f'VAL readout ({len(e)} questions) round 1: agents {[round(x, 2) for x in v["em_agent"]]} either {v["either_correct"]:.2f}')
        except Exception as e_:                                              # the checkpoint is written: a readout must not lose it
            v = None
            log(f'VAL readout skipped: {type(e_).__name__}: {e_}')
    return dict(train=tr, train_complete=tr['complete'], change=ch, train_windows=stats, val_readout=v, timings=dict(train_s=tr['seconds']))


def job_gen(C):
    a, P = C['args'], C['P']
    res, complete = L7.job_gen(C)
    res['rows'] = dict(row_from=a.row_from, row_to=a.row_to, n=len(C['train']), first_id=(C['train'][0]['id'] if C['train'] else None), last_id=(C['train'][-1]['id'] if C['train'] else None))
    return res, complete


def read_cands(a, N, recv_info, log):
    rows, metas = [], []
    for p in [x.strip() for x in a.cands_from.split(',') if x.strip()]:
        d = M.jload(p)
        if int(d.get('seed', -1)) != a.seed or int(d.get('n_agents', -1)) != N:
            raise SystemExit(f'{p}: seed / N mismatch: {d.get("seed")} / {d.get("n_agents")}')
        if not d.get('complete'):
            raise SystemExit(f'{p}: the candidate file is not complete')
        made_by = (d.get('recv_from') or {}).get('sha256')
        if made_by != recv_info['sha256']:
            raise SystemExit(f'{p}: its candidates were made by the reader {str(made_by)[:12]}, not by --recv-from {recv_info["sha256"][:12]}')
        rows += d['rows']
        metas.append(dict(path=os.path.abspath(p), n_rows=len(d['rows']), sha256=M.file_sha256(p)))
    ids = [r['id'] for r in rows]
    if not rows or len(set(ids)) != len(ids):
        raise SystemExit(f'--cands-from: {len(rows)} rows, {len(set(ids))} different questions')
    log(f'candidates: {len(rows)} rows of {len(metas)} files')
    return rows, metas


def job_ver(C):
    a, ag, log, N = C['args'], C['ag'], C['log'], C['N']
    info = L7.load_role_ckpt(ag, a.recv_from, 'recv', 'recv', a.seed, N)
    rows, metas = read_cands(a, N, info, log)
    by_id = {ex['id']: ex for ex in C['train']}
    miss = [r['id'] for r in rows if r['id'] not in by_id]
    if miss:
        raise SystemExit(f'{len(miss)} candidate rows are not in --train, e.g. {miss[:3]}')
    if len(rows) != len(by_id) and not a.smoke:
        raise SystemExit(f'the candidates are {len(rows)} of the {len(by_id)} rows of --train: the verifier is trained on all of them')
    planned = int(a.steps) if a.steps else int(math.ceil(len(rows) / a.batch))
    if C.get('match') and C['match']['steps_planned'] != planned:
        raise SystemExit(f'--match-from: {C["match"]["steps_planned"]} steps there, {planned} here ({len(rows)} rows, batch {a.batch})')
    n_copied = ag.add_role('verify', init_from='recv')
    before = clone_state(ag, 'verify')
    yn = (int(ag.ids(L7.YES)[0]), int(ag.ids(L7.NO)[0]))
    cue = [int(t) for t in ag.ids(L7.VERIFY_CUE)]
    log(f'verify adapter: {n_copied} tensors copied from recv; yes/no ids {yn}; cue tokens {len(cue)}; training rows {len(rows)}; dtypes {sorted({str(p.dtype) for p in ag.roles["verify"]})}')
    tr = watched_loop(L7.train_verifier, C, rows, by_id, cue, yn)
    ch = state_change(before, ag.role_state('verify'))
    log(f'verify: {tr["steps_done"]}/{tr["steps_planned"]} steps in {tr["seconds"]:.0f} s ({tr["sequences"]} sequences); loss first100 {tr["loss_first100"]} last100 {tr["loss_last100"]}; change {ch}; {tr["stopped"]}')
    require_trained(ch, 'verify')
    require_usable(tr, 'verify')
    if ch['changed'] < ch['tensors']:
        log(f'WARNING verify: only {ch["changed"]} of {ch["tensors"]} tensors changed')
    torch.save(dict(job='ver', role='verify', n_agents=N, seed=a.seed, state=ag.role_state('verify'), config=vars(a), train=dict(tr, history=None), recv_from=info, cands=metas, change=ch, msg=a.msg),
               os.path.join(a.out, 'trainable.pt'))
    return dict(train=tr, train_complete=tr['complete'], steps=tr['steps_done'], steps_planned=tr['steps_planned'], change=ch, recv_from=info, cands=metas, timings=dict(train_s=tr['seconds']))


def job_evalk(C):
    a, ag, log, N = C['args'], C['ag'], C['log'], C['N']
    rc = L7.load_role_ckpt(ag, a.recv_from, 'recv', 'recv', a.seed, N)
    vf = L7.load_role_ckpt(ag, a.verify_from, 'verify', 'ver', a.seed, N)
    yn = (int(ag.ids(L7.YES)[0]), int(ag.ids(L7.NO)[0]))
    cue = [int(t) for t in ag.ids(L7.VERIFY_CUE)]
    res = dict(recv_from=rc, verify_from=vf)
    for name in C['splits']:
        out, recs = L7.eval_belief(C, C[name], cue, yn, name)
        v = out['em_variants']
        log(f'{name.upper()} k32: ver_sum {v["ver_sum"]:.2f} select_p {v["select_p"]:.2f} vote {v["vote"]:.2f} | round-1 agents {[round(x, 1) for x in out["round1"]["em_agent"]]} either '
            f'{out["round1"]["either_correct"]:.2f} | union {out["union"]["any_correct"]:.2f} size {out["union"]["size_mean"]:.2f} | {out["timing"]}')
        M.jdump(recs, os.path.join(a.out, f'preds_{name}.json'))
        res[name] = out
        C['P'].span_cache.clear()
    return res


# ================================================================ CLI
def build_parser():
    ap = PF.build_parser()
    ap.description = __doc__
    ap.set_defaults(configs='par/a')
    ap.add_argument('--msg', default='par/a', help=f'the messages of recv / gen / ver: <content>/<gate> (gate in {NEW_GATES}), or {MSG_K32} = the D8-97 windows (arm RK)')
    ap.add_argument('--steps', type=int, default=2500, help='recv: steps; ver: 0 = one pass over the rows')
    ap.add_argument('--batch', type=int, default=4, help='recv: questions per step; ver: rows per step (2 sequences each)')
    ap.add_argument('--lr-lora', type=float, default=2e-4)
    ap.add_argument('--lr-recv', type=float, default=1e-4)
    ap.add_argument('--lr-verify', type=float, default=1e-4)
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--clip', type=float, default=1.0)
    ap.add_argument('--weight-decay', type=float, default=0.0)
    ap.add_argument('--log-every', type=int, default=50)
    ap.add_argument('--cands-from', default=None, help='ver: one or more cands_train.json of gen, comma separated')
    ap.add_argument('--row-from', type=int, default=0, help='gen: the first training row')
    ap.add_argument('--row-to', type=int, default=0, help='gen: one past the last training row (0 = to the end)')
    ap.add_argument('--val-n', type=int, default=200, help='recv: VAL questions of the round-1 readout after training (0 = none)')
    ap.add_argument('--match-from', default=None, help='recv / ver: the D8-97 run whose hyper-parameters this job must repeat (required outside --tiny / --smoke)')
    ap.add_argument('--smoke', action='store_true', help='not a formal run: --match-from is not required and the candidates of ver need not be all rows of --train')
    return ap


def split_job(argv):
    argv = list(sys.argv[1:] if argv is None else argv)
    job, rest, i = 'eval', [], 0
    while i < len(argv):
        if argv[i] == '--job':
            if i + 1 >= len(argv):
                raise SystemExit('--job needs a value')
            job = argv[i + 1]
            i += 2
        elif argv[i].startswith('--job='):
            job = argv[i][len('--job='):]
            i += 1
        else:
            rest.append(argv[i])
            i += 1
    if job not in JOBS:
        raise SystemExit(f'--job: {job!r} is not one of {JOBS}')
    return job, rest


def main_train(job, argv):
    args = build_parser().parse_args(argv)
    args.job = job
    need = dict(recv=('train',), gen=('train', 'recv_from'), ver=('train', 'recv_from', 'cands_from'), evalk=('recv_from', 'verify_from'))[job]
    for k in ('n_agents', 'seed', 'val', 'fresh', 'out') + need:
        if getattr(args, k) is None:
            raise SystemExit(f'--{k.replace("_", "-")} is required by --job {job}')
    if not args.tiny and not args.b0_from:
        raise SystemExit('--b0-from is required outside --tiny')
    content, gate = parse_msg(args.msg)
    if job == 'evalk' and content is not None:
        raise SystemExit(f'--job evalk evaluates the D8-97 windows: --msg {MSG_K32} (the other messages are evaluated by --job eval)')
    if content is not None and not args.tsend_from:
        raise SystemExit('--tsend-from is required by the pointer messages')
    if job == 'gen' and (args.row_from < 0 or (args.row_to and args.row_to <= args.row_from)):
        raise SystemExit('--row-from / --row-to: an empty range')
    if job in MATCH and not args.match_from and not (args.tiny or args.smoke):
        raise SystemExit(f'--match-from is required by --job {job} (the budget of the D8-97 run); --smoke for a run that is not formal')
    names = [s.strip() for s in args.splits.split(',') if s.strip()]
    if not names or any(s not in ('val', 'fresh') for s in names) or len(set(names)) != len(names):
        raise SystemExit('--splits: val, fresh or both')
    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    sp = os.path.join(args.out, 'summary.json')
    for old in ('summary.json', 'trainable.pt', 'cands_train.json', 'INCOMPLETE.json'):
        if os.path.exists(os.path.join(args.out, old)):
            raise SystemExit(f'{os.path.join(args.out, old)} exists (never overwrite)')
    if args.min_free_mb and shutil.disk_usage(args.out).free // 2 ** 20 < args.min_free_mb:
        raise SystemExit(f'less than {args.min_free_mb} MB free under {args.out}')
    log = M.Log(os.path.join(args.out, 'log.txt'))
    log(f'l8_pa start pid {os.getpid()} host {platform.node()} tag {args.host_tag} job {job} msg {args.msg} N {args.n_agents} seed {args.seed} out {args.out}')
    if M.DATA_IS_FALLBACK and not (args.tiny or args.allow_fallback_data):
        raise SystemExit('l1_data.py not importable: a formal run needs it')
    match = check_match(args, job, args.match_from) if (args.match_from and job in MATCH) else None
    reader = check_reader(args.recv_from, args.msg) if job in ('gen', 'ver', 'evalk') else None
    pair = check_pair(args.recv_from, args.verify_from, args.msg) if job == 'evalk' else None
    log(f'checks: match {match and match["sha256"][:12]}; reader {reader and (reader["sha256"][:12], reader["msg"])}; pair {pair}; smoke {bool(args.smoke)}')
    M.seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    N = int(args.n_agents)
    all_train = M.DATA.read_jsonl(args.train) if args.train else []
    val, fresh = M.DATA.read_jsonl(args.val), M.DATA.read_jsonl(args.fresh)
    files = {k: dict(path=os.path.abspath(p_), sha256=M.file_sha256(p_), n=n_) for k, p_, n_ in (('val', args.val, len(val)), ('fresh', args.fresh, len(fresh)))}
    if args.train:
        files['train'] = dict(path=os.path.abspath(args.train), sha256=M.file_sha256(args.train), n=len(all_train))
    train = all_train[args.row_from:(args.row_to or None)] if job == 'gen' else all_train
    if job == 'gen' and not train:
        raise SystemExit(f'no training rows in [{args.row_from}, {args.row_to})')
    if args.limit_eval:
        val, fresh = val[:args.limit_eval], fresh[:args.limit_eval]
    for name, exs in (('train', train), ('val', val), ('fresh', fresh)):
        if content is not None:
            SS.check_rows(name, exs, N)                                      # ids, N shards, gold shards agree with the supporting sentences
        else:
            bad = [ex.get('id') for ex in exs if len(ex.get('shards', [])) != N]
            if bad:
                raise SystemExit(f'{name}: {len(bad)} examples do not have {N} shards, e.g. {bad[:3]}')
    log(f'data: train {len(train)} (of {len(all_train)}) val {len(val)} fresh {len(fresh)}; N {N}')
    tiny = M.tiny_models(all_train + val + fresh + [L7.TINY_WORDS], args.seed) if args.tiny else None
    deadline = args.deadline_epoch or None
    soft_stop = args.train_stop_epoch or None
    try:
        t0 = time.time()
        ag, b0 = L7.build_agent(args, tiny, device)
        ts = L7.load_role_ckpt(ag, args.tsend_from, 'tsend', 'tsend', args.seed, N) if content is not None else None
        load_s = time.time() - t0
        if content is not None:
            P = PaPrompter(ag, N, args.max_ctx_tokens, args.k_ev, args.sel_layer, args.ptr_layer, content, gate)
        else:
            P = L7.Prompter(ag, N, args.max_ctx_tokens, args.k_ev, args.sel_layer)
        log(f'model: {ag.name} layers {ag.n_layers}; B0 {b0}; tsend {ts["sha256"][:12] if ts else None}; messages {args.msg}; doc ctx {P.doc_ctx} (max {args.max_ctx_tokens}); pointer layer {args.ptr_layer}')
        C = dict(args=args, ag=ag, P=P, log=log, N=N, train=train, val=val, fresh=fresh, device=device, deadline=deadline, soft_stop=soft_stop, splits=names, match=match)
        complete = True
        if job == 'recv':
            res = job_recv(C)
        elif job == 'gen':
            res, complete = job_gen(C)
        elif job == 'ver':
            res = job_ver(C)
        else:
            res = job_evalk(C)
    except (M.Deadline, Undertrained) as e:
        M.jdump(dict(incomplete=True, reason=str(e), utc=M.utc()), os.path.join(args.out, 'INCOMPLETE.json'))
        log(f'L8 PA INCOMPLETE: {e}')
        return 3
    if 'train' in res:
        res['train'] = dict(res['train'], history=None)
        complete = bool(res['train_complete'])                               # every planned step (a usable run may have stopped a little early)
    summary = dict(job=job, arm=f'PA-{job.upper()}', msg=args.msg, n_agents=N, seed=args.seed, batch_name=BATCH, prereg=PREREG, complete=bool(complete), smoke=bool(args.smoke), b0=b0, tsend=ts, model=ag.name,
                   host=platform.node(), host_tag=args.host_tag, data=files, match=match, reader=reader, pair=pair,
                   consts=dict(top_k=TOP_K, watch_every=WATCH_EVERY, usable=USABLE, cap=PF.CAP, sent_m=PF.SENT_M), **res)
    summary['timings'] = dict(res.get('timings', {}), load_s=load_s, total_s=time.time() - t_start)
    if device.type == 'cuda':
        summary['timings']['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30
    import transformers
    summary.update(config=dict(vars(args), lora_targets=list(M.LORA_TARGETS), device=str(device), torch=torch.__version__, transformers=transformers.__version__,
                               gpu=(torch.cuda.get_device_name(device) if device.type == 'cuda' else None)),
                   scripts_sha=M.scripts_sha(SCRIPTS), utc_end=M.utc(), pid=os.getpid())
    if job == 'gen' and not complete:                                        # the rows so far are in cands_train.json (complete false): nothing may follow
        M.jdump(dict(summary, incomplete=True, reason='gen met its deadline'), os.path.join(args.out, 'INCOMPLETE.json'))
        log(f'L8 PA INCOMPLETE: gen wrote {res["n_rows"]} of {len(train)} rows')
        return 3
    M.jdump(summary, sp)
    head = dict(recv=lambda r: f'{r["train"]["steps_done"]}/{r["train"]["steps_planned"]} steps, change {r["change"]}, VAL readout {r["val_readout"] and r["val_readout"]["em_agent"]}',
                gen=lambda r: f'{r["n_rows"]} rows; union any {r["gen"]["union_any_correct"]} either {r["gen"]["either_top1"]} complete {complete}',
                ver=lambda r: f'{r["steps"]}/{r["steps_planned"]} steps, change {r["change"]}',
                evalk=lambda r: ' | '.join(f'{s} ver_sum {r[s]["em"]:.2f}' for s in names))
    log(f'l8_pa done: PA-{job.upper()}-N{N}-s{args.seed} msg {args.msg}: {head[job](res)}; total {time.time() - t_start:.0f} s')
    return 0


def main(argv=None):
    job, rest = split_job(argv)
    if job == 'eval':
        return run_eval(rest)
    return main_train(job, rest)


if __name__ == '__main__':
    sys.exit(main())
