#!/usr/bin/env python
"""L8 (D8-98 appendix 29): BSP, the belief pipeline with sentence pointers. Nothing is trained.

B-PTR (l7_nagents.eval_belief unchanged; the D8-97 reader `recv`, verifier `verify` and text sender `tsend`) whose round-1 windows are
`<content>/<gate>`:
  content  w64 : the 64 contiguous tokens with the largest onset-attention mass (l8_ptr.pointer_windows, source ptr: the B-PTR window)
           s2t : the 2 sentences with the largest onset-attention mass (the sentence mode of pointer_windows), written like the oracle
                 window of l8_ceil: " Title: <title>\n<its picked sentences>" per paragraph, paragraphs joined by a newline. A window that
                 fell back to contiguous tokens, or whose sentences cannot be matched to paragraphs, is sent as its tokens (counted).
  gate     a   : always send
           n   : send an empty window when the most likely first token of the onset is " (none)" (B-PTR's ptrn)
           g   : send an empty window when log p(" (none)") at the onset > tau; tau is fitted on the first --select-n training questions
                 (l8_ptr.gate_scores + fit_gate, appendix 8)
           o   : ORACLE gate: send only when the shard holds a gold paragraph (uses the gold annotation: a diagnostic, not deployable)
A window longer than WIN_CAP tokens is cut (counted).
"""
import itertools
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
import l8_bptr as BP  # noqa: E402
import l8_ceil as CE  # noqa: E402
import l8_ptr as PT  # noqa: E402

BATCH = 'L8'
PREREG = 'D8-98'
SCRIPTS = ('l8_bsp.py', 'l8_ceil.py', 'l8_bptr.py', 'l8_ptr.py', 'l7_nagents.py', 'l7_data.py', 'l1_model.py', 'l1_data.py')
CONTENTS = ('w64', 's2t')
GATES = ('a', 'n', 'g', 'o')
K_WIN = 64          # tokens of the contiguous window (B-PTR)
SENT_M = 2          # sentences of the sentence pointer
WIN_CAP = 128       # tokens; a longer window is cut
FORMS = ('window', 'titled', 'untitled', 'fallback')


# ================================================================ pure helpers
def holders(ex):
    """the shards that hold a gold paragraph (l8_ceil.gold_info); the supporting sentences of the row must agree with it"""
    hs = sorted(g['shard'] for g in CE.gold_info(ex))
    has_sup = sorted(i for i in range(len(ex['shards'])) if [s for s in ex['sup'][i] if str(s).strip()])
    if hs != has_sup:
        raise ValueError(f'{ex.get("id")}: gold shards {hs} but supporting sentences in shards {has_sup}')
    return hs


def locate_sentences(ex, i, text, m):
    """the sentences behind `text` (pointer_windows joins at most m raw sentences of shard i, in document order, with one space)
    -> [(paragraph index, raw sentence)] in document order, or None when no such choice of sentences gives the text"""
    flat = [(p, str(s)) for p, (_t, sents) in enumerate(ex['shards'][i]) for s in sents if str(s).strip()]
    flat = [(p, s) for p, s in flat if s in text]
    for r in range(1, int(m) + 1):
        for combo in itertools.combinations(range(len(flat)), r):
            if ' '.join(flat[c][1] for c in combo) == text:
                return [flat[c] for c in combo]
    return None


def n_assignments(ex, i, text, m):
    """how many different paragraph assignments give `text` (a sentence can occur in two paragraphs of a shard; locate_sentences takes
    the first in document order)"""
    flat = [(p, str(s)) for p, (_t, sents) in enumerate(ex['shards'][i]) for s in sents if str(s).strip()]
    flat = [(p, s) for p, s in flat if s in text]
    seen = set()
    for r in range(1, int(m) + 1):
        for combo in itertools.combinations(range(len(flat)), r):
            if ' '.join(flat[c][1] for c in combo) == text:
                seen.add(tuple(flat[c][0] for c in combo))
    return len(seen)


def titled(ex, i, picks):
    """picks [(paragraph index, raw sentence)] in document order -> the window text, in the format of l8_ceil.oracle_text"""
    groups = []
    for p, s in picks:
        if groups and groups[-1][0] == p:
            groups[-1][1].append(s)
        else:
            groups.append((p, [s]))
    return ' ' + '\n'.join(f"Title: {ex['shards'][i][p][0]}\n{' '.join(ss)}" for p, ss in groups)


def sup_hits(ex, i, text, picks=None):
    """for every (non-blank) supporting sentence of shard i -> (whole, start):
    whole: the sentence is in the window. With picks ([(paragraph index, raw sentence)] of a titled window that was not cut): it is one of
           the picked sentences of the gold paragraph; otherwise: its whole normalised text is in the normalised window text.
    start: its first 40 normalised characters are in the window text (the looser count of l8_ptr; it also fires on a cut sentence and, in
           a titled window, on a title that begins like the sentence)"""
    nt = L7.norm(text)
    gp = None
    if picks is not None:
        gt = [g['title'] for g in CE.gold_info(ex) if g['shard'] == i]
        titles = [p[0] for p in ex['shards'][i]]
        gp = titles.index(gt[0]) if gt else -1
    whole, start = [], []
    for s in ex['sup'][i]:
        ns = L7.norm(str(s))
        if not ns:
            continue
        whole.append(((gp, str(s)) in picks) if picks is not None else (ns in nt))
        start.append(ns[:40] in nt)
    return whole, start


# ================================================================ the prompter
class BspPrompter(L7.Prompter):
    """l7_nagents.Prompter whose windows are <content>/<gate> (token ids; [] for a silent agent)"""

    def __init__(self, ag, n_agents, max_ctx, k_ev, sel_layer, ptr_layer, content, gate, tau=None):
        super().__init__(ag, n_agents, max_ctx, k_ev, sel_layer)
        if content not in CONTENTS or gate not in GATES:
            raise ValueError(f'{content}/{gate}')
        if gate == 'g' and tau is None:
            raise ValueError('the calibrated gate needs tau')
        self.ptr_layer, self.content, self.gate, self.tau = int(ptr_layer), content, gate, tau
        self.sent_cache = {}
        self.reset()

    def reset(self):
        self.slots = {}                                                      # (tag, example id, agent) -> what was sent
        self.g_score, self.g_unin, self.g_arg, self.g_fired = [], [], [], []

    @torch.no_grad()
    def windows(self, batch, i, tag=''):
        out = [None] * len(batch)
        need = []
        for b, ex in enumerate(batch):
            key = (tag, i, ex.get('id'))
            if ex.get('id') is not None and key in self.span_cache:
                out[b] = self.span_cache[key]
            else:
                need.append(b)
        if not need:
            return out
        exs = [batch[b] for b in need]
        if self.content == 'w64':
            wins, nones, info = PT.pointer_windows(self.ag, exs, i, 'ptr', self.ptr_layer, K_WIN, self.max_ctx)
        else:
            wins, nones, info = PT.pointer_windows(self.ag, exs, i, 'ptrs', self.ptr_layer, PT.SENT_FALLBACK_K * SENT_M, self.max_ctx, sent_m=SENT_M, span_cache=self.sent_cache)
        for q, b in enumerate(need):
            ex = batch[b]
            informed = i in holders(ex)
            lp = info['none_logp'][q]
            form = 'window'
            ids = [int(t) for t in wins[q]]
            picks, ambig = None, False
            if self.content == 's2t':
                txt = info['texts'][q]
                picks = locate_sentences(ex, i, txt, SENT_M) if txt is not None else None
                ambig = picks is not None and n_assignments(ex, i, txt, SENT_M) > 1
                if txt is None:
                    form = 'fallback'
                elif picks is None:
                    form = 'untitled'
                else:
                    form = 'titled'
                    ids = [int(t) for t in self.ag.ids(titled(ex, i, picks))]
            capped = len(ids) > WIN_CAP
            ids = ids[:WIN_CAP]
            if self.gate == 'a':
                silent = False
            elif self.gate == 'n':
                silent = bool(nones[q])
            elif self.gate == 'g':
                silent = bool(lp is not None and lp > self.tau)
            else:
                silent = not informed
            text = self.ag.tok.decode(ids, skip_special_tokens=True)                  # the content, before the gate
            whole, start = sup_hits(ex, i, text, picks if (form == 'titled' and not capped) else None) if informed else ([], [])
            if lp is not None:
                self.g_score.append(float(lp))
                self.g_unin.append(not informed)
                self.g_arg.append(bool(nones[q]))
                self.g_fired.append(bool(silent))
            if silent:
                ids = []
            self.slots[(tag, ex.get('id'), i)] = dict(informed=bool(informed), silent=bool(silent), form=form, capped=bool(capped), ambiguous=bool(ambig), shortened=bool(info['shortened'][q]),
                                                      n_tok=len(ids), none_logp=(None if lp is None else float(lp)), argmax_none=bool(nones[q]),
                                                      sup_n=len(whole), sup_hit=int(sum(whole)), sup_start=int(sum(start)), text=text)   # n_tok: what was sent (0 when silent); text: the content
            out[b] = ids
            if ex.get('id') is not None:
                self.span_cache[(tag, i, ex['id'])] = ids
        return out

    def window_stats(self, tag, examples):
        """what the agents sent on the examples of one evaluation (the slots recorded under `tag`)"""
        rows = [(ex, i, self.slots[(tag, ex['id'], i)]) for ex in examples for i in range(self.N)]
        inf = [s for _e, _i, s in rows if s['informed']]
        un = [s for _e, _i, s in rows if not s['informed']]
        sent = [s for _e, _i, s in rows if not s['silent']]
        pct = lambda xs: (100.0 * float(np.mean(xs))) if len(xs) else None   # noqa: E731
        deliv = []                                                           # per question: every supporting sentence of every holder was sent
        for ex in examples:
            ok = True
            for i in holders(ex):
                s = self.slots[(tag, ex['id'], i)]
                ok = ok and (not s['silent']) and s['sup_n'] > 0 and s['sup_hit'] == s['sup_n']
            deliv.append(ok)
        st = dict(n=len(rows), empty_rate=float(np.mean([s['silent'] for _e, _i, s in rows])) if rows else None,
                  silent_given_informed=pct([s['silent'] for s in inf]), silent_given_uninformed=pct([s['silent'] for s in un]),
                  tokens_mean_nonempty=float(np.mean([s['n_tok'] for s in sent])) if sent else None,
                  forms={f: sum(1 for _e, _i, s in rows if s['form'] == f) for f in FORMS}, capped=sum(1 for _e, _i, s in rows if s['capped']),          # the content of all slots
                  forms_sent={f: sum(1 for s in sent if s['form'] == f) for f in FORMS}, capped_sent=sum(1 for s in sent if s['capped']),                      # the windows that were sent
                  ambiguous=sum(1 for _e, _i, s in rows if s['ambiguous']), shortened=sum(1 for _e, _i, s in rows if s['shortened']),
                  informed_slots=len(inf), informed_all_sup_start_in_window=pct([s['sup_n'] > 0 and s['sup_start'] == s['sup_n'] for s in inf]),
                  informed_any_sup_in_window=pct([s['sup_hit'] > 0 for s in inf]),                                   # the content, before the gate
                  informed_all_sup_in_window=pct([s['sup_n'] > 0 and s['sup_hit'] == s['sup_n'] for s in inf]),
                  informed_all_sup_sent=pct([(not s['silent']) and s['sup_n'] > 0 and s['sup_hit'] == s['sup_n'] for s in inf]),   # after the gate
                  questions_all_sup_sent=pct(deliv))
        if self.g_score:
            st['gate'] = PT.gate_stats(self.g_score, self.g_unin, self.g_arg, self.g_fired, self.tau if self.gate == 'g' else None)
        return st


# ================================================================ CLI
def build_parser():
    ap = BP.build_parser()
    ap.description = __doc__
    ap.set_defaults(configs='s2t/g', ptr_layer=16)
    ap.add_argument('--splits', default='val,fresh')
    ap.add_argument('--train', default=None, help='training rows; the first --select-n fit tau of the calibrated gate')
    ap.add_argument('--select-n', type=int, default=150)
    return ap


def parse_configs(text):
    out = []
    for c in text.split(','):
        c = c.strip()
        if not c:
            continue
        parts = c.split('/')
        if len(parts) != 2 or parts[0] not in CONTENTS or parts[1] not in GATES:
            raise SystemExit(f'--configs: {c!r} is not <content>/<gate> with content in {CONTENTS} and gate in {GATES}')
        out.append((parts[0], parts[1]))
    if not out or len(set(out)) != len(out):
        raise SystemExit('--configs: at least one configuration, none twice')
    return out


def main(argv=None):
    args = build_parser().parse_args(argv)
    for k in ('n_agents', 'seed', 'val', 'fresh', 'out', 'tsend_from', 'recv_from', 'verify_from'):
        if getattr(args, k) is None:
            raise SystemExit(f'--{k.replace("_", "-")} is required')
    if not args.tiny and not args.b0_from:
        raise SystemExit('--b0-from is required outside --tiny')
    configs = parse_configs(args.configs)
    need_tau = any(g == 'g' for _c, g in configs)
    if need_tau and not args.train:
        raise SystemExit('--train is required by the calibrated gate')
    names = [s.strip() for s in args.splits.split(',') if s.strip()]
    if not names or any(s not in ('val', 'fresh') for s in names) or len(set(names)) != len(names):
        raise SystemExit('--splits: val, fresh or both')
    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    sp = os.path.join(args.out, 'summary.json')
    if os.path.exists(sp):
        raise SystemExit(f'{sp} exists (never overwrite)')
    if args.min_free_mb and shutil.disk_usage(args.out).free // 2 ** 20 < args.min_free_mb:
        raise SystemExit(f'less than {args.min_free_mb} MB free under {args.out}')
    log = M.Log(os.path.join(args.out, 'log.txt'))
    log(f'l8_bsp start pid {os.getpid()} host {platform.node()} tag {args.host_tag} N {args.n_agents} seed {args.seed} configs {configs} splits {names} out {args.out}')
    if M.DATA_IS_FALLBACK and not (args.tiny or args.allow_fallback_data):
        raise SystemExit('l1_data.py not importable: a formal run needs it')
    M.seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    N = int(args.n_agents)
    data = dict(val=M.DATA.read_jsonl(args.val), fresh=M.DATA.read_jsonl(args.fresh))
    files = {k: dict(path=os.path.abspath(p_), sha256=M.file_sha256(p_), n=len(data[k])) for k, p_ in (('val', args.val), ('fresh', args.fresh))}
    train = []
    if need_tau:
        rows = M.DATA.read_jsonl(args.train)
        train = rows[:max(1, args.select_n)]
        files['train'] = dict(path=os.path.abspath(args.train), sha256=M.file_sha256(args.train), n=len(rows), used=len(train), first_id=train[0].get('id'), last_id=train[-1].get('id'))
    if args.limit_eval:
        data = {k: v[:args.limit_eval] for k, v in data.items()}
    for name, exs in list(data.items()) + [('train', train)]:
        if len({ex['id'] for ex in exs}) != len(exs):
            raise SystemExit(f'{name}: repeated question ids')
        for ex in exs:
            if len(ex.get('shards', [])) != N or ex.get('gold_shards') is None:
                raise SystemExit(f'{name}: {ex.get("id")} is not a {N}-agent row with gold_shards')
            holders(ex)                                                      # a malformed row stops the run before the model is loaded
    splits = [(s, data[s]) for s in names]
    tiny = M.tiny_models(data['val'] + data['fresh'] + [L7.TINY_WORDS], args.seed) if args.tiny else None      # as l8_bptr: the same tiny vocabulary
    deadline = args.deadline_epoch or None
    try:
        t0 = time.time()
        ag, b0 = L7.build_agent(args, tiny, device)
        ts = L7.load_role_ckpt(ag, args.tsend_from, 'tsend', 'tsend', args.seed, N)
        rc = L7.load_role_ckpt(ag, args.recv_from, 'recv', 'recv', args.seed, N)
        vf = L7.load_role_ckpt(ag, args.verify_from, 'verify', 'ver', args.seed, N)
        load_s = time.time() - t0
        cue = [int(t) for t in ag.ids(L7.VERIFY_CUE)]
        yn = (int(ag.ids(L7.YES)[0]), int(ag.ids(L7.NO)[0]))
        log(f'model: {ag.name} layers {ag.n_layers}; B0 {b0}; tsend {ts["sha256"][:12]} recv {rc["sha256"][:12]} verify {vf["sha256"][:12]}; configs {configs}; pointer layer {args.ptr_layer}')
        gate_fit, tau = None, None
        if need_tau:
            P0 = L7.Prompter(ag, N, args.max_ctx_tokens, args.k_ev, args.sel_layer)
            C0 = dict(args=args, ag=ag, P=P0, log=log, N=N, device=device, deadline=deadline, soft_stop=None)
            sc, un, ar = PT.gate_scores(C0, train, args.ptr_layer, 'select')
            tau, acc = PT.fit_gate(sc, un)
            gate_fit = dict(tau=PT.jnum(tau), accuracy=acc, n_slots=len(sc), n_questions=len(train), layer=args.ptr_layer,
                            stats=PT.gate_stats(sc, un, ar, [x is not None and x > tau for x in sc], tau))
            log(f'gate: tau {tau:.4f} accuracy {acc:.3f} on {len(sc)} sender slots of {len(train)} training questions: {gate_fit["stats"]}')
        res = {s: {} for s in names}
        for content, gate in configs:
            key = f'{content}/{gate}'
            P = BspPrompter(ag, N, args.max_ctx_tokens, args.k_ev, args.sel_layer, args.ptr_layer, content, gate, tau=(tau if gate == 'g' else None))
            C = dict(args=args, ag=ag, P=P, log=log, N=N, device=device, deadline=deadline, soft_stop=None)
            for name, exs in splits:
                P.reset()
                tag = f'{name}/{key}'
                out, recs = L7.eval_belief(C, exs, cue, yn, tag)
                out['doc_ctx'] = P.doc_ctx
                out['windows'] = P.window_stats(tag, exs)
                res[name][key] = out
                v = out['em_variants']
                log(f'{name.upper()} {key}: ver_sum {v["ver_sum"]:.2f} select_p {v["select_p"]:.2f} vote {v["vote"]:.2f} | round-1 agents {[round(x, 1) for x in out["round1"]["em_agent"]]} either {out["round1"]["either_correct"]:.2f} '
                    f'| union {out["union"]["any_correct"]:.2f} size {out["union"]["size_mean"]:.2f} | windows {out["windows"]} | {out["timing"]}')
                types = {ex['id']: ex.get('type') for ex in exs}
                for r in recs:
                    r['sent'] = [P.slots[(tag, r['id'], i)] for i in range(N)]
                    r['type'] = types[r['id']]
                M.jdump(recs, os.path.join(args.out, f'preds_{name}_{content}_{gate}.json'))
                M.jdump(dict(partial=True, job='bsp', seed=args.seed, gate_fit=gate_fit, results=res, utc=M.utc()), os.path.join(args.out, 'partial.json'))
                P.span_cache.clear()
    except M.Deadline as e:
        M.jdump(dict(incomplete=True, reason=str(e), utc=M.utc()), os.path.join(args.out, 'INCOMPLETE.json'))
        log(f'L8 BSP INCOMPLETE: {e}')
        return 3
    summary = dict(job='bsp', n_agents=N, seed=args.seed, batch_name=BATCH, prereg=PREREG, complete=True, b0=b0, tsend=ts, recv=rc, verify=vf, model=ag.name, host=platform.node(), host_tag=args.host_tag,
                   configs=[f'{c}/{g}' for c, g in configs], splits=names, data=files, gate_fit=gate_fit, consts=dict(k_win=K_WIN, sent_m=SENT_M, win_cap=WIN_CAP))
    for s in names:
        summary[s] = res[s]
    summary['timings'] = dict(load_s=load_s, total_s=time.time() - t_start)
    if device.type == 'cuda':
        summary['timings']['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30
    import transformers
    summary.update(config=dict(vars(args), device=str(device), torch=torch.__version__, transformers=transformers.__version__, gpu=(torch.cuda.get_device_name(device) if device.type == 'cuda' else None)),
                   scripts_sha=M.scripts_sha(SCRIPTS), utc_end=M.utc(), pid=os.getpid())
    M.jdump(summary, sp)
    head = ' | '.join(f'{s} ' + ' '.join(f'{k} {v["em"]:.2f}' for k, v in res[s].items()) for s in names)
    log(f'l8_bsp done: BSP-N{N}-s{args.seed} ver_sum {head}; total {time.time() - t_start:.0f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
