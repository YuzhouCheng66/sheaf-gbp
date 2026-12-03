#!/usr/bin/env python
"""L8 (D8-98 appendix 34): PF, the belief pipeline with a paragraph pointer and one pairwise factor between messages. Nothing is trained.

B-PTR / BSP (l7_nagents.eval_belief unchanged; the D8-97 reader `recv`, verifier `verify` and text sender `tsend`) whose round-1 windows
are `<content>/<gate>`. Every sender slot costs one sender pass (l8_ssh.sent_features: the sentences of the shard, the paragraph of every
sentence, the onset-attention mass of every sentence at the pointer layer averaged over heads, log p(" (none)") at the onset); the rest
is rules.
  content  s2  : the 2 sentences with the largest mass, written " Title: <title>\n<its picked sentences>" per paragraph (BSP's s2t on
                 another code path), at most CAP['s2'] tokens
           par : every sentence of the paragraph with the largest summed mass (document order), same format, at most CAP['par'] tokens
  gate     g   : silent when log p(" (none)") > tau; tau is fitted on the first --select-n training questions (as l8_bsp)
           gp  : g, then ONE sweep of a pairwise factor: a slot that g silenced speaks when the normalised title (at least MIN_TITLE
                 characters) of one of its paragraphs occurs in the normalised text of a window another agent SENT under g (after the
                 cap, without its title lines). It sends the content rule restricted to the first such paragraph in shard order. Slots
                 that speak in the sweep do not trigger others.
           o   : ORACLE gate: send only when the shard holds a gold paragraph (uses the gold annotation: a diagnostic, not deployable)
A slot without sentence spans sends BSP's fallback window (gated by g or o, never part of the sweep); a window whose sentences cannot be
written under titles (a sentence without a paragraph; for s2 a sentence the shortened prompt cut, as in BSP) is sent as its tokens.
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
import l8_bptr as BP  # noqa: E402
import l8_bsp as BS  # noqa: E402
import l8_ceil as CE  # noqa: E402
import l8_ptr as PT  # noqa: E402
import l8_ssh as SS  # noqa: E402

BATCH = 'L8'
PREREG = 'D8-98'
SCRIPTS = ('l8_pf.py', 'l8_ssh.py', 'l8_bsp.py', 'l8_ceil.py', 'l8_bptr.py', 'l8_ptr.py', 'l7_nagents.py', 'l7_data.py', 'l1_model.py', 'l1_data.py')
CONTENTS = ('s2', 'par')
GATES = ('g', 'gp', 'o')
SENT_M = 2                       # sentences of the content s2
CAP = dict(s2=128, par=192)      # tokens; a longer window is cut
MIN_TITLE = 4                    # characters of a normalised title that the pairwise factor may match
FORMS = ('titled', 'untitled', 'fallback')
CLASSES = ('direct', 'second', 'other')


# ================================================================ pure helpers
def choose(score, para, content, only=None):
    """the sentences a content rule sends -> sorted indices ([] when there is nothing to choose from).
    s2 : the SENT_M sentences with the largest score (ties to the earlier sentence); of paragraph `only` when given
    par: every sentence of the paragraph with the largest summed score (ties to the earlier paragraph; a sentence without a paragraph,
         para < 0, belongs to none), or every sentence of paragraph `only`; when no sentence has a paragraph: the rule s2"""
    if content not in CONTENTS:
        raise ValueError(content)
    idx = [r for r in range(len(score)) if only is None or para[r] == only]
    if not idx:
        return []
    if content == 'par':
        if only is not None:
            return idx
        tot = {}
        for r in idx:
            if para[r] >= 0:
                tot[para[r]] = tot.get(para[r], 0.0) + float(score[r])
        if tot:
            best = sorted(tot, key=lambda p: (-tot[p], p))[0]
            return [r for r in idx if para[r] == best]
    return sorted(sorted(idx, key=lambda r: (-float(score[r]), r))[:SENT_M])


def heard_text(text):
    """what the pairwise factor reads of a window that was sent: its text without the title lines, normalised"""
    return L7.norm(' '.join(ln for ln in str(text).split('\n') if not ln.lstrip().startswith('Title:')))


def pair_paragraph(titles, heard, has):
    """titles: the titles of the paragraphs of a shard in shard order; heard: normalised texts other agents sent; has: the paragraphs with
    located sentences -> the first paragraph whose normalised title (at least MIN_TITLE characters) is in one of the texts, or None"""
    for p, t in enumerate(titles):
        nt = L7.norm(str(t))
        if p in has and len(nt) >= MIN_TITLE and any(nt in h for h in heard):
            return p
    return None


def holder_class(ex, i):
    """how the gold paragraph of holder i can be found (appendix 34, section 2.1): 'direct' its title is in the question; 'second' it is
    not, but it is in the text of the gold paragraph of another holder; 'other'. None when shard i holds no gold paragraph."""
    gi = CE.gold_info(ex)
    me = [g for g in gi if g['shard'] == i]
    if not me:
        return None
    t = L7.norm(me[0]['title'])
    if t and t in L7.norm(ex['question']):
        return 'direct'
    for g in gi:
        if g['shard'] == i:
            continue
        for title, sents in ex['shards'][g['shard']]:
            if title == g['title'] and t and t in L7.norm(' '.join(str(s) for s in sents)):
                return 'second'
    return 'other'


# ================================================================ the prompter
class PfPrompter(L7.Prompter):
    """l7_nagents.Prompter whose windows are <content>/<gate> (token ids; [] for a silent agent). The windows of ALL agents of an example
    are made together (the sweep of `gp` needs what the others sent)."""

    def __init__(self, ag, n_agents, max_ctx, k_ev, sel_layer, ptr_layer, content, gate, tau=None):
        super().__init__(ag, n_agents, max_ctx, k_ev, sel_layer)
        if content not in CONTENTS or gate not in GATES:
            raise ValueError(f'{content}/{gate}')
        if gate in ('g', 'gp') and tau is None:
            raise ValueError('the calibrated gate needs tau')
        self.ptr_layer, self.content, self.gate, self.tau = int(ptr_layer), content, gate, tau
        self.sent_cache = {}
        self.reset()

    def reset(self):
        self.slots = {}                                                      # (tag, example id, agent) -> what was sent
        self.g_score, self.g_unin, self.g_arg, self.g_fired = [], [], [], []

    def _window(self, ex, j, it, chosen):
        """the window of the sentences `chosen` of slot (ex, j) -> (token ids, form, picks or None, capped)"""
        paras = ex['shards'][j]
        ok = bool(chosen) and all(it['para'][r] >= 0 for r in chosen)
        if ok and self.content == 's2':                                      # as BSP: a sentence the shortened prompt cut is not written under a title
            ok = all(it['spans'][r][2] in [str(s) for s in paras[it['para'][r]][1]] for r in chosen)
        if ok:
            picks = [(int(it['para'][r]), it['spans'][r][2]) for r in chosen]
            ids, form = [int(t) for t in self.ag.ids(BS.titled(ex, j, picks))], 'titled'
        else:
            picks, form = None, 'untitled'
            ids = [int(t) for r in chosen for t in it['ids'][it['nb'] + it['spans'][r][0]:it['nb'] + it['spans'][r][1]]]
        cap = CAP[self.content]
        return ids[:cap], form, picks, len(ids) > cap

    def _record(self, ex, j, st):
        text = self.ag.tok.decode(st['ids'], skip_special_tokens=True)
        whole, start = BS.sup_hits(ex, j, text, st['picks'] if (st['form'] == 'titled' and not st['capped']) else None) if st['informed'] else ([], [])
        st.update(text=text, sup_n=len(whole), sup_hit=int(sum(whole)), sup_start=int(sum(start)))

    @torch.no_grad()
    def _fill(self, exs, tag):
        N = self.N
        items = [SS.sent_features(self.ag, exs, j, self.max_ctx) for j in range(N)]          # [agent][example]: one sender pass per slot
        n_heads = None
        for q, ex in enumerate(exs):
            hold = BS.holders(ex)
            sts = []
            for j in range(N):
                it = items[j][q]
                informed = j in hold
                st = dict(informed=bool(informed), cls=(holder_class(ex, j) if informed else None), second=False, pair_para=None, shortened=bool(it['shortened']), picks=None)
                if it['spans']:
                    n_heads = it['n_heads']
                    st['score'] = SS.layer_score(it['mass'], self.ptr_layer, it['n_heads'])
                    chosen = choose(st['score'], it['para'], self.content)
                    st['ids'], st['form'], st['picks'], st['capped'] = self._window(ex, j, it, chosen)
                    st['n_sent'], st['none_logp'], st['argmax_none'] = len(chosen), float(it['none_logp']), bool(it['argmax_none'])
                else:                                                        # no sentence spans: BSP's fallback window
                    wins, nones, info = PT.pointer_windows(self.ag, [ex], j, 'ptrs', self.ptr_layer, PT.SENT_FALLBACK_K * SENT_M, self.max_ctx, sent_m=SENT_M, span_cache=self.sent_cache)
                    ids = [int(t) for t in wins[0]]
                    st['ids'], st['form'], st['capped'] = ids[:CAP[self.content]], 'fallback', len(ids) > CAP[self.content]
                    st['n_sent'], st['none_logp'], st['argmax_none'] = 0, (None if info['none_logp'][0] is None else float(info['none_logp'][0])), bool(nones[0])
                lp = st['none_logp']
                st['silent1'] = (not informed) if self.gate == 'o' else bool(lp is not None and lp > self.tau)
                st['silent'] = st['silent1']
                self._record(ex, j, st)
                if lp is not None:
                    self.g_score.append(float(lp))
                    self.g_unin.append(not informed)
                    self.g_arg.append(bool(st['argmax_none']))
                    self.g_fired.append(bool(st['silent1']))
                sts.append(st)
            if self.gate == 'gp':                                            # one sweep: only what was sent under g is heard
                heard = [(heard_text(st['text']) if not st['silent1'] else '') for st in sts]
                for j in range(N):
                    st, it = sts[j], items[j][q]
                    if not st['silent1'] or st['form'] == 'fallback':
                        continue
                    hs = [heard[k] for k in range(N) if k != j and heard[k]]
                    p = pair_paragraph([t for t, _s in ex['shards'][j]], hs, set(int(v) for v in it['para'])) if hs else None
                    if p is None:
                        continue
                    chosen = choose(st['score'], it['para'], self.content, only=p)
                    ids, form, picks, capped = self._window(ex, j, it, chosen)
                    if not ids:
                        continue
                    st.update(ids=ids, form=form, picks=picks, capped=capped, n_sent=len(chosen), silent=False, second=True, pair_para=int(p))
                    self._record(ex, j, st)
            for j in range(N):
                st = sts[j]
                ids = [] if st['silent'] else list(st['ids'])
                self.slots[(tag, ex['id'], j)] = dict(informed=st['informed'], cls=st['cls'], silent=bool(st['silent']), silent1=bool(st['silent1']), second=bool(st['second']), pair_para=st['pair_para'],
                                                      form=st['form'], capped=bool(st['capped']), shortened=st['shortened'], n_tok=len(ids), n_sent=int(st['n_sent']), none_logp=st['none_logp'],
                                                      argmax_none=st['argmax_none'], sup_n=st['sup_n'], sup_hit=st['sup_hit'], sup_start=st['sup_start'], text=st['text'])
                self.span_cache[(tag, j, ex['id'])] = ids
        return n_heads

    def windows(self, batch, i, tag=''):
        if any(ex.get('id') is None for ex in batch):
            raise ValueError('PF needs question ids')
        need = [ex for ex in batch if (tag, i, ex['id']) not in self.span_cache]
        if need:
            self._fill(need, tag)
        return [self.span_cache[(tag, i, ex['id'])] for ex in batch]

    def window_stats(self, tag, examples):
        """what the agents sent on the examples of one evaluation (the slots recorded under `tag`)"""
        rows = [(ex, i, self.slots[(tag, ex['id'], i)]) for ex in examples for i in range(self.N)]
        inf = [s for _e, _i, s in rows if s['informed']]
        un = [s for _e, _i, s in rows if not s['informed']]
        sent = [s for _e, _i, s in rows if not s['silent']]
        pct = lambda xs: (100.0 * float(np.mean(xs))) if len(xs) else None   # noqa: E731
        deliv, changed = [], []
        for ex in examples:
            ok = True
            for i in BS.holders(ex):
                s = self.slots[(tag, ex['id'], i)]
                ok = ok and (not s['silent']) and s['sup_n'] > 0 and s['sup_hit'] == s['sup_n']
            deliv.append(ok)
            changed.append(any(self.slots[(tag, ex['id'], i)]['second'] for i in range(self.N)))
        st = dict(n=len(rows), empty_rate=float(np.mean([s['silent'] for _e, _i, s in rows])) if rows else None,
                  silent_given_informed=pct([s['silent'] for s in inf]), silent_given_uninformed=pct([s['silent'] for s in un]),
                  silent1_given_informed=pct([s['silent1'] for s in inf]), silent1_given_uninformed=pct([s['silent1'] for s in un]),      # before the sweep
                  second_informed=sum(1 for s in inf if s['second']), second_uninformed=sum(1 for s in un if s['second']), questions_changed=int(sum(changed)),
                  by_class={c: dict(n=sum(1 for s in inf if s['cls'] == c), silent1=pct([s['silent1'] for s in inf if s['cls'] == c]), silent=pct([s['silent'] for s in inf if s['cls'] == c]),
                                    all_sup_sent=pct([(not s['silent']) and s['sup_n'] > 0 and s['sup_hit'] == s['sup_n'] for s in inf if s['cls'] == c])) for c in CLASSES},
                  tokens_mean_nonempty=float(np.mean([s['n_tok'] for s in sent])) if sent else None, sentences_mean_nonempty=float(np.mean([s['n_sent'] for s in sent])) if sent else None,
                  forms={f: sum(1 for _e, _i, s in rows if s['form'] == f) for f in FORMS}, capped=sum(1 for _e, _i, s in rows if s['capped']),
                  forms_sent={f: sum(1 for s in sent if s['form'] == f) for f in FORMS}, capped_sent=sum(1 for s in sent if s['capped']),
                  shortened=sum(1 for _e, _i, s in rows if s['shortened']), informed_slots=len(inf),
                  informed_any_sup_in_window=pct([s['sup_hit'] > 0 for s in inf]), informed_all_sup_in_window=pct([s['sup_n'] > 0 and s['sup_hit'] == s['sup_n'] for s in inf]),
                  informed_all_sup_start_in_window=pct([s['sup_n'] > 0 and s['sup_start'] == s['sup_n'] for s in inf]),
                  informed_all_sup_sent=pct([(not s['silent']) and s['sup_n'] > 0 and s['sup_hit'] == s['sup_n'] for s in inf]), questions_all_sup_sent=pct(deliv))
        if self.g_score:
            st['gate'] = PT.gate_stats(self.g_score, self.g_unin, self.g_arg, self.g_fired, self.tau if self.gate in ('g', 'gp') else None)
        return st


# ================================================================ CLI
def build_parser():
    ap = BP.build_parser()
    ap.description = __doc__
    ap.set_defaults(configs='par/gp', ptr_layer=16)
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
    need_tau = any(g in ('g', 'gp') for _c, g in configs)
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
    log(f'l8_pf start pid {os.getpid()} host {platform.node()} tag {args.host_tag} N {args.n_agents} seed {args.seed} configs {configs} splits {names} out {args.out}')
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
        SS.check_rows(name, exs, N)                                          # ids, N shards, gold shards agree with the supporting sentences
    splits = [(s, data[s]) for s in names]
    tiny = M.tiny_models(data['val'] + data['fresh'] + [L7.TINY_WORDS], args.seed) if args.tiny else None      # as l8_bptr / l8_bsp: the same tiny vocabulary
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
            P = PfPrompter(ag, N, args.max_ctx_tokens, args.k_ev, args.sel_layer, args.ptr_layer, content, gate, tau=(tau if gate in ('g', 'gp') else None))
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
                M.jdump(dict(partial=True, job='pf', seed=args.seed, gate_fit=gate_fit, results=res, utc=M.utc()), os.path.join(args.out, 'partial.json'))
                P.span_cache.clear()
    except M.Deadline as e:
        M.jdump(dict(incomplete=True, reason=str(e), utc=M.utc()), os.path.join(args.out, 'INCOMPLETE.json'))
        log(f'L8 PF INCOMPLETE: {e}')
        return 3
    summary = dict(job='pf', n_agents=N, seed=args.seed, batch_name=BATCH, prereg=PREREG, complete=True, b0=b0, tsend=ts, recv=rc, verify=vf, model=ag.name, host=platform.node(), host_tag=args.host_tag,
                   configs=[f'{c}/{g}' for c, g in configs], splits=names, data=files, gate_fit=gate_fit, consts=dict(sent_m=SENT_M, cap=CAP, min_title=MIN_TITLE))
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
    log(f'l8_pf done: PF-N{N}-s{args.seed} ver_sum {head}; total {time.time() - t_start:.0f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
