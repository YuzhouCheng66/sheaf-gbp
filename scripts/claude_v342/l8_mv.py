#!/usr/bin/env python
"""L8 (D8-98 appendix 20): MV, the belief pipeline with pointer windows (B-PTR, ptr/<k>) whose SECOND round scores a multi-view
candidate union. Nothing is trained.

Round 1 is B-PTR's: every agent reads the other agents' onset-pointer windows and answers greedily with the reader LoRA `recv`. The
candidate set of a question is the union of these answers (the "base union", B-PTR's candidate set) PLUS the answers the same agents gave
under other window sources ("views"), read from saved prediction files of earlier runs by question id. In round 2 the verifier LoRA
`verify` scores EVERY candidate of the extended union under every agent's round-1 prompt and the scores are summed (ver_sum). The single
variable against B-PTR is the candidate set; `ver_sum_base` (the arg max restricted to the base union, same scores) is B-PTR again.

--views  name=path:field[,name=path:field ...]   path may contain {split} (val / fresh); field is `cands` or `own_cands`
         (lists of one answer per agent in the records of l7_nagents.eval_belief); empty answers are skipped
--ref    path with {split}: B-PTR predictions of the same configuration, only compared with (never used)

Implementation: l7_nagents.eval_belief is reused unchanged. Inside `Extended`, l7_nagents.round1_answers registers the per-question
candidate lists it returns, l7_nagents.union appends the extra candidates when it is called on one of those lists (the union of the
no-evidence arm is a different list and stays as it is), and l7_nagents.judge is wrapped only to keep its UNROUNDED summed scores per
question (the records hold scores rounded to 4 decimals; picks are recomputed from the unrounded sums). All three are restored on exit.
The raw records of a split are written right after its evaluation (preds_<split>_mv_k<k>.raw.json), before any post-processing.
"""
import json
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

BATCH = 'L8'
PREREG = 'D8-98'
SCRIPTS = ('l8_mv.py', 'l8_bptr.py', 'l8_ptr.py', 'l7_nagents.py', 'l7_data.py', 'l1_model.py', 'l1_data.py')
FIELDS = ('cands', 'own_cands')


def parse_views(spec):
    """'b0=path:cands,own=path:own_cands' -> [(name, path template, field)]"""
    out = []
    for item in [x.strip() for x in (spec or '').split(',') if x.strip()]:
        if '=' not in item or ':' not in item.split('=', 1)[1]:
            raise SystemExit(f'--views: cannot read {item!r} (name=path:field)')
        name, rest = item.split('=', 1)
        path, field = rest.rsplit(':', 1)
        if field not in FIELDS:
            raise SystemExit(f'--views: field {field!r} is not one of {FIELDS}')
        if not name or name == 'base' or name in [n for n, _p, _f in out]:
            raise SystemExit(f'--views: bad or repeated view name {name!r}')
        out.append((name, path, field))
    return out


def load_extras(views, split, ids, n_agents):
    """{question id: [(view name, answer string), ...]} in view order then agent order; every id must be in every view file and
    carry one answer LIST per agent (a file of another N, or a flat list of strings, is refused)"""
    extras = {i: [] for i in ids}
    files = {}
    for name, path, field in views:
        p = path.replace('{split}', split)
        recs = json.load(open(p, encoding='utf-8'))
        by = {r['id']: r for r in recs}
        missing = [i for i in ids if i not in by]
        if missing:
            raise SystemExit(f'view {name}: {len(missing)} of {len(ids)} questions are not in {p}, e.g. {missing[:3]}')
        for i in ids:
            if field not in by[i]:
                raise SystemExit(f'view {name}: no field {field} in {p}')
            if len(by[i][field]) != n_agents or not all(isinstance(lst, list) for lst in by[i][field]):
                raise SystemExit(f'view {name}: question {i} in {p} does not hold one answer list for each of {n_agents} agents')
            for lst in by[i][field]:
                for c in lst[:1]:
                    if L7.norm(c):
                        extras[i].append((name, str(c)))
        files[name] = dict(path=p, field=field, sha256=M.file_sha256(p), n=len(recs))
    return extras, files


class Extended:
    """inside the block the candidate union of a registered question is the base union followed by the extra candidates"""

    def __init__(self, extras):
        self.extras = extras
        self.reg = {}                      # id(list object returned by round1_answers) -> question id
        self.keep = []                     # the registered objects stay alive: an id() cannot be recycled
        self.base_n = {}                   # question id -> size of the base union
        self.fused = {}                    # question id -> the judge's unrounded summed scores over the (extended) union

    def __enter__(self):
        self._union, self._round1, self._judge = L7.union, L7.round1_answers, L7.judge
        base_union, base_round1, base_judge = self._union, self._round1, self._judge

        def judge(ex, *a, **k):
            out = base_judge(ex, *a, **k)
            self.fused[ex['id']] = [float(x) for x in out['fused']]
            return out

        def round1(C, examples, *a, **k):
            out = base_round1(C, examples, *a, **k)
            cands = out[1]
            for ex in examples:
                self.reg[id(cands[ex['id']])] = ex['id']
                self.keep.append(cands[ex['id']])
            return out

        def union(cands):
            out = base_union(cands)
            qid = self.reg.get(id(cands))
            if qid is None:
                return out
            self.base_n[qid] = len(out)
            seen = {L7.norm(c) for c in out}
            for _name, c in self.extras[qid]:
                k = L7.norm(c)
                if k and k not in seen:
                    seen.add(k)
                    out.append(c)
            return out

        L7.round1_answers, L7.union, L7.judge = round1, union, judge
        return self

    def __exit__(self, *exc):
        L7.round1_answers, L7.union, L7.judge = self._round1, self._union, self._judge
        return False


def annotate(recs, ext, extras, N, k_win, k_ev):
    """adds to every record: n_base, src (per candidate: ['base'] or the views that proposed it), base pick / flag; returns the readouts"""
    pct = lambda xs: (100.0 * float(np.mean(xs))) if len(xs) else None       # noqa: E731
    names = list(dict.fromkeys(n for lst in extras.values() for n, _c in lst))
    rows = []
    sc = dict(base=([], []), extra=([], []))
    per_view = {n: dict(new_candidates=0, new_correct=0, picked=0, picked_correct=0) for n in names}
    for r in recs:
        nb = ext.base_n[r['id']]
        U = r['union']
        if not 1 <= nb <= len(U):
            raise RuntimeError(f'{r["id"]}: base union of size {nb} in a union of size {len(U)}')
        S = np.asarray(r['ver_scores'], dtype=float)
        if S.shape != (N, len(U)):
            raise RuntimeError(f'{r["id"]}: scores of shape {S.shape} for {N} agents and {len(U)} candidates')
        prop = {}
        for name, c in extras[r['id']]:
            prop.setdefault(L7.norm(c), [])
            if name not in prop[L7.norm(c)]:
                prop[L7.norm(c)].append(name)
        src = [['base'] if ci < nb else list(prop.get(L7.norm(c), [])) for ci, c in enumerate(U)]
        if any(not s for s in src):
            raise RuntimeError(f'{r["id"]}: a candidate that no view proposed')
        ssum = np.asarray(ext.fused[r['id']], dtype=float)                 # the judge's own sums (unrounded): its ties stay ties
        if ssum.shape != (len(U),) or float(np.max(np.abs(ssum - S.sum(0)))) > 1e-3:
            raise RuntimeError(f'{r["id"]}: the kept sums do not match the recorded scores')
        labels = [L7.em(c, r['gold']) for c in U]
        pick = L7.argmax_first([float(x) for x in ssum])
        pick_b = L7.argmax_first([float(x) for x in ssum[:nb]])
        if U[pick] != r['picks']['ver_sum']:
            raise RuntimeError(f'{r["id"]}: recomputed ver_sum pick differs from the record')
        r.update(n_base=nb, src=src, pick_base=U[pick_b], ok_base=labels[pick_b])
        for ci in range(len(U)):
            which = 'base' if ci < nb else 'extra'
            sc[which][0].extend(float(x) for x in S[:, ci]); sc[which][1].extend([labels[ci]] * N)
            if ci >= nb:
                for name in src[ci]:
                    per_view[name]['new_candidates'] += 1
                    per_view[name]['new_correct'] += int(labels[ci])
        if pick >= nb:
            for name in src[pick]:
                per_view[name]['picked'] += 1
                per_view[name]['picked_correct'] += int(labels[pick])
        extra_b = sum(len(c.encode('utf-8')) for c in U[nb:])
        rows.append(dict(ok=labels[pick], ok_base=labels[pick_b], base_any=max(labels[:nb]), ext_any=max(labels), nb=nb, n=len(U), pick_extra=float(pick >= nb),
                         changed=float(pick != pick_b), extra_bytes=extra_b))
    resc = [x for x in rows if x['ext_any'] and not x['base_any']]
    lost = [x for x in rows if x['ok_base'] and not x['ok']]
    won = [x for x in rows if x['ok'] and not x['ok_base']]
    pe = [x for x in rows if x['pick_extra']]
    out = dict(n=len(rows), ver_sum=pct([x['ok'] for x in rows]), ver_sum_base=pct([x['ok_base'] for x in rows]), base_any=pct([x['base_any'] for x in rows]), ext_any=pct([x['ext_any'] for x in rows]),
               base_size=float(np.mean([x['nb'] for x in rows])) if rows else None, ext_size=float(np.mean([x['n'] for x in rows])) if rows else None,
               cond_select=(100.0 * sum(x['ok'] for x in rows) / max(1.0, sum(x['ext_any'] for x in rows))), cond_select_base=(100.0 * sum(x['ok_base'] for x in rows) / max(1.0, sum(x['base_any'] for x in rows))),
               rescuable=dict(n=len(resc), picked_correct=pct([x['ok'] for x in resc])), pick_extra=dict(rate=pct([x['pick_extra'] for x in rows]), n=len(pe), em=pct([x['ok'] for x in pe])),
               pick_changed=pct([x['changed'] for x in rows]), base_right_mv_wrong=len(lost), mv_right_base_wrong=len(won), per_view=per_view,
               auroc=dict(base=L7.auroc(*sc['base']) if sc['base'][0] else None, extra=L7.auroc(*sc['extra']) if sc['extra'][0] else None),
               extra_candidate_bytes=float(np.mean([x['extra_bytes'] for x in rows])) if rows else None)
    # two separate terms: the new strings (each distinct extra candidate once, sent to the N-1 other agents) and the window tokens that
    # l7_nagents.belief_bytes does not count when the window is longer than k_ev (the same correction applies to B-PTR itself)
    out['extra_strings_wire_bytes'] = (N - 1) * (out['extra_candidate_bytes'] or 0.0)
    out['window_bytes_uncounted'] = N * max(0, k_win - k_ev) * 2 * (N - 1)
    out['wire_bytes_extra'] = out['extra_strings_wire_bytes'] + out['window_bytes_uncounted']
    return out


def compare_ref(recs, path):
    """how far the base part of this run is from saved B-PTR predictions of the same configuration (reported, never used)"""
    ref = {r['id']: r for r in json.load(open(path, encoding='utf-8'))}
    n = same_union = same_pick = 0
    dmax = 0.0
    for r in recs:
        q = ref.get(r['id'])
        if q is None:
            continue
        n += 1
        base = r['union'][:r['n_base']]
        eq = [L7.norm(c) for c in base] == [L7.norm(c) for c in q['union']]
        same_union += int(eq)
        same_pick += int(L7.norm(r['pick_base']) == L7.norm(q['picks']['ver_sum']))
        if eq:
            a = np.asarray(r['ver_scores'], dtype=float)[:, :r['n_base']]
            dmax = max(dmax, float(np.max(np.abs(a - np.asarray(q['ver_scores'], dtype=float)))))
    return dict(path=path, n=n, same_base_union=same_union, same_base_pick=same_pick, max_abs_score_diff_on_equal_unions=dmax)


def build_parser():
    ap = BP.build_parser()
    ap.description = __doc__
    ap.add_argument('--views', default='')
    ap.add_argument('--ref', default=None)
    ap.add_argument('--k-win', type=int, default=64)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    for k in ('n_agents', 'seed', 'val', 'fresh', 'out', 'tsend_from', 'recv_from', 'verify_from'):
        if getattr(args, k) is None:
            raise SystemExit(f'--{k.replace("_", "-")} is required')
    if not args.tiny and not args.b0_from:
        raise SystemExit('--b0-from is required outside --tiny')
    if not args.keep_preds:
        raise SystemExit('--keep-preds is required: the judgement needs the per-question records')
    views = parse_views(args.views)
    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    sp = os.path.join(args.out, 'summary.json')
    if os.path.exists(sp):
        raise SystemExit(f'{sp} exists (never overwrite)')
    if args.min_free_mb and shutil.disk_usage(args.out).free // 2 ** 20 < args.min_free_mb:
        raise SystemExit(f'less than {args.min_free_mb} MB free under {args.out}')
    log = M.Log(os.path.join(args.out, 'log.txt'))
    log(f'l8_mv start pid {os.getpid()} host {platform.node()} tag {args.host_tag} N {args.n_agents} seed {args.seed} out {args.out} views {[(n, f) for n, _p, f in views]}')
    if M.DATA_IS_FALLBACK and not (args.tiny or args.allow_fallback_data):
        raise SystemExit('l1_data.py not importable: a formal run needs it')
    M.seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    N = int(args.n_agents)
    val, fresh = M.DATA.read_jsonl(args.val), M.DATA.read_jsonl(args.fresh)
    if args.limit_eval:
        val, fresh = val[:args.limit_eval], fresh[:args.limit_eval]
    for name, exs in (('val', val), ('fresh', fresh)):
        bad = [ex.get('id') for ex in exs if len(ex.get('shards', [])) != N]
        if bad:
            raise SystemExit(f'{name}: {len(bad)} examples do not have {N} shards, e.g. {bad[:3]}')
        if len({ex['id'] for ex in exs}) != len(exs):
            raise SystemExit(f'{name}: repeated question ids')
    extras, files = {}, {}
    for name, exs in (('val', val), ('fresh', fresh)):
        extras[name], files[name] = load_extras(views, name, [ex['id'] for ex in exs], N)
        if args.ref:                                                          # before the model is loaded: a wrong --ref must not cost an evaluation
            rp = args.ref.replace('{split}', name)
            try:
                rr = json.load(open(rp, encoding='utf-8'))
                if not (isinstance(rr, list) and rr and all(k in rr[0] for k in ('id', 'union', 'picks', 'ver_scores'))):
                    raise ValueError('not a list of belief records')
            except (OSError, ValueError) as e:
                raise SystemExit(f'--ref {rp}: {e}')
    tiny = M.tiny_models(val + fresh + [L7.TINY_WORDS], args.seed) if args.tiny else None
    deadline = args.deadline_epoch or None
    key = f'mv/k{args.k_win}'
    try:
        t0 = time.time()
        ag, b0 = L7.build_agent(args, tiny, device)
        ts = L7.load_role_ckpt(ag, args.tsend_from, 'tsend', 'tsend', args.seed, N)
        rc = L7.load_role_ckpt(ag, args.recv_from, 'recv', 'recv', args.seed, N)
        vf = L7.load_role_ckpt(ag, args.verify_from, 'verify', 'ver', args.seed, N)
        load_s = time.time() - t0
        cue = [int(t) for t in ag.ids(L7.VERIFY_CUE)]
        yn = (int(ag.ids(L7.YES)[0]), int(ag.ids(L7.NO)[0]))
        log(f'model: {ag.name} layers {ag.n_layers}; B0 {b0}; tsend {ts["sha256"][:12]} recv {rc["sha256"][:12]} verify {vf["sha256"][:12]}; window {args.k_win}; pointer layer {args.ptr_layer}')
        res = {'val': {}, 'fresh': {}}
        P = BP.PtrPrompter(ag, N, args.max_ctx_tokens, args.k_ev, args.sel_layer, args.ptr_layer, args.k_win, use_none=False)
        C = dict(args=args, ag=ag, P=P, log=log, N=N, device=device, deadline=deadline, soft_stop=None)
        for name, exs in (('val', val), ('fresh', fresh)):
            with Extended(extras[name]) as ext:
                out, recs = L7.eval_belief(C, exs, cue, yn, f'{name}/{key}')
            M.jdump(dict(records=recs, base_n=ext.base_n, fused=ext.fused, eval=out), os.path.join(args.out, f'preds_{name}_mv_k{args.k_win}.raw.json'))
            out['doc_ctx'] = P.doc_ctx
            out['none_rate'] = P.n_none / max(1, P.n_win)
            out['mv'] = annotate(recs, ext, extras[name], N, args.k_win, args.k_ev)
            if out['mv']['ver_sum'] is not None and abs(out['mv']['ver_sum'] - out['em_variants']['ver_sum']) > 1e-9:
                raise RuntimeError('the recomputed ver_sum differs from the evaluation')
            if args.ref:
                try:
                    out['mv']['ref'] = compare_ref(recs, args.ref.replace('{split}', name))
                except Exception as e:                                        # noqa: BLE001  (reported, never fatal: the comparison is not used)
                    out['mv']['ref'] = dict(error=f'{type(e).__name__}: {e}')
            res[name][key] = out
            m = out['mv']
            log(f'{name.upper()} {key}: ver_sum {m["ver_sum"]:.2f} (base union {m["ver_sum_base"]:.2f}) | union any {m["ext_any"]:.2f} (base {m["base_any"]:.2f}) size {m["ext_size"]:.2f} (base {m["base_size"]:.2f}) '
                f'| picks an extra candidate {m["pick_extra"]["rate"]:.2f} % | rescuable {m["rescuable"]} | ref {m.get("ref")} | {out["timing"]}')
            M.jdump(recs, os.path.join(args.out, f'preds_{name}_mv_k{args.k_win}.json'))
            P.span_cache.clear()
    except M.Deadline as e:
        M.jdump(dict(incomplete=True, reason=str(e), utc=M.utc()), os.path.join(args.out, 'INCOMPLETE.json'))
        log(f'L8 MV INCOMPLETE: {e}')
        return 3
    summary = dict(job='mv', n_agents=N, seed=args.seed, batch_name=BATCH, prereg=PREREG, complete=True, b0=b0, tsend=ts, recv=rc, verify=vf, model=ag.name, host=platform.node(), host_tag=args.host_tag,
                   views=[dict(name=n, path=p, field=f) for n, p, f in views], view_files=files, val=res['val'], fresh=res['fresh'], timings=dict(load_s=load_s, total_s=time.time() - t_start))
    if device.type == 'cuda':
        summary['timings']['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30
    import transformers
    summary.update(config=dict(vars(args), device=str(device), torch=torch.__version__, transformers=transformers.__version__, gpu=(torch.cuda.get_device_name(device) if device.type == 'cuda' else None)),
                   scripts_sha=M.scripts_sha(SCRIPTS), utc_end=M.utc(), pid=os.getpid())
    M.jdump(summary, sp)
    v, f = res['val'][key]['mv'], res['fresh'][key]['mv']
    log(f'l8_mv done: MV-N{N}-s{args.seed} VAL ver_sum {v["ver_sum"]:.2f} (base {v["ver_sum_base"]:.2f}, union {v["ext_any"]:.2f}) fresh {f["ver_sum"]:.2f} (base {f["ver_sum_base"]:.2f}, union {f["ext_any"]:.2f}); total {time.time() - t_start:.0f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
