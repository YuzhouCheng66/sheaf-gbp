#!/usr/bin/env python
"""L8 (D8-98 appendix 24): CEIL, the evidence-ceiling diagnostics. Nothing is trained.

job read: the centralized same-base reader (L1 arm B4: one model, the prompt of l1_data.full_prompt, the checkpoint --reader-from)
          answers every question once per condition; the only variable is the document set of the prompt:
            all     : the 10 paragraphs (the reader's training condition; reproduces the saved B4q run)
            gold2   : the two gold paragraphs
            gold2d2 : the two gold paragraphs + the first two distractors of the context
            sup     : the two gold paragraphs cut down to their title and supporting sentences
            ans1    : the one gold paragraph that holds the answer (questions without an answer owner are left out)
          Every condition keeps the paragraph order of `all_paragraphs`.
job orw : B-PTR (l7_nagents.eval_belief unchanged, the D8-97 reader `recv` and verifier `verify`) whose round-1 windows are ORACLE
          windows built from the gold annotation:
            tsup : an agent that holds a gold paragraph sends " Title: <title>\n<its supporting sentences>", the others an empty window
            gold : the same agents send the whole gold paragraph (title + all sentences)
          An upper bound of what a pointer could carry, not a deployable arm.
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

BATCH = 'L8'
PREREG = 'D8-98'
SCRIPTS = ('l8_ceil.py', 'l8_bptr.py', 'l8_ptr.py', 'l7_nagents.py', 'l7_data.py', 'l1_model.py', 'l1_data.py')
READ_CONDS = ('all', 'gold2', 'gold2d2', 'sup', 'ans1')
ORW_KINDS = ('tsup', 'gold')


# ================================================================ the gold annotation of a row
def gold_info(ex):
    """the two gold paragraphs in context order: [dict(title, index into all_paragraphs, sup = its supporting sentences, shard = the agent
    that holds it)]. splits_l7 rows carry gold_shards (aligned with gold_title; sup is per shard); splits_l1 rows have two shards and
    gold_title[k] / sup[k] belong to shard k."""
    titles = [p[0] for p in ex['all_paragraphs']]
    gt = list(ex['gold_title'])
    if len(gt) != 2 or gt[0] == gt[1] or any(titles.count(t) != 1 for t in gt):
        raise ValueError(f'{ex.get("id")}: gold titles {gt} are not two distinct paragraphs of the context')
    gs = ex.get('gold_shards')
    shards = [int(g) for g in gs] if gs is not None else [0, 1]
    if len(shards) != 2 or shards[0] == shards[1]:
        raise ValueError(f'{ex.get("id")}: gold shards {shards}')
    out = []
    for t, sh in zip(gt, shards):
        if not 0 <= sh < len(ex['shards']) or t not in [p[0] for p in ex['shards'][sh]]:
            raise ValueError(f'{ex.get("id")}: the gold paragraph {t!r} is not in shard {sh}')
        out.append(dict(title=t, index=titles.index(t), sup=[str(s) for s in ex['sup'][sh]], shard=sh))
    return sorted(out, key=lambda g: g['index'])


def owner_of(ex):
    """the shard that holds the answer, or None"""
    o = ex.get('answer_owner')
    try:
        if o is None or o == 'none' or int(o) < 0:
            return None
        return int(o)
    except (TypeError, ValueError):
        return None


def read_paragraphs(ex, cond):
    """the document set of one `read` condition (context order), or None when the condition does not apply to this question"""
    paras = [[t, list(s)] for t, s in ex['all_paragraphs']]
    if cond == 'all':
        return paras
    g = gold_info(ex)
    gi = [x['index'] for x in g]
    if cond == 'gold2':
        return [paras[i] for i in gi]
    if cond == 'gold2d2':
        d = [i for i in range(len(paras)) if i not in gi][:2]
        return [paras[i] for i in sorted(gi + d)]
    if cond == 'sup':
        return [[x['title'], list(x['sup'])] for x in g]
    if cond == 'ans1':
        o = owner_of(ex)
        if o is None:
            return None
        m = [x for x in g if x['shard'] == o]
        if len(m) != 1:
            raise ValueError(f'{ex.get("id")}: the answer owner {o} holds no gold paragraph')
        return [paras[m[0]['index']]]
    raise ValueError(cond)


def oracle_text(ex, i, kind):
    """the oracle window of agent i: '' unless it holds a gold paragraph"""
    if ex.get('gold_shards') is None:
        raise ValueError(f'{ex.get("id")}: oracle windows need N-agent rows (gold_shards)')
    m = [g for g in gold_info(ex) if g['shard'] == i]
    if not m:
        return ''
    g = m[0]
    if kind == 'tsup':
        sents = g['sup']
    elif kind == 'gold':
        sents = [str(s) for s in ex['all_paragraphs'][g['index']][1]]
    else:
        raise ValueError(kind)
    return f" Title: {g['title']}\n{' '.join(sents)}"


class OraclePrompter(L7.Prompter):
    """l7_nagents.Prompter whose windows are the oracle windows (token ids of the oracle text; [] for an agent without a gold paragraph)"""

    def __init__(self, ag, n_agents, max_ctx, k_ev, sel_layer, kind):
        super().__init__(ag, n_agents, max_ctx, k_ev, sel_layer)
        if kind not in ORW_KINDS:
            raise ValueError(kind)
        self.kind = kind
        self.n_win = self.n_empty = self.n_tok = 0

    def windows(self, batch, i, tag=''):
        out = []
        for ex in batch:
            key = (tag, i, ex.get('id'))
            if ex.get('id') is not None and key in self.span_cache:
                out.append(self.span_cache[key])
                continue
            ids = [int(t) for t in self.ag.ids(oracle_text(ex, i, self.kind))]
            self.n_win += 1
            self.n_empty += int(not ids)
            self.n_tok += len(ids)
            if ex.get('id') is not None:
                self.span_cache[key] = ids
            out.append(ids)
        return out


# ================================================================ job read
def load_reader(pair, path, name, seed, expect=None):
    """the LoRA of the B4 checkpoint `path` (l1_train: state = {model name: {parameter: tensor}}) -> the pair; every LoRA tensor must be there"""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(ck, dict) or ck.get('arm') != 'B4' or int(ck.get('seed', -1)) != int(seed):
        raise SystemExit(f'{path}: not the B4 checkpoint of seed {seed}: arm {ck.get("arm") if isinstance(ck, dict) else None} seed {ck.get("seed") if isinstance(ck, dict) else None}')
    cfg = ck.get('config') or {}
    for k, v in (expect or {}).items():
        if k in cfg and cfg[k] is not None and cfg[k] != v:
            raise SystemExit(f'{path}: trained with {k} = {cfg[k]}, this run uses {v}')
    st = ck['state']
    if isinstance(st.get(name), dict):
        st = st[name]
    elif any(isinstance(v, dict) for v in st.values()):
        raise SystemExit(f'{path}: no state of the model {name} (has {sorted(st)})')
    own = sorted(n for n, _ in pair.named_parameters() if 'lora_' in n)
    have = sorted(k for k in st if 'lora_' in k)
    if not own or own != have:
        raise SystemExit(f'{path}: the checkpoint holds {len(have)} LoRA tensors, the model has {len(own)}; e.g. {sorted(set(own) ^ set(have))[:3]}')
    M.load_trainable_state(pair, {k: st[k] for k in own}, strict=True)
    return dict(path=os.path.abspath(path), sha256=M.file_sha256(path), arm=ck.get('arm'), seed=ck.get('seed'), models=ck.get('models'), n_tensors=len(own))


def job_read(args, log, device, splits, tiny, deadline):
    conds = [c.strip() for c in args.conds.split(',') if c.strip()]
    if not conds or any(c not in READ_CONDS for c in conds) or len(set(conds)) != len(conds) or conds[0] != 'all':
        raise SystemExit(f'--conds must start with all and hold distinct names of {READ_CONDS}')
    name = M.TINY_NAMES[0] if tiny is not None else M.MODELS['hetero'][0]
    t0 = time.time()
    pair = M.build_pair('B4', 'hetero', device, model=name, hf_cache=args.hf_cache, tiny=tiny, grad_ckpt=False, max_ctx=args.read_ctx_tokens,
                        layer_frac=args.layer_frac, lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout)
    reader = None
    if args.reader_from:
        reader = load_reader(pair, os.path.join(args.reader_from, 'trainable.pt'), name, args.seed,
                             expect=dict(lora_r=args.lora_r, lora_alpha=args.lora_alpha, layer_frac=args.layer_frac, max_ctx_tokens=args.read_ctx_tokens, max_new_tokens=args.max_new_tokens))
    elif tiny is None:
        raise SystemExit('--reader-from is required outside --tiny')
    load_s = time.time() - t0
    ag = pair.agents[0]
    log(f'model: {ag.name} layers {ag.n_layers}; reader {reader}; conditions {conds}; context {args.read_ctx_tokens}')
    res = {}
    for sp, exs in splits:
        res[sp] = {}
        base = None
        for cond in conds:
            rows, n_sup_empty, n_par, n_tok = [], 0, [], []
            for ex in exs:
                paras = read_paragraphs(ex, cond)
                if paras is None:
                    continue
                n_sup_empty += sum(1 for _t, s in paras if not s)
                n_par.append(len(paras))
                row = dict(ex, all_paragraphs=paras)
                n_tok.append(len(ag.ids(M.DATA.full_prompt(row))))
                rows.append(row)
            t1 = time.time()
            out = M.eval_plain(pair, rows, args.eval_batch, args.max_new_tokens, deadline, keep_preds=True, log=None)
            recs = out.pop('records')
            if [r['id'] for r in recs] != [r['id'] for r in rows]:
                raise RuntimeError(f'{sp}/{cond}: the records are not one per question in order')
            em = {r['id']: float(r['em']) for r in recs}
            if cond == 'all':
                base = em
            same = [base[i] for i in em]
            out.update(n_questions=len(rows), n_left_out=len(exs) - len(rows), paragraphs_mean=float(np.mean(n_par)) if n_par else None, prompt_tokens_mean=float(np.mean(n_tok)) if n_tok else None,
                       empty_paragraphs=n_sup_empty, em_all_same_questions=100.0 * float(np.mean(same)) if same else None, seconds=time.time() - t1)
            out['d_vs_all'] = (out['em'] - out['em_all_same_questions']) if rows else None
            res[sp][cond] = out
            M.jdump([dict(id=r['id'], pred=r['pred'], gold=r['gold'], em=r['em'], f1=r['f1'], type=r['type'], owner=r['owner'], prompt_tokens=n_tok[k]) for k, r in enumerate(recs)],
                    os.path.join(args.out, f'preds_{sp}_read_{cond}.json'))
            M.jdump(dict(partial=True, job='ceil_read', seed=args.seed, results=res, utc=M.utc()), os.path.join(args.out, 'partial.json'))     # S1: nothing finished is lost
            log(f'{sp.upper()} read/{cond}: EM {out["em"]:.2f} F1 {out["f1"]:.2f} on {len(rows)} questions (all on the same questions {out["em_all_same_questions"]:.2f}, difference {out["d_vs_all"]:+.2f}) | '
                f'paragraphs {out["paragraphs_mean"]:.2f} prompt tokens {out["prompt_tokens_mean"]:.0f} | by type {out["em_by_type"]} | truncation {out["truncation"]} | {out["seconds"]:.0f} s')
    return dict(reader=reader, model=ag.name, conds=conds, results=res, load_s=load_s)


# ================================================================ job orw
def job_orw(args, log, device, splits, tiny, deadline):
    kinds = [k.strip() for k in args.kinds.split(',') if k.strip()]
    if not kinds or any(k not in ORW_KINDS for k in kinds) or len(set(kinds)) != len(kinds):
        raise SystemExit(f'--kinds must hold distinct names of {ORW_KINDS}')
    N = int(args.n_agents)
    for sp, exs in splits:
        bad = [ex.get('id') for ex in exs if len(ex.get('shards', [])) != N or ex.get('gold_shards') is None]
        if bad:
            raise SystemExit(f'{sp}: {len(bad)} examples are not {N}-agent rows with gold_shards, e.g. {bad[:3]}')
    t0 = time.time()
    ag, b0 = L7.build_agent(args, tiny, device)
    rc = L7.load_role_ckpt(ag, args.recv_from, 'recv', 'recv', args.seed, N)
    vf = L7.load_role_ckpt(ag, args.verify_from, 'verify', 'ver', args.seed, N)
    load_s = time.time() - t0
    cue = [int(t) for t in ag.ids(L7.VERIFY_CUE)]
    yn = (int(ag.ids(L7.YES)[0]), int(ag.ids(L7.NO)[0]))
    log(f'model: {ag.name} layers {ag.n_layers}; B0 {b0}; recv {rc["sha256"][:12]} verify {vf["sha256"][:12]}; oracle windows {kinds}')
    res = {sp: {} for sp, _ in splits}
    for kind in kinds:
        key = f'orw/{kind}'
        P = OraclePrompter(ag, N, args.max_ctx_tokens, args.k_ev, args.sel_layer, kind)
        C = dict(args=args, ag=ag, P=P, log=log, N=N, device=device, deadline=deadline, soft_stop=None)
        for sp, exs in splits:
            P.n_win = P.n_empty = P.n_tok = 0
            out, recs = L7.eval_belief(C, exs, cue, yn, f'{sp}/{key}')
            out['doc_ctx'] = P.doc_ctx
            out['windows'] = dict(n=P.n_win, empty_rate=P.n_empty / max(1, P.n_win), tokens_mean_nonempty=P.n_tok / max(1, P.n_win - P.n_empty))
            res[sp][key] = out
            v = out['em_variants']
            log(f'{sp.upper()} {key}: ver_sum {v["ver_sum"]:.2f} select_p {v["select_p"]:.2f} vote {v["vote"]:.2f} | round-1 agents {[round(x, 1) for x in out["round1"]["em_agent"]]} either {out["round1"]["either_correct"]:.2f} '
                f'| union {out["union"]["any_correct"]:.2f} size {out["union"]["size_mean"]:.2f} | windows {out["windows"]} | {out["timing"]}')
            M.jdump(recs, os.path.join(args.out, f'preds_{sp}_orw_{kind}.json'))
            M.jdump(dict(partial=True, job='ceil_orw', seed=args.seed, results=res, utc=M.utc()), os.path.join(args.out, 'partial.json'))
            P.span_cache.clear()
    return dict(b0=b0, recv=rc, verify=vf, model=ag.name, kinds=kinds, results=res, load_s=load_s)


# ================================================================ CLI
def build_parser():
    ap = BP.build_parser()
    ap.description = __doc__
    ap.add_argument('--job', choices=('read', 'orw'))
    ap.add_argument('--reader-from', default=None, help='read: the B4 run dir of this seed (runs/l1/B4q-hetero-s<seed>)')
    ap.add_argument('--conds', default=','.join(READ_CONDS))
    ap.add_argument('--kinds', default=','.join(ORW_KINDS))
    ap.add_argument('--read-ctx-tokens', type=int, default=2048, help='read: the context of the L1 B4 runs')
    ap.add_argument('--splits', default='val,fresh')
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    need = ('job', 'seed', 'val', 'fresh', 'out') + (('n_agents', 'recv_from', 'verify_from') if args.job == 'orw' else ())
    for k in need:
        if getattr(args, k) is None:
            raise SystemExit(f'--{k.replace("_", "-")} is required')
    if args.job == 'orw' and not args.tiny and not args.b0_from:
        raise SystemExit('--b0-from is required outside --tiny')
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
    log(f'l8_ceil start pid {os.getpid()} host {platform.node()} tag {args.host_tag} job {args.job} seed {args.seed} out {args.out}')
    if M.DATA_IS_FALLBACK and not (args.tiny or args.allow_fallback_data):
        raise SystemExit('l1_data.py not importable: a formal run needs it')
    M.seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = dict(val=M.DATA.read_jsonl(args.val), fresh=M.DATA.read_jsonl(args.fresh))
    files = {k: dict(path=os.path.abspath(p_), sha256=M.file_sha256(p_), n=len(data[k])) for k, p_ in (('val', args.val), ('fresh', args.fresh))}
    if args.limit_eval:
        data = {k: v[:args.limit_eval] for k, v in data.items()}
    for name, exs in data.items():
        if len({ex['id'] for ex in exs}) != len(exs):
            raise SystemExit(f'{name}: repeated question ids')
        for ex in exs:
            gold_info(ex)                                                    # a malformed row stops the run before the model is loaded
    splits = [(s, data[s]) for s in names]
    tiny = M.tiny_models(data['val'] + data['fresh'] + [L7.TINY_WORDS], args.seed) if args.tiny else None
    deadline = args.deadline_epoch or None
    try:
        res = job_read(args, log, device, splits, tiny, deadline) if args.job == 'read' else job_orw(args, log, device, splits, tiny, deadline)
    except M.Deadline as e:
        M.jdump(dict(incomplete=True, reason=str(e), utc=M.utc()), os.path.join(args.out, 'INCOMPLETE.json'))
        log(f'L8 CEIL INCOMPLETE: {e}')
        return 3
    results = res.pop('results')
    load_s = res.pop('load_s')
    summary = dict(job=f'ceil_{args.job}', n_agents=args.n_agents, seed=args.seed, batch_name=BATCH, prereg=PREREG, complete=True, host=platform.node(), host_tag=args.host_tag, splits=names, data=files, **res)
    for s in names:
        summary[s] = results[s]
    summary['timings'] = dict(load_s=load_s, total_s=time.time() - t_start)
    if device.type == 'cuda':
        summary['timings']['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30
    import transformers
    summary.update(config=dict(vars(args), device=str(device), torch=torch.__version__, transformers=transformers.__version__, gpu=(torch.cuda.get_device_name(device) if device.type == 'cuda' else None)),
                   scripts_sha=M.scripts_sha(SCRIPTS), utc_end=M.utc(), pid=os.getpid())
    M.jdump(summary, sp)
    if args.job == 'read':
        head = ' | '.join(f'{s} ' + ' '.join(f'{c} {results[s][c]["em"]:.2f}' for c in res['conds']) for s in names)
    else:
        head = ' | '.join(f'{s} ' + ' '.join(f'{k} {results[s]["orw/" + k]["em"]:.2f}' for k in res['kinds']) for s in names)
    log(f'l8_ceil done: CEIL-{args.job}-s{args.seed} {head}; total {time.time() - t_start:.0f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
