#!/usr/bin/env python
"""L8 (D8-98 appendix 3): B-PTR, the D8-97 belief pipeline with the round-1 windows chosen by the ONSET POINTER. Nothing is trained.

D8-97's belief arm: round 1, every agent reads from every other agent a 32-token window of its documents (chosen by the B0 adapter's
question-region attention) and answers greedily with the reader LoRA `recv`; round 2, the verifier LoRA `verify` scores every candidate
under every agent's round-1 prompt and the scores are summed. Here the only change is the window: the k tokens with the largest attention
mass of the answer-onset position of the text sender's prompt (LoRA `tsend`, l8_ptr.pointer_windows, source `ptr`). The reader and the
verifier are the D8-97 checkpoints, the prompt format is unchanged, the document budget is D8-97's.

configs: ptr/<k> (pointer window of k tokens) | ptrn/<k> (the same, but an agent whose onset decision is " (none)" sends an empty window)
         | b0/32 (the D8-97 windows: a reproduction check)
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
import l1_model as M  # noqa: E402
import l7_nagents as L7  # noqa: E402
import l8_ptr as PT  # noqa: E402

BATCH = 'L8'
PREREG = 'D8-98'
SCRIPTS = ('l8_bptr.py', 'l8_ptr.py', 'l7_nagents.py', 'l7_data.py', 'l1_model.py', 'l1_data.py')


class PtrPrompter(L7.Prompter):
    """l7_nagents.Prompter whose windows are the onset-pointer windows (token ids of the sender's own documents)"""

    def __init__(self, ag, n_agents, max_ctx, k_ev, sel_layer, ptr_layer, k_win, use_none):
        super().__init__(ag, n_agents, max_ctx, k_ev, sel_layer)
        self.ptr_layer, self.k_win, self.use_none = int(ptr_layer), int(k_win), bool(use_none)
        self.n_none = 0
        self.n_win = 0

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
        if need:
            wins, nones, _info = PT.pointer_windows(self.ag, [batch[b] for b in need], i, 'ptr', self.ptr_layer, self.k_win, self.max_ctx)
            for q, b in enumerate(need):
                ids = [] if (self.use_none and nones[q]) else [int(t) for t in wins[q]]
                self.n_none += int(bool(nones[q]))
                self.n_win += 1
                out[b] = ids
                if batch[b].get('id') is not None:
                    self.span_cache[(tag, i, batch[b]['id'])] = ids
        return out


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n-agents', type=int)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--val')
    ap.add_argument('--fresh')
    ap.add_argument('--out')
    ap.add_argument('--b0-from', default=None)
    ap.add_argument('--tsend-from', default=None)
    ap.add_argument('--recv-from', default=None)
    ap.add_argument('--verify-from', default=None)
    ap.add_argument('--configs', default='ptr/64,ptr/32')
    ap.add_argument('--ptr-layer', type=int, default=20)
    ap.add_argument('--sel-layer', type=int, default=18)
    ap.add_argument('--k-ev', type=int, default=L7.K_EV, help='sets the document budget (D8-97: 32)')
    ap.add_argument('--eval-batch', type=int, default=16)
    ap.add_argument('--gen-batch', type=int, default=16)
    ap.add_argument('--score-batch', type=int, default=32)
    ap.add_argument('--max-new-tokens', type=int, default=M.ANSWER_MAX_NEW)
    ap.add_argument('--max-ctx-tokens', type=int, default=900)
    ap.add_argument('--limit-eval', type=int, default=0)
    ap.add_argument('--deadline-epoch', type=float, default=0.0)
    ap.add_argument('--train-stop-epoch', type=float, default=0.0)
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
    for k in ('n_agents', 'seed', 'val', 'fresh', 'out', 'tsend_from', 'recv_from', 'verify_from'):
        if getattr(args, k) is None:
            raise SystemExit(f'--{k.replace("_", "-")} is required')
    if not args.tiny and not args.b0_from:
        raise SystemExit('--b0-from is required outside --tiny')
    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    sp = os.path.join(args.out, 'summary.json')
    if os.path.exists(sp):
        raise SystemExit(f'{sp} exists (never overwrite)')
    if args.min_free_mb and shutil.disk_usage(args.out).free // 2 ** 20 < args.min_free_mb:
        raise SystemExit(f'less than {args.min_free_mb} MB free under {args.out}')
    log = M.Log(os.path.join(args.out, 'log.txt'))
    log(f'l8_bptr start pid {os.getpid()} host {platform.node()} tag {args.host_tag} N {args.n_agents} seed {args.seed} out {args.out}')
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
    configs = []
    for c in args.configs.split(','):
        src, k = c.strip().split('/')
        if src not in ('ptr', 'ptrn', 'b0'):
            raise SystemExit(f'--configs: unknown source {src}')
        configs.append((src, int(k)))
    tiny = M.tiny_models(val + fresh + [L7.TINY_WORDS], args.seed) if args.tiny else None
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
        res = {'val': {}, 'fresh': {}}
        for src, k in configs:
            key = f'{src}/k{k}'
            if src == 'b0':
                P = L7.Prompter(ag, N, args.max_ctx_tokens, k, args.sel_layer)
                P.doc_ctx = L7.Prompter(ag, N, args.max_ctx_tokens, args.k_ev, args.sel_layer).doc_ctx
            else:
                P = PtrPrompter(ag, N, args.max_ctx_tokens, args.k_ev, args.sel_layer, args.ptr_layer, k, use_none=(src == 'ptrn'))
            C = dict(args=args, ag=ag, P=P, log=log, N=N, device=device, deadline=deadline, soft_stop=None)
            for name, exs in (('val', val), ('fresh', fresh)):
                out, recs = L7.eval_belief(C, exs, cue, yn, f'{name}/{key}')
                out['doc_ctx'] = P.doc_ctx
                if src != 'b0':
                    out['none_rate'] = P.n_none / max(1, P.n_win)
                res[name][key] = out
                v = out['em_variants']
                log(f'{name.upper()} {key}: ver_sum {v["ver_sum"]:.2f} select_p {v["select_p"]:.2f} vote {v["vote"]:.2f} | round-1 agents {[round(x, 1) for x in out["round1"]["em_agent"]]} either {out["round1"]["either_correct"]:.2f} '
                    f'| union {out["union"]["any_correct"]:.2f} size {out["union"]["size_mean"]:.2f} | {out["timing"]}')
                if args.keep_preds:
                    M.jdump(recs, os.path.join(args.out, f'preds_{name}_{src}_k{k}.json'))
                P.span_cache.clear()
    except M.Deadline as e:
        M.jdump(dict(incomplete=True, reason=str(e), utc=M.utc()), os.path.join(args.out, 'INCOMPLETE.json'))
        log(f'L8 B-PTR INCOMPLETE: {e}')
        return 3
    summary = dict(job='bptr', n_agents=N, seed=args.seed, batch_name=BATCH, prereg=PREREG, complete=True, b0=b0, tsend=ts, recv=rc, verify=vf, model=ag.name, host=platform.node(), host_tag=args.host_tag,
                   val=res['val'], fresh=res['fresh'], timings=dict(load_s=load_s, total_s=time.time() - t_start))
    if device.type == 'cuda':
        summary['timings']['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30
    import transformers
    summary.update(config=dict(vars(args), device=str(device), torch=torch.__version__, transformers=transformers.__version__, gpu=(torch.cuda.get_device_name(device) if device.type == 'cuda' else None)),
                   scripts_sha=M.scripts_sha(SCRIPTS), utc_end=M.utc(), pid=os.getpid())
    M.jdump(summary, sp)
    head = ' | '.join(f'{k} {v["em"]:.2f}' for k, v in res['val'].items())
    log(f'l8_bptr done: BPTR-N{N}-s{args.seed} VAL ver_sum {head}; total {time.time() - t_start:.0f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
