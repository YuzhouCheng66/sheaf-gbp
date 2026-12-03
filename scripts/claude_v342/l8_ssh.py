#!/usr/bin/env python
"""L8 (D8-98 appendix 31): SSH, a supporting-sentence scoring head on the onset attention of the sender. Only the head is trained.

One forward pass of the sender (adapter `tsend`, the sender prompt: the pass of l8_ptr.pointer_windows, no decoding step) gives, for every
sentence s of the shard, the attention mass m[l, h](s) from the onset position to the tokens of s at every layer l and head h (the first
SINK_SKIP document positions zeroed). x(s) = [log(m[l, h](s) + EPS)] + [log p(" (none)") at the onset, log(tokens of s)]. A head gives
p(s is a supporting sentence). The agent sends the sentences with p >= theta (at most MAX_SENT, document order, written like the oracle
window of l8_ceil, cut at WIN_CAP tokens) and nothing when no sentence passes: the gate and the choice of sentences are one decision.

jobs
  ext  : features of every (question, agent, sentence) of --heads -> feats.npz, meta.json. Also tau of the calibrated gate of l8_bsp (the
         first --select-n rows of --train), which only the zero-training rules of the readout use.
  fit  : CPU, no model. The head on the first --fit-n questions; theta and all readouts on the last --dev-n -> head.npz, fit.json
  eval : the belief pipeline (l7_nagents.eval_belief unchanged; the D8-97 `recv`, `verify`, `tsend`) with the windows above, config `ssh`.
         First the features of the dev questions are recomputed on this machine and the exact-set rate is compared with fit.json
         (the head was fitted on features of another GPU): a difference above --dev-tol points stops the run (exit 4).
"""
import hashlib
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
import l8_bsp as BS  # noqa: E402
import l8_ceil as CE  # noqa: E402
import l8_ptr as PT  # noqa: E402

BATCH = 'L8'
PREREG = 'D8-98'
SCRIPTS = ('l8_ssh.py', 'l8_bsp.py', 'l8_ceil.py', 'l8_bptr.py', 'l8_ptr.py', 'l7_nagents.py', 'l7_data.py', 'l1_model.py', 'l1_data.py')
JOBS = ('ext', 'fit', 'eval')
EPS = 1e-4          # added to an attention mass before the logarithm
MAX_SENT = 3        # sentences sent at most
WIN_CAP = BS.WIN_CAP
N_EXTRA = 2         # log p(none), log(tokens)
MLP_HIDDEN = 64
MLP_MARGIN = 0.02   # the mlp is used only when its dev average precision exceeds the linear head's by this much
GATE_MARGIN = 10.0  # points of exact-set rate over the zero-training rule that the GPU evaluation needs
FORMS = ('titled', 'untitled', 'fallback', 'none')
RULES = ('ssh', 'top2', 'top2g', 'top1')


# ================================================================ pure helpers
def span_paragraphs(ag, ex_fit, j, spans):
    """the paragraph of every span of l8_ptr.sentence_spans: the last paragraph whose title line ends at or before the first token of the
    span (token counts of text prefixes, the boundaries sentence_spans uses) -> [paragraph index], -1 when the title lines cannot be
    followed. ex_fit is the example whose text is in the prompt (its paragraphs keep their titles when they are shortened)."""
    doc_t, _ = L7.doc_parts(ex_fit, j)
    ends, cur = [], 0
    for title, _s in ex_fit['shards'][j]:
        head = f'Title: {title}\n'
        ct = doc_t.find(head, cur)
        if ct < 0:
            return [-1] * len(spans)
        cur = ct + len(head)
        ends.append(len(ag.ids(doc_t[:cur].rstrip(' '))))
    out = []
    for lo, _hi, _t in spans:
        p = -1
        for k, e in enumerate(ends):
            if e <= lo:
                p = k
        out.append(p)
    return out


def sentence_labels(ex, i, spans, para, shortened=False):
    """which spans are supporting sentences of the gold paragraph of shard i -> (labels, number of supporting sentences of the shard,
    complete). complete: every supporting sentence is one span (only then can a set of spans equal the supporting set). A sentence that
    the shortening of the prompt cut counts when it is the beginning (at least half) of a supporting sentence."""
    sup = [str(s) for s in ex['sup'][i] if str(s).strip()]
    gt = [g['title'] for g in CE.gold_info(ex) if g['shard'] == i]
    if not gt:
        return [False] * len(spans), len(sup), not sup
    gp = [p[0] for p in ex['shards'][i]].index(gt[0])
    lab, used = [], set()
    for (_lo, _hi, text), p in zip(spans, para):
        hit = None
        if p == gp:
            for k, s in enumerate(sup):
                if k in used:
                    continue
                t, st = str(text).strip(), s.strip()
                if text == s or (shortened and t and st.startswith(t) and 2 * len(t) >= len(st)):
                    hit = k
                    break
        if hit is not None:
            used.add(hit)
        lab.append(hit is not None)
    return lab, len(sup), len(used) == len(sup)


def build_x(mass, none_logp, ntok):
    """mass [n, L * H] raw attention masses, none_logp scalar or [n], ntok [n] -> features [n, L * H + N_EXTRA] (float64)"""
    mass = np.asarray(mass, dtype=np.float64)
    n = mass.shape[0]
    nl = np.broadcast_to(np.asarray(none_logp, dtype=np.float64), (n,))
    nt = np.log(np.maximum(1.0, np.asarray(ntok, dtype=np.float64)))
    return np.concatenate([np.log(mass + EPS), nl[:, None], nt[:, None]], 1)


def head_prob(head, X):
    """p(supporting sentence) of the rows of X under a head dict (kind lin: mu, sd, w, b; kind mlp: mu, sd, W1, b1, w2, b2)"""
    X = np.asarray(X, dtype=np.float64)
    if X.shape[0] == 0:
        return np.zeros(0)
    z = (X - head['mu']) / head['sd']
    if str(head['kind']) == 'lin':
        u = z @ head['w'] + float(head['b'])
    elif str(head['kind']) == 'mlp':
        u = np.maximum(0.0, z @ head['W1'] + head['b1']) @ head['w2'] + float(head['b2'])
    else:
        raise ValueError(str(head['kind']))
    return 1.0 / (1.0 + np.exp(-np.clip(u, -60.0, 60.0)))


def choose(p, theta, max_sent=MAX_SENT):
    """the sentences that are sent: p >= theta, at most max_sent (the largest p, ties to the earlier sentence), in document order"""
    idx = [r for r in range(len(p)) if p[r] >= theta]
    if len(idx) > max_sent:
        idx = sorted(idx, key=lambda r: (-float(p[r]), r))[:max_sent]
    return sorted(idx)


def top_m(score, m):
    """the m sentences with the largest score (ties to the earlier sentence), in document order: the rule of l8_ptr.pointer_windows"""
    return sorted(sorted(range(len(score)), key=lambda r: (-float(score[r]), r))[:m])


def fit_theta(p, y):
    """the threshold theta (one of the values of p) that maximises the sentence-level F1 of (p >= theta); ties -> the LARGEST theta
    -> (theta, f1). With no positive: +inf (nothing is sent)."""
    p, y = np.asarray(p, dtype=np.float64), np.asarray(y, dtype=bool)
    if len(p) == 0 or not y.any():
        return float('inf'), 0.0
    order = np.argsort(-p, kind='mergesort')
    ps, tp = p[order], np.cumsum(y[order])
    k = np.arange(1, len(p) + 1)
    f1 = 2.0 * tp / (k + int(y.sum()))
    cand = np.flatnonzero(np.r_[ps[1:] != ps[:-1], True])                    # the last row of every group of equal p
    best = cand[np.flatnonzero(f1[cand] >= f1[cand].max() - 1e-12)[0]]
    return float(ps[best]), float(f1[best])


def avg_precision(p, y):
    """average precision of score p against labels y (rows with equal scores enter together); None without a positive"""
    p, y = np.asarray(p, dtype=np.float64), np.asarray(y, dtype=bool)
    if not y.any():
        return None
    order = np.argsort(-p, kind='mergesort')
    ps, ys = p[order], y[order]
    tp, k = np.cumsum(ys), np.arange(1, len(p) + 1)
    last = np.flatnonzero(np.r_[ps[1:] != ps[:-1], True])
    prec, rec = tp[last] / k[last], tp[last] / float(ys.sum())
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def layer_score(mass, layer, n_heads):
    """the score of the zero-training pointer: the mass at one layer, averaged over heads"""
    mass = np.asarray(mass, dtype=np.float64)
    return mass[:, layer * n_heads:(layer + 1) * n_heads].mean(1)


def rule_choice(slot, rule, head=None, theta=None, layer=None, n_heads=None, tau=None):
    """the sentences one rule sends from a slot with spans -> sorted indices"""
    if rule == 'ssh':
        return choose(head_prob(head, build_x(slot['mass'], slot['none_logp'], slot['ntok'])), theta)
    sc = layer_score(slot['mass'], layer, n_heads)
    if rule == 'top1':
        return top_m(sc, 1)
    if rule == 'top2':
        return top_m(sc, 2)
    if rule == 'top2g':
        return [] if slot['none_logp'] > tau else top_m(sc, 2)
    raise ValueError(rule)


def rule_readout(slots, chosen):
    """slots: dicts(ok, informed, complete, label); chosen: the indices sent per slot (None for a slot without spans, which counts as
    not exact) -> exact-set rates (the sent set equals the supporting set; for a shard without a gold paragraph: nothing is sent),
    sentence-level precision / recall / F1, how much is sent"""
    pct = lambda xs: (100.0 * float(np.mean(xs))) if len(xs) else None       # noqa: E731
    ex_all, ex_inf, ex_un, n_sent, sil_inf, sil_un = [], [], [], [], [], []
    tp = fp = fn = 0
    for s, c in zip(slots, chosen):
        pos = [r for r, v in enumerate(s['label']) if v] if s['ok'] else []
        e = bool(s['ok'] and c is not None and s['complete'] and list(c) == pos)
        ex_all.append(e)
        (ex_inf if s['informed'] else ex_un).append(e)
        if s['ok'] and c is not None:
            tp += len(set(c) & set(pos))
            fp += len(set(c) - set(pos))
            fn += len(set(pos) - set(c))
            n_sent.append(len(c))
            (sil_inf if s['informed'] else sil_un).append(len(c) == 0)
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    return dict(n=len(slots), no_spans=sum(1 for s in slots if not s['ok']), incomplete=sum(1 for s in slots if s['ok'] and not s['complete']),
                exact_all=pct(ex_all), exact_informed=pct(ex_inf), exact_uninformed=pct(ex_un), informed_slots=len(ex_inf),
                precision=prec, recall=rec, f1=(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None),
                sent_mean=float(np.mean(n_sent)) if n_sent else None, silent_given_informed=pct(sil_inf), silent_given_uninformed=pct(sil_un),
                n_sent_hist={str(k): int(sum(1 for x in n_sent if x == k)) for k in range(0, MAX_SENT + 1)})


def pack(slots, ids):
    """slots (in order; slot['q'] indexes ids) -> the arrays of feats.npz"""
    ok = [s for s in slots if s['ok']]
    return dict(mass=(np.concatenate([s['mass'] for s in ok], 0).astype(np.float32) if ok else np.zeros((0, 0), np.float32)),
                ntok=np.asarray([t for s in ok for t in s['ntok']], dtype=np.int32),
                label=np.asarray([v for s in ok for v in s['label']], dtype=bool),
                para=np.asarray([v for s in ok for v in s['para']], dtype=np.int16),
                slot_n=np.asarray([(len(s['ntok']) if s['ok'] else 0) for s in slots], dtype=np.int32),
                slot_q=np.asarray([s['q'] for s in slots], dtype=np.int32), slot_agent=np.asarray([s['agent'] for s in slots], dtype=np.int16),
                slot_ok=np.asarray([s['ok'] for s in slots], dtype=bool), slot_informed=np.asarray([s['informed'] for s in slots], dtype=bool),
                slot_complete=np.asarray([s['complete'] for s in slots], dtype=bool), slot_shortened=np.asarray([s['shortened'] for s in slots], dtype=bool),
                slot_none_logp=np.asarray([s['none_logp'] for s in slots], dtype=np.float64), slot_argmax_none=np.asarray([s['argmax_none'] for s in slots], dtype=bool),
                slot_n_sup=np.asarray([s['n_sup'] for s in slots], dtype=np.int16), n_questions=np.asarray(len(ids), dtype=np.int64))


def unpack(z):
    """the arrays of feats.npz -> slots"""
    out, at = [], 0
    for k in range(len(z['slot_n'])):
        n = int(z['slot_n'][k])
        out.append(dict(q=int(z['slot_q'][k]), agent=int(z['slot_agent'][k]), ok=bool(z['slot_ok'][k]), informed=bool(z['slot_informed'][k]), complete=bool(z['slot_complete'][k]),
                        shortened=bool(z['slot_shortened'][k]), none_logp=float(z['slot_none_logp'][k]), argmax_none=bool(z['slot_argmax_none'][k]), n_sup=int(z['slot_n_sup'][k]),
                        mass=z['mass'][at:at + n], ntok=[int(t) for t in z['ntok'][at:at + n]], label=[bool(v) for v in z['label'][at:at + n]], para=[int(v) for v in z['para'][at:at + n]]))
        at += n
    if at != len(z['ntok']):
        raise ValueError('feats.npz: the slot sizes do not add up to the number of sentences')
    return out


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def ids_sha(ids):
    return hashlib.sha256('\n'.join(str(i) for i in ids).encode('utf-8')).hexdigest()


def split_rows(n, fit_n, dev_n):
    """the first fit_n questions fit the head, the last dev_n are the dev questions -> (fit range, dev range)"""
    if fit_n < 1 or dev_n < 1 or fit_n + dev_n > n:
        raise SystemExit(f'--fit-n {fit_n} + --dev-n {dev_n} do not fit {n} questions')
    return range(0, fit_n), range(n - dev_n, n)


def check_rows(name, rows, N):
    if len({ex['id'] for ex in rows}) != len(rows):
        raise SystemExit(f'{name}: repeated question ids')
    for ex in rows:
        if len(ex.get('shards', [])) != N or ex.get('gold_shards') is None:
            raise SystemExit(f'{name}: {ex.get("id")} is not a {N}-agent row with gold_shards')
        BS.holders(ex)                                                       # a malformed row stops the run before the model is loaded


# ================================================================ features
@torch.no_grad()
def sent_features(ag, batch, j, max_ctx, sub_batch=L7.ATTN_SUB_BATCH):
    """one sender pass per example of agent j -> one dict per example: ids (the prompt), nb, n_doc, shortened, spans ([(lo, hi, raw text)]
    relative to the first document token, or None), para, mass (float32 [sentences, L * H], index l * H + h), ntok, none_logp,
    argmax_none, n_layers, n_heads. Leaves the agent on `tsend`."""
    ag.use('tsend')
    ag.eval()
    nb = 1 if ag.bos is not None else 0
    items = []
    for ex in batch:
        ids, n_doc, tr, ex_fit = PT.fit_with_doc_ex(ag, ex, j, lambda e, j=j: L7.sender_parts(e, j), max_ctx)
        sp = PT.sentence_spans(ag, ex_fit, j, n_doc, orig=(ex if tr else None))
        items.append(dict(ids=ids, nb=nb, n_doc=int(n_doc), shortened=bool(tr), spans=(sp if sp else None), para=(span_paragraphs(ag, ex_fit, j, sp) if sp else []),
                          mass=None, ntok=([int(b_ - a_) for a_, b_, _t in sp] if sp else [])))
    none_id = ag.ids(PT.NONE_TEXT)[0]
    for lo_b in range(0, len(batch), sub_batch):
        sub = [it['ids'] for it in items[lo_b:lo_b + sub_batch]]
        A = ag.assemble([(p, [], []) for p in sub], None, 'right', embeds=False)
        out = ag.decoder(input_ids=A['ids'], attention_mask=A['mask'], output_attentions=True, use_cache=False)
        h = out.last_hidden_state
        for bb in range(len(sub)):
            it = items[lo_b + bb]
            s = int(A['start'][bb])
            last = s + len(sub[bb]) - 1
            lo, hi = s + nb, s + nb + it['n_doc']
            lg = ag.lm_head(h[bb, last][None]).float()
            it['argmax_none'] = bool(int(lg.argmax(-1)) == none_id)
            it['none_logp'] = float(torch.log_softmax(lg[0], -1)[none_id])
            it['n_layers'], it['n_heads'] = len(out.attentions), int(out.attentions[0].shape[1])
            if hi <= lo:
                it['spans'], it['para'], it['ntok'] = None, [], []
            if not it['spans']:
                continue
            rows = torch.stack([a[bb, :, last, lo:hi].float() for a in out.attentions])       # [L, H, document tokens]: the onset row
            rows[..., :min(L7.SINK_SKIP, rows.shape[-1])] = 0.0
            m = torch.stack([rows[..., a_:b_].sum(-1) for a_, b_, _t in it['spans']])          # [sentences, L, H]
            it['mass'] = m.reshape(len(it['spans']), -1).cpu().numpy().astype(np.float32)
        del out, h
    return items


def extract(C, rows, label):
    """the slots (question, agent) of rows with features and labels, in the order batch, agent, question"""
    a, ag, N = C['args'], C['ag'], C['N']
    slots, dims = [], None
    for bi, idx in enumerate(M.chunks(list(range(len(rows))), a.gen_batch)):
        M.check_deadline(C['deadline'], f'features {label} batch {bi}')
        b_ex = [rows[q] for q in idx]
        for j in range(N):
            items = sent_features(ag, b_ex, j, C['max_ctx'])
            for b, q in enumerate(idx):
                it, ex = items[b], b_ex[b]
                dims = (it['n_layers'], it['n_heads'])
                ok = bool(it['spans'])
                lab, n_sup, complete = sentence_labels(ex, j, it['spans'] or [], it['para'], it['shortened'])
                slots.append(dict(q=q, agent=j, ok=ok, informed=bool(j in BS.holders(ex)), complete=bool(ok and complete), shortened=it['shortened'], none_logp=it['none_logp'],
                                  argmax_none=it['argmax_none'], n_sup=n_sup, mass=it['mass'], ntok=it['ntok'], label=lab, para=it['para']))
    return slots, dims


# ================================================================ the head
def fit_lin(X, y, l2=1.0, max_iter=500):
    """L2 logistic regression on standardised features: mean cross-entropy + l2 / (2 n) |w|^2 (the bias is free); deterministic (L-BFGS)"""
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    mu, sd = X.mean(0), np.maximum(X.std(0), 1e-6)
    Z, Y = torch.from_numpy((X - mu) / sd), torch.from_numpy(y)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, tolerance_grad=1e-9, tolerance_change=1e-12, history_size=20, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, Y) + (l2 / (2.0 * len(Y))) * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return dict(kind='lin', mu=mu, sd=sd, w=w.detach().numpy().copy(), b=float(b.detach()), train_loss=float(closure().detach()))


def fit_mlp(X, y, seed, epochs=20, batch=2048, lr=1e-3, wd=1e-4):
    """one hidden layer of MLP_HIDDEN units; Adam, a fixed number of epochs, a seeded order (no selection on the dev questions)"""
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    mu, sd = X.mean(0), np.maximum(X.std(0), 1e-6)
    g = torch.Generator().manual_seed(int(seed))
    Z, Y = torch.from_numpy(((X - mu) / sd).astype(np.float32)), torch.from_numpy(y.astype(np.float32))
    W1 = (torch.randn(X.shape[1], MLP_HIDDEN, generator=g) / np.sqrt(X.shape[1])).requires_grad_(True)
    b1 = torch.zeros(MLP_HIDDEN, requires_grad=True)
    w2 = (torch.randn(MLP_HIDDEN, generator=g) / np.sqrt(MLP_HIDDEN)).requires_grad_(True)
    b2 = torch.zeros((), requires_grad=True)
    opt = torch.optim.Adam([W1, b1, w2, b2], lr=lr, weight_decay=wd)
    loss = None
    for _ep in range(int(epochs)):
        perm = torch.randperm(len(Y), generator=g)
        for k in range(0, len(Y), batch):
            ii = perm[k:k + batch]
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(torch.relu(Z[ii] @ W1 + b1) @ w2 + b2, Y[ii])
            loss.backward()
            opt.step()
    f = lambda t: t.detach().numpy().astype(np.float64)                      # noqa: E731
    return dict(kind='mlp', mu=mu, sd=sd, W1=f(W1), b1=f(b1), w2=f(w2), b2=float(b2.detach()), train_loss=(None if loss is None else float(loss.detach())))


def save_head(path, head, theta, n_layers, n_heads):
    arrs = {k: np.asarray(v) for k, v in head.items() if k not in ('kind', 'train_loss')}
    np.savez(path, kind=np.asarray(str(head['kind'])), theta=np.asarray(float(theta)), n_layers=np.asarray(int(n_layers)), n_heads=np.asarray(int(n_heads)), **arrs)


def load_head(path):
    z = load_npz(path)
    head = {k: v for k, v in z.items() if k not in ('theta', 'n_layers', 'n_heads')}
    head['kind'] = str(head['kind'])
    return head, float(z['theta']), int(z['n_layers']), int(z['n_heads'])


def pick_kind(ap_lin, ap_mlp):
    """the linear head unless the dev average precision of the mlp exceeds it by MLP_MARGIN"""
    return 'mlp' if ap_lin is not None and ap_mlp is not None and ap_mlp >= ap_lin + MLP_MARGIN else 'lin'


def stack_xy(slots):
    ok = [s for s in slots if s['ok']]
    X = np.concatenate([build_x(s['mass'], s['none_logp'], s['ntok']) for s in ok], 0)
    y = np.asarray([v for s in ok for v in s['label']], dtype=bool)
    return X, y


def all_rules(slots, head, theta, layer, n_heads, tau):
    out = {}
    for rule in RULES:
        out[rule] = rule_readout(slots, [(rule_choice(s, rule, head=head, theta=theta, layer=layer, n_heads=n_heads, tau=tau) if s['ok'] else None) for s in slots])
    return out


# ================================================================ the prompter of the evaluation
class SshPrompter(L7.Prompter):
    """l7_nagents.Prompter whose windows are the sentences the head passes (token ids; [] when none passes)"""

    def __init__(self, ag, n_agents, max_ctx, k_ev, sel_layer, ptr_layer, head, theta):
        super().__init__(ag, n_agents, max_ctx, k_ev, sel_layer)
        self.ptr_layer, self.head, self.theta = int(ptr_layer), head, float(theta)
        self.reset()

    def reset(self):
        self.slots = {}                                                      # (tag, example id, agent) -> what was sent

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
        items = sent_features(self.ag, [batch[b] for b in need], i, self.max_ctx)
        for q, b in enumerate(need):
            ex, it = batch[b], items[q]
            informed = i in BS.holders(ex)
            picks, chosen, p_max, n_pass = None, [], None, 0
            lab, n_sup, complete = sentence_labels(ex, i, it['spans'] or [], it['para'], it['shortened'])
            if it['spans']:
                p = head_prob(self.head, build_x(it['mass'], it['none_logp'], it['ntok']))
                p_max, n_pass = float(p.max()), int((p >= self.theta).sum())
                chosen = choose(p, self.theta)
                if not chosen:
                    form, ids = 'none', []
                elif all(it['para'][r] >= 0 for r in chosen):
                    form = 'titled'
                    picks = [(it['para'][r], it['spans'][r][2]) for r in chosen]
                    ids = [int(t) for t in self.ag.ids(BS.titled(ex, i, picks))]
                else:
                    form = 'untitled'
                    ids = [int(t) for r in chosen for t in it['ids'][it['nb'] + it['spans'][r][0]:it['nb'] + it['spans'][r][1]]]
            else:                                                            # the sentences cannot be located: B-PTR's contiguous window, never gated
                wins, _n, _info = PT.pointer_windows(self.ag, [ex], i, 'ptr', self.ptr_layer, BS.K_WIN, self.max_ctx)
                form, ids = 'fallback', [int(t) for t in wins[0]]
            capped = len(ids) > WIN_CAP
            ids = ids[:WIN_CAP]
            text = self.ag.tok.decode(ids, skip_special_tokens=True)
            whole, start = BS.sup_hits(ex, i, text, picks if (form == 'titled' and not capped) else None) if informed else ([], [])
            pos = [r for r, v in enumerate(lab) if v]
            exact = bool(it['spans']) and complete and not capped and chosen == pos
            self.slots[(tag, ex.get('id'), i)] = dict(informed=bool(informed), silent=not ids, form=form, capped=bool(capped), shortened=bool(it['shortened']), n_tok=len(ids),
                                                      n_sent=len(chosen), n_pass=n_pass, p_max=p_max, none_logp=it['none_logp'], argmax_none=it['argmax_none'],
                                                      sup_n=len(whole), sup_hit=int(sum(whole)), sup_start=int(sum(start)), exact=bool(exact), text=text)
            out[b] = ids
            if ex.get('id') is not None:
                self.span_cache[(tag, i, ex['id'])] = ids
        return out

    def window_stats(self, tag, examples):
        rows = [(ex, i, self.slots[(tag, ex['id'], i)]) for ex in examples for i in range(self.N)]
        inf = [s for _e, _i, s in rows if s['informed']]
        un = [s for _e, _i, s in rows if not s['informed']]
        sent = [s for _e, _i, s in rows if not s['silent']]
        pct = lambda xs: (100.0 * float(np.mean(xs))) if len(xs) else None   # noqa: E731
        deliv = []
        for ex in examples:
            ok = True
            for i in BS.holders(ex):
                s = self.slots[(tag, ex['id'], i)]
                ok = ok and (not s['silent']) and s['sup_n'] > 0 and s['sup_hit'] == s['sup_n']
            deliv.append(ok)
        return dict(n=len(rows), empty_rate=float(np.mean([s['silent'] for _e, _i, s in rows])) if rows else None,
                    silent_given_informed=pct([s['silent'] for s in inf]), silent_given_uninformed=pct([s['silent'] for s in un]),
                    tokens_mean_nonempty=float(np.mean([s['n_tok'] for s in sent])) if sent else None,
                    forms={f: sum(1 for _e, _i, s in rows if s['form'] == f) for f in FORMS}, capped_sent=sum(1 for s in sent if s['capped']),
                    shortened=sum(1 for _e, _i, s in rows if s['shortened']), over_max=sum(1 for _e, _i, s in rows if s['n_pass'] > MAX_SENT),
                    n_sent_hist_informed={str(k): sum(1 for s in inf if s['n_sent'] == k) for k in range(0, MAX_SENT + 1)},
                    n_sent_hist_uninformed={str(k): sum(1 for s in un if s['n_sent'] == k) for k in range(0, MAX_SENT + 1)},
                    exact_all=pct([s['exact'] for _e, _i, s in rows]), exact_informed=pct([s['exact'] for s in inf]), exact_uninformed=pct([s['exact'] for s in un]),
                    informed_slots=len(inf), informed_any_sup_sent=pct([s['sup_hit'] > 0 for s in inf]),
                    informed_all_sup_sent=pct([s['sup_n'] > 0 and s['sup_hit'] == s['sup_n'] for s in inf]),
                    informed_all_sup_start_sent=pct([s['sup_n'] > 0 and s['sup_start'] == s['sup_n'] for s in inf]), questions_all_sup_sent=pct(deliv))


# ================================================================ CLI
def build_parser():
    ap = BP.build_parser()
    ap.description = __doc__
    ap.set_defaults(configs='ssh', ptr_layer=16)
    ap.add_argument('--job', choices=JOBS)
    ap.add_argument('--heads', default=None, help='the rows that train the head (never seen by an adapter)')
    ap.add_argument('--train', default=None, help='training rows of the adapters; the first --select-n fit tau of the calibrated gate (ext)')
    ap.add_argument('--select-n', type=int, default=150)
    ap.add_argument('--fit-n', type=int, default=3400)
    ap.add_argument('--dev-n', type=int, default=600)
    ap.add_argument('--limit-heads', type=int, default=0)
    ap.add_argument('--feats', default=None, help='the directory of the ext job (fit)')
    ap.add_argument('--head', default=None, help='the directory of the fit job (eval)')
    ap.add_argument('--splits', default='val,fresh')
    ap.add_argument('--l2', type=float, default=1.0)
    ap.add_argument('--mlp-epochs', type=int, default=20)
    ap.add_argument('--dev-tol', type=float, default=1.0)
    return ap


def open_out(args):
    os.makedirs(args.out, exist_ok=True)
    sp = os.path.join(args.out, 'summary.json')
    if os.path.exists(sp):
        raise SystemExit(f'{sp} exists (never overwrite)')
    if args.min_free_mb and shutil.disk_usage(args.out).free // 2 ** 20 < args.min_free_mb:
        raise SystemExit(f'less than {args.min_free_mb} MB free under {args.out}')
    return sp, M.Log(os.path.join(args.out, 'log.txt'))


def need(args, keys):
    for k in keys:
        if getattr(args, k) is None:
            raise SystemExit(f'--{k.replace("_", "-")} is required by --job {args.job}')


def tiny_models(args, groups):
    return M.tiny_models([ex for g in groups for ex in g] + [L7.TINY_WORDS], args.seed) if args.tiny else None


def read_opt(path):
    return M.DATA.read_jsonl(path) if path else []


def env_info(args, device, t_start, load_s=None):
    import transformers
    t = dict(total_s=time.time() - t_start)
    if load_s is not None:
        t['load_s'] = load_s
    if device is not None and device.type == 'cuda':
        t['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30
    return dict(timings=t, config=dict(vars(args), device=str(device), torch=torch.__version__, transformers=transformers.__version__,
                                       gpu=(torch.cuda.get_device_name(device) if device is not None and device.type == 'cuda' else None)),
                scripts_sha=M.scripts_sha(SCRIPTS), utc_end=M.utc(), pid=os.getpid(), host=platform.node(), host_tag=args.host_tag)


def main_ext(args):
    need(args, ('n_agents', 'seed', 'heads', 'train', 'out', 'tsend_from'))
    if not args.tiny and not args.b0_from:
        raise SystemExit('--b0-from is required outside --tiny')
    t_start = time.time()
    sp, log = open_out(args)
    log(f'l8_ssh ext start pid {os.getpid()} host {platform.node()} tag {args.host_tag} N {args.n_agents} seed {args.seed} out {args.out}')
    if M.DATA_IS_FALLBACK and not (args.tiny or args.allow_fallback_data):
        raise SystemExit('l1_data.py not importable: a formal run needs it')
    M.seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    N = int(args.n_agents)
    rows_all = M.DATA.read_jsonl(args.heads)
    n_file = len(rows_all)
    rows = rows_all[:args.limit_heads] if args.limit_heads else rows_all
    tr_all = M.DATA.read_jsonl(args.train)
    train = tr_all[:max(1, args.select_n)]
    check_rows('heads', rows, N)
    check_rows('train', train, N)
    if {ex['id'] for ex in rows} & {ex['id'] for ex in tr_all}:
        raise SystemExit('--heads shares question ids with --train')
    files = dict(heads=dict(path=os.path.abspath(args.heads), sha256=M.file_sha256(args.heads), n=n_file, used=len(rows)),
                 train=dict(path=os.path.abspath(args.train), sha256=M.file_sha256(args.train), n=len(tr_all), used=len(train), first_id=train[0].get('id'), last_id=train[-1].get('id')))
    tiny = tiny_models(args, [rows_all, tr_all, read_opt(args.val), read_opt(args.fresh)])
    deadline = args.deadline_epoch or None
    try:
        t0 = time.time()
        ag, b0 = L7.build_agent(args, tiny, device)
        ts = L7.load_role_ckpt(ag, args.tsend_from, 'tsend', 'tsend', args.seed, N)
        load_s = time.time() - t0
        P0 = L7.Prompter(ag, N, args.max_ctx_tokens, args.k_ev, args.sel_layer)
        C = dict(args=args, ag=ag, P=P0, log=log, N=N, device=device, deadline=deadline, soft_stop=None, max_ctx=P0.max_ctx)
        sc, un, ar = PT.gate_scores(C, train, args.ptr_layer, 'select')
        tau, acc = PT.fit_gate(sc, un)
        gate_fit = dict(tau=PT.jnum(tau), accuracy=acc, n_slots=len(sc), n_questions=len(train), layer=args.ptr_layer, stats=PT.gate_stats(sc, un, ar, [x is not None and x > tau for x in sc], tau))
        log(f'gate: tau {tau:.4f} accuracy {acc:.3f} on {len(sc)} sender slots of {len(train)} training questions')
        t0 = time.time()
        slots, dims = extract(C, rows, 'heads')
        ext_s = time.time() - t0
    except M.Deadline as e:
        M.jdump(dict(incomplete=True, reason=str(e), utc=M.utc()), os.path.join(args.out, 'INCOMPLETE.json'))
        log(f'L8 SSH ext INCOMPLETE: {e}')
        return 3
    ids = [ex['id'] for ex in rows]
    fp = os.path.join(args.out, 'feats.npz')
    np.savez(fp, **pack(slots, ids))
    st = dict(slots=len(slots), no_spans=sum(1 for s in slots if not s['ok']), incomplete=sum(1 for s in slots if s['ok'] and not s['complete']), shortened=sum(1 for s in slots if s['shortened']),
              sentences=int(sum(len(s['ntok']) for s in slots if s['ok'])), positives=int(sum(sum(s['label']) for s in slots if s['ok'])), informed=sum(1 for s in slots if s['informed']),
              unassigned=int(sum(sum(1 for p in s['para'] if p < 0) for s in slots if s['ok'])))
    summary = dict(job='ssh-ext', n_agents=N, seed=args.seed, batch_name=BATCH, prereg=PREREG, complete=True, b0=b0, tsend=ts, model=ag.name, data=files, gate_fit=gate_fit, n_layers=dims[0], n_heads=dims[1],
                   ptr_layer=args.ptr_layer, ids=ids, ids_sha=ids_sha(ids), feats=dict(path=os.path.abspath(fp), sha256=M.file_sha256(fp)), stats=st, consts=dict(eps=EPS, sink_skip=L7.SINK_SKIP))
    summary.update(env_info(args, device, t_start, load_s))
    summary['timings']['extract_s'] = ext_s
    M.jdump(summary, sp)
    log(f'l8_ssh ext done: SSHX-N{N}-s{args.seed} {st} layers {dims[0]} heads {dims[1]}; extraction {ext_s:.0f} s; total {time.time() - t_start:.0f} s')
    return 0


def main_fit(args):
    need(args, ('seed', 'feats', 'out'))
    t_start = time.time()
    sp, log = open_out(args)
    meta = json.load(open(os.path.join(args.feats, 'summary.json')))
    if meta.get('job') != 'ssh-ext' or not meta.get('complete') or int(meta['seed']) != int(args.seed):
        raise SystemExit(f'{args.feats}: not the complete ext run of seed {args.seed}')
    fp = os.path.join(args.feats, 'feats.npz')
    if M.file_sha256(fp) != meta['feats']['sha256']:
        raise SystemExit(f'{fp}: sha256 differs from its summary')
    M.seed_all(args.seed)
    z = load_npz(fp)
    slots = unpack(z)
    n_q, L, H = len(meta['ids']), int(meta['n_layers']), int(meta['n_heads'])
    if int(z['n_questions']) != n_q or z['mass'].shape[1] != L * H:
        raise SystemExit('feats.npz does not match its summary')
    fit_r, dev_r = split_rows(n_q, args.fit_n, args.dev_n)
    fit_s = [s for s in slots if s['q'] in fit_r]
    dev_s = [s for s in slots if s['q'] in dev_r]
    Xf, yf = stack_xy(fit_s)
    Xd, yd = stack_xy(dev_s)
    log(f'l8_ssh fit start seed {args.seed}: fit {len(fit_r)} questions {len(fit_s)} slots {len(yf)} sentences {int(yf.sum())} positive; dev {len(dev_r)} questions {len(dev_s)} slots {len(yd)} sentences {int(yd.sum())} positive; features {Xf.shape[1]}')
    heads, ap = {}, {}
    t0 = time.time()
    heads['lin'] = fit_lin(Xf, yf, l2=args.l2)
    lin_s = time.time() - t0
    t0 = time.time()
    heads['mlp'] = fit_mlp(Xf, yf, args.seed, epochs=args.mlp_epochs)
    mlp_s = time.time() - t0
    for k in ('lin', 'mlp'):
        ap[k] = dict(dev=avg_precision(head_prob(heads[k], Xd), yd), fit=avg_precision(head_prob(heads[k], Xf), yf), train_loss=heads[k]['train_loss'])
    kind = pick_kind(ap['lin']['dev'], ap['mlp']['dev'])
    head = heads[kind]
    theta, f1 = fit_theta(head_prob(head, Xd), yd)
    tau = float(meta['gate_fit']['tau'])
    layer = int(meta['ptr_layer'])
    dev = all_rules(dev_s, head, theta, layer, H, tau)
    fit_ro = all_rules(fit_s, head, theta, layer, H, tau)
    other = 'mlp' if kind == 'lin' else 'lin'
    th_o, f1_o = fit_theta(head_prob(heads[other], Xd), yd)
    dev_other = rule_readout(dev_s, [(rule_choice(s, 'ssh', head=heads[other], theta=th_o) if s['ok'] else None) for s in dev_s])
    Md = np.concatenate([s['mass'] for s in dev_s if s['ok']], 0)
    layer_ap = [avg_precision(layer_score(Md, l_, H), yd) for l_ in range(L)]         # the zero-training pointer score of every layer (diagnostic)
    margin = dev['ssh']['exact_all'] - dev['top2g']['exact_all']
    hp = os.path.join(args.out, 'head.npz')
    save_head(hp, head, theta, L, H)
    summary = dict(job='ssh-fit', seed=args.seed, batch_name=BATCH, prereg=PREREG, complete=True, feats=dict(path=os.path.abspath(fp), sha256=meta['feats']['sha256']), ext_host=meta.get('host'), ext_gpu=meta['config'].get('gpu'),
                   n_layers=L, n_heads=H, ptr_layer=layer, tau=PT.jnum(tau), fit_n=len(fit_r), dev_n=len(dev_r), fit_ids_sha=ids_sha([meta['ids'][q] for q in fit_r]), dev_ids_sha=ids_sha([meta['ids'][q] for q in dev_r]),
                   sentences=dict(fit=len(yf), fit_positive=int(yf.sum()), dev=len(yd), dev_positive=int(yd.sum())), ap=ap, kind=kind, theta=PT.jnum(theta), theta_f1=f1, dev=dev, fit=fit_ro,
                   other_head=dict(kind=other, theta=PT.jnum(th_o), theta_f1=f1_o, dev=dev_other), layer_ap_dev=layer_ap, margin_exact_over_top2g=margin, launch_gate=bool(margin >= GATE_MARGIN),
                   head=dict(path=os.path.abspath(hp), sha256=M.file_sha256(hp)), consts=dict(eps=EPS, max_sent=MAX_SENT, win_cap=WIN_CAP, l2=args.l2, mlp_hidden=MLP_HIDDEN, mlp_epochs=args.mlp_epochs, mlp_margin=MLP_MARGIN, gate_margin=GATE_MARGIN))
    summary.update(env_info(args, None, t_start))
    summary['timings'].update(lin_s=lin_s, mlp_s=mlp_s)
    M.jdump(summary, sp)
    log(f'l8_ssh fit done: seed {args.seed} head {kind} AP dev lin {ap["lin"]["dev"]} mlp {ap["mlp"]["dev"]} theta {theta:.4f} F1 {f1:.4f} | dev exact-set ' + ' '.join(f'{r} {dev[r]["exact_all"]:.2f}' for r in RULES)
        + f' | margin over top2g {margin:.2f} launch gate {margin >= GATE_MARGIN}; total {time.time() - t_start:.0f} s')
    return 0


def main_eval(args):
    need(args, ('n_agents', 'seed', 'val', 'fresh', 'out', 'tsend_from', 'recv_from', 'verify_from', 'head', 'heads'))
    if not args.tiny and not args.b0_from:
        raise SystemExit('--b0-from is required outside --tiny')
    names = [s.strip() for s in args.splits.split(',') if s.strip()]
    if not names or any(s not in ('val', 'fresh') for s in names) or len(set(names)) != len(names):
        raise SystemExit('--splits: val, fresh or both')
    t_start = time.time()
    sp, log = open_out(args)
    log(f'l8_ssh eval start pid {os.getpid()} host {platform.node()} tag {args.host_tag} N {args.n_agents} seed {args.seed} splits {names} out {args.out}')
    if M.DATA_IS_FALLBACK and not (args.tiny or args.allow_fallback_data):
        raise SystemExit('l1_data.py not importable: a formal run needs it')
    fit = json.load(open(os.path.join(args.head, 'summary.json')))
    hp = os.path.join(args.head, 'head.npz')
    if fit.get('job') != 'ssh-fit' or not fit.get('complete') or int(fit['seed']) != int(args.seed) or M.file_sha256(hp) != fit['head']['sha256']:
        raise SystemExit(f'{args.head}: not the complete fit of seed {args.seed}, or head.npz changed')
    head, theta, L, H = load_head(hp)
    M.seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    N = int(args.n_agents)
    data = dict(val=M.DATA.read_jsonl(args.val), fresh=M.DATA.read_jsonl(args.fresh))
    files = {k: dict(path=os.path.abspath(p_), sha256=M.file_sha256(p_), n=len(data[k])) for k, p_ in (('val', args.val), ('fresh', args.fresh))}
    hrows_all = M.DATA.read_jsonl(args.heads)
    files['heads'] = dict(path=os.path.abspath(args.heads), sha256=M.file_sha256(args.heads), n=len(hrows_all))
    hrows = hrows_all[:args.limit_heads] if args.limit_heads else hrows_all
    data_all = dict(data)
    _fit_r, dev_r = split_rows(len(hrows), int(fit['fit_n']), int(fit['dev_n']))
    dev_rows = [hrows[q] for q in dev_r]
    if ids_sha([ex['id'] for ex in dev_rows]) != fit['dev_ids_sha']:
        raise SystemExit('--heads: the dev questions are not the dev questions of the fit')
    if args.limit_eval:
        data = {k: v[:args.limit_eval] for k, v in data.items()}
    for name, exs in list(data.items()) + [('heads-dev', dev_rows)]:
        check_rows(name, exs, N)
    if {ex['id'] for ex in hrows} & ({ex['id'] for ex in data['val']} | {ex['id'] for ex in data['fresh']}):
        raise SystemExit('--heads shares question ids with VAL or fresh')
    splits = [(s, data[s]) for s in names]
    tiny = tiny_models(args, [hrows_all, read_opt(args.train), data_all['val'], data_all['fresh']])    # the vocabulary of the ext job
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
        log(f'model: {ag.name} layers {ag.n_layers}; B0 {b0}; tsend {ts["sha256"][:12]} recv {rc["sha256"][:12]} verify {vf["sha256"][:12]}; head {fit["kind"]} {fit["head"]["sha256"][:12]} theta {theta:.4f}')
        P = SshPrompter(ag, N, args.max_ctx_tokens, args.k_ev, args.sel_layer, args.ptr_layer, head, theta)
        C = dict(args=args, ag=ag, P=P, log=log, N=N, device=device, deadline=deadline, soft_stop=None, max_ctx=P.max_ctx)
        # the head was fitted on features of another machine: the dev questions again, here
        t0 = time.time()
        dslots, dims = extract(C, dev_rows, 'dev')
        if tuple(dims) != (L, H):
            raise SystemExit(f'the model has {dims} layers and heads, the head was fitted on {(L, H)}')
        here = rule_readout(dslots, [(rule_choice(s, 'ssh', head=head, theta=theta) if s['ok'] else None) for s in dslots])
        diff = here['exact_all'] - fit['dev']['ssh']['exact_all']
        dev_check = dict(exact_here=here['exact_all'], exact_fit=fit['dev']['ssh']['exact_all'], diff=diff, tol=args.dev_tol, ok=bool(abs(diff) <= args.dev_tol), readout=here, seconds=time.time() - t0,
                         fit_gpu=fit.get('ext_gpu'), gpu=(torch.cuda.get_device_name(device) if device.type == 'cuda' else None))
        log(f'dev check: exact-set here {here["exact_all"]:.2f} fit {fit["dev"]["ssh"]["exact_all"]:.2f} diff {diff:+.2f} (tolerance {args.dev_tol}) -> {"ok" if dev_check["ok"] else "STOP"}')
        if not dev_check['ok']:
            M.jdump(dict(dev_check=dev_check, utc=M.utc()), os.path.join(args.out, 'DEVCHECK_FAILED.json'))
            return 4
        res = {s: {} for s in names}
        for name, exs in splits:
            P.reset()
            tag = f'{name}/ssh'
            out, recs = L7.eval_belief(C, exs, cue, yn, tag)
            out['doc_ctx'] = P.doc_ctx
            out['windows'] = P.window_stats(tag, exs)
            res[name]['ssh'] = out
            v = out['em_variants']
            log(f'{name.upper()} ssh: ver_sum {v["ver_sum"]:.2f} select_p {v["select_p"]:.2f} vote {v["vote"]:.2f} | round-1 agents {[round(x, 1) for x in out["round1"]["em_agent"]]} either {out["round1"]["either_correct"]:.2f} '
                f'| union {out["union"]["any_correct"]:.2f} size {out["union"]["size_mean"]:.2f} | windows {out["windows"]} | {out["timing"]}')
            types = {ex['id']: ex.get('type') for ex in exs}
            for r in recs:
                r['sent'] = [P.slots[(tag, r['id'], i)] for i in range(N)]
                r['type'] = types[r['id']]
            M.jdump(recs, os.path.join(args.out, f'preds_{name}_ssh.json'))
            M.jdump(dict(partial=True, job='ssh', seed=args.seed, results=res, utc=M.utc()), os.path.join(args.out, 'partial.json'))
            P.span_cache.clear()
    except M.Deadline as e:
        M.jdump(dict(incomplete=True, reason=str(e), utc=M.utc()), os.path.join(args.out, 'INCOMPLETE.json'))
        log(f'L8 SSH INCOMPLETE: {e}')
        return 3
    summary = dict(job='ssh', n_agents=N, seed=args.seed, batch_name=BATCH, prereg=PREREG, complete=True, b0=b0, tsend=ts, recv=rc, verify=vf, model=ag.name, configs=['ssh'], splits=names, data=files,
                   head=dict(path=os.path.abspath(hp), sha256=fit['head']['sha256'], kind=fit['kind'], theta=PT.jnum(theta), fit_summary_sha256=M.file_sha256(os.path.join(args.head, 'summary.json'))),
                   dev_check=dev_check, consts=dict(max_sent=MAX_SENT, win_cap=WIN_CAP, k_win=BS.K_WIN, eps=EPS))
    for s in names:
        summary[s] = res[s]
    summary.update(env_info(args, device, t_start, load_s))
    M.jdump(summary, sp)
    head_line = ' | '.join(f'{s} ssh {res[s]["ssh"]["em"]:.2f}' for s in names)
    log(f'l8_ssh done: SSH-N{N}-s{args.seed} ver_sum {head_line}; total {time.time() - t_start:.0f} s')
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.job is None:
        raise SystemExit('--job is required')
    return dict(ext=main_ext, fit=main_fit, eval=main_eval)[args.job](args)


if __name__ == '__main__':
    sys.exit(main())
