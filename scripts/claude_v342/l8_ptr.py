#!/usr/bin/env python
"""L8 (D8-98 appendix 1): the ONSET POINTER, a zero-training, zero-decode-step text sender.

The D8-97 text sender (LoRA `tsend`) was trained to write the supporting sentence of its shard after the prompt
"... Question: q\\nFacts my partner needs:". Hypothesis: at the answer-onset position of that prompt (the last prompt token, about to emit
the first token of the message) the model has already decided WHICH sentence it will copy, and its attention at that position points at it.
So: read (a) the first-token decision at the onset (" (none)" or not) and (b) the attention of the onset position over the sender's own
document tokens; send the k-token window with the largest attention mass as a text message; the D8-97 text receiver (LoRA `trecv`) reads
it. Nothing is trained and the sender spends no decoding step.

Sources of the window (the single variable):
  ptr    : tsend adapter, sender prompt, attention of the LAST prompt token only
  ptrq   : tsend adapter, sender prompt, attention averaged over the question + cue tokens (the old way of reading attention)
  b0win  : B0 adapter, answering layout, question-region attention (exactly the D8-97 window selection), decoded as text
  gen    : the real generated messages of the text sender (the D8-97 text arm, recomputed here as the reference)
The layer of the attention is chosen on the first --select-n training questions (EM through trecv) and then applied to VAL / fresh.

PTR2 (D8-98 appendix 7): three more sources that use the attention row and the layer of `ptr` (the single variables are the gate and the
shape of the window):
  ptra/k  : ptr without the " (none)" gate (the window is always sent)
  ptrs/m  : the SENTENCE pointer: the m sentences of the own shard with the largest attention mass, in document order, as text (the format
            of the gold message), cut to --budget tokens; gated like ptr. In a shortened prompt the sentence that the shortening cut
            counts as a sentence. Examples whose sentences cannot be located fall back to a contiguous window of 32 * m tokens (counted).
  ptrsa/m : ptrs without the gate
  ptrg/k, ptrsg/m (D8-98 appendix 8): ptr / ptrs with a CALIBRATED gate. The gate of ptr fires when " (none)" is the most likely first
            token of the message; here it fires when log p(" (none)") at the onset exceeds a threshold tau, fitted once per run on the
            selection questions (the tau that best separates the shards without a supporting sentence from the others; among equally
            good thresholds the largest, so that with no such shard the gate never fires).
In result keys the number after the slash is written k<number> for every source (ptrs/k2 = two sentences).
"""
import argparse
import os
import platform
import shutil
import sys
import time
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import l1_model as M  # noqa: E402
import l7_nagents as L7  # noqa: E402

BATCH = 'L8'
PREREG = 'D8-98'
SOURCES = ('ptr', 'ptrq', 'b0win', 'ptra', 'ptrs', 'ptrsa', 'ptrg', 'ptrsg')
SHARE_PTR = ('ptra', 'ptrs', 'ptrsa', 'ptrg', 'ptrsg')    # same prompt, adapter, attention row and layer as ptr
NO_GATE = ('b0win', 'ptra', 'ptrsa')                 # sources that never replace the message by the literal (none)
CAL_GATE = ('ptrg', 'ptrsg')                         # gate = log p(" (none)") at the onset > tau (tau fitted on the selection questions)
SENT = ('ptrs', 'ptrsa', 'ptrsg')                    # sentence pointers: the number after the slash is a number of sentences
SENT_FALLBACK_K = 32                                 # tokens per requested sentence of the fallback window
NONE_TEXT = ' (none)'
SCRIPTS = ('l8_ptr.py', 'l7_nagents.py', 'l7_data.py', 'l1_model.py', 'l1_data.py')
em = L7.em


def fit_with_doc(ag, ex, i, build, max_ctx):
    """like l7_nagents.fit_pieces, but also returns the number of tokens of the document region of the (possibly shrunk) prompt.
    -> (prompt ids with BOS, n_doc, truncation code). The document region is [nb, nb + n_doc)."""
    return fit_with_doc_ex(ag, ex, i, build, max_ctx)[:3]


def fit_with_doc_ex(ag, ex, i, build, max_ctx):
    """fit_with_doc plus the example whose text is in the prompt (its paragraphs are shortened when the prompt did not fit)"""
    nb = 1 if ag.bos is not None else 0
    pre_t, suf_t = build(ex)
    ids = ag.ids(pre_t) + ag.ids(suf_t)
    trunc = 0
    if max_ctx and nb + len(ids) > max_ctx:
        over = nb + len(ids) - max_ctx
        for attempt in range(4):
            ex = M.shrink_paragraphs(ag, ex, i, 'latent', over)
            pre_t, suf_t = build(ex)
            ids = ag.ids(pre_t) + ag.ids(suf_t)
            trunc = 1
            over = nb + len(ids) - max_ctx
            if over <= 0:
                break
            over += 4 * (attempt + 1)
    doc_t, _ = L7.doc_parts(ex, i)
    n_doc = max(0, min(len(ag.ids(doc_t)) - 1, len(ids) - 2))               # minus the boundary token, which may merge with the next piece
    if max_ctx and nb + len(ids) > max_ctx:
        cut = nb + len(ids) - max_ctx                                        # drop the tail of the documents, keep the question and the cue
        ids = ids[:max(1, n_doc - cut)] + ids[n_doc:]
        n_doc = max(1, n_doc - cut)
        trunc = 2
    return ([ag.bos] if nb else []) + ids, n_doc, trunc, ex


def sentence_spans(ag, ex, j, n_doc, orig=None):
    """token spans of the sentences of shard j inside the document region of agent j's prompt -> list of (lo, hi, sentence text) with lo, hi
    relative to the first document token, or None when the layout cannot be followed. The text is the sentence as written in the shard
    (not stripped: the gold message joins the raw sentences with one space). Paragraph titles are not sentences. A boundary is the
    number of tokens of the document text up to a character (prefix tokenisation), which needs no offset mapping; the text before a
    sentence is cut at the end of the previous word so that a leading space stays with the sentence it belongs to.
    ex is the example whose text is in the prompt. When the prompt was shortened, orig is the unshortened example: every paragraph of ex is
    then one chunk that starts with the paragraph's sentences and ends inside one of them; the sentences found in full are spans and the
    rest of the chunk is one more span if it is the beginning of the next sentence (otherwise None: review_ptr2 finding 1)."""
    doc_t, _ = L7.doc_parts(ex, j)
    out, cur = [], 0

    def add(c0, c1, text):
        lo = len(ag.ids(doc_t[:c0].rstrip(' ')))
        hi = min(len(ag.ids(doc_t[:c1])), int(n_doc))
        if lo < hi:
            out.append((lo, hi, text))

    for p, (title, sents) in enumerate((orig if orig is not None else ex)['shards'][j]):
        head = f'Title: {title}\n'                                           # the title line, not a bare title (it may occur elsewhere)
        ct = doc_t.find(head, cur)
        if ct < 0:
            return None
        cur = ct + len(head)
        if orig is None:
            body = ' '.join(str(x) for x in sents)
        else:
            body = ex['shards'][j][p][1]
            body = str(body[0]) if body else ''
            if not body.strip():
                continue                                                     # the shortening left nothing of this paragraph
        if doc_t[cur:cur + len(body)] != body:
            return None
        end = cur + len(body)
        for raw in sents:
            raw = str(raw)
            st = raw.strip()
            if not st:
                continue
            cands = (st,) if orig is None else tuple(dict.fromkeys((st, unicodedata.normalize('NFC', st))))
            hit = next(((c, v) for c, v in ((doc_t.find(v, cur, end), v) for v in cands) if c >= 0), None)
            if hit is None:
                if orig is None:
                    return None
                rest = doc_t[cur:end]
                cut = rest.strip().rstrip('\ufffd')
                if cut:                                                      # the sentence that the shortening cut
                    if not any(v.startswith(cut) for v in cands):
                        return None
                    add(cur + len(rest) - len(rest.lstrip()), end, raw[:len(raw) - len(raw.lstrip())] + rest.strip())
                break
            c0, v = hit
            if doc_t[cur:c0].strip():
                return None                                                  # text that belongs to no sentence: the layout is not understood
            cur = c0 + len(v)
            add(c0, cur, raw)
        cur = end
    return out


@torch.no_grad()
def pointer_windows(ag, batch, j, source, layer, k, max_ctx, sub_batch=L7.ATTN_SUB_BATCH, sent_m=0, span_cache=None):
    """-> (window token ids per example, none flag per example, info). Leaves the agent on the adapter of the source.
    sent_m > 0 (sentence pointers): the window is the sent_m sentences with the largest attention mass (document order); info['texts'] has
    their text, info['fallback'] marks the examples that fell back to the contiguous window of k tokens.
    info['none_logp']: log p(" (none)") of the first message token at the onset (None for b0win, which has no sender prompt).
    info['shortened']: the prompt did not fit and its paragraphs were shortened. info['picked'] / info['picked_cut']: sentences sent, and
    how many of them are sentences that the shortening cut. info['span_s']: seconds spent locating sentences in this call (cache
    misses); info['span_s_attr']: the same with the cached examples counted at what they cost when they were computed."""
    base = 'ptr' if source in SHARE_PTR else source
    role = 'default' if base == 'b0win' else 'tsend'
    build = (lambda e, j=j: L7.doc_parts(e, j)) if base == 'b0win' else (lambda e, j=j: L7.sender_parts(e, j))
    ag.use(role)
    ag.eval()
    nb = 1 if ag.bos is not None else 0
    prompts, ndocs, spans, shortened = [], [], [], []
    span_s, span_s_attr, n_pick, n_cut = 0.0, 0.0, 0, 0
    for ex in batch:
        ids, n_doc, _tr, ex_fit = fit_with_doc_ex(ag, ex, j, build, max_ctx)
        prompts.append(ids)
        ndocs.append(n_doc)
        shortened.append(bool(_tr))
        sp = None
        if sent_m > 0:
            key = (ex.get('id'), j, int(max_ctx or 0))
            use_cache = span_cache is not None and ex.get('id') is not None
            if use_cache and key in span_cache:
                sp, dt = span_cache[key]
            else:
                t0 = time.perf_counter()
                sp = sentence_spans(ag, ex_fit, j, n_doc, orig=(ex if _tr else None))
                dt = time.perf_counter() - t0
                span_s += dt
                if use_cache:
                    span_cache[key] = (sp, dt)
            span_s_attr += dt
        spans.append(sp)
    none_id = ag.ids(NONE_TEXT)[0]
    wins, nones, mass = [None] * len(batch), [False] * len(batch), [0.0] * len(batch)
    texts, fallback, exact = [None] * len(batch), [False] * len(batch), []
    lpn = [None] * len(batch)
    for lo_b in range(0, len(batch), sub_batch):
        sub = prompts[lo_b:lo_b + sub_batch]
        A = ag.assemble([(p, [], []) for p in sub], None, 'right', embeds=False)
        out = ag.decoder(input_ids=A['ids'], attention_mask=A['mask'], output_attentions=True, use_cache=False)
        att = out.attentions[layer]
        h = out.last_hidden_state
        for bb in range(len(sub)):
            b = lo_b + bb
            s = int(A['start'][bb])
            last = s + len(sub[bb]) - 1
            lo, hi = s + nb, s + nb + int(ndocs[b])
            if base != 'b0win':
                lg = ag.lm_head(h[bb, last][None]).float()
                nones[b] = bool(int(lg.argmax(-1)) == none_id)
                lpn[b] = float(torch.log_softmax(lg[0], -1)[none_id])
            if hi <= lo:
                wins[b] = []
                continue
            # ptr: the onset position only; ptrq / b0win: the positions after the documents, without the boundary token at `hi`,
            # which may still be a document token and attends only to documents (review finding 2)
            q_lo = last if base == 'ptr' else min(last, hi + 1)
            row = att[bb, :, q_lo:last + 1, lo:hi].float().mean(0).mean(0).clone()
            row[:min(L7.SINK_SKIP, row.numel())] = 0.0
            n_ = int(hi - lo)
            if sent_m > 0 and spans[b]:
                score = [float(row[a_:b_].sum()) for a_, b_, _s in spans[b]]
                pick = sorted(sorted(range(len(score)), key=lambda r: (-score[r], r))[:sent_m])
                mass[b] = float(sum(score[r] for r in pick) / max(1e-9, float(row.sum())))
                wins[b] = [int(t) for r in pick for t in sub[bb][nb + spans[b][r][0]:nb + spans[b][r][1]]]
                texts[b] = ' '.join(spans[b][r][2] for r in pick)            # raw sentences, one space: the format of the gold message
                exact += [L7.norm(window_text(ag, sub[bb][nb + spans[b][r][0]:nb + spans[b][r][1]])) == L7.norm(spans[b][r][2]) for r in pick]
                full = {str(x).strip() for _t, ss in batch[b]['shards'][j] for x in ss}
                n_pick += len(pick)
                n_cut += sum(spans[b][r][2].strip() not in full for r in pick)
                continue
            fallback[b] = bool(sent_m > 0)
            if n_ <= k:
                st = 0
            else:
                c = torch.cumsum(torch.cat([row.new_zeros(1), row]), 0)
                st = int((c[k:] - c[:-k]).argmax())
            m = min(k, n_ - st)
            mass[b] = float(row[st:st + m].sum() / max(1e-9, float(row.sum())))
            wins[b] = [int(t) for t in sub[bb][nb + st:nb + st + m]]
        del out, att, h
    return wins, nones, dict(window_mass=mass, n_doc=ndocs, texts=texts, fallback=fallback, span_exact=exact, none_logp=lpn, shortened=shortened,
                             picked=n_pick, picked_cut=n_cut, span_s=span_s, span_s_attr=span_s_attr)


def window_text(ag, ids):
    return ag.tok.decode(ids, skip_special_tokens=True).replace('\n', ' ').strip()


def auroc(score, label):
    """probability that an example with label 1 has a larger score than one with label 0 (ties count one half); None with a single class"""
    s, y = np.asarray(score, dtype=np.float64), np.asarray(label, dtype=bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(s, kind='mergesort')
    rank = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):                                                        # average ranks over ties
        k = i
        while k + 1 < len(s) and s[order[k + 1]] == s[order[i]]:
            k += 1
        rank[order[i:k + 1]] = 0.5 * (i + k) + 1.0
        i = k + 1
    return float((rank[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def fit_gate(score, label):
    """the threshold tau that maximises the accuracy of (score > tau) against label (1 = the gate should fire) -> (tau, accuracy).
    Candidates: the midpoints between consecutive distinct scores, -inf and +inf. Among equally accurate thresholds the LARGEST is taken
    (silencing an informed sender costs more than passing a useless window; with no label 1 the gate never fires)."""
    s, y = np.asarray(score, dtype=np.float64), np.asarray(label, dtype=bool)
    u = np.unique(s)
    cand = np.concatenate([[-np.inf], (u[:-1] + u[1:]) / 2.0, [np.inf]])
    acc = np.array([float(((s > t) == y).mean()) for t in cand])
    best = int(np.flatnonzero(acc >= acc.max() - 1e-12)[-1])
    return float(cand[best]), float(acc[best])


def jnum(x):
    """a float that json can carry (the infinite thresholds are written as text)"""
    return None if x is None else (float(x) if np.isfinite(x) else repr(float(x)))


@torch.no_grad()
def answers_with(C, examples, msgs, label):
    """every agent answers with the text receiver given msgs[j][q] (text of sender j for question q) -> (tops {id: [N]}, seconds)"""
    a, ag, P, N = C['args'], C['ag'], C['P'], C['N']
    ag.use('trecv')
    ag.eval()
    tops, t = {}, 0.0
    for bi, idx in enumerate(M.chunks(list(range(len(examples))), a.eval_batch)):
        M.check_deadline(C['deadline'], f'answers {label} batch {bi}')
        b_ex = [examples[q] for q in idx]
        outs = []
        for i in range(N):
            m = [{j: msgs[j][q] for j in range(N) if j != i} for q in idx]
            pcs = P.pieces(b_ex, i, 'treceiver', msgs=m)
            M.sync(ag.device)
            t0 = time.perf_counter()
            texts, _ = ag.generate(pcs, None, a.max_new_tokens, want_logits=False, first_line=True)
            M.sync(ag.device)
            t += time.perf_counter() - t0
            outs.append(texts)
        for b, ex in enumerate(b_ex):
            tops[ex['id']] = [outs[i][b] for i in range(N)]
    return tops, t


def readout(examples, tops, N):
    pct = lambda xs: (100.0 * float(np.mean(xs))) if len(xs) else None       # noqa: E731
    e = {ex['id']: [em(tops[ex['id']][i], ex['answer']) for i in range(N)] for ex in examples}
    buckets = {'own': [], 'other': [], 'none': []}
    for ex in examples:
        ow = L7.owner_label(ex)
        for i in range(N):
            buckets['none' if ow == 'none' else ('own' if ow == f'agent{i}' else 'other')].append(e[ex['id']][i])
    votes = [em(tops[ex['id']][L7.majority(tops[ex['id']])], ex['answer']) for ex in examples]
    return dict(n=len(examples), em=pct([x for k in e for x in e[k]]), em_agent=[pct([e[k][i] for k in e]) for i in range(N)], either_correct=pct([max(e[k]) for k in e]), vote=pct(votes),
                em_by_bucket={k: dict(n=len(v), em=pct(v)) for k, v in buckets.items()})


@torch.no_grad()
def messages_from_pointer(C, examples, source, layer, k, use_none, label):
    a, ag, N = C['args'], C['ag'], C['N']
    msgs = [[None] * len(examples) for _ in range(N)]
    t, n_none, mass, gold_hit, gold_n = 0.0, 0, [], 0, 0
    sent_m = int(k) if source in SENT else 0
    k_tok = SENT_FALLBACK_K * sent_m if sent_m else int(k)
    cache = C.setdefault('span_cache', {}) if sent_m else None
    n_fallback, exact, n_tok = 0, [], []
    tau = C.get('gate_tau')
    if source in CAL_GATE and tau is None:
        raise ValueError(f'{source}: the gate threshold has not been fitted')
    g_score, g_unin, g_arg, g_fired = [], [], [], []
    t_span, n_short, n_pick, n_cut = 0.0, 0, 0, 0
    for bi, idx in enumerate(M.chunks(list(range(len(examples))), a.gen_batch)):
        M.check_deadline(C['deadline'], f'pointer {label} batch {bi}')
        b_ex = [examples[q] for q in idx]
        for j in range(N):
            M.sync(ag.device)
            t0 = time.perf_counter()
            wins, nones, info = pointer_windows(ag, b_ex, j, source, layer, k_tok, C['P'].max_ctx, sent_m=sent_m, span_cache=cache)
            M.sync(ag.device)
            # locating the sentences is charged to every sentence configuration, also when the spans come from the cache
            t += time.perf_counter() - t0 - info['span_s'] + info['span_s_attr']
            t_span += info['span_s_attr']
            n_short += sum(info['shortened'])
            n_pick += info['picked']
            n_cut += info['picked_cut']
            n_fallback += sum(info['fallback'])
            exact += info['span_exact']
            for b, q in enumerate(idx):
                if info['texts'][b] is not None:                             # sentence pointer: the sentences themselves, cut to the budget of a text message
                    txt = ag.tok.decode(ag.ids(' ' + info['texts'][b])[:a.budget], skip_special_tokens=True).replace('\n', ' ').strip()
                else:
                    txt = window_text(ag, wins[b])
                gold = M.DATA.text_sender_target(b_ex[b], j).strip()
                has_gold = bool(gold) and gold != '(none)'
                if has_gold:
                    gold_n += 1
                    first = L7.norm(gold.split(' . ')[0])[:40]               # the start of the first supporting sentence
                    gold_hit += int(bool(first) and first in L7.norm(txt))
                lp = info['none_logp'][b]
                if source in CAL_GATE:
                    fire = lp is not None and lp > tau
                else:
                    fire = bool(use_none and nones[b] and source not in NO_GATE)
                if lp is not None:                                           # how well the onset decision separates the shards without gold
                    g_score.append(lp)
                    g_unin.append(not has_gold)
                    g_arg.append(bool(nones[b]))
                    g_fired.append(bool(fire))
                if fire:
                    txt = NONE_TEXT.strip()                                  # the literal the text receiver saw in training for a shard without gold
                    n_none += 1
                msgs[j][q] = txt
                mass.append(info['window_mass'][b])
                n_tok.append(len(ag.ids(' ' + txt)))
    n = max(1, len(examples))
    st = dict(sender_s_per_example=t / n, none_rate=n_none / (n * N), window_mass_mean=float(np.mean(mass)) if mass else None,
              gold_sentence_start_in_window=(100.0 * gold_hit / gold_n) if gold_n else None, chars_mean=float(np.mean([len(m) for row in msgs for m in row])),
              tokens_mean=float(np.mean(n_tok)) if n_tok else None, shortened_prompts=int(n_short), shortened_rate=n_short / (n * N))
    if sent_m:
        st.update(sentences=sent_m, fallback_windows=int(n_fallback), fallback_rate=n_fallback / (n * N), sentence_span_exact=(100.0 * float(np.mean(exact))) if exact else None,
                  picked_sentences=int(n_pick), picked_cut_sentences=int(n_cut), span_s_per_example=t_span / n)
    if g_score:
        st['gate'] = gate_stats(g_score, g_unin, g_arg, g_fired, tau if source in CAL_GATE else None)
    return msgs, st


def gate_stats(score, unin, arg, fired, tau=None):
    """the onset decision against the truth 'this shard has no supporting sentence': AUROC of log p(" (none)"), and how often the gate
    in use (fired) and the most-likely-token gate (argmax) fire for informed / uninformed senders"""
    y, a, f = np.asarray(unin, dtype=bool), np.asarray(arg, dtype=bool), np.asarray(fired, dtype=bool)
    rate = lambda x, m: float(x[m].mean()) if m.any() else None             # noqa: E731
    return dict(n=int(len(y)), uninformed_share=float(y.mean()), auroc=auroc(score, y), tau=jnum(tau),
                fired_given_informed=rate(f, ~y), fired_given_uninformed=rate(f, y), argmax_given_informed=rate(a, ~y), argmax_given_uninformed=rate(a, y),
                argmax_accuracy=float((a == y).mean()))


@torch.no_grad()
def gate_scores(C, examples, layer, label):
    """log p(" (none)") at the onset of the sender prompt, the label 'shard without a supporting sentence' and the most-likely-token gate,
    for every (question, sender) -> (scores, labels, argmax flags)"""
    a, ag, N = C['args'], C['ag'], C['N']
    score, unin, arg = [], [], []
    for bi, idx in enumerate(M.chunks(list(range(len(examples))), a.gen_batch)):
        M.check_deadline(C['deadline'], f'gate {label} batch {bi}')
        b_ex = [examples[q] for q in idx]
        for j in range(N):
            _w, nones, info = pointer_windows(ag, b_ex, j, 'ptr', layer, 1, C['P'].max_ctx)
            for b in range(len(b_ex)):
                gold = M.DATA.text_sender_target(b_ex[b], j).strip()
                score.append(info['none_logp'][b])
                unin.append(not (bool(gold) and gold != '(none)'))
                arg.append(bool(nones[b]))
    return score, unin, arg


def run_config(C, examples, source, layer, k, use_none, label):
    msgs, st = messages_from_pointer(C, examples, source, layer, k, use_none, label)
    tops, t_ans = answers_with(C, examples, msgs, label)
    r = readout(examples, tops, C['N'])
    r['message'] = st
    r['timing'] = dict(sender_s_per_example=st['sender_s_per_example'], answer_s_per_example=t_ans / max(1, len(examples)), total_s_per_example=st['sender_s_per_example'] + t_ans / max(1, len(examples)))
    return r, tops


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n-agents', type=int)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--train')
    ap.add_argument('--val')
    ap.add_argument('--fresh')
    ap.add_argument('--out')
    ap.add_argument('--b0-from', default=None)
    ap.add_argument('--tsend-from', default=None)
    ap.add_argument('--trecv-from', default=None)
    ap.add_argument('--ptr-layers', default='12,16,20,24', help='attention layers tried on the selection questions')
    ap.add_argument('--configs', default='ptr/64,ptr/32,ptrq/64,b0win/64', help='source/window pairs evaluated on VAL and fresh')
    ap.add_argument('--select-n', type=int, default=150)
    ap.add_argument('--budget', type=int, default=L7.BUDGET)
    ap.add_argument('--sel-layer', type=int, default=18)
    ap.add_argument('--k-ev', type=int, default=L7.K_EV)
    ap.add_argument('--eval-batch', type=int, default=16)
    ap.add_argument('--gen-batch', type=int, default=16)
    ap.add_argument('--max-new-tokens', type=int, default=M.ANSWER_MAX_NEW)
    ap.add_argument('--max-ctx-tokens', type=int, default=900)
    ap.add_argument('--limit-eval', type=int, default=0)
    ap.add_argument('--skip-gen', action='store_true', help='do not recompute the generated-message reference')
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
    for k in ('n_agents', 'seed', 'train', 'val', 'fresh', 'out', 'tsend_from', 'trecv_from'):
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
    log(f'l8_ptr start pid {os.getpid()} host {platform.node()} tag {args.host_tag} N {args.n_agents} seed {args.seed} out {args.out}')
    if M.DATA_IS_FALLBACK and not (args.tiny or args.allow_fallback_data):
        raise SystemExit('l1_data.py not importable: a formal run needs it')
    M.seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    N = int(args.n_agents)
    train = M.DATA.read_jsonl(args.train)[:max(1, args.select_n)]
    val, fresh = M.DATA.read_jsonl(args.val), M.DATA.read_jsonl(args.fresh)
    if args.limit_eval:
        val, fresh = val[:args.limit_eval], fresh[:args.limit_eval]
    for name, exs in (('train', train), ('val', val), ('fresh', fresh)):
        bad = [ex.get('id') for ex in exs if len(ex.get('shards', [])) != N]
        if bad:
            raise SystemExit(f'{name}: {len(bad)} examples do not have {N} shards, e.g. {bad[:3]}')
    tiny = M.tiny_models(train + val + fresh + [L7.TINY_WORDS], args.seed) if args.tiny else None
    deadline = args.deadline_epoch or None
    try:
        t0 = time.time()
        ag, b0 = L7.build_agent(args, tiny, device)
        ts = L7.load_role_ckpt(ag, args.tsend_from, 'tsend', 'tsend', args.seed, N)
        tr = L7.load_role_ckpt(ag, args.trecv_from, 'trecv', 'trecv', args.seed, N)
        load_s = time.time() - t0
        P = L7.Prompter(ag, N, args.max_ctx_tokens, args.k_ev, args.sel_layer)
        C = dict(args=args, ag=ag, P=P, log=log, N=N, device=device, deadline=deadline)
        layers = [int(x) for x in args.ptr_layers.split(',') if 0 <= int(x) < ag.n_layers]
        configs = []
        for c in args.configs.split(','):
            src, k = c.strip().split('/')
            if src not in SOURCES:
                raise SystemExit(f'--configs: unknown source {src}')
            configs.append((src, int(k)))
        log(f'model: {ag.name} layers {ag.n_layers}; B0 {b0}; tsend {ts["sha256"][:12]} trecv {tr["sha256"][:12]}; pointer layers {layers}; configs {configs}; selection on {len(train)} training questions')
        # 1 choose the attention layer of every source on the selection questions, with its largest window (b0win: the D8-97 layer, no selection)
        sel = {}
        srcs = sorted({c[0] for c in configs})
        if any(s_ in SHARE_PTR for s_ in srcs) and 'ptr' not in srcs:
            raise SystemExit('--configs: ptra / ptrs / ptrsa use the layer chosen for ptr; add a ptr/<k> config')
        for source in srcs:
            if source in SHARE_PTR:
                continue
            if source == 'b0win':
                sel[f'{source}/chosen'] = args.sel_layer
                continue
            k = max(kk for ss, kk in configs if ss == source)
            best = None
            for layer in layers:
                r, _ = run_config(C, train, source, layer, k, use_none=True, label=f'select/{source}/k{k}/L{layer}')
                log(f'select {source} k {k} layer {layer}: em {r["em"]:.2f} gold-start-in-window {r["message"]["gold_sentence_start_in_window"]} none {r["message"]["none_rate"]:.3f}')
                sel[f'{source}/k{k}/L{layer}'] = dict(em=r['em'], gold_start=r['message']['gold_sentence_start_in_window'], none_rate=r['message']['none_rate'])
                if best is None or r['em'] > best[0]:
                    best = (r['em'], layer)
            sel[f'{source}/chosen'] = best[1]
        for source in srcs:
            if source in SHARE_PTR:
                sel[f'{source}/chosen'] = sel['ptr/chosen']
        if any(s_ in CAL_GATE for s_ in srcs):                              # the calibrated gate: one threshold, fitted on the selection questions
            sc, un, ar = gate_scores(C, train, sel['ptr/chosen'], 'select')
            tau, acc = fit_gate(sc, un)
            C['gate_tau'] = tau
            sel['gate'] = dict(gate_stats(sc, un, ar, [s_ > tau for s_ in sc], tau), accuracy=acc)
            log(f'gate: tau {tau:.4f} accuracy {acc:.3f} on {len(sc)} sender slots of the selection questions: {sel["gate"]}')
        # 2 the reference: the generated messages of the text sender
        res = {'val': {}, 'fresh': {}}
        preds = {'val': {}, 'fresh': {}}
        for name, exs in (('val', val), ('fresh', fresh)):
            if not args.skip_gen:
                g = L7.gen_messages(ag, P, exs, args.budget, args.gen_batch, deadline, log, name)
                tops, t_ans = answers_with(C, exs, g['texts'], f'{name}/gen')
                r = readout(exs, tops, N)
                r['timing'] = dict(sender_s_per_example=g['seconds_per_example'], answer_s_per_example=t_ans / max(1, len(exs)), total_s_per_example=g['seconds_per_example'] + t_ans / max(1, len(exs)))
                r['message'] = dict(chars_mean=float(np.mean([len(m) for row in g['texts'] for m in row])), tokens_mean=float(np.mean([n for row in g['n_tokens'] for n in row])))
                res[name]['gen'] = r
                preds[name]['gen'] = tops
                log(f'{name.upper()} gen (reference): em {r["em"]:.2f} either {r["either_correct"]:.2f} | {r["timing"]}')
            for source, k in configs:
                layer = sel[f'{source}/chosen']
                key = f'{source}/k{k}'
                r, tops = run_config(C, exs, source, layer, k, use_none=(source not in NO_GATE), label=f'{name}/{key}')
                r['layer'] = layer
                res[name][key] = r
                preds[name][key] = tops
                g = r['message'].get('gate') or {}
                log(f'{name.upper()} {key} (layer {layer}): em {r["em"]:.2f} either {r["either_correct"]:.2f} gold-start-in-window {r["message"]["gold_sentence_start_in_window"]} none {r["message"]["none_rate"]:.3f} | {r["timing"]}'
                    f' | buckets {({k_: v_["em"] for k_, v_ in r["em_by_bucket"].items()})} gate auroc {g.get("auroc")} fired|informed {g.get("fired_given_informed")} fired|uninformed {g.get("fired_given_uninformed")}')
            if args.keep_preds:
                M.jdump([dict(id=ex['id'], gold=ex['answer'], owner=L7.owner_label(ex), tops={k: v[ex['id']] for k, v in preds[name].items()}) for ex in exs], os.path.join(args.out, f'preds_{name}.json'))
    except M.Deadline as e:
        M.jdump(dict(incomplete=True, reason=str(e), utc=M.utc()), os.path.join(args.out, 'INCOMPLETE.json'))
        log(f'L8 PTR INCOMPLETE: {e}')
        return 3
    summary = dict(job='ptr', n_agents=N, seed=args.seed, batch_name=BATCH, prereg=PREREG, complete=True, b0=b0, tsend=ts, trecv=tr, model=ag.name, host=platform.node(), host_tag=args.host_tag,
                   selection=sel, val=res['val'], fresh=res['fresh'], timings=dict(load_s=load_s, total_s=time.time() - t_start))
    if device.type == 'cuda':
        summary['timings']['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30
    import transformers
    summary.update(config=dict(vars(args), device=str(device), torch=torch.__version__, transformers=transformers.__version__, gpu=(torch.cuda.get_device_name(device) if device.type == 'cuda' else None)),
                   scripts_sha=M.scripts_sha(SCRIPTS), utc_end=M.utc(), pid=os.getpid())
    M.jdump(summary, sp)
    head = ' | '.join(f'{k} {v["em"]:.2f}' for k, v in res['val'].items())
    log(f'l8_ptr done: PTR-N{N}-s{args.seed} VAL {head}; total {time.time() - t_start:.0f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
