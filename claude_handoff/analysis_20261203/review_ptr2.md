# Independent review: PTR2 sources `ptra` / `ptrs` / `ptrsa` in `l8_ptr.py` (D8-98 appendix 7)

**Verdict: LAUNCH OK AFTER FIXES.** No blocker. The old sources are bit-identical to HEAD, and the new sources implement the
pre-registered design on clean text. Before the GPU lease: apply the small guard of finding 1 and run the CPU check of finding 2
(the hot shortened-prompt branch has never seen the real tokenizer or real text). Findings 3-5 are cheap and should go in the same edit.

Reviewed: uncommitted diff of `scripts/claude_v342/l8_ptr.py` and `scripts/claude_v342/test_l8_onset.py` against HEAD 45ce705.
Line numbers are those of the working tree. No source file was edited; no GPU; the Qwen tokenizer was not loaded (not allowed here).

## Findings

1. **SHOULD-FIX - shortened prompts: a sentence that is not matched inside the chunk silently swallows the rest of the paragraph**
   (`l8_ptr.py:119-127`). In the `orig` branch any miss of `doc_t.find(s, cur, end)` is treated as "the cut sentence" and the whole
   remainder of the chunk becomes one span. A miss also happens when the sentence is complete in the chunk but not byte-identical:
   (a) the first non-empty sentence has leading whitespace or follows an empty sentence (`M.shrink_paragraphs` strips the chunk,
   `l1_model.py:299`); (b) the sentence has a non-NFC character (a tokenizer with an NFC normaliser returns NFC text from `decode`);
   (c) `cur` is wrong because of finding 6. Reproduced: `['', ' The population ...', ...]` -> one span of three sentences;
   `'The café is nice.'` -> one span of four sentences. Such a span is long, so it tends to win the mass ranking; it is not
   counted as a fallback and `sentence_span_exact` stays 100. This branch is not rare: the report gives 16.5-22 % of the N=2 shard
   prompts shortened at 900 tokens (OVERNIGHT_REPORT lines 4111, 4233). The rate of (a)/(b) in HotpotQA could not be measured here.
   Fix (tested on a scratch copy: both new tests pass, clean text gives identical spans, all planted cases become clean or counted
   fallbacks): search the stripped sentence and accept the remainder only if it is the beginning of that sentence:
   `s = str(s).strip()` before line 119, and before line 124
   `if rest.strip() and not s.startswith(rest.strip().rstrip('�')): return None`.

2. **SHOULD-FIX (pre-launch CPU check) - no test uses a subword tokenizer.** The tests run a lower-casing word-level tokenizer with BOS;
   Qwen is byte-level BPE, no BOS, with punctuation glued to newlines. I emulated this (BPE trained on the prompts with the Qwen
   pre-tokeniser regex, NFC, no BOS, HotpotQA-style leading-space sentences; vocabulary contains `.Ċ`, `).Ċ`, `."Ċ`): 600 prompts
   (120 full, 466 code 1, 14 code 2), 4,336 spans, checked against the tokenizer's offset mapping: no overlap, no title token, no
   wrong text, every chunk character covered. Residual risk that only the real vocabulary can settle: `hi` is a prefix token count
   (`l8_ptr.py:100`); at the end of a paragraph the last punctuation is merged with `\n`, and if the prefix tokenises into more
   pieces than the merged token, the span gains the next token (`Title`). The message text is not affected (it comes from the
   sentence string), only that sentence's score. Run on the launch machine, CPU only, VAL + fresh, N=2 and N=4, real tokenizer:
   count prompts with code 0/1/2, `sentence_spans` returning None, spans whose decoded tokens differ from the text over ALL spans
   (not only picked ones), cut spans that are not a prefix of their sentence, first sentences that are empty or start with whitespace,
   non-NFC sentences, titles that are substrings of `'Documents:\nTitle: '`. Expect zeros except code 1 at N=2.

3. **SHOULD-FIX - the gate of the new sources is not tested; the assertions that claim it are vacuous.** The tiny model never emits
   `(` first, so `none_rate` is 0.0 for every source: `test_l8_onset.py:307-308` compare 0 == 0, and `:226` compares all-False
   lists. Mutation check on scratch copies: "ptra/ptrsa gated like ptr" (`NO_GATE = ('b0win',)`) and "sentence messages never
   gated" both pass both new tests. The code itself is right (verified by forcing the gate to fire on 44 % of prompts: flags equal
   for the four sources; `(none)` exactly where `ptr` is gated for `ptr`/`ptrs`, never for `ptra`/`ptrsa`; ungated text identical).
   Fix: one test that wraps `ag.lm_head` so that the argmax is the none token for some prompts and asserts those four properties
   through `messages_from_pointer`.

4. **SHOULD-FIX - the reach of the deliberate deviation cannot be read from the summary.** Appendix 7 says shortened prompts fall
   back to a window "and are counted"; the code segments them, so `fallback_rate` (`l8_ptr.py:192, 289`) will be about 0 while
   roughly one N=2 prompt in six is shortened. Add `shortened_prompts` (count of `_tr != 0`, `l8_ptr.py:146`) and
   `picked_cut_sentences` to `info` / the message stats, and write the deviation with these numbers.

5. **SHOULD-FIX - sender time is not comparable between sentence configs.** `sentence_spans` runs inside the timed region
   (`l8_ptr.py:155` within `260-264`) but only on a cache miss (`152-157`). Measured here 9-19 ms per (example, agent) for 370
   document tokens; the reported GPU forward is about 38 ms per (example, agent). With the config order of appendix 7 the first
   sentence config pays it (N=2 `ptrs/1`, N=4 `ptrs/2`) and both primary configs (`ptrs/2`, `ptrsa/2`) are cache hits. Fix: fill
   the cache before `t0` and report `span_s_per_example` separately, or state it in the result appendix.

6. **NOTE - the title is located with a bare `find`** (`l8_ptr.py:105-107`). A title that is a substring of the scaffold
   (`Title`, `Document`, `T`, `D`) is found inside `Documents:\nTitle: `; then a sentence equal to the title (unshortened) or any cut
   first sentence (shortened) yields a span over the title line (reproduced: text `': Title\nWhat'`). Essentially absent from real
   data; fix with `doc_t.find(f'Title: {title}\n', cur)` and `cur = ct + len(f'Title: {title}')` (included in the tested fix).

7. **NOTE - message whitespace differs from the gold format.** `l8_ptr.py:129, 189` join stripped sentences with one space; the
   gold target is `' ' + ' '.join(sup)` with the raw sentences (`l1_data.py:201-204`), which gives two spaces between sentences
   when they carry HotpotQA's leading space (reproduced: 48 vs 49 tokens). Negligible; record it or join the raw strings.

8. **NOTE - boundary token and tail cut.** `n_doc` excludes the last document token (`l8_ptr.py:78`), so the last sentence of every
   shard loses its final token when that is punctuation merged with `\n` (154 of 4,336 spans in the emulation); `span_exact` hides
   it for ASCII punctuation (`L7.norm`) and shows it for `…`. In code-2 prompts a clamped span keeps the full sentence text
   (`l8_ptr.py:100` vs `129`). No action needed.

9. **NOTE - cache key** `(ex.get('id'), j)` (`l8_ptr.py:151`): rows without an id share one entry (reproduced: wrong text, flagged by
   `span_exact`); the key ignores `max_ctx`. Formal rows have unique ids and one `max_ctx`. Guard like `l7_nagents.py:446`.

10. **NOTE - an empty chunk discards the whole example** (`l8_ptr.py:110-114` returns None): conservative and counted;
    `continue` would keep the other paragraphs.

11. **NOTE - statistics.** `tokens_mean` and `chars_mean` are taken after the `(none)` replacement (`l8_ptr.py:278-283`), so gated
    sources average in 2-token messages: compare message size between gated and ungated sources with care.
    `gold_sentence_start_in_window` is taken before the gate, as in HEAD, and for sentence messages on the budget-cut text; it stays
    meaningful and comparable ("the message contains the first 40 normalised characters of the first gold sentence").

12. **NOTE - still untested:** the `32 * m` fallback size in `messages_from_pointer` (`l8_ptr.py:253`; a mutant with `k_tok = int(k)`
    passes; verified correct by experiment), ties in the ranking, code-2 prompts, the no-BOS path, `1 < m < n` beyond `m = 99`.

13. **NOTE - launch.** The missing-`ptr` error (`l8_ptr.py:391-392`) fires after the model is loaded. Pass `--keep-preds` (the paired
    bootstrap of appendix 7 needs it) and leave `--budget` at 64. `l8_bptr.py` lists `l8_ptr.py` in its `SCRIPTS`, so B-PTR
    summaries written after the pin change carry the new sha although their code path is unchanged.

## Answers to the seven questions

1. **Regression: none.** For `ptr`, `ptrq`, `b0win`: `base == source` (`l8_ptr.py:138`), `sent_m == 0` skips every new branch
   (`150, 184`), `fit_with_doc` is the old body (`54-84`), `use_none` is unchanged (`427`: `NO_GATE` contains only `b0win` of the old
   sources). Added keys only: `texts`, `fallback`, `span_exact` in `info` (`202`), `tokens_mean` in the stats (`287`).
   `l8_bptr.py:54` uses the positional signature and the first two return values: unchanged.
2. **`sentence_spans`:** boundaries are right on clean text in both branches (finding 2). Consecutive spans are contiguous
   (`lo` of a sentence is the `hi` of the previous one because both tokenise the same prefix, `99-100`); titles are excluded; the
   last span is clamped to `n_doc`. Duplicates, empty sentences, a title equal to a sentence, sentences containing the title:
   correct, because every search starts at `cur` and the true position is the first candidate. Exceptions: findings 1, 6, 10; a
   sentence with trailing spaces would overlap the next span by the space token (not seen).
3. **Selection:** same prompt, adapter, layer and row as `ptr` (`138-140, 180-182`: onset row only, heads averaged, first two
   document positions zeroed); score = sum over the span (`185`); top-m with ties to the earlier sentence, then document order
   (`186`); `window_mass` = picked mass over the non-sink document mass (`187`); token ids and text from the same spans
   (`188-189`); `fallback` set only when the window path is taken (`192`). The gate flag is computed before the branch (`173-174`)
   from identical prompts: identical for the four sources.
4. **Messages:** the cut is `ids(' ' + text)[:budget]` (`269`), the rule of `L7.gold_message` (`l7_nagents.py:568-569`) and
   equivalent to the generated messages (`l7_nagents.py:558, 564`). `(none)` only under `use_none and nones[b]` (`278`). Statistics
   as in findings 4 and 11.
5. **`main`:** `ptra`/`ptrs`/`ptrsa` are skipped in the search (`393-395`) and copy `ptr/chosen` (`408-410`); `ptr` is searched
   with its own largest k, gated, as before (`399-407`); SystemExit without a `ptr` config (`391-392`); gate per source at `427`;
   keys `ptrs/k2` etc.
6. **Tests:** they do pin document order, top-m, the onset row, sum (not mean), the budget cut, the shared layer, title exclusion,
   fallback counting and the per-agent cache key (nine planted defects are caught). They do not pin the gate (finding 3), nor the
   items of finding 12. "Exactly the sentence" (`test_l8_onset.py:221`) is modulo `L7.norm`.
7. **Fairness:** `ptra` vs `ptr` differ only by the gate (windows, flags and ungated text identical). `ptrs`/`ptrsa` vs the windows
   differ by the shape as pre-registered (titles never sent, at most 64 tokens: usually fewer than `ptr/64`, which is conservative
   for SENTENCE-POINTER-ADDS) plus: whitespace (finding 7), the cut sentences of shortened prompts (the deviation; finding 4), the
   timing (finding 5). None of these can move an EM difference of 2 points, provided finding 2 comes back clean.

## Verified by running (local CPU; scratch scripts under `...\scratchpad\review_ptr2\`, repository untouched)

- The two test files: 7 passed in 234 s.
- Old sources against HEAD's `l8_ptr.py` loaded side by side: `pointer_windows` (wins, nones, window_mass, n_doc) identical in 720
  calls (max_ctx 400/70/60/40/30, two layers, k 2-64, two sub-batch sizes); `messages_from_pointer` and `run_config` identical in
  24 + 36 configs, including a BPE agent without BOS, shortened prompts, and the gate firing 244 times.
- CLI end to end, HEAD script vs working tree, same tiny checkpoints, max_ctx 400 and 70: `selection`, `val`, `fresh`,
  `preds_*.json` identical for `gen`, `ptr`, `ptrq`, `b0win`; also identical when the PTR2 sources are added to `--configs`.
- `sentence_spans` against offset-mapping ground truth under the Qwen-style BPE emulation (numbers in finding 2), with leading-space
  and single-space sentence styles; the planted edge cases of findings 1, 6, 8, 9, 10.
- Selection against a brute-force recomputation of the onset attention row: 384 (example, agent, layer, m) cases, m = 1, 2, 3, 99.
- Forced gate (finding 3); budget cut (maximum 64 and 12 tokens at budgets 64 and 12); fallback message equals the `ptra/32m`
  window and is counted; span-computation timing (finding 5).
- Mutation check of the two new tests on scratch copies: 13 planted defects, 9 caught, 4 survive (two gate defects, fallback size,
  sink zeroing for sentence scores, which is an equivalent mutant: no sentence covers the two sink positions).
- The fix of findings 1 and 6 on a scratch copy: new tests pass; clean-text spans unchanged; planted cases resolved.

## Verified by reading only

- Agreement with appendix 7 (sources, shared layer, score definition, m and budget, fallback size, criteria readouts).
- `main` control flow other than what the CLI runs exercise; result keys; the launch notes of finding 13.
- The argument that the Qwen pre-tokeniser never joins the end of a sentence with the following space, so `lo` is exact.
- The share of shortened prompts (taken from the report, not recomputed) and anything about real HotpotQA text.

## Addendum: second round (fixes and calibrated gate)

**Verdict: LAUNCH OK.** No blocker and no should-fix before the lease. The old sources are still identical to HEAD, the fixes of
findings 1/6/7/9/10 do what they claim without accepting a wrong span, and the calibrated gate implements appendix 8 exactly (score,
threshold fit, label, one tau per run fitted on the selection questions only). What is left are notes for the result appendix and
gaps in the tests (test file only; they do not touch the pinned scripts). The real-tokenizer numbers of the coordinator's point 8
and its own 10/10 mutation check are taken as reported: I could not rerun them here.

Reviewed: working tree `l8_ptr.py` sha256 `38834524...` and `test_l8_onset.py` `09e8ae47...` (both unchanged from the start to the
end of this round), against the first-round version (`3f59058e...`) and HEAD 789663c (its `l8_ptr.py` is still the pre-PTR2 file).
Line numbers are those of the working tree. No source file edited, no GPU, no real tokenizer or model.

### Findings (numbered R1-R9; all NOTE)

- **R1 - NOTE (tests) - three properties of the calibrated gate are not pinned.** Mutants that pass all five PTR2 tests:
  (a) the score is the largest log-probability instead of that of the none token (`l8_ptr.py:208`); (b) the label is inverted in
  both `gate_scores` (`:413`) and `messages_from_pointer` (`:368`): the tests compare the two with each other
  (`test_l8_onset.py:436`), never with `ex['sup']`; (c) the `fired_*` statistics of every source are filled from the argmax flag
  (`:370`). The code is right on all three (verified independently, see below). Cheap additions to `test_ptr2_calibrated_gate`:
  `un == [not rows[q]['sup'][j] ...]` in the order of `gate_scores`; `none_logp` against `log_softmax` of the causal LM's logits
  on the single unpadded prompt; `fired_given_informed / _uninformed` of `ptrg` at the median threshold against `sc`, `un`.
- **R2 - NOTE (tests) - parts of the first-round fixes are not pinned either.** Surviving mutants: empty chunk returns None instead
  of `continue` (`:122-123`, finding 10); rows without an id are cached (`:178`, finding 9); the cut sentence loses its raw
  leading whitespace (`:142`); the body-position check removed (`:124-125`); bare title search (`:112-116`, finding 6: with the
  body check in place a bad title match now ends in a counted fallback, not in a wrong span); no `rstrip` before a sentence
  (`:106`: invisible to a word-level tokenizer). All of these behave correctly in the BPE emulation below.
- **R3 - NOTE - leading whitespace other than a plain space.** `rstrip(' ')` (`:106`) leaves a tab or no-break space in the
  prefix; the pre-tokeniser glues it to the first word, so the span starts one token late (two after a tab-only "sentence"), and a
  one-token sentence gets no span. Planted set with about 8 % such sentences: 121 of 3,401 spans start late, 2 sentences missing; 0 on
  clean and on HotpotQA-style odd text. The message text is not affected, only that sentence's score. The coordinator's 3 of
  40,090 spans that do not decode to their text bound this from above. No action.
- **R4 - NOTE - where the message still differs from the gold format.** With picks = supporting sentences the message equals
  `L7.gold_message` in 240/240 (clean) and 224/224 (empty sentences elsewhere in the paragraph, duplicates) cases at budgets 6, 24,
  64, 4000, and also with NFD text, trailing spaces, leading tab / nbsp. It differs when (a) a supporting sentence is empty or
  whitespace-only (the gold has one more space, a sentence without text has no span: 26/240 when planted; a possible source
  of the reported 5 of 1,841 shards), (b) a sentence contains `\n` (`:352` replaces it by a space, `gold_message` does not:
  10/212 when planted), (c) the sentence was cut by the shortening (by design, counted).
- **R5 - NOTE - counters.** `picked_sentences`, `picked_cut_sentences`, `fallback_windows` are taken before the gate and before
  the budget cut (`:225-227`, `:346-348`; the docstring `:159` says "sentences sent"): for `ptrs` / `ptrsg` they include prompts
  whose message became `(none)`. Read them from `ptrsa`, or say so. `picked_cut` is decided by text (`:227`): a cut remainder that
  equals another complete sentence of the shard is not counted (1 of 119 in the emulation, a title-only sentence).
- **R6 - NOTE - what the score is.** `none_id` is the FIRST token of `" (none)"` (`:190`), so tau thresholds
  log p(first token = " (") as the old gate takes its argmax; appendix 8 writes log p(' (none)'). The comparison ptr / ptra / ptrg
  stays single-variable. One sentence in the result appendix.
- **R7 - NOTE - reading the gate fit.** tau is fitted on questions the sender was trained on (pre-registered). The summary has what
  is needed to see the shift: `selection.gate` (AUROC, rates, accuracy on the selection slots) against `message.gate` of every
  sender-prompt source on VAL / fresh. `tau` is a float or the string `'inf'` / `'-inf'` (`:277-279`, `:394`): the analysis script
  must accept both (`float()` reads both).
- **R8 - NOTE - `fit_gate` outside its domain** (`:265-274`): exact for finite scores; with +inf scores the midpoints collapse and
  the fit is not optimal, a NaN score does not crash and never fires, an empty list raises IndexError. None is reachable (a
  log-softmax of finite logits; `train` has at least one row, `:487`). "N=2 has no uninformed shard" holds only if no gold shard
  has an empty `sup` (`l1_data.py:101-102` drops out-of-range indices); `ptrg` is not run at N=2, and at N=4 such a shard is
  labelled uninformed, which is the sender's training target.
- **R9 - NOTE - cosmetics.** The error text at `:517` does not name `ptrg` / `ptrsg` and still fires after the model is loaded
  (finding 13). `use_none` is ignored for the calibrated sources (`:362-363`; `main` passes True). The N=4 real-tokenizer check was
  still running when this was written: wait for its zeros before lease 117 / 120.

### Answers

- **A - regression: none.** `ptr`, `ptrq`, `b0win` are identical to HEAD in windows, gate flags, messages, statistics and CLI
  outputs; keys added: `info`: `none_logp`, `shortened`, `picked`, `picked_cut`, `span_s`, `span_s_attr` (plus `texts`,
  `fallback`, `span_exact` from round 1); message stats: `gate` (not for `b0win`), `shortened_prompts`, `shortened_rate`,
  `tokens_mean`. The old gate rule is unchanged (`:365`). `l8_bptr.py:54` calls positionally and uses two return values:
  unaffected; its test passes.
- **B - fixes: correct, no new silent failure found.** Title by its line (`:112-116`), body directly after it (`:124-125`),
  stripped / NFC search (`:129-133`), whitespace-only gaps (`:145-146`), prefix check of the cut remainder (`:138-142`), empty
  chunk skipped (`:122-123`), raw text (`:148`, `:223`). No legitimate layout returned None; no damaged layout produced a span that
  does not decode to its sentence. Residue: R3, R4.
- **C - calibrated gate: correct.** `none_logp` comes from the same logits as the argmax flag (`:206-208`); `fit_gate` equals brute
  force, largest threshold among ties, +inf with no label 1, -inf with only label 1; label = `sup[j]` empty (`:411-413`, same rule
  as `:355-356`); tau is fitted once, on `train[:select_n]`, before the evaluation loop (`:536-541`) and read from `C['gate_tau']`
  by both sources (`:329`); +-inf survives as text. `ptr` / `ptra` / `ptrg` (and the three sentence sources) have identical
  windows, flags, log-probs and ungated texts: they differ only in `fire` (`:362-365`). No VAL / fresh label enters a decision.
- **D - statistics, timing, `main`: correct.** Counters agree with an independent count (R5); the span search is charged once per
  (example, sender) to every sentence configuration, hits included (`:182-188`, `:343-344`); `ptr` / `ptra` are not charged. The
  log lines at `:541` and `:563-564` ran with finite and infinite tau; the file parses as Python 3.8-3.11; `jdump` gets only
  floats / ints / None / str. No late-crash path found, including the single-class fit.
- **E - teeth: good, with the gaps of R1 / R2.** 38 defects of my own planted: 29 caught, 9 survive. Caught: reversed gate,
  `ptrsg` on the argmax gate, smallest threshold among ties, label inverted in one place, tau fitted on VAL, tau refitted per
  split, infinite tau written as a float, sentence messages never gated, ungated sources gated, gate needing the argmax too, fit on
  informed slots only, threshold = a score, fit on the first sender only, prefix guard removed, no NFC candidate, stripped span
  text, text between sentences accepted, stripped join, cache hits not charged (two forms), cache key without `max_ctx`,
  fallback 32 instead of 32 m, the three counters, unclamped span end, cut sentence dropped, mass order, fallback not counted.

### Status of the first-round findings

1, 6, 7, 9, 10: fixed, verified (R2 for what the tests pin). 2: done by the coordinator (not verifiable here). 3: fixed
(`test_ptr2_forced_gate` catches both first-round survivors). 4, 5: fixed, verified. 12: fallback size now pinned. 8, 11, 13: unchanged
notes.

### Verified by running (local CPU, tiny models; scratch scripts `r2_*.py` under `...\scratchpad\review_ptr2\`)

- Both test files: 10 passed in 185 s.
- Old sources against HEAD's `l8_ptr.py` side by side: `pointer_windows` identical in 1,008 calls and `messages_from_pointer` /
  `run_config` in 120 configs (word-level agent with BOS at five context limits, the same with the gate forced, BPE agent without
  BOS with the gate forced and shortened prompts). CLI, HEAD script against working tree, max_ctx 400 and 70: `selection`, `val`,
  `fresh`, `preds_*` identical for the old configs, alone and inside a ten-config list with every new source.
- `sentence_spans` under the Qwen-style BPE emulation against character labels built by construction (no sentence search):
  1,800 prompts (360 full, 1,440 shortened), 11,644 spans. Clean and HotpotQA-style odd text (empty sentences, duplicates,
  sentence = title, titles `T` / `D` / `Title` / `Documents`): 0 None, 0 title tokens, 0 spans over two sentences, 0 overlaps,
  0 wrong texts, 0 incomplete, 0 missing. Third set (NFD, trailing spaces, tab / nbsp, whitespace-only sentences, empty
  paragraphs, newline or zero-width space inside): the same zeros except R3.
- Damaged chunks that `shrink_paragraphs` cannot produce (sentence dropped, swapped, doubled, character deleted or changed, junk
  between sentences, lower-cased, bodies or paragraphs exchanged): 8,975 cases, 7,885 rejected (None); in the accepted ones and in
  1,721 undamaged prefixes (never None) all 26,563 spans decode to the sentence they name.
- `none_logp` against an independent forward of the causal LM on the single prompt: 3,024 cases within 2e-4; the flag equals the
  greedy first token of `generate` (756 True with a biased head). `ptrg` / `ptrsg` send `(none)` exactly when log p > tau and the
  ungated text otherwise: 1,080 messages, five thresholds (median, two scores, +-inf), two context limits; `gate` statistics and
  `gate_scores` (scores, labels against `sup`) agree with the recomputation; ValueError without a fitted tau.
- `fit_gate` against brute force and `auroc` against pair counting: 20,000 random cases (ties, one class, extreme values);
  `gate_stats` through `json.dumps(allow_nan=False)`.
- Timing with a 30 ms sleep injected into the span search: 24 searches for the first sentence configuration, 0 for the next two,
  all three report the same `span_s_per_example` and a `sender_s_per_example` that contains it. Cache: key with `max_ctx`, rows
  without id never cached.
- CLI with the planned config strings: N=4 `ptr/64,ptra/64,ptrg/64,ptrsa/1,ptrsa/2,ptrsg/2` (max_ctx 400 and 60) and
  `ptrq/64,b0win/64`; N=2 `ptr/64,ptrs/1,ptrs/2,ptrq/64,b0win/64` (400 and 70), with the generated reference and `--keep-preds`:
  all complete, strict JSON, expected keys. N=2 with `ptrg` / `ptrsg` (single class): tau `'inf'`, `ptrg` = `ptra` and
  `ptrsg` = `ptrsa` in every prediction and statistic.
- Mutation check of the five PTR2 tests on scratch copies (E).

### Verified by reading only, or not verified

- Agreement of the implementation with the text of appendix 8; the parts of `main` the CLI runs do not reach (deadline path).
- Not verified: everything that needs the real tokenizer, the real model or real HotpotQA text (the coordinator's point 8, the
  frequency of R3 / R4 cases in the data), the coordinator's own mutation check, GPU timing and the 7,200 s margin of the leases.
