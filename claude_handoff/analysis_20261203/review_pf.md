# Independent review of `l8_pf.py` (D8-98 appendix 34, PF)

Saved by the main session on 2026-12-03 from the reviewer agent's final message (the agent could not write files itself; the text below
is its report, unedited apart from this header and the local scratch paths of the reviewer's probe files, which are replaced by
`<reviewer scratch>`). The reviewer saw the code, the tests and appendix 34, not the author's conclusions. How each finding was handled
is recorded in the launch appendix of the report (D8-98 appendix 35).

---

VERDICT: LAUNCH OK

I found no bug in `l8_pf.py` (sha e34a2813…) that changes the EM of any arm. The main weakness is in the tests: the central `par` rule ("all sentences of the paragraph") and the `s2` rule inside the sweep are not pinned by any of the 6 tests. I confirmed by running extra probes on an unmodified copy that the code itself is correct there. Adding those tests does not change the script hash, so I recommend doing it before launch.

What I ran: the 5 model-free tests pass on a copy outside the repo; 37 mutants; a model-free proxy of the `ref_windows` check of `test_cli_tiny`; 5 scenario probes. `test_cli_tiny` itself could not run here (no peft). Nothing was written into the repository.

## Findings, by severity

**1. Test gap on the two rules H1 and H2 rest on. Code is correct today; a regression would change EM of `par/g`, `par/gp`, `par/o`, `s2/gp`.**
- Every paragraph in every test has exactly 2 sentences, which equals `SENT_M`: `test_l8_pf.py:179` says so, `rows_linked` at `:388` builds them that way, and `:251` / `:566` assert `n_sent == 2`.
- So "whole paragraph" cannot be told apart from "first 2 sentences of the best paragraph", in the first pass (`l8_pf.py:71`) or the sweep (`:64`).
- Likewise "top-2 of paragraph p" cannot be told apart from "all of p" for `s2/gp` (`:191`); the test comment at `:304` admits "here it has exactly two".
- Mutants 1–3 below survive the 5 tests and my proxy of the CLI window check, and would survive `test_cli_tiny` for the same reason.
- My probe with 4- and 5-sentence paragraphs passes on the unmodified code and kills all three mutants. It is `test_long_paragraphs` in `<reviewer scratch>\base\test_scen_review.py`.
- In the real-model smoke, also check that `par` windows have `n_sent > 2` on some slots.

**2. Paired comparisons across leases depend on identical tau and log p(none). Not a code bug; changes the paired differences if violated.**
- `l8_pf.py:326-333` refits tau in every run, and appendix 34 itself reports that tau moves a lot across hardware (−0.532 on the 3090 vs −0.452 on the Ada for the same 150 questions).
- The primary criterion is `par/gp` (lease P) minus `s2/g` (lease A), and the "questions where gp changed a window" readout assumes the first-pass gate is identical in both.
- `l8_pf.py` has no guard (no `--tau`, no check). `pf_stage.sh` chains a seed's leases on one GPU and `pf_judge.py:103-114` checks `one_tau` and first-pass agreement, so this is covered operationally. Do not split a seed across uk / ic / bb.

**3. `s2/g` is not token-identical to BSP `s2t/g` when a picked sentence's text also occurs in an earlier paragraph of the same shard. Anchor EM only, expected well under 0.2.**
- BSP re-derives the paragraph from text and takes the first assignment in document order (`l8_bsp.py:56-65`, `:158`). PF uses the true paragraph of the span (`l8_ssh.py:54-74`, `l8_pf.py:135`).
- Example: a shard with A = [" One fact.", " Shared."] and B = [" Shared.", " Two fact."], pointer picks B's two sentences. BSP writes `Title: A\n Shared.\nTitle: B\n Two fact.`; PF writes `Title: B\n Shared.  Two fact.`. PF is the correct one.
- The BSP smoke counted `ambiguous` 1 of 128 slots. Only the subset where the duplicate sits in a later paragraph and the slot is not silenced differs, so my estimate is a handful of the 4,000 VAL slots.
- The tiny CLI equivalence test has no duplicates, so it cannot see this.

**4. Receiver prompts silently exceed `--max-ctx-tokens`, and the pre-registered "receiver documents shortened" readout cannot respond to window length. Readout only.**
- `l7_nagents.py:413` reserves (N−1)·(k_ev+12) = 132 tokens; `span_prompt` (`:476-483`) fits only the own documents to `doc_ctx` = 768 and appends the windows unchecked.
- With three 192-token `par` windows the prompt can reach roughly 1,370 tokens (BSP's worst case was about 1,180). Nothing truncates, counts or crashes.
- `out['truncation']` (`:961`) is therefore the same in every arm. It is also cumulative across VAL and fresh, because `PfPrompter.reset()` (`l8_pf.py:124-126`) does not reset `P.trunc`, and it mixes in the own-document prompts.
- Uncertainty (b) of the pre-registration should be read from the per-slot `n_tok` in the records instead.

**5. Under `gp` the "in window" readouts mix two things. Readout only.**
- `_record` is re-run for slots that speak in the sweep (`l8_pf.py:196`), so `informed_any_sup_in_window` / `informed_all_sup_in_window` (`:239`) describe the unary pointer for some slots and the sweep paragraph for others. They are not comparable to the same keys under `g`.
- `questions_all_sup_sent` and `by_class.all_sup_sent` are correct (silence respected, sweep content used).
- For capped windows `sup_hit` falls back to the text rule (`:145`); my probe confirms a supporting sentence cut by the cap counts as not sent. Nothing tests this (mutant 4).

**6. Small labelling issues. Readout only.**
- `tokens_mean_nonempty` (`:235`) includes title-line tokens; the dev table in appendix 34 (106 for `par`) excluded them.
- `n_sent` / `sentences_mean_nonempty` count chosen sentences before the cap.
- `by_class` (`:233`) pools bridge and comparison questions; the appendix table was bridge only (`type` is in the records).
- `gate.fired_given_*` is the decision before the sweep.
- `bytes` (`l7_nagents.py:948`) still assumes 32-token windows.

**7. The title match is a character substring, exactly as pre-registered, so some false opens are by design.**
- `pair_paragraph` (`:83-86`) tests `nt in h` on normalised strings. My probe confirms "Asia" matches inside "Eurasian", a title "1990" matches any year mention, and "Batman" is opened by a body that begins "Batman Begins is…" even though the sender's title line is removed.
- The cost shows up in `second_uninformed`. No change proposed.

## Answers to the seven questions

**Q1. Deviations from section 三.** All are minor; none is expected to touch more than a few slots.
- **Title-line removal** (`:77`): drops lines where `ln.lstrip().startswith('Title:')`, a superset of "starts with `Title: `". Identical on titled windows.
- **Paragraph must have located sentences** (`:85`, `:188`): the search skips a named paragraph with no located sentence and goes to the next. The pre-registration text does not say this; the dev probe did the same.
- **Fallback windows are heard**: a fallback window sent under `g` is heard by others (`:182`), though the fallback slot never speaks in the sweep (`:185`). "Does not take part" is ambiguous on this; 0 slots expected.
- **Fallback under `o`**: gated by the oracle, not by `g` (`:172`), as in BSP.
- **Fallback cap**: `CAP[content]` (`:169`); irrelevant because the window is at most 64 tokens.
- **`par` in a shortened prompt**: sends the sentences present in the shortened prompt, the cut one included, under a title; `s2` sends a cut sentence as untitled tokens (`:132-133`). About 0.8 % of slots were shortened in the SSH extraction.
- **`par` with no paragraph assignment**: falls back to the `s2` rule, untitled (`:72`); 0 of 163,598 sentences in the SSH extraction.
- **Ties**: earlier sentence, earlier paragraph (`:70`, `:72`); the pre-registration is silent.
- **"Sent" and the cap**: text decoded from the capped ids of slots with `silent1` false (`:144`, `:182`). My probe confirms a title named only beyond the cap is not heard.
- **One sweep**: `heard` is computed before the loop.
- **Adapters**: sender pass and fallback on `tsend`; round 1 on `recv`; scoring on `verify`; own-document arm on `default`.

**Q2. `s2/g` versus BSP `s2t/g`.** On the same GPU and batch sizes the two paths agree except in the cases below.
- **Same in both**: prompt fitting, sentence spans, the sink zeroing, the onset row, top-2 with ties to the earlier sentence, `BS.titled`, the 128 cap, the gate, and the untitled case for a cut sentence (`l8_ptr.py:215-223` versus `l8_ssh.py:303-306` + `:168-171` + `l8_pf.py:72`).
- **Duplicated sentence text**: finding 3; the only realistic code-path difference.
- **Score arithmetic**: BSP averages heads then sums tokens in float32; PF sums tokens per head in float32 then averages in float64. The model runs in bf16 on GPU (`l1_model.py:460`). A flip needs the 2nd and 3rd sentence scores within about 1e-7 relative; I expect well under 0.1 slot per 8,000.
- **Fallback slot**: PF recomputes it in a batch of one (`:167`), so padding differs; 0 slots expected.
- **In practice**: the anchor difference will be dominated by hardware (tau refit, greedy flips), not by the code path.

**Q3. Leaks.** None.
- Gold enters `_fill` only through `informed` (`:154`, `:158`), which feeds `cls`, the `o` gate, the gate statistics and the `_record` guard.
- Everything that builds ids for `g` / `gp` uses only shards, question, attention mass and log p(none): `sent_features`, `choose`, `_window`, `heard_text`, `pair_paragraph`.
- "First paragraph in shard order" is not a positional leak: `l7_data.py:85-86` shuffles each shard.
- tau uses labels of the 150 training questions only.

**Q4. State and caching.** No bug.
- `round1_answers` calls `all_windows` once per batch (`l7_nagents.py:751`); `eval_belief` reuses the returned windows (`:875`, `:881`) and never calls `windows` again.
- The first agent's call fills all N agents for every uncached example (`l8_pf.py:209-211`, `:197-203`), so a half-cached example cannot occur.
- Tags are `<split>/<content>/<gate>`; a new prompter per config; `reset()` before and `span_cache.clear()` after each split. `sent_cache` is a pure function of the example.
- After `_fill` the agent is on `tsend`; every caller sets its adapter explicitly (`l7_nagents.py:539`, `:884`, `:912`, `:927`, `:931`).
- Only `trunc` is stale across splits (finding 4).

**Q5. Readouts.** `silent1`, `second`, `pair_para`, `questions_changed`, `by_class`, `questions_all_sup_sent`, `capped_sent` are right. The misleading ones are in findings 4–6.

**Q6. Test coverage per rule.**

| Rule | Caught by the tests? |
|---|---|
| `s2` top-2, ties, titled format, cap 128 | Yes |
| `par` picks the paragraph by summed mass, ties, cap 192 | Yes |
| `par` sends all sentences | No (mutants 1, 2) |
| `g` strict `>` | Yes |
| `gp` only silenced slots speak | Yes |
| `gp` only windows sent under `g` are heard | Yes |
| `gp` title lines removed, normalised, at least 4 chars, first in shard order | Yes |
| `gp` one sweep | Yes |
| `gp` restricted `par` content | Yes for 2-sentence paragraphs only |
| `gp` restricted `s2` content | No (mutant 3) |
| `gp` hears the capped text | No test; no single-line mutant exists |
| Fallback gated and not in the sweep | Yes; whether it is heard is untested (mutant 14) |
| Untitled token offsets with a BOS | No (mutant 12) |
| `sup_hit` on capped windows | No (mutant 4) |
| tau fit, `--train` required for `gp`, `reset` per split, BSP equivalence | Only in `test_cli_tiny`, which needs peft |

**Q7. Late failures.** None found.
- Slots without spans or with an empty document region go to the fallback and never reach `st['score']`.
- Empty paragraphs give no spans and are skipped by the sweep.
- Short or empty normalised titles never match.
- Sentences without a paragraph give untitled windows.
- Windows over the cap are cut.
- Records and stats contain only JSON-safe types.
- Malformed rows stop before the model loads (`:310-311`).
- Memory: the sender pass is unchanged from BSP / SSH; reader and verifier see at most about 1,370 tokens at batch 16 / 32 without attention outputs.
- Time: spans are recomputed per config and split (no cache), which is small next to the 7,200 s cap.

## Surviving mutants

Mutants 1–15 survive the 5 model-free tests and my proxy when run. I expect them to survive `test_cli_tiny` too: the tiny rows have 2-sentence paragraphs, no cap, no untitled or fallback windows, and those stats keys are not asserted.

1. `:71` `return [r for r in idx if para[r] == best]` → `return [r for r in idx if para[r] == best][:SENT_M]` (EM of `par/*`)
2. `:64` `return idx` → `return idx[:SENT_M]` (EM of `par/gp`)
3. `:191` `chosen = choose(st['score'], it['para'], self.content, only=p)` → `chosen = choose(st['score'], it['para'], 'par', only=p)` (EM of `s2/gp`)
4. `:145` `... if (st['form'] == 'titled' and not st['capped']) else None` → `... if (st['form'] == 'titled') else None` (cut sentences counted as sent)
5. `:195` `capped=capped,` → `capped=st['capped'],`
6. `:195` `form=form,` → `form=st['form'],`
7. `:241` `informed_all_sup_sent=pct([(not s['silent']) and s['sup_n'] > 0 and ...` → `informed_all_sup_sent=pct([s['sup_n'] > 0 and ...`
8. `:237` `capped_sent=sum(1 for s in sent if s['capped'])` → `capped_sent=sum(1 for _e, _i, s in rows if s['capped'])`
9. `:235` `np.mean([s['n_sent'] for s in sent])` → `np.mean([s['n_tok'] for s in sent])`
10. `:239` `pct([s['sup_hit'] > 0 for s in inf])` → `pct([s['sup_hit'] >= 0 for s in inf])`
11. `:240` `s['sup_start'] == s['sup_n']` → `s['sup_hit'] == s['sup_n']`
12. `:139` `it['ids'][it['nb'] + it['spans'][r][0]:it['nb'] + it['spans'][r][1]]` → `it['ids'][it['spans'][r][0]:it['spans'][r][1]]`
13. `:229` `np.mean([s['silent'] for _e, _i, s in rows])` → `np.mean([s['silent1'] for _e, _i, s in rows])`
14. `:182` `if not st['silent1'] else ''` → `if not st['silent1'] and st['form'] != 'fallback' else ''`
15. `:146` `sup_start=int(sum(start))` → `sup_start=int(sum(whole))`

My two probes `test_long_paragraphs` and `test_cap_then_heard` kill mutants 1–4 when run.

## Not checked

- `test_cli_tiny`, including the PF-versus-BSP token equality and all of `main()` (read only).
- Real data and the real tokenizer: the duplicate-sentence rate, how often the substring match opens wrongly, cap rates, decode round trip. The rates above are estimates from numbers in appendices 30 and 34.
- GPU memory and wall time; the Q7 statements are from reading plus the BSP / SSH timings in the report.
- Whether two leases on the same GPU reproduce tau bit for bit (the judge checks it afterwards).
- `pf_judge.py`: only grepped to see which readouts it uses.

The reviewer's probe files (not in the repository): `mutate.py`, `mutate2.py`, `base\test_scen_review.py`, `base\test_proxy_review.py` in `<reviewer scratch>`.
