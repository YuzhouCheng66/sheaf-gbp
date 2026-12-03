LAUNCH OK

# Independent review of BSP (D8-98 appendix 29): `l8_bsp.py` and `test_l8_bsp.py`

Reviewer: a separate agent with no access to the author's reasoning, 2026-12-03 about 14:45–14:56 UTC. Reviewed (uncommitted working copies):

| file | sha256 at review |
|---|---|
| `scripts/claude_v342/l8_bsp.py` | `baccf9f78caa40d61017bfa1d687ceadfacff11a534ae4a146ca325c0d68b17a` |
| `scripts/claude_v342/test_l8_bsp.py` | `d338e11a5a83cfe5bf8e76fffa3aae057828a20648886d19f4a246b5a3abb82a` |

Verdict in the reviewer's words: "LAUNCH OK — no bug found that changes a pre-registered criterion number. The fixes below affect readouts and test
strength only; one data check should run before the lease." The reviewer ran the 5 tests without a model locally (no `peft`); everything about
`main` is from reading.

## What the reviewer checked and found correct

- `w64/a` against `ptr/64`: the `pointer_windows` call is argument for argument the one of `l8_bptr.py`; the cap is a no-op at 64 tokens, gate `a`
  never silences. Data slicing, tiny vocabulary, the position of `seed_all` and the order of the checkpoint loads match `l8_bptr.main`.
- Sentence mode: `k = SENT_FALLBACK_K * SENT_M = 64`, `sent_m=2`, `span_cache=` match `l8_ptr.messages_from_pointer`.
- Gate direction: `fit_gate(sc, un)` takes label 1 = uninformed = should fire; `silent = lp > tau` is the same side. tau = +inf never fires,
  -inf always fires.
- Oracle leak: `informed` drives `silent` only in the `o` branch; elsewhere it feeds statistics only.
- Cache keys: the `tag` of `main` is the label that `eval_belief` passes to `round1_answers`; `windows` runs once per (question, agent), so the
  gate lists hold exactly N x n entries per split.
- Adapter: `pointer_windows` leaves `tsend`; `eval_belief` selects `recv` / `verify` explicitly before every model call.
- Format: `ex['sup']` holds the same raw strings as the shard sentences, so `titled` equals `oracle_text(..., 'tsup')` when the picks are the
  supporting sentences, leading spaces included.
- Defaults: `--ptr-layer 16`, `--sel-layer 18`, `--k-ev 32`, `--max-ctx-tokens 900`.

## Findings and what was done (author, 15:00–15:20 UTC)

| # | finding | action |
|---|---|---|
| 1 | `sup_hits` over-counts (readout only): the 40-character rule fires on a title line that begins like the supporting sentence, on a cut sentence in a token window (bias toward `w64`), and on a short sentence inside another | FIXED. `sup_hits` returns two counts: `sup_hit` = the whole sentence (a titled window that was not cut: the sentence is one of the picked sentences of the gold paragraph; otherwise the whole normalised sentence is in the window text) and `sup_start` = the old 40-character rule. The window text is recorded for silent slots too |
| 2 | the strict `holders` check had never run on the real rows | DONE before launch, CPU, bigboy: VAL 1,000 / fresh 1,000 / the first 150 and 300 training rows: 0 bad rows; VAL and fresh ids disjoint |
| 3 | `locate_sentences` takes the first paragraph when a sentence repeats across paragraphs, uncounted | FIXED (counted): `n_assignments`, slot field `ambiguous`, statistic `ambiguous`. The first assignment in document order is still the one that is sent |
| 4 | no `type` in the records; the training file not in `summary['data']`; `shortened` dropped | FIXED: `type` per record, `data.train` (sha256, rows, rows used, first / last id), slot field and statistic `shortened` |
| 5 | inherited fields that mislead if quoted: `bytes` (assumes 32-token windows), `truncation` under fresh is cumulative, `capped` / `forms` count silenced windows, `empty_rate` is the silenced rate | `capped_sent` / `forms_sent` added (the windows that were sent); `bytes` and `truncation` are not to be quoted (appendix 30) |
| – | the anchor needs the batch sizes of the archived B-PTR runs | CHECKED: `gen_batch 16, eval_batch 16, score_batch 32, max_new_tokens 16, max_ctx 900, k_ev 32, sel 18, ptr 16, lora 16 / 32` in both (B-PTR summary on uk-linux against the BSP smoke summary); the stage script passes none of them |

Surviving mutants named by the reviewer, all killed now: `deliv` ignoring `silent`; "all" replaced by "any" (three places); the cap group
(`sup_hits` before the cap, cap skipped for titled windows, flag skipped, `>` to `>=`); `tokens_mean_nonempty` over all rows; the 40 -> 20 prefix;
`g_score` 0 and `g_arg` = fired; the default pointer layer; sel / ptr layers swapped in the prompter call; gate labels flipped; the last instead
of the first `select_n` training rows; `P.reset()` removed; the startup validation removed.

Not changed: `sent_cache` keyed by id without split (VAL and fresh ids are disjoint: checked); `--keep-preds` ignored; `--fresh` required
with `--splits val`.

## After the revision

| file | sha256 |
|---|---|
| `scripts/claude_v342/l8_bsp.py` | `7c8a092935875d02fa696a7950a369b1524536fa4df059ef16c3c0078a9f8248` |
| `scripts/claude_v342/test_l8_bsp.py` | `6b077b916e9655f20177bf8c61b1d900670fba87951a9fb4dab365419253e2c5` |

- Tests: 7 passed (bigboy CPU sandbox `runs/stage/v10`, with the tiny models); the 6 tests without a model also pass locally.
- Mutations (baseline first, in a sandbox copy): 44 of `l8_bsp.py` against the tests without a model: 41 killed at first, the 3 survivors
  (`informed_all_sup_start` computed from `sup_hit`; membership never used; `n_assignments` counting combinations) got tests, then 44 of 44
  killed. 16 of `main` against the command-line test (bigboy CPU): 14 killed, 2 survive: `tau` passed to every prompter (equivalent: only
  gate `g` reads it) and the summary `em` replaced by the `select_p` EM (the two coincide in the tiny runs; `em` comes from
  `l7_nagents.eval_belief`, and `bsp_judge.py` recomputes it from the records and stops on a difference).
- The revision was NOT sent back to the reviewer (the changes are the ones the reviewer asked for; none touches the windows that are sent or
  the EM). Check: the revised script on the 32 VAL questions of the first smoke (seed 342101, `w64/a`, `s2t/g`, `s2t/o`) gives the same
  tau and, for all 96 question-configurations, identical records (ok, candidates, verifier scores) and identical slots (silent, tokens, form,
  log p(none)).
