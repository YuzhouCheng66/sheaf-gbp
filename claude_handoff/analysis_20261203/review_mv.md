LAUNCH OK AFTER FIXES

# Independent review of MV (D8-98 appendix 20): `l8_mv.py` and `test_l8_mv.py`

Reviewed files (uncommitted working copies, not modified by this review):

| file | sha256 |
|---|---|
| `scripts/claude_v342/l8_mv.py` | `de22596e838cf96613ca5ec995065683775c46cd4eb685bbbb77ab354ec52c99` |
| `scripts/claude_v342/test_l8_mv.py` | `eed490dfc66d360bced7d2e65b87d7a312684f1ecfb284acba5c400dd08d27b5` |
| `scripts/claude_v342/l7_nagents.py` (reused, read) | `95fc55435951d59d196b88dd4e4ec4fc3689e31ab99facaa6d61b8dca7bad757` |
| `scripts/claude_v342/l8_bptr.py` (reused, read) | `cb55cc521bfb45059a72324b1c20360fdaf81725b2d4286b5c8f98e64d86a44e` |
| `scripts/claude_v342/l8_ptr.py` (reused, grepped) | `388345248a4e8eeef287e3cb9f02418b0749043dffde56c73b814bdbe7644426` |

Pre-registration read: `claude_handoff/OVERNIGHT_REPORT_20261021.md`, "D8-98 附录 20" (lines 5958-6005) and "附录 16" (5808-5870).
Everything executed ran on CPU with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""`, in the scratch copy
`C:/Users/27118/AppData/Local/Temp/claude/l8stage/review_mv_sandbox/`. Baseline there: `3 passed in 47 s`.

Summary: the experimental logic is correct. I found no leakage, no change to round 1, and no path by which the extra candidates alter
the base candidates' scores other than batch composition. The two must-fix items are about the run surviving to write its output and
about `ver_sum_base` being exact; neither changes the criterion number `em_variants.ver_sum`.

## Must fix

1. **`annotate` recomputes the picks from scores rounded to 4 decimals and raises when the result differs from the record:
   `l8_mv.py:134`, `l8_mv.py:145-150` (scores rounded at `l7_nagents.py:951`; the real pick is made on unrounded sums at
   `l7_nagents.py:157-158`).**
   - Why it matters. On GPU the model runs in bfloat16 (`l1_model.py:460`), so every score `logit(yes) - logit(no)` lies on a coarse dyadic
     grid (1/16 for logits in [8,16), 1/32 in [4,8), ...). Exact ties between the two best summed scores are therefore not rare, and
     appendix 20 itself expects tied questions. When a tied pair contains scores on the 1/32 grid or finer, `round(x, 4)` moves them
     by +-0.00005 in value-dependent directions, the rounded sums no longer tie, and the rounded arg max can be the later candidate while
     `judge` took the first. `annotate` then raises `recomputed ver_sum pick differs from the record` (`l8_mv.py:149-150`). This happens
     after the whole evaluation of a split and before anything is written (`l8_mv.py:264-276`), so the lease output is lost.
   - Evidence. Reproducer in the sandbox (`probe_round.py`): N=4, two candidates, scores `[[0.03125, 0.09375], [0.03125, 0], [0.03125, 0],
     [0, 0]]`; `judge` picks index 0 (exact tie 0.09375 / 0.09375), the record holds `0.0312 / 0.0938`, rounded sums `0.0936 / 0.0938`,
     and `annotate` raises. Simulation (`probe_round2.py`, independent Gaussian yes/no logits cast to bfloat16, 4 agents, 4 candidates):
     the rounded and exact picks disagree on 0.049 % of questions for logits ~N(6,2), 0.031 % for N(10,3), 0.0015 % for N(14,3), 0 for
     N(20,4). Over the 2,000 questions of one run that is a crash probability of roughly 0.62 / 0.46 / 0.03 / 0. I could not measure the
     real logit magnitudes (no B-PTR predictions on this machine), so the true risk is somewhere in that range. The tiny model of the
     tests is float32, so the tests cannot see this.
   - Second consequence, silent. `ver_sum_base` and `pick_base` (`l8_mv.py:148`, `:151`) are computed from the rounded scores, so on
     exactly those tied questions they are not "the arg max over the first n_base columns with the tie rule of `argmax_first`" on the
     numbers the judge used. The effect is at most a few questions (<= 0.1-0.2 points), inside the 0.3 tolerance, but it is avoidable.
   - Fix (tried in the sandbox copy `review_mv_sandbox/fix/`, the three tests still pass). Let `Extended` also wrap `L7.judge`, which
     `eval_belief` calls as a module global (`l7_nagents.py:947`), store `out['fused']` (the unrounded sums) per question id, restore it
     in `__exit__`, and in `annotate` use `ssum = np.asarray(ext.fused[r['id']])` for both `pick` and `pick_b`:
     ```python
     # __init__:   self.fused = {}
     # __enter__:  self._judge = L7.judge; base_judge = self._judge
     def judge(ex, *a, **k):
         out = base_judge(ex, *a, **k)
         self.fused[ex['id']] = [float(x) for x in out['fused']]
         return out
     L7.round1_answers, L7.union, L7.judge = round1, union, judge
     # __exit__:   L7.round1_answers, L7.union, L7.judge = self._round1, self._union, self._judge
     # annotate:   ssum = np.asarray(ext.fused[r['id']], dtype=float)   # then a loose check |ssum - S.sum(0)| <= 1e-3
     ```
     A smaller alternative without a third patch: `pick = U.index(r['picks']['ver_sum'])`, `pick_b = pick if pick < nb else
     argmax_first(rounded sums[:nb])`, and count the questions whose two best rounded base sums are within 4e-4 as "rounding-ambiguous".
     Either way, add a unit test with the reproducer above.

2. **Nothing is on disk until all post-processing of a split has succeeded, and `--ref` is first opened after the evaluation:
   `l8_mv.py:263-276` (order: `eval_belief` -> `annotate` -> equality check `:268-269` -> `compare_ref` `:270-271`, `:183` -> `jdump` `:276`).**
   - Why it matters. Any exception in `annotate` or `compare_ref` (item 1; a wrong or missing `--ref` path; a ref file without `picks` /
     `ver_scores`) discards the evaluated split. A mistyped `--ref` is only discovered after the VAL evaluation. Views are loaded before the
     model (`l8_mv.py:243-245`), `--ref` is not.
   - Fix. (a) Before the model is loaded, check that `args.ref.replace('{split}', s)` exists and parses for `val` and `fresh`.
     (b) Write the raw records immediately after `eval_belief` returns (for example `preds_{split}_mv_k{K}.raw.json`, plus `out` as
     `eval_{split}.raw.json`), then annotate and write the final file. (c) Wrap `compare_ref` so that a failure is stored as
     `mv['ref'] = dict(error=...)` instead of aborting.

## Should fix

1. **`load_extras` checks only that the ids exist (`l8_mv.py:57-76`).** Not checked: the view comes from the same seed / same checkpoints
   (the pre-registration requires "同一组检查点"), the same N, the same question (gold), and the record shape.
   - A view file of the other seed, or of an N=2 run with the same ids, is accepted silently. Cross-seed answers would add candidate
     diversity that the pre-registered arm does not have. It is auditable afterwards (`views` and `view_files` with sha256 are in the
     summary, `l8_mv.py:75`, `:283`), but cheap to prevent: read `summary.json` beside each view file and refuse when `seed` or `n_agents`
     differ from the run (also compare `recv.sha256` for the two B-PTR views); refuse when `len(by[i][field]) != N`; refuse when
     `by[i].get('gold') != ex['answer']`.
   - `for c in list(lst)[:1]` (`l8_mv.py:72`): if a file stored a flat list of strings, `list('Paris')[:1]` is `'P'` and the run would
     silently verify single characters. The real files (`cands` and `own_cands` from `eval_belief`, `l7_nagents.py:950-952`) are lists
     of one-element lists, so this does not bite today; add `isinstance(lst, list)`.
   - `by = {r['id']: r ...}` (`l8_mv.py:64`): a repeated id in a view file is resolved silently (last wins); assert `len(by) == len(recs)`.
2. **`wire_bytes_extra` (`l8_mv.py:163`, `:177`) undercounts and mixes two things.**
   - `extra_bytes` sums the strings of `U[nb:]`, the globally de-duplicated new candidates. An agent cannot know that another agent
     proposes the same string, so what is sent is every non-empty extra answer of every agent that differs from that agent's own round-1
     answer (up to 3 x N strings), times N-1. `belief_bytes` counts the base candidates this per-agent way (`l7_nagents.py:231`). Report
     both numbers (`extra_candidate_bytes_unique`, `extra_candidate_bytes_sent`).
   - The second term, `N * (k_win - k_ev) * 2 * (N - 1)`, is the correction of the known `belief_bytes` window miscount (appendix 16
     section 4). It applies to B-PTR equally, so it is not "extra" relative to B-PTR. Keep it as a separate field
     (`window_bytes_correction`), otherwise a readout that adds `wire_bytes_extra` to MV and compares with the hand-corrected B-PTR
     value is fine, but one that compares with B-PTR's `summary.json` value attributes 768 B of window bytes to the multi-view step.
   - Not a criterion (MV does not claim to be cheaper).
3. **Readout fields that are no longer comparable with B-PTR's `summary.json`, although they carry the same names** (all computed by
   the unchanged `aggregate` over the extended union): `verifier.by_rel.*.auroc`, `verifier.positive_rate`, `verifier.prior`
   (`l7_nagents.py:177-178`, `:206-220`); `em_variants.ver_self*`, `ver_select`, `ver_prior`, `ver_prior_half`, `ver_informed`,
   `ver_owner` (`l7_nagents.py:158-167`); `em_by_owner.*.ver_sum` / `ver_owner` (`:204`); `know.know_wins` (`:201`);
   `bytes.score_bytes_*`, `message_bytes`, `wire_bytes` (`:232-234`, extended scores but base candidate strings only). For the
   like-for-like verifier AUROC use `mv.auroc.base`. `timing.total_s_per_example` (`:959-960`) contains the extended verification but
   not the round 1 of the three extra views; that has to be added by hand from the three source runs, as appendix 20 says. A line in the
   result appendix listing these is enough; alternatively write `comparable_with_bptr=False` markers.
4. **Add the number of exactly tied questions to the readout** (two best unrounded sums equal, for the base union and for the extended
   union). It is free once must-fix 1 is in, and it turns "批内排布不同可能带来极少数平分题的差异" into a count when `ver_sum_base` is
   compared with REF.
5. The equality check `l8_mv.py:268-269` is redundant with the per-record check in `annotate` and is one more way to abort before the
   records are written; after must-fix 2 it is harmless.

## Known gaps in the tests

Mutation check: 26 mutants of `l8_mv.py`, each in its own scratch copy, full test file run for each. 7 killed, 19 survived.

Killed: base pick taken over the full union (m01); no de-duplication in the patched `union` (m02); `k_win` / `k_ev` swapped in the
`PtrPrompter` call (m15); registry by value instead of `id()` (m18, by the unit test only); extras inserted before the base union (m21);
`ext_any` computed on the base union (m24); extra bytes over the whole union (m26).

Survivors that matter:

| mutant | what it shows |
|---|---|
| m22: `rows` gets `ok_base = labels[pick]`, so the summary `ver_sum_base` equals `ver_sum` | In the tiny data the extended pick and the base pick are never of different correctness, so the number the reproduction check relies on is not separated from `ver_sum` by any assertion (`test_l8_mv.py:141-146` pass trivially). |
| m17: record field `ok_base = labels[pick]` | Same cause; the per-question field used for the paired bootstrap is untested in the case that matters. |
| m14: `use_none=True` (MV would run ptrn instead of ptr) | The tiny model never decides "(none)", so the "no views = B-PTR ptr" regression cannot tell ptr from ptrn. |
| m16: `ptr_layer` replaced by `sel_layer` | The test passes `--sel-layer 1 --ptr-layer 1`. Use two different layers. |
| m11: a view is listed once per proposing agent in `src` | `per_view` double counting when several agents of one view give the same new answer (the common case on real data) is not tested. |
| m06, m10: `picked_correct`, `new_correct` | Not asserted at all. |
| m07: base / extra AUROC swapped | `mv.auroc` is not asserted at all. |
| m08: extra candidate bytes multiplied by 0 | `wire_bytes_extra` is asserted only in the no-views case, where the term is 0. |
| m09: `rescuable` without the `ext_any` condition | The fabricated view always contains the gold answer, so `ext_any` is 100 % and the condition is never exercised. |
| m12, m13, m23, m25: `pick_extra.em`, `rescuable.picked_correct`, `cond_select` denominator, `pick_changed` | Not asserted. |
| m20: `compare_ref.same_base_pick` computed from the full pick | Asserted only in the no-views case. |
| m03 / m04: empty-answer guard removed in `union` or in `load_extras` | Each guard hides the other (redundant); only removing both would be caught. Harmless. |
| m05: the `[:1]` slice removed; m19: view order reversed | Test views have one answer per agent; order only matters for ties among extras. Low importance. |

Not covered by any test, mutation aside:
- The rounding / exact-tie path of must-fix 1 (float32 tiny model).
- The own-arm fields of case (b): `own_union`, `own_scores`, `own_cands`, `p`, `prior_scores` are not compared with the B-PTR
  records, so contamination of the no-evidence arm would be caught only by the unit test `test_extended_registers_only_round1_lists`.
- View files of another seed, another N, another question set with the same ids, or with a flat `cands` list.
- A missing `--ref` file.

The cheapest way to close most of these is one pure-function test of `annotate` on four or five hand-built records (a base-correct
question lost to an extra candidate, a rescued question, a candidate proposed by two views and by two agents of one view, an exact
tie between a base and an extra candidate, the reproducer of must-fix 1) with every field of the returned dict asserted.

## What I checked and found correct

1. **Round 1 is unchanged.** The wrapper calls the original `round1_answers` with the same arguments and only reads its result
   (`l8_mv.py:92-98`). Windows, prompts, greedy answers, `cids` and therefore `select_p` (`l7_nagents.py:910-918`) do not depend on the
   union. `PtrPrompter` is built exactly as in B-PTR for `ptr` (`l8_mv.py:260` against `l8_bptr.py:155`, `use_none=False`). The label
   `val/mv/k64` is used only as a cache key (`l8_bptr.py:48`, `:61`). The no-views run reproduces the B-PTR records field by field in
   the test (`union`, `cands`, `picks`, `ver_scores`, `em_variants`, `doc_ctx`).
2. **The patched `union` fires only on the round-1 lists.** During an MV run `union` is called in two places: `l7_nagents.py:880` on
   `cands[ex['id']]`, the very object that `round1_answers` returned and the wrapper registered, and `l7_nagents.py:930` on a list built
   on the spot for the own arm. `l8_ptr.py`, `l8_bptr.py`, `l1_model.py` and `Prompter` do not call `union` (grep). The `id()` registry
   is sound: registered lists are kept alive by `ext.keep` and by the `cands` dict, so a temporary list cannot receive a registered id;
   a new `Extended` is created per split; repeated question ids are refused (`l8_mv.py:241-242`); `eval_belief` does not copy the lists.
   If a later change of `l7_nagents` copied them, `union` would stop firing and `annotate` would fail loudly with a `KeyError` on
   `ext.base_n` (`l8_mv.py:130`) rather than silently returning B-PTR.
3. **`judge` / `aggregate` with a union larger than the agents' answers.** `idx` is keyed by normalised string and the extended union has
   unique normalised keys (base de-duplicated by `union`, extras by `seen`), so `top_idx`, `agent{i}`, `select_p`, `vote`
   (`l7_nagents.py:154-155`, `:168-169`) point at the right base columns. `either`, `informed_either`, `all_correct`, `agree`,
   `know_case` (`:171-176`) depend only on the agents' own answers and are unchanged. `ver_sum` is the first arg max of the unrounded
   sums over the whole extended union (`:157-158`), which is the pre-registered quantity. `union.any_correct` and `union.size_mean`
   (`:199`) are over the extended union, as the readout needs. `score_verify` is called for every (agent, candidate) pair of the
   extended union (`:886-896`), so there is no partial scoring.
4. **`annotate`.** Apart from must-fix 1: `ver_sum_base` uses `argmax_first` on the first `nb` columns (`l8_mv.py:148`), the same tie
   rule as `judge`; ties between a base and an extra candidate go to the base candidate (base columns come first), which is
   conservative for MV. `src` (`:137-144`): every extra member of the union is one of the strings of `extras[qid]` with a non-empty
   normalised form, and `prop` is keyed by the same normalisation, so an empty `src` cannot occur; a base candidate whose normalised
   form is empty is labelled `base`. `per_view` counts a new candidate for every view that proposed it (multi-attribution, once per
   view). `rescuable`, `pick_extra`, `cond_select`, the two AUROCs (pooled over agents, base columns against extra columns) are as
   named. `extra_candidate_bytes` is as coded (see should-fix 2 for what it leaves out).
5. **`load_extras`.** View order then agent order; top-1 of each agent; answers with an empty normalised form are skipped (the
   pre-registration says "空串不收"); a missing id or field stops the run before the model is loaded; `{split}` is substituted per split.
6. **Leakage and fairness.** The gold answer enters only `ok` / `labels` after the picks (`l7_nagents.py:170-172`, `l8_mv.py:146`).
   `informed_of` and `owner` feed `ver_informed` / `ver_owner` only, not `ver_sum`. The view fields are model outputs. Prompts are built
   from the windows alone (`l7_nagents.py:887`), each (prompt, candidate) pair is scored independently, padding is on the right, so the
   extra candidates can change a base score only through batch composition in `score_verify`. Nothing is sampled.
7. **Restoration.** `__exit__` restores both functions on success, on an exception and on `M.Deadline` (tested).
8. **CLI.** `parse_views` handles Windows drive letters (`rsplit(':', 1)`), refuses the name `base`, repeated names and unknown fields.
   `--keep-preds` is enforced, `summary.json` is never overwritten, `l8_mv.py` is in `scripts_sha`.

## What I could not check

- Anything with the real model: magnitude and grid of the real verifier logits, the real rate of exact ties (and so the real
  probability of must-fix 1), GPU memory, the run time against the 12,600 s cap (verification and prior calls grow by about 3.9 / 1.6).
- The real view files (`runs/l7/VER-N4-s*/preds_{split}.json`, B-PTR `preds_{split}_ptrn_k64.json` and `preds_{split}_ptr_k64.json`):
  they are not on this machine, so their format, ids and seed were not inspected. Only the code that writes them was read.
- The launch command. `l8_mv.py` inherits B-PTR's parser defaults, and `--ptr-layer` defaults to 20 (`l8_bptr.py:77`), while both N=4
  B-PTR runs used 16 (appendix 16). `--ptr-layer 16`, `--k-ev 32`, `--max-ctx-tokens 900`, `--k-win 64`, the same `--b0-from` /
  `--tsend-from` / `--recv-from` / `--verify-from` as the B-PTR run of the same seed, and view paths of the same seed have to be right
  on the command line; nothing in the code enforces them. The `--ref` comparison (`same_base_union`) in the real-model smoke run is the
  check that would reveal a wrong value.
- Reproduction across hardware. REF was measured on two RTX 5090 machines (uk-linux, ic); MV is scheduled on the Ada cards of bigboy.
  Greedy answers and bfloat16 scores can differ on a few questions between GPU types, so `ver_sum_base` may miss REF by more than
  batch-composition ties alone. The pre-registered rule (|difference| <= 0.3, otherwise use this run's `ver_sum_base`) covers it; the
  in-run paired difference MV - `ver_sum_base` is the cleanest effect estimate in either case.
- No independent second review of this review; the mutation list is mine and not exhaustive.
