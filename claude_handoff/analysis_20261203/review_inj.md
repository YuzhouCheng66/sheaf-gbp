# Review of `l8_inj.py` (D8-98 appendix 5, same-layer injection) before launch

**Verdict: LAUNCH OK AFTER FIXES**

No blocking defect was found: nothing in `l8_inj.py` makes the INJ-ONSET / INJ-END / shuf / none numbers wrong or biases one arm.
The fixes are three small guards (F1-F3, about 15 lines, to be applied before the file is pinned, because the pin freezes it for both
seeds) and three launch-side conditions (F4-F6). On uk-linux and bigboy the file as it stands would give valid numbers; on ic I could
not exclude a silent failure (different library versions), see F1 / F6.

Reviewed: `l8_inj.py` (sha256 6a41a4bd...), `test_l8_inj.py`, and the code they call in `l8_onset.py`, `l1_model.py`, `l7_nagents.py`,
against appendix 5 of D8-98. Environment of every run below: CPU, torch 2.15, transformers 4.52.4, peft 0.19.1 (= uk-linux and
bigboy; NOT ic, which has transformers 4.51.3 / torch 2.7.1 / a copied PEFT). The 3 unit tests pass (55 s). Throw-away checks are in
`C:\Users\27118\AppData\Local\Temp\claude\23fc9ab3d1536477\160d1fa0-6b2e-4733-9167-0e4000fcc081\scratchpad\review_inj\` (rv1.py ... rv6.py);
they use a tiny Llama and a tiny 4-layer Qwen3 without BOS, float32 and bf16. No GPU, no ssh, no source file edited.

---

## A. Confirmed findings (reproduced or traced line by line)

### F1 [should-fix] No per-call evidence that a receiver pass was patched; one cumulative `hooks_fired`
- **Where**: `l8_inj.py:54-55` (shape heuristic returns silently), `:60` (single counter), `:132-135` (evaluation), `:250` (summary).
- **What**: the hook patches only if the block output is `[B, T]` of the plan; otherwise it returns without a trace. The summary holds
  one total over pre-readout + training + VAL + fresh + shuf. Training contributes about 20,000 of about 21,664, so a missing 504
  (one evaluation never patched) is invisible unless someone does the arithmetic. The training count also depends on torch internals:
  measured here, the checkpoint recomputation re-enters the hook but the early-stop exception is raised inside `index_put`, before
  `n_patched += 1`, so the count is exactly 1 per (step, agent, layer); another torch may count 2.
- **Failure scenario**: a transformers version whose `generate` does not run the prompt as one `[B, T]` pass (I could only test
  4.52.4; ic runs 4.51.3). Training is patched, evaluation is not: VAL = none = shuf to the last digit, which is exactly the
  pre-registered CHANNEL-NO-INJ outcome and would be read as a result.
- **Minimal fix**: in `eval_inj`, `n0 = inj.n_patched` before `ag.generate`, then `if Hs is not None and inj.n_patched - n0 != L: raise
  RuntimeError(...)`; in `train_inj` after `ag.loss`, require an increase of at least `L`; store the per-phase counts (pre, train, val,
  fresh, shuf, none) in the summary instead of one total.
- **Check for a finished run of the current file** (torch where recomputation is not counted): `hooks_fired == N * L * (ceil(pre_n /
  gen_batch) + steps_done + 2 * ceil(n_val / gen_batch) + ceil(n_fresh / gen_batch))` = 21,664 for the defaults with 1,000 / 1,000.

### F2 [should-fix] END arm: the own-answer cache is neither required nor recorded
- **Where**: `l8_inj.py:102` (silent fallback to live generation), `:262-268` (no argument check), `:247-250` (no summary field).
- **What / reproduced**: `main(... --arm end)` without `--answers-from` runs to the end and the summary has no cache field (rv5). The
  same happens for any batch containing an id missing from the cache (other train file, `--limit-train`).
- **Failure scenario**: the queue line of INJ-END lacks `--answers-from`. Live generation costs 2.66 instead of 1.95 s/step (appendix 2),
  the soft stop at 5,100 s cuts training near step 1,850 of 2,500 (cosine lr still about 17 % of peak) while INJ-ONSET completes.
  The single-variable comparison is broken; only `steps_done` shows it, not the cause.
- **Minimal fix**: `if args.arm in ('end', 'first') and not args.tiny and not args.answers_from: raise SystemExit(...)`; count cached
  rows in `states_of` only for these arms and write `sender_answers_cached_rate` (must be 1.0).

### F3 [should-fix] The empty-answer fallback rate of END is dropped at evaluation
- **Where**: `l8_inj.py:123` (`Hs, _ = states_of(...)`), `:148-150` (no field); the fallback itself is `l8_onset.py:97`.
- **What**: for END an empty own answer reads the ONSET position. Training reports `train.n_empty`; evaluation reports nothing
  (`l8_onset.eval_round1` does: `n_empty_sender_answers`).
- **Failure scenario**: x % of VAL sender rows are empty, so x % of the "end" states are onset states; INJ-ONSET minus INJ-END is pulled
  toward NEUTRAL by an unknown amount.
- **Minimal fix**: return the count from `states_of` in `eval_inj` and store `n_empty_sender_answers` per evaluation.

### F4 [should-fix, launch] Pin and deployment
- **Where**: `l8_lease.sh:25-26,41`; local `l8_onset.py` is 6635d3da..., the servers pin e858951f...
- **What**: `l8_inj.py` is not in `scripts/l8_pins.txt` (the lease aborts an unpinned runner). The local `l8_onset.py` differs from the
  pinned one by the probe line only (`git diff b8f5885`: line 331); everything `l8_inj` imports from it (`sender_states`, `recv_pieces`,
  `stack_others`, `build_parser`, `HINT`, `SLOT_POST`, `TINY_WORDS`) is identical in both.
- **Failure scenario**: uploading the local `l8_onset.py` together with `l8_inj.py` to a machine whose queue still runs makes every
  remaining lease abort ("scripts differ from l8_pins.txt").
- **Minimal fix**: upload only `l8_inj.py` (and the test), append its sha to `l8_pins.txt`, leave `l8_onset.py` as pinned until that
  machine's queue is done; both INJ arms of a seed on the same machine under the same pins.

### F5 [should-fix, launch] Queue-line conditions that the script cannot check
- `--answers-from runs/l8/OWN-N2-s<seed>` on the END line (F2); the OWN run must come from the same machine.
- `--keep-preds` on every line: the paired interval for INJ-ONSET minus shuf needs `preds_val.json` and `preds_val_shuf.json`
  (`l8_inj.py:244-245` writes the control predictions, which `l8_onset.py` did not).
- `--train` = `train7_N2.jsonl` (B0 never saw it); `--b0-from` of the same seed.

### F6 [should-fix, launch] ic is untested
- **Where**: the version-dependent lines are `l8_inj.py:53-55` (block output type and first-pass shape) and `:192` (recomputation).
- transformers 4.51.3 / torch 2.7.1 / PEFT of unknown version; a silent no-patch there is the scenario of F1. Run `test_l8_inj.py` with ic's interpreter on CPU before its first INJ
  lease: it covers the first-pass shape of `generate` (`n_patched == n1 + L`), the checkpoint recomputation through the hook, and the
  gradient equality with and without checkpointing.

### F7 [note] Traceability gaps and small deviations from the text of appendix 5
- No data-file sha, no `P.trunc`, no `lora_targets` in the summary; no progress line during evaluation.
- `complete: True` is written even after a soft stop (reproduced: stop at step 0 gives `complete True`, `train_complete False`); judge
  by `train_complete` and `steps_done`.
- `trainable.pt` stores the placeholder and gates in fp16 (`:228`); the exact gates are in the summary; a re-evaluation from the file is
  not bit-exact.
- Placeholder initial value = mean of the first 20,000 token embeddings (`:309`), not of the whole vocabulary.
- Placeholder and gates train at `--lr-proj` 1e-3; appendix 5 only states the LoRA rate. Write it in the result appendix.
- `--job` is inherited from `l8_onset.build_parser` and ignored.

### F8 [note] Unit-test gaps (each covered once by the throw-away scripts, all passed)
- Only L = 1 on a 2-layer model: the mapping layer index -> placeholder -> block is untested with several layers (rv3 / rv6: L = 3 on a
  4-layer Qwen3; own-state injection is an exact no-op, states of layer l-1 or l+1 are not; permuting layers changes the output).
- Generation is only counted, not checked functionally (rv6: with the same injected vectors the first-answer-token distribution of the
  training path and of the generation path agree to 5e-7; a plan shifted by one position or rolled by one row does not).
- Nothing asserts that evaluation ignores the cache (rv5, poisoned cache), that only lrecv / placeholder / gates move (rv1), or that the
  placeholder positions are where the placeholder embedding sits under both paddings (rv4).

---

## B. Suspicions (not confirmed)

- **B1 Soft-stop margin.** The pre-readout runs inside the lease before training: about 85 s (onset) or 110 s (end, the sender
  decodes) from the appendix-2 timings. With 2,500 x 1.95 s + 55 s load, training ends at about 5,015 / 5,040 s against a soft stop of
  5,100 s (margin 1.2-1.7 %). A 2 % slower step cuts both arms, END a few steps earlier. Harmless numerically (cosine lr is under 1 %
  of peak in the last 5 % of steps) but it is an unequal `steps_done` to report. Suggest a soft stop of 5,400 s for INJ leases
  (the four evaluations after training need about 620 s onset / 900 s end, still inside the 7,140 s deadline).
- **B2 PEFT on ic.** With peft 0.19.1 `add_adapter` up-casts the new adapter to float32 (`peft_model.py:1093`; rv3: lrecv float32 on a
  bf16 base). An older PEFT leaves lrecv in bf16, and AdamW updates of 1e-4 x schedule fall below bf16 resolution for much of the run.
  That would confound machine with seed for every L8 arm on ic (not specific to INJ). One-line check on ic:
  `print({p.dtype for p in ag.roles['lrecv']})`.
- **B3 Shared gradient clip.** The clip at 1.0 is over LoRA + placeholder + 4 gates; a gate's gradient is the inner product of an
  un-normalised residual state with dL/dvec and may dominate `gnorm`. Adam renormalises, so the LoRA step stays about lr; the logged
  `gnorm` is just not comparable with `l8_onset`'s. Watch `gnorm` and `gate` in the log. Not measurable on a tiny model.

---

## C. The eight questions: what was traced and what it showed

1. **Hook positions.** `slot_plan` (`:88-94`) uses the formula of `Agent.assemble` (`l1_model.py:487-499,507`) for both paddings;
   rv4: plan positions = rows whose input embedding is the placeholder, right and left padding, unequal prompt lengths. Generation:
   block passes are `[(5, 111), (5, 1) x 5]`, exactly L hooks fire per `generate`. Stale plans: instrumented (rv5), the plan is `None`
   during every sender pass in training, evaluation, shuf, and after the run; every `set` is followed by `clear` on the non-exception
   path. Evidence in the summary: insufficient, F1.
2. **hidden_states indexing.** `modeling_qwen3.py:459-484` (4.52.4): `hidden_states[l]` is appended before block l, i.e. the output of
   block l-1; `[n_layers]` is post-norm and is refused (`:41`). `sender_states` reads `out.hidden_states[l]` (`l8_onset.py:105`). Same
   convention on both sides; confirmed by the exact no-op of own-state injection and the sensitivity to l +/- 1.
3. **Gradient checkpointing.** The hook is inside the checkpointed call (`GradientCheckpointingLayer.__call__`). Clearing the plan
   before `backward` raises `CheckpointError` (66 vs 64 saved tensors): loud, not silent; the code clears after `backward` (`:192-193`).
   Gradients of gates, placeholder and LoRA are identical with and without checkpointing (float32, bf16, bf16 + CPU autocast: relative
   difference 0). Per-agent backward equals one backward of the mean loss. dtype: `vec.to(h.dtype)` matches; CUDA autocast itself
   could not be run here.
4. **Adapter roles.** rv5: sender passes run on `default`; receiver loss runs on `lrecv` in train mode with lrecv trainable and default
   frozen; receiver generation runs on `lrecv`. rv1 (tiny model): optimizer groups = the 28 lrecv tensors at 1e-4 and `inj_state.ph` +
   `inj_state.gate` at 1e-3; after 3 steps lrecv, placeholder and gate moved, default LoRA and base did not (max change 0.0). `use()` never touches
   `inj_state`.
5. **Leakage / fairness.** Sender prompts carry no gold answer (`target=None`); END states come from the sender's own cached (training)
   or generated (evaluation) answer. Evaluation passes `cached=False`: a cache poisoned with VAL ids was never read. shuf: source offset
   exactly 7, with that question's own generated answer. Training batches equal `batch_stream(train, batch, seed + 3)`.
6. **Pre-readout.** Runs before `train_inj`, receiver = lrecv just copied from B0, gates 1, placeholder at its initial value, injection
   on vs off on `val[:pre_n]`. Matches appendix 5.
7. **main().** Tiny end-to-end runs write the summary for both arms; soft stop at step 0 and a past deadline behave (summary with
   `train_complete False`; `INCOMPLETE.json`, exit 3). No key collision in `dict(..., **res)`. `trainable.pt` is saved before the
   evaluations. `SCRIPTS` lists the six files that exist. Gaps: F1-F3, F7.
8. **Against `train_loop8` / `eval_round1`.** Same parser defaults (2,500 steps, batch 8, lr 1e-4 / 1e-3, warm-up 100, clip 1.0, no
   weight decay, LoRA dropout 0), same stream seed, same optimizer and schedule. Differences, none unfair between the two INJ arms:
   one backward per agent (equivalent); sender states computed outside autocast in training (same as at evaluation); 4 placeholders
   instead of 5; evaluation omits `all_correct`, `agree_all`, `n_empty_sender_answers`.

## D. First things to read when the runs finish
- `train.steps_done` equal for the two arms of a seed, `train_complete` true; END: cache rate 1.0 (after F2), small `n_empty`.
- `hooks_fired` equals the formula in F1 (or the per-phase counts after the fix).
- `preds_val.json` differs from `preds_val_none.json`; three identical EMs (VAL, shuf, none) mean "not patched", not "no channel".
- `pre.none.em` and `controls.none.em` should sit near the own-shard level (probe: 42.15 on VAL, seed 342101).
