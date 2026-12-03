# Independent review of `l8_ssh.py` (D8-98 appendix 31, SSH)

Saved by the main session on 2026-12-03 from the reviewer agent's final message (the agent could not write files itself; the text below
is its report, unedited apart from this header). The reviewer saw the code and appendix 31, not the author's conclusions. How each
finding was handled is recorded in the launch appendix of the report (D8-98 appendix 33).

---

LAUNCH OK

**Verdict:** I found no bug in `l8_ssh.py` that changes a pre-registered number, lets gold reach what an agent sends, or breaks the comparison with the zero-training rules. What remains is one conditional bias in the launch-gate margin, a weak cross-GPU and provenance check, several unrecorded choices, and test holes.

## Reviewed versions

- **Code:** `scripts/claude_v342/l8_ssh.py`, sha256 `b04a60b21843392398ab627731337f5fb01dc267580d0c9557a0e2b0beddec03` (mtime 15:51:59 UTC, 770 lines). All line numbers below refer to this version; it was unchanged at 16:59 UTC.
- **Tests:** `scripts/claude_v342/test_l8_ssh.py` was edited while I reviewed. Mutation results are for sha256 `8558b9206a9f9f093de1ca6f9b28900240a13547187ba944a0a7f1d13a780b21` (mtime 16:35:05 UTC).
- **A transient test version failed unmutated.** The version with sha256 `4a9e7294…` (on disk about 16:33–16:35 UTC) failed at its line 650, `max(lens.values()) > cap`, because all eight oracle windows are 10 tokens. The current version dropped that clause and passes.
- **Test environment here:** CPU only, with a scratch stand-in for `peft` (my own minimal LoRA), forced eager attention, and `torch.cuda.is_available()` forced to False. Baseline: 12 passed. "Run" below always means this stand-in, not the remote environment.
- **Repository:** nothing written; `git status` is unchanged and no `l8_ssh` bytecode was created.

## Findings

1. **Launch-gate margin is biased toward SSH when a slot has no spans** (`l8_ssh.py:196-197`, `:400`, `:648`).
   - What is wrong: a slot with `ok == False` counts as not exact for every rule. The real `s2t/g` gate also silences fallback windows (`l8_bsp.py:173-185`), which is the exact empty set for an uninformed slot. SSH's fallback is never gated (`:447-449`).
   - Scenario: k uninformed dev slots with no spans and `none_logp > tau` inflate `margin_exact_over_top2g` by 100·k/2400; k = 24 gives 1.0 point of the 10-point gate.
   - Severity: changes a criterion number only if `dev.*.no_spans > 0`. I could not check the real count.
   - Fix: give `top2g` the choice `[]` for such slots, or require `no_spans == 0` before reading the gate.

2. **The cross-GPU check is one aggregate, and eval is not tied to ext's checkpoint or settings** (`:717-727`, `:596`, `:651-655`, `:676-679`, `:713`).
   - What is wrong: `diff` compares only `exact_all`, so opposite flips cancel. The `tsend` sha, `b0`, model, `max_ctx` and `ptr_layer` from ext are not carried through `fit/summary.json` or compared in eval.
   - Scenario: 15 dev slots turn exact and 15 turn inexact on the Ada; `diff == 0.0` and the check passes with nothing recorded.
   - Severity: readout / integrity.
   - Fix: carry those fields through fit and refuse on mismatch; store per-slot dev choices and report the number of changed slots.

3. **theta and head kind are chosen on the same 600 dev questions that give the gate rates** (`:636-648`).
   - What is wrong: nothing in the code; this is as registered. The SSH side of the margin is in-sample for two selected quantities, while `tau` for `top2g` is out of sample (`:563`, `:579-580`).
   - Severity: readout only. I expect the optimism to be small, but that is inferred, not measured.
   - Fix: record it; optionally add a cross-fitted theta readout.

4. **`fit_lin` records no convergence information and is almost unregularised** (`:331-346`, `:505`).
   - What is wrong: the penalty is `l2/(2n)` with `l2 = 1`, about 3.7e-6 at n ≈ 136k. The summary keeps only `train_loss`.
   - Measured on synthetic data:
     - 16,000 slots × 450 features, well conditioned: max|grad| 1.45e-7, identical `w` at 500 and 5,000 iterations.
     - 60,000 × 450, strongly collinear: max|grad| 9.0e-7 at 500 iterations against 6.6e-7 at 3,000, max|dp| 1.4e-4, zero decisions differ at theta.
   - Not verified on the real features. The `max_iter=15` mutant survives.
   - Severity: readout only on my evidence.
   - Fix: store the iteration count and final max|grad| in `fit/summary.json`.

5. **Test hole: which rows train the MLP is untested** (`:632`).
   - Scenario: mutants that train the MLP on dev, on fit+dev, or with a constant seed all survive. My local tiny run selects kind `mlp`, so a leak there would have reached the head.
   - Severity: test strength; the code is correct.
   - Fix: refit `fit_mlp(Xf, yf, seed, epochs=…)` in the test and compare.

6. **Test hole: the offline `ssh` readout is compared with itself** (`:177`).
   - Scenario: replacing the token-count feature by ones in `rule_choice` survives.
   - Severity: test strength.
   - Fix: recompute per-slot choices independently in the test.

7. **Test hole: the dev check is perturbed in one direction only** (`:722`).
   - Scenario: `ok = diff <= tol`, which accepts any drop on the evaluation GPU, survives.
   - Severity: test strength.
   - Fix: test both directions.

8. **Other surviving mutants.** They cover the shortened-prompt path, the exactness flags, `launch_gate` with `>`, a gated fallback, eval seed and `P.reset()`; names and lines are in the list below.
   - Severity: test strength; none is a defect in the reviewed code.

9. **A cut sentence ending in U+FFFD is never labelled** (`:93-94`; `l8_ptr.py:138-142` keeps the character in the span text).
   - Scenario (run): `sentence_labels` returns `([False], 2, False)` with the trailing `�` and `([True], 2, False)` without it. The slot becomes incomplete for every rule and one positive is lost.
   - Severity: readout only; shortened prompts only.
   - Fix: `.rstrip('�')` on `t`, and compare NFC forms.

10. **Two definitions of "exact"** (offline `:197` ignores the 128-token cap; eval-time `:455` requires `not capped`).
    - Scenario: three supporting sentences whose titled form is 140 tokens are exact in the fit summary and not exact in eval `windows.exact_all`.
    - Severity: readout only.
    - Fix: document it, or apply the cap offline.

11. **`eval` never reads `fit['launch_gate']`** (written at `:654`, read nowhere).
    - Scenario: one seed misses the gate and eval still runs.
    - Severity: cosmetic / operator procedure.
    - Fix: enforce in the launch script or add a `--require-gate` flag.

12. **Robustness** (severity: cosmetic).
    - `:298` `out.attentions[0]` raises IndexError when attentions are not returned (seen locally with sdpa on transformers 5.14.1). It is loud, and `l8_ptr.py:198` has the same dependence.
    - `:334`, `:352` the `sd` floor of 1e-6 would blow up a feature that is constant on the fit rows.
    - `:584-592` ext saves once at the end, so a crash loses the whole extraction.
    - `:694-699` the overlap check runs after `--limit-eval` truncation.

13. **`tau` for the offline `top2g` is refitted on the extraction machine** (`:579-581`, `:639`).
    - What is wrong: same procedure as BSP, but on a different lease from the BSP runs (appendix quotes −0.452), so bf16 differences can move it.
    - Severity: readout only.
    - Fix: report both `tau` values next to the margin.

14. **Deviations and specifications to record in appendix 31.**
    - Linear head: `l2/(2n)` form with `l2 = 1`, bias unpenalised, population-std standardisation with floor 1e-6, L-BFGS `max_iter` 500, history 20, strong Wolfe.
    - MLP: ReLU, Adam lr 1e-3, coupled weight decay 1e-4, 20 epochs, batch 2,048, float32, no early stopping.
    - More than 3 sentences pass: the 3 with largest p are sent, ties to the earlier sentence, in document order.
    - theta: fitted on the uncapped decision over all dev sentences with spans; candidates are the observed p; +inf with no positive. `theta_f1` is uncapped while `dev.ssh.f1` is capped.
    - Head kind: `mlp` iff dev AP(mlp) ≥ dev AP(lin) + 0.02, with tied scores entering AP together.
    - Fallback: ungated 64-token `ptr` window at `--ptr-layer`, plus an unlisted `untitled` form.
    - Dev check: `|diff| ≤ 1.0` on `exact_all` only; failure is exit 4 plus `DEVCHECK_FAILED.json` with no automatic refit, where the appendix says "report and refit".
    - No-span and incomplete slots count as not exact for every rule.
    - Labels: gold paragraph only, raw-text equality, duplicate goes to first occurrence, a cut sentence counts if it is a prefix of at least half.
    - Zero-training rules are recomputed from float32 per-head sums, so exact ties may resolve differently from `pointer_windows`.
    - `EPS = 1e-4`, `log(max(1, tokens))`, first 2 document tokens zeroed.
    - The dev extraction runs inside eval before VAL/fresh, so timing and peak-memory fields include it.

## Checked and found correct

- **Feature layout `l*H+h`** (`:303-306`): `test_features_contain_the_pointer` passes, and the transposed-layout, onset−1, wrong-none-logit and default-adapter mutants are killed.
- **`layer_score(mass, 16, H)`** equals the `pointer_windows` sentence score for base `ptr` up to float rounding (same onset row, same sink zeroing, same spans).
- **`span_paragraphs`**: 0 mismatches on 164 shards with a merging BPE-like fake tokenizer, including nasty titles. Not run with the real Qwen tokenizer.
- **`sentence_labels`**: labels only inside the gold paragraph, duplicate goes to first occurrence, a repeated supporting sentence needs two spans, uninformed shards are all False.
- **Pure helpers**: `fit_theta` (p ≥ θ, ties to the largest), `choose`, `top_m`, `avg_precision`, `pack`/`unpack`, `split_rows` (first 3,400 / last 600 by `s['q']`), `rule_readout` arithmetic.
- **`top2g`**: gate direction and strictness match `l8_bsp.py:173-174`; `tau` is fitted as in `l8_bsp.main` on `train[:150]`.
- **Fit/dev separation** (`:621-638`): both heads are fitted on fit rows only; kind and theta come from dev.
- **Gold leakage (question 2)**: `informed`, `lab`, `complete` and `sup_hits` feed statistics only. Sent ids depend on the prompt, head, theta and the agent's own shard titles. VAL/fresh never reach the head or theta; the id-overlap checks are at `:566` and `:698`.
- **Eval vs BSP (question 3)**: eval matches `l8_bsp.main` in seeding, checkpoint order, cue and yes/no ids, the `eval_belief` call, tag, cache key, `P.reset()` and `span_cache.clear()`.
- **Adapter state**: `sent_features` and the fallback `pointer_windows` leave the agent on `tsend`, and every later forward in `eval_belief` sets its role explicitly.
- **Scale, CPU part (question 5)**: `--job fit` on synthetic features of real size gives a 275 MB `feats.npz` and takes 14 s in total (lin 6.2 s, mlp 2.8 s).

## Unkilled mutants

85 mutants ran against all 12 tests of version `8558b920`; 65 were killed and 20 survive.

- `lin_maxiter` (`:331`): `max_iter=15`.
- `mlp_on_dev` (`:632`): MLP fitted on dev rows.
- `mlp_on_fit_and_dev` (`:632`): MLP fitted on fit+dev rows.
- `mlp_seed_const` (`:632`): seed fixed at 0.
- `ssh_choice_ntok1` (`:177`): token-count feature replaced by ones.
- `devcheck_one_sided` (`:722`): `diff <= tol`.
- `launch_gate_gt` (`:654`): `>` instead of `>=`.
- `spans_orig_none` (`:281`): `orig=None`.
- `extract_labels_not_shortened` (`:324`): `shortened` not passed.
- `label_half_gt` (`:94`): `2*len(t) > len(st)`.
- `windows_max_ctx_none` (`:428`): `max_ctx=None`.
- `extract_complete_true` (`:325`): `complete=bool(ok)`.
- `windows_exact_no_complete` (`:455`): `complete` dropped.
- `readout_nospan_unin_exact` (`:197`): no-span uninformed slot counted exact.
- `readout_incomplete_ok_for_unin` (`:197`): incomplete uninformed slot counted exact.
- `fallback_gated` (`:449`): fallback silenced when the argmax is none.
- `eval_seed_plus1` (`:681`): seed + 1.
- `eval_no_reset` (`:730`): no `P.reset()`.
- `eval_no_cache_clear` (`:745`): equivalent, because the tags differ per split.
- `sink_not_zeroed` (`:304`): equivalent in practice, because spans never cover the first 2 document tokens.

Newly killed by the current test version, compared with the 16:04 version: `features_max_ctx_none`, `exact_ignores_cap`, `eval_no_overlap_check`.

## What I could not check

- **Real data**: `heads_N4.jsonl`, train, VAL and fresh are not local. That leaves open the counts of no-span, incomplete and shortened slots, whether the last 600 rows are representative, and whether `sup` strings equal the sentences.
- **Real model and tokenizer**: the Qwen tokenizer, GPU memory and time for `ext`/`eval`, bf16 behaviour, and how far 3090 and Ada features differ.
- **Remote tests**: the "12 passed" result and anything depending on the real `peft`.
- **L-BFGS convergence** on the real features.
- **Launch arguments**: whether ext and eval will get identical `--max-ctx-tokens`, `--tsend-from`, `--b0-from` and `--ptr-layer`; no launch script for this arm was in scope.
- **Dependencies** beyond the functions `l8_ssh.py` calls.
