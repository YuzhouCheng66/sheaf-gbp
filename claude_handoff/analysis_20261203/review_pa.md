# Review of `scripts/claude_v342/l8_pa.py` (D8-98 appendix 38 / 39, batch PA)

**Verdict: LAUNCH OK AFTER FIXES.**
The training path itself is sound: I found no way for `recv` or `verify` to be a no-op again, to train the wrong adapter, or to be
evaluated with the wrong adapter, and no gold leak into what `a` / `k2` / `n` send. What `l8_pa.py` does not do is tie the jobs
together: it accepts, with exit 0 and `complete: true`, a verifier trained on half the rows, a reader stopped at 25 % of its steps,
candidates made with another message format, and a reader paired with the verifier of another arm (F1-F4).

`pa_stage.sh` and `pa_judge.py` appeared while I was reviewing (see the next section). For the **RT / Z chain on uk-linux / ic** they
close most of this from outside: the stage script writes every command explicitly and the judge refuses an RT label when one of the
conditions fails. So no wrong label can come out of that chain through F1-F4; what is left there is lost GPU time and three small
holes in the judge. The fixes I would make before the launch:

1. **Smoke on a 5090 with at least 60 `recv` steps and at least 60 `ver` steps** (today: "a few" and 20, so the watch never looks
   on the real model), and read three numbers against the caps: `recv` <= 2.45 s/step for 2,500 steps before the soft stop at
   6,300 s (above about 2.75 s/step the 90 % rule fails by construction); `ver` <= 4.9 s/step (1,250 steps before the same soft stop; 5.5 for 90 %);
   `gen` <= 0.70 s per row (10,000 rows before the hard deadline at 7,090 s), with room to spare.
2. **Stop the chain on a reader the pre-registration forbids** (F3): the queue only asks for the predecessor's `summary.json`, and a
   reader soft-stopped below 90 % writes one with `complete: true`. GEN1, GEN2, VER, RTa, RTr then run (five leases) before the
   judge says "no label". Five lines in `l8_pa.py` (not pinned yet): `gen` / `ver` refuse a `--recv-from` whose `ck['train']` is
   below 90 %.
3. **Judge**: check `msg == 'par/a'` and the `tsend` sha of the `gen` runs too, and do not print the `bytes` field of the summary
   (F8) next to the correct `messages` numbers.
4. **Arm RK (bigboy) is not covered by any of this**: no stage script, no judge pair, three commands whose default `--msg` is the
   wrong one, an unknown PEFT version. Do not start it before F1's guards (or an explicit stage script and judge check) exist.

Reviewed: `l8_pa.py` sha256 `04656408b23b6710...` (470 lines, mtime 19:34:47 UTC, unchanged during the review). `test_l8_pa.py` changed
three times while I worked (458 lines at my first read; 587 lines, sha256 `ad48b559a522e281...`, mtime 19:56:06 at the end); the
mutant list below is against the last version. Nothing in the repo was modified; all work is in
`<reviewer scratch>/review_pa_work/`.

---

## Files that appeared during the review (read, not tested)

`claude_handoff/analysis_20261203/stage/pa_stage.sh` (sha256 `57a2f78e...`, 19:44:52), `claude_handoff/analysis_20261203/pa_judge.py`
(sha256 `15521754...`, 20:13:05, 311 lines) and `test_pa_judge.py`. I also read `scripts/claude_v342/l8_queue.sh` and `l8_lease.sh`.
I did not run the judge or its tests.

What they settle:
- `pa_stage.sh` gives `--msg par/a`, `--steps 2500 --batch 4` / `--steps 0 --batch 16`, `--match-from` and both candidate files
  explicitly, checks that the training file has 20,000 rows, and chains by `after:`. A job that fails a hard check writes no
  `summary.json`, so every later lease of the seed is skipped (traced through `l8_queue.sh:18-24`): correct.
- `pa_judge.check_training` refuses the RT label when: `recv` or `ver` did less than 90 % of its steps; the adapter did not change
  (written NaN-safe); a logged gnorm is 0; `match` is missing; `msg` of `recv` / `ver` is not `par/a`; the `gen` runs are incomplete
  or do not cover [0, 20000) exactly once; the candidates or the verifier come from another reader (sha of `trainable.pt`); the
  verifier was trained on other candidate files. `judge_seed` requires the RT evaluations to have loaded exactly that pair, Z another
  single pair, and one `tsend` for all evaluations. This covers F1 (for RT), F2, F4 and the label side of F3.

What they leave open:
- **Lost GPU time, not wrong labels.** `l8_lease.sh` always exits 0 and the queue starts a lease when the predecessor has a
  `summary.json`. (a) A reader below 90 %: summary written -> five more leases run for nothing (fix 2 above). (b) GEN1 reaching its
  deadline (`l8_pa.py:433`, `453`: summary with `complete: false`, exit 0) -> GEN2 runs, then VER refuses the incomplete file and
  the rest is skipped; GEN1 has to be redone in full under a new name and lease. There is no resume anywhere.
- **Judge holes** (small): the `msg` of the `gen` runs is not checked (the candidate windows are the verifier's training input; the
  summary of `gen` has `msg`); the `tsend` sha of the three training runs is not compared with that of the evaluations
  (`one_sender` looks at the evaluations only); `round1[...]['bytes']` is still copied from the summary (`pa_judge.py:225`, printed
  at `:298`) although it is `N * k_ev * 2` whatever was sent (F8): `messages` right below it is the correct number, drop the other.
- **A possible false alarm, on the safe side**: the log prints `gnorm {:.2f}` (`l7_nagents.py:608`) and the judge counts
  `x == 0.0` (`pa_judge.py:59`), so a real norm below 0.005 on one logged step blocks the label. Unlikely for these losses; if it
  happens, the adapter-change numbers decide, and that should be written down beforehand.
- **Arm RK**: `pa_stage.sh` knows `uk` and `ic` only, the judge has no RK pair. F1's scenario (a missing `--msg k32` on one of
  three commands) is fully open there.

---

## What I checked and found correct (evidence)

Runs: CPU only, tiny models. Two environments: (i) `/d/Anaconda3/envs/jax-gpu` with a 100-line PEFT stand-in I wrote
(`review_pa_work/src/peft/__init__.py`; it reproduces the appendix-39 defect: `l7_nagents --job recv` gives 0 changed tensors between
1 and 3 steps); (ii) the existing CPU venv `<local venv>` (torch 2.15 CPU, transformers 4.52.4,
**real PEFT 0.19.1**, the server versions according to the handoff report). In (ii) the unmodified files give `5 passed` (116 s) with
the latest test file. Both probes below gave the same output in both environments.

1. **Adapter / mode / gradients at every loss** (`review_pa_work/probe.py`, a spy on `M.Agent.loss` and `L7.verify_logits`, for
   `--msg par/a`, `par/k2`, `k32`): every one of the reader's losses runs with `ag.active == 'recv'`, PEFT active adapter `recv`,
   `ag.training` and `decoder.training` true, and `recv` the only role with `requires_grad`; every verifier forward the same with
   `verify`. No loss call happens during `gen`. The optimizer is built after `ag.use(role, train=True)` and `train_loop` raises unless
   it holds LoRA parameters only (`l7_nagents.py:577-580`). `train_verifier` never touches the window code (it reads `r['wins']` and
   only tokenises in `span_prompt`), so `PaPrompter` cannot switch its adapter.
2. **The windows are the same in training, in `gen` and in the evaluation.** Same probe: the windows used inside the `recv` steps equal
   the `wins` that `gen` stores for the same questions, and those equal the `sent[i].text` of `--job eval` on the same questions (run
   with a vocabulary-matched tiny model); the `gen` answers equal the round-1 answers of the evaluation (16/16 checks for `par/a` and
   for `par/k2`). The `autocast(enabled=False)` block (`l8_pa.py:225-226`) is the right thing: `gen` and the evaluation compute
   windows without autocast.
3. **No gold in what is sent** (traced by reading): `sent_features`, `fit_with_doc_ex`, `shrink_paragraphs`, `sentence_spans`,
   `span_paragraphs`, `PF.choose`, `PfPrompter._window`, `BS.titled`, the fallback `PT.pointer_windows`, `silent_rule`. `holders`,
   `holder_class`, `sup_hits` feed only `informed` / `cls` / `sup_*` and the `g_*` lists. Only the gate `o` reads `informed`.
   A mutant that leaks `informed` into `k2` is killed by `test_prompter`.
4. **`PaPrompter._fill` against `PfPrompter._fill`**, line by line: identical except that the gate is decided after all N slots exist
   (so `_record` and the `g_*` appends move into a second loop; the order of the appended values, (question, agent), is unchanged) and
   the names are qualified with `PF.`. Slots with / without spans, the cap, `picks` only for uncapped titled windows, `None` scalars,
   `silent1 == silent`, `second=False`, `pair_para=None` all match. The differential test with the `rule` hook covers it; mutants on the
   fallback `k`, layer, score layer, `argmax_none`, the dropped scalar and "silent keeps ids" are all killed.
5. **`run_eval`**: `parse_configs`, `PfPrompter.__init__` (called with `'o'` for the new gates), `need_tau`, `tau=None`,
   `window_stats(... tau None)`, `scripts_sha` all behave; `finally` restores the three attributes on any exception including
   `SystemExit`. `PaPrompter._fill` tests `gate not in NEW_GATES`, so the temporarily extended `PF.GATES` cannot misroute `g/gp/o`.
6. **Budget of `recv`**: stream `M.batch_stream(train, batch, seed + 3)`, `lr=a.lr_recv`, warm-up / clip / weight decay through `a`,
   mean of the N per-agent losses: the same expressions as `L7.job_recv`; the only differences are the re-selection of `recv`, the
   autocast-off block around the windows and the watch (which pulls batches one at a time, no look-ahead, so `train_verifier`'s
   `state['s']` stream is not shifted either). `ver`: `init_from='recv'`, `yn` / `cue` expressions, `train_verifier` and the checkpoint
   fields `job / role / seed / n_agents / state` that `L7.load_role_ckpt` and `l8_pf.main` need are right.
7. **Hard-check failures leave nothing that looks valid**: the watch and `require_trained` raise `RuntimeError` (not `M.Deadline`, so
   it is not turned into exit 3) before `torch.save`; no `trainable.pt`, no `summary.json` (tests X3, X4, X7b, X7c).
8. **The watch cannot false-alarm on uk-linux / ic.** With PEFT 0.19.1 every adapter, including those made by `add_adapter`, is
   float32 on a bf16 base (checked: tiny model cast to bf16, `default` / `tsend` / `recv` / `verify` all `torch.float32`). The schedule
   never reaches 0 inside the run (`lr_at(steps-1) > 0`; at the last check of `recv`, steps 2200-2250, lr is 2.7e-6 to 3.8e-6), and a
   float32 AdamW step of that size always moves the weights. `WATCH_UNTIL` is therefore not even needed there.

---

## Findings (ranked)

Each finding describes `l8_pa.py` on its own. The line "With the stage script and judge" says what is left for the RT / Z chain.

### F1 (medium; for RT / Z caught after the fact by the judge, open for RK) Nothing ties the reader, the candidates, the verifier and `--msg` of one arm together
With the stage script and judge: every pairing of the RT chain is checked by sha after the runs; only the `msg` and `tsend` of the
`gen` runs are not. Arm RK has neither.

`l8_pa.py:253-257` (`job_gen`), `260-277` (`read_cands`), `280-299` (`job_ver`), `302-317` (`job_evalk`), `203-210` (`run_eval`).
The reader checkpoint stores `msg`, but no later job reads it; the candidate file (written by the pinned `L7.job_gen`) has no `msg`;
no evaluation checks that the verifier was made from the reader it is paired with. `review_pa_work/probe2.py`, all **exit 0**:
- `gen --msg par/k2` with a reader trained on `par/a`; `ver --msg par/a` on those candidates;
- `gen --msg par/a` (the default) with the **RK** reader (`k32`), then `ver --msg k32` on those `par/a` candidates;
- `eval par/a` with the RK reader and the RT verifier; `evalk` with the RT reader and a verifier made from the RK reader.

Failure scenario: arm RK needs `--msg k32` on three commands whose default is `par/a`. If the RK-GEN line is derived from the RT
template (it then has `--tsend-from`) and `--msg k32` is missing, the candidates carry paragraph windows, RK-VER trains on them,
`evalk` scores 32-token windows: "D8-97 as designed" is then a verifier trained on a format it never sees, and RT - RK ("what the
format is worth") is wrong with no trace except two different `msg` strings in two summaries. The same holds for an evaluation lease
that takes `--verify-from runs/l7/VER-N4-s<seed>` (Z's) together with the new reader: the primary criterion is a difference of two
such evaluations.

Fix (all inside `l8_pa.py`, nothing pinned changes):
- `job_gen`, `job_ver`, `job_evalk`: read `ck['msg']` of `--recv-from` and require it to equal `args.msg` (a D8-97 checkpoint has
  none: allow it only with an explicit flag).
- `job_gen`: after `L7.job_gen` write a sidecar (or add to the summary, which already exists next to the file) `msg`, `row_from`,
  `row_to`; `read_cands`: read it and require the same `msg` for every file and for the job.
- `run_eval` and `job_evalk`: before the model is loaded, `torch.load` both checkpoints on CPU and require
  `verify['recv_from']['sha256'] == sha256(recv/trainable.pt)` (D8-97's VER checkpoint has that field too, so Z passes).

### F2 (medium; for RT / Z caught after the fact by the judge) `ver` accepts any subset of the training rows; with `--steps 0` the schedule silently shrinks
With the stage script and judge: `pa_stage.sh` names both files and the judge requires coverage of [0, 20000) and the same file
shas, so a wrong label is excluded; the guard below would only save the VER / RTa / RTr leases of such a run.
`l8_pa.py:260-277`, `l7_nagents.py:829`. `read_cands` rejects duplicates, wrong seed / N, incomplete files and another reader, but
not **missing** rows. Probe: one of the two candidate files, `--steps 0` -> exit 0, `complete: true`, `train_complete: true`,
steps 2/2 on 4 of 8 rows. In the formal run: lease 173 started with the file of lease 169 only (a typo, or 171 late) trains 625 steps
on 10,000 rows and reports `625/625`; `--match-from` passes because `steps` is 0 on both sides.
Fix: require `{r['id']} == {ex['id'] for ex in train}` (or `--expect-rows 20000`) unless an explicit `--allow-partial`; with
`--match-from` also compare `tr['rows']` and `tr['steps_planned']` with `ck['train']` of the reference (both are in D8-97's VER
checkpoint).

### F3 (medium; the one that still costs something in the RT / Z chain) The 90 % rule of appendix 38 section 6 is not enforced by the jobs; an under-trained checkpoint looks complete; an incomplete `gen` exits 0
With the stage script and judge: the judge applies the 90 % rule, so the label is safe. The queue does not: it starts GEN1 as soon
as RECV has a `summary.json`, whatever `train_complete` says, and `l8_lease.sh` discards the exit code. The margin is thin: RECV has
a soft stop at 6,300 s for an estimated 5,750 s of steps plus loading.
`l8_pa.py:238` (save), `429-437` and `444` (`complete` is true for `recv` / `ver` whatever `train_complete` is), `459` (`return 0`).
Probe: a reader soft-stopped after 1 of 4 steps -> exit 0, `complete: true`, `train_complete: false`, `trainable.pt` written; `gen`
then takes it without a word. A `gen` that meets its deadline also returns 0 (the new test asserts this) and the refusal only comes
three leases later in `ver`.
Why it matters now: the estimate is 2.3 s/step -> 5,750 s against a soft stop at 6,300 s; 2,250 steps (90 %) need <= about 2.7 s/step
including loading, i.e. the estimate may be off by 20 %, and appendix 38 itself notes that the PF estimate was off by a factor of 2.
There is no resume (no optimizer state, no `--resume`), so "open another lease and complete it" means a full rerun with a longer cap.
A chain that keys on the exit code or on `complete` spends about 5 GPU hours per seed on a reader the pre-registration says must not
be used.
Fix: for `recv` / `ver` set `complete = train_complete`, add `usable = steps_done >= 0.9 * steps_planned`, and exit non-zero (say 4)
when not usable; `gen` / `ver` / `eval` refuse a `--recv-from` / `--verify-from` whose `ck['train']` is below 90 % unless
`--allow-short`; `gen` returns 3 when its file is incomplete. Measure s/step of `recv` on a 5090 (not the 3090) before fixing the
lease caps, and decide now whether RECV gets a longer cap (as planned for RK). Consider letting `read_cands` take an incomplete file
when the union of all files still covers every training row exactly once (F2's check makes that safe); today a `gen` that reaches
9,900 of 10,000 rows has to be redone in full.

### F4 (low for RT / Z, medium-low otherwise) `--match-from` is optional and the defaults are those of `recv`, not of `ver`
With the stage script and judge: `pa_stage.sh` passes `--steps`, `--batch` and `--match-from` on both lines and the judge refuses a
run without `match`. Open for any hand-written command (reruns, arm RK).
`l8_pa.py:326-327`, `393`, `50-52`. For `--job ver` the defaults are `--steps 2500 --batch 4`; the pre-registered values are one pass
(`--steps 0`) and `--batch 16`. A `ver` command without `--steps 0 --batch 16 --match-from ...` trains 2,500 steps of 4 rows
(half a pass at a quarter of the batch) and exits 0. Fix: make `--match-from` mandatory for `recv` / `ver` outside `--tiny` (an
explicit `--no-match` to opt out), or give `ver` its own defaults.
Smaller holes in `check_match` (`126-136`): it does not look at `limit_train` of the reference (this parser has no such option, so a
D8-97 run made with one could not be repeated and nothing would say so: require `ref.get('limit_train', 0) == 0`), nor at the seed /
N of the reference, nor at the `--train` file. Mutants that drop `warmup`, or `lora_r, lora_alpha, lora_dropout, layer_frac,
max_ctx_tokens, sel_layer, no_grad_ckpt`, from `MATCH['recv']` survive the tests; so does not calling `check_match` for `ver` in
`main_train`.

### F5 (low) The two hard checks are not quite what appendix 39 section 6.2 says, and three corner cases
`l8_pa.py:88-110`.
- The watch compares a fingerprint (sum of |w|), not the gradient norm, and skips the last 10 %. Record that as a deviation, or
  implement the wording literally at no risk: `train_loop` calls `torch.nn.utils.clip_grad_norm_` through the module attribute, so
  `watched_loop` can wrap it for the duration, collect the norms, fail when a 50-step window has max norm 0, and put min / median
  into the summary. Today the gradient norm exists only in `log.txt` (`history=None` also drops the loss curve from the summary),
  while appendix 39 section 7 wants it in the result appendix.
- NaN: `now == last` is false for NaN, so a NaN adapter passes the watch; in `state_change` a NaN difference counts as "unchanged"
  and `max_abs` becomes NaN (written to JSON as `NaN`). `train_loop` stops on a non-finite loss at the next step, so only a NaN
  produced by the very last update can slip through, and then only if some tensor is finite. Add `math.isfinite(now)` and
  `math.isfinite(max_abs)`.
- `require_trained` passes when 1 of 392 tensors moved. D8-97's working adapters moved 392/392; warn or fail when
  `changed < tensors`.
- bigboy (arm RK): I could not check its PEFT version. With an old PEFT the new adapters are bf16, where late-schedule updates fall
  below the resolution (your own `review_inj.md`, B2). The watch would then be the least of the problems; print
  `{p.dtype for p in ag.roles['recv']}` once in the smoke run there.

### F6 (low) A statistics error or a readout error can cost a whole lease
- `PF.holder_class`, `BS.holders`, `BS.sup_hits` (statistics only) run inside `_fill` for every training slot, i.e. inside every
  `recv` step and every `gen` batch (`l8_pa.py:161-185`). They have been exercised on VAL / fresh (2,000 questions) and on the
  SSH feature rows, not on all 20,000 training rows with this code path. An exception on one unusual row at step 2,000 loses the
  run: there is no intermediate checkpoint. `check_rows` covers `holders` before the model loads; the rest is uncovered. Cheap
  insurance: a CPU pre-flight over the 20,000 rows that calls `holder_class` for every holder, or wrap the statistics of a slot in
  `try / except` and count failures.
- The VAL readout of `recv` (`240-249`) only swallows `M.Deadline`. Any other exception there (e.g. an out-of-memory error in
  `generate` right after training) gives exit 1 and no `summary.json` although `trainable.pt` is valid. It is "a readout, not a
  result": catch `Exception`, log it, go on.

### F7 (low) "Never overwrite" guards `summary.json` only
`l8_pa.py:384-386`. After a crash between `torch.save` and the summary (F6), a rerun into the same `--out` starts with the old
`trainable.pt` present; if the rerun dies on the watch, the old file stays and looks like the product of the failed run. Refuse to
start when `trainable.pt` or `cands_train.json` exists in `--out`. `INCOMPLETE.json` of an earlier attempt also survives a later
success.

### F8 (low) What the evaluation writes for the new gates
- `summary[split][config]['bytes']` is `belief_bytes(N, a.k_ev, ...)`: `span_bytes = N * k_ev * 2` (256 B) whatever was sent (probe:
  32 B = 4 agents x `--k-ev 4` x 2 for paragraph windows). Appendix 38 section 2.3 promises honest byte counts: the judge must
  compute them from `preds_*.json` (`sent[i].text`, `n_tok`), not from this field. (Pinned code; same in PF.)
- An evaluation through `l8_pa.py` is recorded as `job: 'pf'`, its log says `l8_pf start` / `l8_pf done: PF-N4-...`, and `consts`
  has no `top_k`. Stage scripts that wait for a "done" line need the `l8_pf` marker for `--job eval` and `l8_pa` for the rest; the
  judge must tell Z from RT by `recv.sha256`.
- `--job eval` without `--configs` runs `par/gp` (the default of `PF.build_parser`), not `par/a` (the default of
  `PA.build_parser`, which `--job eval` never uses). It fails loudly without `--train`, so this is only a surprise.

### F9 (info, method, not code) Two things to read before judging RT
- `tsend` was trained on the same 20,000 training questions (target: the gold supporting sentences). Its onset attention is
  probably sharper there than on VAL, so the reader and the verifier are trained on better-delivered windows than they get at test
  time. `train_windows.questions_all_sup_sent` of the `recv` summary against the same field of the VAL evaluation (about 90.5 % for
  always-send in appendix 37) measures this directly.
- Now that the reader really trains, it has seen exactly half of the training questions (2,500 x 4 = the first 10,000 of the
  `seed + 3` shuffle), and `gen` runs on all 20,000. On the seen half its answers are easier, so the verifier's positive rate is
  inflated on half of its data. D8-97's verifier never had this (its reader was B0). The two `gen` leases split by row index, not by
  seen / unseen, so the split has to be computed (the ids follow from `M.batch_stream(train, 4, seed + 3)`). Report
  `either_top1` / `positive_rate` for both halves; otherwise a NEUTRAL or HURTS cannot be told from "the verifier over-trusts".

### Memory (item 6): no problem
`recv`: `P.slots` gets 40,000 small dicts with the window text and `span_cache` 40,000 lists of at most 192 ints, a few hundred MB
of Python objects. `gen`: `L7.job_gen` clears `span_cache` per batch but `P.slots` grows to 40,000 entries per 10,000-row lease, and
the rows are kept until the single `jdump` at the end (about 30 MB of JSON per lease). `ver` holds both files.

---

## Mutants that survive `test_l8_pa.py` (latest version, sha256 `ad48b559...`)

65 mutants of a copy were run, three of them equivalent under the test data and not listed (`review_pa_work/mutate.py`, `mutate2.py`; results in `mut_results.txt`, `mut2_results.txt`; the
survivors of the first round were re-run against the latest test file). Killed, among others: no re-selection of `recv`, no
`ag.train()`, loss of agent 0 only, another stream seed / lr, no watch (reader and verifier), no `require_trained`, verifier started
from B0, first candidate file only, save before the check, an oracle leak into `k2`, every change of the copied `_fill` that
alters a window.

Survivors that matter:

| mutant | what it means |
|---|---|
| `R10` the windows of question 0 of the batch are used for every question (`W[j][b] -> W[j][0]`) | nothing checks which windows enter the reader's prompt |
| `R11` all windows emptied before the loss; `N01` the loss on the own-documents prompt (`P.pieces(..., 'own')`) | a reader trained **without any message** passes every test |
| `V10` the verifier is trained with all `wins` emptied | same for the verifier |
| `V04` `yn` swapped in `job_ver`; `V05` the cue shortened; `N02` `yn` swapped in `job_evalk` | training / evaluation agreement of the yes-no ids and the cue is not tested (`l8_pa.py` re-derives them in two places) |
| `M04` the training prompter gets pointer layer 0; `M05` `k_ev + 20` (another document budget) | the arguments of the training-time prompter are not compared with those of the evaluation |
| `R02` no `autocast(enabled=False)` around the windows | cannot fail on CPU as written |
| `M06` `--match-from` ignored for `ver` in `main_train`; `N03`, `N04` keys dropped from `MATCH['recv']` | F4 |
| `E01` `run_eval` restores `PF.*` only on success | the restore after an exception is not asserted |
| `N07` a hard deadline returns 0 instead of 3; `N08` the VAL readout no longer survives a deadline | no test raises `M.Deadline` in `recv` / `ver` / `evalk` |
| `R13` the reader checkpoint without `train` | nothing reads it (F3 would) |
| `N10` `evalk` overwrites `recv` with B0 after loading | no test ties `evalk` (or `eval`) to the reader it was given beyond the sha in the summary |
| `N14`, `N15`, `N16` `--min-free-mb`, the fallback-data stop, `--b0-from` required | the guards copied from `l8_pf.main` are untested here |
| `P02` fallback `capped` with `>=`; `P04` fallback without the span cache; `P09` `shortened` always false | statistics / speed only; the test data has no shortened prompt and no window exactly at the cap |

Tests that would kill the first six rows: in `test_cli_tiny` spy on `L7.Prompter.span_prompt` (its `wins` must equal what a fresh
`PaPrompter` gives for the same questions and tag) and on `L7.verify_logits` / `L7.verify_pieces` (the prompt contains the row's
`wins`; `yn`, `cue` equal those `l8_pf.main` passes to `eval_belief`), and compare `(ptr_layer, k_ev, max_ctx, doc_ctx)` of the
prompter of `recv` / `gen` / `ver` with the one of `--job eval` through the existing `Spy`. For `R02`: run the step inside
`torch.autocast('cpu', dtype=torch.bfloat16)` (a wrapper around `L7.train_loop`) and assert in a spy on `SS.sent_features` that
`torch.is_autocast_enabled('cpu')` is false.

One structural limit of `test_cli_tiny`: `l8_pf.main` builds the tiny vocabulary from `val + fresh` only, the training jobs from
`train + val + fresh`; the two orders differ (checked: same 57 words, first difference at index 9). The tiny evaluation therefore
loads checkpoints trained under another word-to-id mapping, so the CLI test cannot compare training-time and evaluation-time windows
or answers. My probe does it with `--val` = all rows (same vocabulary) and they agree.

---

## What I could not check
- Anything on a GPU: bf16 autocast, the real model, speed, peak memory, the 2.3 s/step estimate, whether three 192-token windows on
  top of 768 document tokens fit comfortably in `ver` (32 sequences per step with gradients, about 1.5x D8-97's length).
- The D8-97 checkpoints and their `config` (what `--match-from` will say; `smoke_pa.sh` step M does this), the data files, and
  whether all 20,000 training rows pass `check_rows` and the statistics code (F6).
- The PEFT version on bigboy (F5).
- `pa_stage.sh`, `pa_judge.py`, `test_pa_judge.py`: read only (they appeared late and the judge was still changing at 20:13 UTC).
  Not run, not mutated. `add_pin.sh` and the server copies of the queue scripts were not seen; I read the local
  `l8_queue.sh` / `l8_lease.sh`.
- Whether `gen` fits its lease: 10,000 rows in 7,090 s minus loading needs <= about 0.70 s per row; the paragraph windows make the
  prompts longer than in D8-97. Step G of the smoke gives `gen.s_per_example`.
- `smoke_pa.sh` runs `recv` for `<recv steps>` and `ver` for 20 steps; with fewer than 51 steps the watch never looks. Use at least
  60 for both so that one check runs on the real model under bf16 autocast.

Environment notes: the local `jax-gpu` python has transformers 5.14, whose `sdpa` attention returns no attentions for the tiny
model; in my scratch copy only, `l1_model.tiny_model_and_tokenizer` sets eager attention (one line, marked REVIEW-ONLY), and a
`sitecustomize` forces `torch.cuda.is_available()` to false so that no GPU was touched. The `venv-l1` runs used unmodified copies.
