LAUNCH OK AFTER FIXES

# Review of `l8_msg.py` (D8-98 appendix 10, onset-message arms OMSG w / wi) before launch

No defect was found in the logic of `l8_msg.py`: at the reviewed hash the injection is the only difference between the arms, the
controls do what appendix 10 says, nothing derived from the labels reaches the receiver at evaluation, and training and evaluation
build the same prompt. The two must-fix items are launch-line conditions that the script does not enforce and whose violation is
silent (M1, M2); each can be closed either in the queue line or by a two-line guard before the file is pinned. The rest are
recommendations and test gaps.

**What was reviewed**

| file | sha256 | state |
|---|---|---|
| `scripts/claude_v342/l8_msg.py` | bf8bdd4f0a80...78b646fa | unchanged during the review (mtime 06:23:10 UTC) |
| `scripts/claude_v342/test_l8_msg.py` | 73f882cfa3dc...9e504a | **changed during the review**: I first read a 316-line version; at 06:32:48 UTC it became 339 lines (new assertions on `eval_msg`'s `inj.set` argument, on the adapter / mode of every generation, on the budget handed to `fit_pieces`). Every run reported below is against 73f882cf... |
| reused, read as far as `l8_msg.py` calls them | `l8_inj.py` 084d8c80..., `l8_ptr.py` 38834524..., `l8_onset.py` 6635d3da..., `l7_nagents.py` 95fc5543..., `l1_model.py` aa3a4eec..., `l1_data.py` 41d0db81..., `l7_data.py` 571a9268... | no defect found that affects `l8_msg.py` |

Specification: appendix 10 of D8-98 (`claude_handoff/OVERNIGHT_REPORT_20261021.md:5540-5586`), with appendices 5-9 for context.

**How** (every finding below says `[read]` = traced in the code, `[ran]` = executed here)
- Environment of every run: Windows, CPU only, torch 2.15.0+cpu, transformers 4.52.4, peft 0.19.1, random tiny Llama models. No GPU, no
  network, no real tokenizer or model, no CUDA autocast / bf16. Nothing in the repository was edited; the checks were piped to the
  interpreter on stdin (no script files), temporary run directories were `tempfile` directories that are removed on exit.
- `python -B -m pytest test_l8_msg.py -q -p no:cacheprovider`: **6 passed in 27.8 s** (test file 73f882cf...).
- An independent end-to-end check through the real `eval_msg` and `train_msg` (described under "Answers", question 2).
- 37 behaviour-changing variants of `l8_msg.py`, built in memory and run against the six tests in process (list at the end).

What I could not verify: the real Qwen3 model and tokenizer, bf16 + CUDA autocast, step and evaluation times, GPU memory, the library
versions of ic. These need the real-model smoke that appendix 10 section 6 already plans.

---

## Must-fix

### M1. Per-question predictions are written only with `--keep-preds` (default off), and nothing can evaluate a saved receiver afterwards
- **Where**: `l8_msg.py:230-231` and `:237-238` (`if a.keep_preds:`); the flag is inherited from `l8_onset.py:443` (`action='store_true'`);
  `l8_msg.py:220` (`job_msg` always trains; there is no evaluation-only entry that loads `trainable.pt`).
- **Evidence** `[ran]`: a tiny `main()` run without the flag ends with exit 0 and the files `log.txt, summary.json, trainable.pt`; no
  `preds_*.json`; `summary.json` holds no per-question record (`val` has only `n, control, injected, em, em_agent, either_correct,
  em_by_bucket, hooks_fired, message, timing`). `[read]` `l8_readout.py:34-37,51-64` needs exactly the records of `preds_*.json`
  (`id, gold, owner, tops, em_agent`).
- **What goes wrong**: a queue line without `--keep-preds` still gives the EM numbers that section 4 judges, but not the paired bootstrap
  intervals for WI - W and WI - shuf, not the own / other / none and "sender right / wrong" readouts of section 4, and no way to
  recompute the EM if the hard deadline falls inside the control evaluations (R3). The lease and its number are then spent.
- **Fix** (either): put `--keep-preds` on all eight queue lines and check it in the launch appendix; or, before pinning, make the
  predictions unconditional outside `--tiny` (`if a.keep_preds or not a.tiny:` at the two places), or refuse to start a non-tiny run
  without the flag.

### M2. `--ptr-layer` is the only pre-registered per-(seed, N) value that nothing cross-checks
- **Where**: `l8_msg.py:256` (argument), `:264-266` (required), `:311-312` (only a range check), `:48` (use).
- **Evidence** `[read]`: appendix 10 section 3 fixes the layer to "the layer the PTR run of this seed selected: N=4 both seeds 16, N=2
  20 / 16". The script never opens the PTR run; any layer in `0..n_layers-1` is accepted. The other inputs are checked
  (`L7.load_role_ckpt` verifies job, role, seed and N of `tsend` / `trecv`, `l7_nagents.py:354-360`; `build_agent` verifies the B0 seed,
  `:346-349`).
- **What goes wrong**: for N=2 the value differs by seed. A queue with the two seeds' values swapped runs to the end with a window
  source that is not the pre-registered `ptr/64`; if only one arm of a seed has the wrong value, the windows differ between w and wi and
  WI - W is no longer a single-variable difference. Nothing fails; only `config.ptr_layer` and `channel.window.layer` in the summaries
  show it.
- **Fix** (either): before launch, read `selection["ptr/chosen"]` from the four PTR summaries on the launch machine and paste the
  check into the launch appendix; or add an optional `--ptr-from RUN_DIR` that reads that value from the PTR `summary.json` (after
  checking `seed` and `n_agents`) and refuses a different `--ptr-layer`. Post-run check that costs nothing: `val.message.window_none_rate`
  and `val.message.window_chars_mean` of every OMSG run must equal `val["ptr/k64"].message.none_rate` / `chars_mean` of the PTR run of
  the same seed, N and machine (`[read]`: same function, same chunking by `--gen-batch 16`, same sub-batches of 4; `l8_msg.py:91-95,131`
  against `l8_ptr.py:334-380`).

---

## Recommendations and notes

### R1. `shuf` is the identity when the number of evaluated questions is 1 or 7
- **Where**: `l8_msg.py:88` (`examples[(k + 7) % n]`); same line in `l8_inj.py:121`.
- **Evidence** `[ran]`: `--limit-eval 7`: `preds_val.json` and `preds_val_shuf.json` are identical and the two EMs are equal; the run ends
  normally. The formal VAL has 1,000 questions, so the formal runs are not affected.
- **Fix**: in `eval_msg`, `if control == 'shuf' and 7 % n == 0: raise ValueError(...)`. Until then, never smoke with 7 questions.

### R2. Unequal step counts between the arms are reported but easy to produce
- **Where**: `l8_msg.py:158-160` (soft stop on wall time), `:167` (wi runs N extra sender passes per step), `:216-218` (wi reads the
  first 200 VAL questions twice before training, w once), `:329` (`complete=True` unconditionally).
- **Evidence** `[ran]`: `--train-stop-epoch` in the past gives `steps_done 0`, `stopped 'soft time stop at step 0/3'`,
  `train.complete False`, `train_complete False`, top-level `complete True`, and all evaluations and controls still run.
- **What goes wrong**: with the same soft-stop seconds for both arms, wi is the one that gets cut. Appendix 10 already says such a seed
  is marked "unequal steps", but that costs the seed.
- **Suggestion**: size `--steps` (1,250 or 1,000 for both arms) from the smoke of the **wi** arm including its two pre-readings, and set
  the soft stop only as a safety net well beyond that. Judge by `train.steps_done` and `train_complete`, not by `complete`.

### R3. A hard deadline during the evaluations loses the summary; size the cap for five evaluation passes
- **Where**: `l8_msg.py:86` (deadline checked per evaluation batch), `:322-325` (`INCOMPLETE.json`, exit 3, no summary), `:225-238`
  (order: VAL, fresh, shuf, none).
- **Evidence** `[ran]`: `--deadline-epoch 1` gives exit 3 and the files `INCOMPLETE.json, log.txt` only. `[read]`: wi evaluates
  2 x 200 + 4 x 1,000 questions, and every pass recomputes the windows (N sender passes with eager attention) and, when injecting, the
  states (N more passes). Not measured here: I have no timing for this on any GPU. For scale only: the INJ leases (N=2, 2,500 steps,
  one sender pass per sender and question, the same number of evaluated questions) used a cap of 7,150 s.
- **Suggestion**: take the evaluation seconds per question from the smoke and set the cap from load + pre-reading + training + four
  passes with a margin; with M1 fixed, a deadline during shuf / none at least leaves `preds_val.json` and `preds_fresh.json` and the
  EM lines in `log.txt`.

### R4. In wi the gates share the gradient-clipping norm with the LoRA and the placeholder
- **Where**: `l8_msg.py:144` (gates trainable only in wi), `:147-148` (`params` = every optimizer parameter), `:186` (one clip over all).
- **Evidence** `[ran]`: optimizer groups are lrecv LoRA + `inj_state.ph` in w (tiny model: 17,408 + 32 parameters) and lrecv LoRA +
  `inj_state.ph` + `inj_state.gate` in wi (17,408 + 33). `[read]` the clip factor of a wi step therefore depends on the gate gradients.
- **Meaning**: this is the INJ recipe that appendix 10 pre-registers ("warm-up and clipping as INJ"), not a deviation, but it is a second,
  small difference in the training dynamics that comes with the injection. `gnorm` is in the log lines only; adding it to `history`
  would let the result appendix compare it between the arms.

### R5. Traceability gaps in `summary.json`
- `[read]` `l8_msg.py:332`: `truncation` is one cumulative counter over sender prompts (`P.pieces` inside `sender_states`) and receiver
  prompts, over training, pre-reading and every evaluation (`[ran]`: `{'0': 201}` for a whole tiny run). The number of VAL receiver
  prompts that needed the hard cut (code 2, `l7_nagents.py:382-384`, which removes the tail of the prefix, i.e. the message lines)
  cannot be read off. After a run, `truncation` should have no key `2`.
- Not recorded: K (only in the log line `:318`), the sha256 of the three data files, the PTR run the layer came from.
- `trainable.pt` stores the placeholder and the gates in fp16 (`:222`); the exact gates are in the summary (same as INJ).

### R6. Inherited options are accepted and recorded although they do nothing
- **Where**: `l8_msg.py:252-253` (parser of `l8_onset`), `:57` (the read position is the literal `'onset'`).
- **Evidence** `[ran]`: `--arm end --job probe` runs normally; `config.arm = 'end'`, `config.job = 'probe'` in the summary while the
  states are still read at the onset. Also ignored: `--answers-from`, `--sel-layer`, `--k-ev`.
- **Fix**: refuse `--arm` other than `onset`, or drop these keys from `config`.

### R7. Deployment
- `[read]` `l8_lease.sh:25-26`: the runner must be in `scripts/l8_pins.txt`; add `l8_msg.py` on each machine.
- `[ran]` `git diff b8f5885 e5ef6ec -- scripts/claude_v342/l8_onset.py`: the two pinned versions of `l8_onset.py` (e858951f... on ic,
  6635d3da... on uk-linux) differ in one line of `job_probe` only; `sender_states`, `stack_others`, `build_parser`, `TINY_WORDS` are
  identical, so the two machines compute the same thing; only `scripts_sha["l8_onset.py"]` will differ between them.
- `[ran]` a rerun into a directory that holds `INCOMPLETE.json` but no summary is accepted and leaves the stale `INCOMPLETE.json` next
  to the new `summary.json`. `l8_lease.sh:28` already refuses an existing run directory, so this only matters for manual runs.

### R8. Notes for reading the results (no code change)
- **The pre-reading of w is not the zero-training `ptr/64` reference.** `[read]` `:216-218`: it is TRECV with the K untrained
  placeholder positions (mean token embedding) between the message lines and the question, a prompt TRECV never saw. "W minus
  zero-training `ptr/64`" must use the PTR numbers, as appendix 10 says.
- **`pre.none` of the two arms of a seed should be the same number.** `[read]` same weights (TRECV copy), same prompts, no injection,
  same 200 questions, greedy decoding. A difference beyond one or two answers means the two arms did not start from the same inputs.
- **Windows of the training questions come from a sender that was trained on them.** `[read]` `l7_nagents.py:632`: `tsend` was trained
  on `--train`; `l8_msg.py:164` computes the training windows with `tsend` on the same file (if `--train` is `train7_N{N}.jsonl` as in
  D8-97), while the onset states come from B0, which never saw that file (`l7_data.py:4-5`). Equal in both arms. Whether it makes the
  training windows better than the evaluation windows is not measured; `train.window_none_rate` against
  `val.message.window_none_rate` (both saved) shows it for N=4.
- **WI against T_N compares a receiver with 1,250 more steps than the text receiver.** Pre-registered; W - T_N is the readout that
  separates this from the state.
- The module docstring says "One forward pass of a sender gives two things"; the implementation makes two passes with two adapters and
  two prompts (`tsend` + sender prompt for the window, B0 + own prompt for the state). `channel.sender_forward_passes = 2` and the
  timing fields are correct.

---

## Answers to the eight questions

**1. Is the injection the only difference between w and wi?** Yes, as far as code can make it so.
- `[read]` Initial receiver: `ag.add_role('lrecv', init_from='trecv')` for both arms (`:210`; copy of every `lora_` tensor,
  `l7_nagents.py:247-267`). Prompt: `recv_pieces` (`:60-72`) has no branch on the arm. Windows: `window_msgs` (`:42-51`), no branch.
  Stream: `M.batch_stream(C['train'], a.batch, a.seed + 3)` (`:220`), no branch; `batch_stream` uses its own
  `random.Random(seed * 1000 + epoch)` (`l1_model.py:139-152`), so nothing else in the process can change the order. Steps, rates,
  warm-up, clip: the same arguments (`:147,186`). Placeholders: `K = (N - 1) * len(layers)` for both (`:317`), and both arms pass
  `st.soft(len(batch), K)` (`:110,178`). Parser defaults `[ran]`: steps 1250, batch 8, lr 1e-4 / 1e-3, warm-up 100, clip 1.0, layers
  8,14,20,24, pre-n 200, k-win 64, max-ctx 900, LoRA dropout 0.0.
- `[ran]` `job_msg` for 4 steps on a tiny model, three ways: arm w; arm wi; arm wi with an Injector whose hook fires and counts but
  leaves the residual stream untouched. w and "wi with the patch disabled" end with **bit-identical** lrecv tensors and placeholder
  vector and the same loss (4.167911976575851); the batches drawn are identical in all three (stream called with seed 5 + 3); real wi
  differs (loss 4.16206, gate 1.0030). So no hidden difference (RNG, mode, adapter order, extra passes) exists besides the patch.
- Differences that come with the injection: the gates are in the optimizer and in the clip set only in wi (R4); wi is slower per step
  (R2). Random numbers: none are drawn during training with LoRA dropout 0.0 `[read]`; the sender passes run in evaluation mode.

**2. Controls.** Correct.
- `[read]` shuf: windows from `batch`, states from `src` (`:88,91,97`), receiver prompt from `batch` (`:105`). none: `inject` false
  (`:83`), no plan is set, and the code itself raises if a hook fires (`:112-114`). Arm w: `inject` false in `eval_msg` and `train_msg`
  (`:83,143`), a control is refused (`:81-82`), a fired hook raises (`:113,179`). The gate multiplies the states in both loops
  (`:108,177`). One Injector per process, removed in `finally` (`:326-328`); every `set` is followed by `clear` (`:111,184`).
- `[ran]` Independent check through the real `eval_msg` (plain and shuf) and `train_msg` (3 steps, gradient checkpointing off and on),
  on 5-block tiny models, for N=2 without BOS with layers [1,3,4], N=4 without BOS with layers [2,4], N=3 with BOS with layers
  [1,2,3,4], gates set to different values per layer. For every receiver pass I captured the embeddings entering the decoder and the
  outputs of the injected blocks, located the placeholders as the positions whose input embedding is the placeholder vector (this does
  not use `slot_plan`), and compared the block output there with the state of the expected sender, layer and question recomputed on a
  single unpadded prompt under the `default` adapter. All 2,052 (question, sender, layer) slots match (largest deviation 1.5e-7); the
  state of the next layer or of the next sender does not match at any slot (> 1e-3). Under shuf the states are those of question
  (k + 7) mod n and the receiver prompts are token-for-token those of the plain evaluation; under none nothing is set. The receiver
  adapter is `lrecv` at every pass, in train mode during training. In a further run with questions of different lengths (N=4, no
  BOS), 12 of the 16 left-padded receiver passes had rows with different placeholder positions and all 240 slots match.
- Degenerate case: R1 (n = 1 or 7).

**3. Leakage.** None found.
- `[read]` Sender prompts: `sender_parts` / `own_parts` use the shard and the question only (`l1_data.py:179-198`). Window: attention
  row and first-token argmax (`l8_ptr.py:194-237`); the gold-sentence statistics of `messages_from_pointer` are not on the path of
  `window_msgs`. Receiver at evaluation: `target=None` (`:105`), and `Agent.generate` drops the answer piece anyway
  (`l1_model.py:560`). Truncation uses token counts only (`l7_nagents.py:364-386`). `owner_label` and `answer` are used after
  generation, for scoring (`:122-127`). Training uses `C['train']` only (`:220`); VAL is read before training without gradient and
  nothing from it is kept except counters.
- `[ran]` Replacing `answer`, `sup`, `gold_title`, `gold_shards`, `answer_owner`, `type`, `level`, `all_paragraphs` of every row leaves
  the windows, the gate flags, the onset states (`torch.equal`), the receiver prompts and the generated answers (plain and shuf)
  identical, also with a context of 70 tokens where two thirds of the counted prompts are shortened.

**4. Train / evaluation consistency.** Consistent.
- `[read]` One function builds the prompt for both (`recv_pieces`); the budget is `max_ctx - K` in both (`:64`); the answer tokens are
  outside the budget in training, as for the text receiver. Positions: `slot_plan(..., 'right', True)` with `Agent.loss` (right padding,
  `l1_model.py:529`) and `slot_plan(..., 'left', False)` with `Agent.generate` (left padding, `:560`).
- `[ran]` See question 2: positions verified under both paddings with unequal row lengths, without relying on `slot_plan`.

**5. Adapters.** Correct.
- `[read]` Windows: `pointer_windows` selects `tsend` for the source `ptr` (`l8_ptr.py:162-165`). States: `sender_states` selects
  `default` for the arm `onset` (`l8_onset.py:79-80`) with the `own` prompt. Receiver: `ag.use('lrecv')` + `ag.eval()` before the
  generations (`:101-102`), `ag.use('lrecv', train=True)` + `ag.train()` after the sender passes of every step (`:168-169`),
  `ag.eval()` + `ag.use('lrecv', train=False)` at the end (`:201-202`).
- `[ran]` At every receiver pass of training the parameters with `requires_grad` are exactly lrecv LoRA, `inj_state.ph` and (wi)
  `inj_state.gate`. The test suite checks that `default`, `tsend`, `trecv` are unchanged after training and that all LoRA tensors are
  frozen afterwards.

**6. Run hygiene.** Adequate, with M1, R2, R3, R5.
- `[ran]` existing summary refused (test); deadline -> `INCOMPLETE.json`, exit 3; soft stop -> summary with `steps_done`, `stopped`.
- `[read]` The summary has what section 4 needs for the point estimates: `val.em`, `fresh.em`, `controls.shuf.em`, `controls.none.em`
  (wi), `train.steps_done / steps_planned / stopped`, `em_by_bucket`, per-phase hook counts, message bytes and timings. Per-question
  predictions are separate files and conditional: M1.

**7. Tests.** See the list below.

**8. Anything else.** M2, R2, R4, R8.

---

## First things to read when a run finishes
- `train.steps_done` equal for the two arms of a seed and `train_complete` true; `config` equal between the arms except `msg` and `out`.
- `trecv.sha256`, `tsend.sha256`, `b0.sha256` equal between the arms; `config.ptr_layer` as pre-registered (M2).
- `val.message.window_none_rate` and `window_chars_mean` equal to the PTR run's `ptr/k64` values (M2).
- `pre.none.em` equal between the arms (R8).
- Hook counts `[read]` (`:112-115,179`, 1,000 questions, `--gen-batch 16`, L = 4): per evaluation pass N x 4 x 63 (1,008 for N=4, 504
  for N=2) in `hooks.val`, `hooks.fresh`, `hooks.shuf`; `hooks.none` = 0; `hooks.pre.inject` = N x 4 x 13; `hooks.train` = N x 4 x
  `steps_done` (or twice that on a torch whose checkpoint recomputation is counted); every entry 0 for arm w.
- `truncation` without key `2` (R5).
- `preds_val.json` of wi differs from `preds_val_none.json`; identical files mean "not patched", which the code already refuses.

---

## Properties with no test that fails when they are broken

Each line names a variant of `l8_msg.py` that I built in memory; "survived" means all six tests of 73f882cf... still pass `[ran]`. The
property itself holds in the reviewed file (verified as stated in the answers above).

Injection plan
1. `eval_msg` plans the positions for left padding (variant: `'right'` at `:107`) - survived. The new assertion checks the vectors
   handed to `inj.set`, not the positions.
2. `train_msg` plans the positions for right padding with the answer (variant: `'left'` at `:176`) - survived.
3. `train_msg` injects the states of the other agents in ascending order (variant: `stack_others(Hs, (i + 1) % N)` at `:177`) -
   survived. The same variant in `eval_msg` is caught.
4. Under shuf the receiver keeps its own documents and question (variant: `recv_pieces(C, src, ...)` at `:105`) - survived. This variant
   would inflate WI - shuf.
5. The plan is cleared after `backward` (variant: no `inj.clear()` at `:184`) - survived. Clearing before `backward` is caught, but
   only by the command-line test (the only one with gradient checkpointing on).

Training recipe
6. LoRA at `--lr-recv`, placeholder and gates at `--lr-proj` (variant: the two swapped at `:147`) - survived.
7. Gradient clipping (variant: clip at 1e9) - survived.
8. Loss = mean over the N receivers (variant: no `/ N` at `:178`) - survived.
9. `opt.zero_grad` and `sched.step` (variants: each line removed) - both survived.
10. Train mode during the receiver pass (variant: no `ag.train()` at `:169`) - survived.
11. The stream of `job_msg` is `seed + 3` and the same for both arms (variant: `a.seed + 3 + int(a.msg == 'wi')` at `:220`) -
    survived. `test_job_starts_from_the_text_receiver` runs zero steps and so draws no batch; `test_training_...` passes its own stream.
12. Parser defaults (variant: `steps=2500`) - survived.

Splits
13. Training reads `C['train']` (variant: `C['val']` at `:220`) - survived.
14. `fresh` is evaluated on fresh (variant: on VAL), VAL is evaluated in full (variant: `C['val'][:a.pre_n]`), the controls run on VAL
    (variant: on fresh), the pre-reading runs on VAL (variant: on fresh) - all four survived. The command-line test uses two questions
    for both VAL and fresh and checks only the lengths.
15. `em` is the mean over all agents (variant: agent 0 only at `:129`) - survived.

Run control
16. Hard deadline in training and in evaluation, soft stop, the `INCOMPLETE.json` path (four variants) - all survived; no test sets a
    deadline or a soft stop.
17. The non-tiny branch of `main` (`:300-308`, loading `tsend` / `trecv` from checkpoints; variant: a fresh `trecv` adapter instead) -
    survived; no test has a checkpoint.

Structural gaps (not variants)
18. Every test uses N = 3, one injection layer on a 2-block model, a tokenizer with BOS, and questions of equal length. Nothing pins
    the layer-to-placeholder mapping for L > 1, N = 2 or 4, the BOS-less layout of Qwen, or left padding with different placeholder
    positions inside a batch. I checked these by hand (question 2).
19. Assertions that compare generated answers or EM are empty on the tiny model `[ran]`: in the configuration of
    `test_arms_and_controls` all 27 answers of every condition are the same string and every EM is 0.0. This concerns
    `[r['tops'] for r in p_w] == [r['tops'] for r in p_none]` (test file `:202`) and `res['val']['em'] == want['em']` (`:290`). "Arm w =
    arm wi without injection" is held up by the hook counts only.
20. No test perturbs the label fields and asserts that the receiver input does not move (the check of question 3).
21. No test covers n = 7 for shuf (R1) or a missing `--keep-preds` (M1).

Caught by the suite (12 of the 37 variants, for the record): shuf windows from the other question; gates frozen in wi; gate not applied
in `eval_msg`; receiver adapter not selected in `eval_msg`; wrong senders in `eval_msg`; zero placeholders for arm w (crash); states
read under the `tsend` prompt; plan not cleared after a generation; plan cleared before `backward`; windows from `ptrq`; windows from
layer 0; placeholder frozen in arm w. One further variant (passing the answer target to `recv_pieces` at evaluation) survives but
changes nothing, because `generate` drops the answer piece.

**Defect classes the 18-defect check is likely to miss**: anything that keeps the hook count right but changes where or what is
injected in training (items 2, 3, 5); anything in the optimizer recipe (6-9); anything that swaps or shortens a split (13, 14);
anything that needs more than one layer, N other than 3, no BOS, or unequal question lengths (18); anything whose only symptom is a
different generated answer (19); deadline and soft-stop handling (16); the checkpoint-loading branch (17).

**Cheap additions that would close most of this**: one test on a 5-block tiny model without BOS, N = 2 and N = 4, two injection
layers, questions of different lengths, that reads the block outputs at the placeholder positions during the real `eval_msg` (plain and
shuf) and `train_msg`; a wrapper around `M.batch_stream` in the `job_msg` test with at least one step; splits of different sizes
(for example VAL 3, fresh 5, pre-n 2) in the command-line test; one deadline and one soft-stop case; one assertion on the parser
defaults.
