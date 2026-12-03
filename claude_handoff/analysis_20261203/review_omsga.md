LAUNCH OK AFTER FIXES

# Review of `l8_msga.py` (D8-98 appendix 13, arm WA = pointer window + answer text) before launch

No defect was found in the logic of `l8_msga.py` at the reviewed hash. With the answer text suppressed, a whole WA job ends with
receiver weights that are bit-identical to those of arm W of `l8_msg.py`; the answers are B0's greedy answers on the sender's own
prompt; the controls do what appendix 13 says; nothing derived from the labels reaches a model input at evaluation; the patch of
`l8_msg.window_msgs` is removed on every path I could construct. The one must-fix item (M1) is a launch-line condition that the
script cannot enforce: the soft stop and the cap are inherited from a plan that was sized on arm WI, and WA does more sender work
per step than WI. The rest are recommendations and test gaps.

**What was reviewed**

| file | sha256 | state |
|---|---|---|
| `scripts/claude_v342/l8_msga.py` | `6bf3a02c6dc1a34fb233f3528d581dac131161702e7f994286e08aed48ab0e9c` | **changed once during the review.** I first read `14fd9f83...` (268 lines, mtime 07:53:46 UTC); the current file is 280 lines, mtime 08:05:10 UTC: `own_answers` was rewritten (the N x B own prompts are flattened sender-major and generated in chunks of `--gen-batch` rows; the decoding steps are the generator's per-row `steps`; new statistic `gen_calls`). Everything below is for `6bf3a02c...` unless it says otherwise. |
| `scripts/claude_v342/test_l8_msga.py` | `63e8cafbc50d21b7dbc3e22103ba8715f2bfd3f65ef7a7f67ff25f6aa2bc6b5d` | **changed twice during the review**: `d39f5045...` (300 lines, 07:54:30 UTC) -> `23b27d58...` (304 lines, 08:00:43 UTC: sets `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` at import, `--hf-cache <temp>/no-cache` in the last refusal) -> `63e8cafb...` (320 lines, 08:05:10 UTC: `fake_greedy` checks the sender-major row order and returns traceable step counts; chunk size 5 in `test_messages`; `gen_calls`). |
| reused, unchanged, read as far as `l8_msga.py` uses them | `l8_msg.py` `bf8bdd4f...78b646fa`, `l8_inj.py` `084d8c80...`, `l8_ptr.py` `38834524...`, `l8_onset.py` `6635d3da...`, `l7_nagents.py` `95fc5543...`, `l1_model.py` `aa3a4eec...`, `l1_data.py` `41d0db81...`, `l7_data.py` `571a9268...` | the hashes of `review_omsg.md`; hashed again at the end of this review |

Specification: appendix 13 of D8-98 (`claude_handoff/OVERNIGHT_REPORT_20261021.md:5681-5711`), with appendices 10-12 for the arms W / WI
and the plan rule; `review_omsg.md` for the shared loops (not repeated here).

**How** (`[read]` = traced in the code, `[ran]` = executed here)
- Windows, CPU only, torch 2.15.0+cpu, transformers 4.52.4, random tiny Llama models (2 and 5 blocks, with and without BOS,
  N = 2 / 3 / 4, 1-4 placeholder layers). No GPU, no network, no real model or tokenizer, no bf16 / autocast.
- `python -B -m pytest test_l8_msga.py -q -p no:cacheprovider`: **5 passed** on each of the three versions of the test file
  (21.4 s on the current pair).
- My own checks were piped to the interpreter on stdin; helper and variant files were written only to the session scratch directory
  outside the repository; run directories were `tempfile` directories. Nothing in the repository was created or edited except this
  file (checked at the end: in `scripts/claude_v342` and `claude_handoff` the only files newer than my first run are the two
  reviewed files and this one; no `__pycache__` or pytest cache was written).
- Offline variables: every run after the coordinator's notice had `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, with **one exception
  that I made on purpose and report here**: the check of R3 imports `huggingface_hub` and `transformers` with the two variables
  unset and then sets them, to see whether they still take effect. It makes no loading call and no network request, but it does not
  follow the letter of that notice. Two runs before the notice (pytest on the first version, one tiny-model training check) also
  ran without the variables; they used in-memory tiny models only. No variant that removes a guard in front of model loading was run.
- 41 behaviour-changing variants of `l8_msga.py` (current version) against the five tests, each in its own process. **My first
  pass of this was invalid and I discarded it**: `l8_msg.py:24` puts the repository directory first on `sys.path`, so the tests
  imported the unmodified `l8_msga.py` and "passed"; the second pass preloads the variant, prints for every run that the module under
  test is the variant, requires the unmodified copy to pass 5 / 5, and counts only `FAILED test_l8_msga.py::` lines.

**What I could not verify**: the real Qwen3 model and tokenizer, bf16 + CUDA, step and evaluation times, GPU memory, the plan files
and queue lines on the servers, the non-tiny checkpoint-loading branch of `main` (no checkpoints here).

---

## Must-fix

### M1. The soft stop and the cap are inherited from a plan sized on arm WI; WA does more sender work per step and per question, and nothing checks that it fits
- **Where**: appendix 13 section 二 ("步数与软停止时刻 = `omsg_plan.py` 为该机器的 W / WI 定下的值，不另行计时"); `l8_lease.sh:42-44`
  (soft stop and deadline are seconds from the lease start); `l8_msg.py:157-160` (soft stop ends training early), `:86` and
  `l8_msga.py:255-258` (a deadline during any evaluation batch -> `INCOMPLETE.json`, exit 3, no `summary.json`);
  `l8_msga.py:46-63` (per training step: `ceil(N*B / gen_batch)` generations, each one forward pass over the own prompts plus up to
  `max_new_tokens` cached steps), against WI's N forward passes over the same prompts (`l8_msg.py:57,167`).
- **Evidence**: `[read]` the sender work of a WA step is a superset of WI's (same prompts, same adapter, plus the decoding steps), and
  the receiver prompt is longer by the answer text; the plan (appendix 11 section 五) takes `t` and `e` from a WI timing lease with a
  margin of 1.15 on the evaluations only. The coordinator reports from the real-model smoke that a WA step was 35 % slower than a WI
  step before the batching change of `6bf3a02c...`; I have no timing after it. `[ran]` soft stop in the past: exit 0, `steps_done 0`,
  `train_complete False`, top-level `complete True`, all evaluations still run. `[ran]` a deadline that falls inside the `noa`
  control: exit 3, files `INCOMPLETE.json, log.txt, preds_fresh.json, preds_val.json, preds_val_shufa.json, trainable.pt`, no summary.
  For the formal configuration (N=4, `--batch 8`, `--gen-batch 16`) a training step is **two** generations of 16 rows, not one
  (`[ran]` tiny N=4, batch 8, gen-batch 16: `gen_calls` 6 in 3 steps).
- **What goes wrong**: if `pre + S x t_WA` exceeds the inherited soft stop, WA trains fewer steps than W / WI and section 三 marks
  the seed "步数不等" for WA - W and WA - WI; nothing fails, only `train.steps_done` shows it. If the four final passes exceed what is
  left before the deadline, the lease ends without `summary.json`.
- **Fix (no code change)**: before the queue line is written, take from the WA smoke on the launch machine `t_WA` (s / step),
  `e_a` (s / question of a pass with answers, `val.timing.total_s_per_example`) and `e_n` (the same for `noa`), take `S`, the soft
  stop and the cap from `runs/l8/omsg_plan_<machine>.json`, and write both inequalities with their numbers into the launch appendix:
  `load + 1.15 x (e_a + e_n) x 200 + 30 + S x t_WA <= soft` and `1.15 x (3 e_a + e_n) x 1000 + 120 <= (cap - 60) - soft`. If either
  fails, keep `S` (equal steps is what the criteria need) and pre-register a WA-specific soft stop / cap as a deviation before launch,
  instead of inheriting the WI values.

---

## Recommendations and notes

### R1. The answers that were sent are not saved; the "sender right / wrong" readout of section 三 cannot be made on them
- **Where**: `l8_msga.py:56-64` (the answers exist only inside `own_answers`), `:160-172` (the records written are those of
  `l8_msg.eval_msg`: `id, gold, owner, tops, em_agent`); `claude_handoff/analysis_20261203/transmission.py:20,33`.
- **Evidence** `[ran]` `preds_val.json` record keys: `em_agent, gold, id, owner, tops`. `[read]` `transmission.py` reads
  `preds_val_none.json` (a WA run writes `preds_val_noa.json`) and takes "the sender's own answer" from `tops[j]` of that control.
  For INJ (N=2, receiver trained from B0, control = own documents only) that was close to what was sent. For WA it is the answer of
  the WA-trained receiver reading its documents and three windows, not B0's answer on its own documents, which is the text in the line.
- **Fix** (small, in `l8_msga.py` only): let `messages` store the answers per question id in `C['wa']` and let `eval_wa` add
  `sent=[answer of sender 0..N-1]` to every record. Besides the readout this gives two things for free: the share of `shufa` lines
  whose shuffled answer equals the question's own answer (yes / no, empty answers; these dilute the control and cannot be counted
  otherwise), and a measurement of R6 on the real model (the same question's answers in the plain pass and in the `shufa` pass are
  generated in different padded batches). Without it the sent answers need one more B0 generation pass over VAL.

### R2. The answer text takes room from the receiver's own documents when the prompt does not fit
- **Where**: `l8_msg.py:64,69` (`room = max_ctx - K`, the message lines are part of the prefix that must fit), `l7_nagents.py:371-384`.
- **Evidence** `[ran]` tiny N=4, K=12, 52 receiver prompts, 8-token answers. Room 388: no difference. Room 98: truncation codes
  W-line `{0: 52}` against WA-line `{0: 4, 1: 48}`, mean own-document tokens 42.0 -> 24.4. Room 84: W-line `{0: 26, 1: 26}` against
  WA-line `{1: 29, 2: 23}`; code 2 cuts the tail of the prefix, that is the message lines themselves.
- **Meaning**: at the formal sizes the extra text is at most (N-1) x (16 answer tokens + the " Answer:" tokens) per receiver against a
  room of 888, and the OMSG smoke had about 1 % shortened prompts, so the effect should be small; it is a second, inherent difference
  between WA and W that comes with "more text in the line". `summary.truncation` cannot show it: it is one counter over the senders'
  own prompts and the receivers' prompts of every phase (`[ran]` W `{0: 96}` against WA `{0: 192}` for the same three steps).
- **Suggestion**: after a run, `truncation` must have no key `2`; report the key-`1` count next to that of W.

### R3. The offline guard of the test file depends on import order
- **Where**: `test_l8_msga.py:9-10` (variables set at import of this file), `:315-320` (the formal-looking call).
- **Evidence** `[ran]` (imports only, no network) with transformers 4.52.4: when the two variables are set after `transformers` /
  `huggingface_hub` were imported, `huggingface_hub.constants.HF_HUB_OFFLINE` and `transformers.utils.hub.is_offline_mode()` stay
  `False`. `[read]` `test_l1_model.py:21` imports `transformers` at module level and is collected before `test_l8_msga.py` in a
  whole-directory pytest run.
- **What goes wrong**: `pytest test_l8_msga.py` alone is safe; `pytest` over the directory with a broken `--keep-preds` guard would
  again reach `AutoModelForCausalLM.from_pretrained` online (into `<temp>/no-cache`).
- **Fix**: in that refusal check replace `L7.build_agent` by a function that raises (restore it in `finally`), or export the two
  variables in the shell that runs the tests; keep the lines at the top as a second layer.

### R4. Two fields mean something else in a WA summary
- `[ran]` `val.message.window_chars_mean` is the length of the whole line (window + " Answer: " + answer): 34.8 against 14.8 for
  `controls.noa.message` in the same tiny run. The post-run check of appendix 11 (M2 of `review_omsg.md`: `window_none_rate` and
  `window_chars_mean` equal to the PTR run's `ptr/k64`) must read `controls.noa.message`; `window_none_rate` is right in every pass.
- `[ran]` `config.msg` is `'w'` in `summary.json` and in `trainable.pt`; only the top-level `msg` is `'wa'` (`l8_msga.py:185,262`;
  the test asserts it). Any tool that groups runs by `config.msg` files a WA run under arm W. `[ran]` an explicit `--msg w` is accepted.
- `train.answers.answer_s` is the total seconds of the whole training, `val.answers.answer_s_per_example` is per question.

### R5. Docstring and expected counters
- `l8_msga.py:41-42` says "a training batch is one generation". With `--batch 8`, N=4, `--gen-batch 16` it is two (senders 0-1, then
  2-3). `channel.sender_forward_passes = 2` counts the window pass and the prompt pass of the generation, not the decoding steps.
- Expected values `[read]` for N=4, batch 8, gen-batch 16, 1,000 VAL / fresh questions, pre-n 200: `train.answers.gen_calls` =
  2 x `steps_done`, `train.answers.n` = 32 x `steps_done`; every pass with answers `answers.n` = 4,000 and `gen_calls` = 62 x 4 + 2 =
  250; `pre.answer`: 800 and 50; `noa`: 0 and 0; every `hooks` entry 0.

### R6. Mixing senders in one padded generation: I agree it is numerical noise
- **Mapping** `[read]` `l8_msga.py:46,64`: row `j*B + b` in, `flat[j*B:(j+1)*B]` out; `Agent.generate` returns one row per input row
  in input order whatever the padding (`l1_model.py:560-573`). `[ran]` in every sender generation of an evaluation the prompt rows are
  the own prompts of (sender, source question) in sender-major order; `own_answers` called directly over 7 batch sizes x 6 chunk sizes
  x 2 offsets with own prompts of 43 to 347 tokens: 1,776 / 1,776 answers and every step count equal to the same prompt generated
  alone. The variants "flat list read question-major", "senders reversed", "questions reversed" each fail two tests.
- **Outputs** `[ran]` float32: first-token logits of a prompt alone against the same prompt left-padded by 304 positions differ by at
  most 7.5e-08 (top-1 margin 4.7e-02) on the tiny Llama. Padded positions are masked (`l1_model.py:490-497,561`) and the position
  encoding of these models is relative (rotary; from the model family, not re-read in the library source here), so the exact result
  does not depend on the padding. What remains is rounding, which in bf16 can flip a near-tie. That existed before the change (a prompt was
  padded to the longest of the 8 or 16 questions of its batch) and it has no direction between the conditions: full evaluation batches
  are still one chunk per sender, exactly as before. Not verified here: the size of the effect in bf16 on the real model (R1 would
  measure it).

### R7. Controls: notes
- `[read]` `l8_msga.py:223-224`: the identity guard for 1 or 7 questions is in `main` and looks at VAL only, which is the only split
  with `shufa`; `eval_wa` itself has no guard. `[ran]` `--limit-eval 7` is refused.
- `[read]` `:119`: `src_of` is keyed by question id; duplicate ids in VAL would map two questions to one source (`eval_msg` keys its
  answers by id as well, so duplicates already break the loop).
- `[ran]` on the tiny models 28 of 52 shuffled answers equal the question's own answer (a random model has few distinct outputs). On
  real data this should be limited to yes / no and empty answers; see R1 for counting it.

### R8. Run hygiene inherited from `l8_msg.py`
- `[ran]` a rerun into a directory that holds `INCOMPLETE.json` and no summary is accepted, overwrites `trainable.pt` and the
  prediction files and leaves the stale `INCOMPLETE.json`; `l8_lease.sh:28` refuses an existing run directory, so this is for manual
  runs only. `complete` is always `True`; judge by `train.steps_done` and `train_complete`.
- `[ran]` `--arm end --job probe --lora-dropout 0.1` are accepted and recorded; the first two do nothing. With LoRA dropout 0.1 the
  generation still draws no random number (it runs in evaluation mode); the formal default is 0.0.

### R9. Reading notes (no code change)
- `pre.noa` of WA, `pre.none` of W and `pre.none` of WI of the same seed and machine are the same weights on the same prompts: the
  three EMs should be the same number. `controls.noa.message` of WA should equal `val.message` of W.
- WA against WI changes the carrier and the sender's decoding steps together, as appendix 13 says. `val.timing.window_s_per_example`
  of WA already contains the answer generation; compare `total_s_per_example`.
- As for W / WI (R8 of `review_omsg.md`): if `--train` is the D8-97 training file, the training windows come from `tsend`, which
  was trained on those questions (`l7_nagents.py:632`), while B0 never saw them (`l7_data.py:4-5`). In WA the receiver therefore
  learns its trust in the window relative to the answer on windows that may be better than those of VAL. Not measured; the queue
  line was not available to me.

---

## Answers to the seven questions

**1. Is the answer text the only difference between WA and W?** Yes, as far as code can make it so.
- `[read]` `job_wa` (`l8_msga.py:143-180`) is `job_msg` line for line: `add_role('lrecv', init_from='trecv')`,
  `M.batch_stream(C['train'], a.batch, a.seed + 3)`, the loops `MSG.train_msg` / `MSG.eval_msg` with `a.msg == 'w'` (enforced at
  `:116,132`), the same `K`, `InjState`, `Injector` (never armed), the same `main` up to the two added guards.
  `[ran]` the parser defaults differ in `msg` only (steps 1250, batch 8, 1e-4 / 1e-3, warm-up 100, clip 1.0, layers 8,14,20,24,
  pre-n 200, k-win 64, max-ctx 900, max-new 16, gen-batch 16, LoRA dropout 0.0).
- `[ran]` With `join` replaced by "return the window" (the answers are still generated), `train_wa` against `MSG.train_msg` for
  3 steps: receiver tensors, placeholder and loss **bit-identical**, and the next `torch.rand` equal, in four configurations
  (N=4 / 3 / 2, with and without BOS, gradient checkpointing on / off, LoRA dropout 0.0 and 0.1, chunks that cut across senders).
  The same at job level (`job_wa` against `job_msg`, pre-reading included, 4 steps): `trainable.pt` state, placeholder / gates,
  `preds_val.json` and `preds_fresh.json` identical. With the real `join` the weights differ. So the extra generations leave no
  trace: no random number, mode and adapter restored by the loops (`l8_msg.py:101-102,168-169`), no dropout while generating.
- Differences that come with the text: the document budget (R2); two pre-readings instead of one (no effect on the weights); time (M1).
  The Prompter: `span_cache` and `n_attn` are not touched; `P.trunc` also counts the own prompts (R2).

**2. The answers.** As specified.
- `[read]` `own_answers` -> `P.pieces(batch, j, 'own')` (target `None`, so no answer piece) -> `L7.greedy(ag, chunk, 'default',
  a.max_new_tokens)` -> `Agent.generate(..., first_line=True)`: the call of `l8_onset.sender_states(..., 'end', ...)` (`:82,89`) and
  of `job_own` (`:280`), with the same budget (default 16). `[ran]` every sender generation: adapter `default`, evaluation mode, no
  soft tokens, `max_new == a.max_new_tokens`, prompts equal to the own prompts; answers equal to the single-prompt answers.
- `[ran]` Receiver prompts rebuilt without `l8_msg.recv_pieces` / `receiver_parts` (documents, then for every j != i
  `Agent j says: <window> Answer: <answer>`, then the question): 52 / 52 token-identical for plain, `shufa` and `noa`. The receiver's
  own answer is never in its prompt (`l8_msg.py:67`). The gold answer appears only as the training target.
- `[ran]` Replacing `answer, sup, gold_title, gold_shards, answer_owner, type, level, all_paragraphs` in every row leaves every
  model input, every generated answer and every step count identical (plain and `shufa`, six configurations).

**3. Controls.** Correct.
- `[ran]` `shufa`: the lines are "window of the question itself + answer of the same sender to question (k+7) mod n" (exact rebuild).
  `noa`: every generate call and output identical to `MSG.eval_msg` on the same weights, zero sender generations. Statistics are reset
  per evaluation (`:120`). Degenerate cases: R7.

**4. The patch.** Safe.
- `[read]` `eval_msg` / `train_msg` look `window_msgs` up in the module globals at call time (`[ran]` the name is in `co_names` and
  their globals are `vars(l8_msg)`); `messages` calls `WINDOW_MSGS`, bound at import, so there is no recursion, also when nested.
  `__exit__` restores on every exit. `[ran]` an exception in `recv_pieces` (evaluation, `shufa`, training) and one inside the answer
  generation: the original function is back each time; nested patches restore in order.
- Timing `[read]` `l8_msg.py:89-93,163,191`: `window_s_per_example` and `step_time_s` include the answer generation;
  `answers.answer_s_per_example` is the answer part. `[ran]` `window_s` 0.091 >= `answer_s` 0.069; `noa`: 0.
- Decoding steps: the current file adds the generator's per-row `steps` = `min(index of the end mark + 1, generated length)`
  (`l1_model.py:567-571`), which is "answer tokens + end mark, at most max_new_tokens" and also counts tokens after a first newline
  that the text drops. `[ran]` reported = sum over the calls = sum of the single-prompt counts (395 / 395 / 395; 623; 127).
  The first version (`14fd9f83...`) re-tokenised the decoded text: equal on the tiny models (`[ran]` 395 / 395) but `[read]` too low
  whenever the text is cut at the first line or special tokens are skipped. That question no longer applies.

**5. Run hygiene and summary.** Adequate, with M1, R1, R4, R8.
- `[ran]` existing summary refused; `--keep-preds` required outside `--tiny` (`:198-199`, before anything is created); deadline ->
  `INCOMPLETE.json`, exit 3; soft stop -> summary with `steps_done`, `stopped`.
- `[ran]` `summary.json` has `val.em`, `fresh.em`, `controls.shufa.em`, `controls.noa.em`, `pre.answer`, `pre.noa`,
  `train.steps_done / steps_planned / stopped`, `em_by_bucket`, `val.answers.decode_steps_mean` (= `channel.sender_decode_steps`),
  `val.timing`, `answers.answer_s_per_example`, `message`, `scripts_sha` (with `l8_msga.py` and `l8_msg.py`). Predictions:
  `preds_val.json, preds_fresh.json, preds_val_shufa.json, preds_val_noa.json`. Missing: the sent answers (R1).

**6. Tests.** See the list below.

**7. Anything else.** M1, R2, R4.

---

## First things to read when a run finishes
- `train.steps_done` equal to W and WI of the seed, `train_complete` true (M1).
- `scripts_sha["l8_msg.py"]` = `bf8bdd4f...`; `config` equal to W's except `out` and the two epochs; `trecv / tsend / b0` sha equal.
- `pre.noa.em` = `pre.none.em` of W; `controls.noa.message` = `val.message` of W = the PTR run's `ptr/k64` values (R4, R9).
- The counters of R5; `truncation` without key `2` (R2); `val.answers.empty_rate`.
- `preds_val.json` differs from `preds_val_shufa.json` and from `preds_val_noa.json`.

---

## Properties with no test that fails when they are broken

Variants of `6bf3a02c...` against `63e8cafb...` `[ran]`: 41 built, **35 caught, 6 survived**. The property itself holds in the
reviewed file; the last column says how I checked it.

| # | property | variant that survived | verified directly |
|---|---|---|---|
| 1 | the patch is removed when the loop raises | restore only when no exception | `[ran]` four exception paths |
| 2 | the WHOLE answer text is in the line | only the first word of every answer is sent | `[ran]` exact prompt rebuild with real multi-word answers |
| 3 | `shufa` is refused with 1 or 7 questions | guard removed | `[ran]` `--limit-eval 7` |
| 4 | the soft stop reaches the loop | `soft_stop = None` in `main` | `[ran]` |
| 5 | the hard deadline reaches the loops, `INCOMPLETE.json` | `deadline = None` in `main` | `[ran]` before training and inside a control |
| 6 | (neutral) `ag.eval()` before the generation | line removed: `pointer_windows` and `generate` already set the mode | `[read]` |

Not expressible as a variant of this file, or structural:

7. Every assertion on the content of a line uses `fake_greedy` (one-word, unique answers; no padding; no end mark). No test puts a
   really generated answer next to the line the receiver gets, so row mapping under left padding with unequal prompt lengths is
   untested. `[ran]` R6.
8. "Generating the answers leaves no trace in training" (bit-identity with arm W). `[ran]` question 1.
9. No test perturbs the label fields. `[ran]` question 2.
10. The decoding-step count against a real generator (the tests use invented counts). `[ran]` question 4.
11. `window_s_per_example` / `step_time_s` include the answer generation. `[read]`, `[ran]`.
12. The document budget with the longer lines (R2). `[ran]`.
13. Comparisons of generated answers or EM are empty on the tiny model (`[ran]` every EM is 0.0): `r_w['em'] == out['noa'][0]['em']`
    and the `tops` equality at `test_l8_msga.py:175` cannot fail. `[ran]` "noa = arm W" at the level of every model input.
14. All tests use N = 3, one placeholder layer, a 2-block model with BOS, `gen_batch` 2-5. `[ran]` N = 2 / 3 / 4, 2-4 layers, K = 12,
    no BOS, batch 8 with gen-batch 16.
15. The `--keep-preds` refusal is tested, but what happens when it is broken depends on R3. Not run by me (the coordinator did).
16. The non-tiny branch of `main` (`l8_msga.py:232-241`). `[read]` only: the lines of `l8_msg.py:299-308`.
17. `config.msg == 'w'` is asserted as the intended behaviour (R4).

Caught, for the record: answers from the `tsend` adapter; from the sender prompt; budget fixed at 16; three wrong flat -> [N][B]
mappings; steps + 1; steps averaged per question; empty answer left empty; empty count dropped; line format; window dropped from the
line; `shufa` = identity; `shufa` shuffling the windows too; offset 1; `noa` keeping the answers; controls not applied; patch never
removed; statistics not reset; statistics lost after the first chunk; training without answers; stream seed + 4; training on VAL;
receiver from B0; controls on fresh; fresh = VAL; pre-reading on fresh; gold answer in the line; answer of the next sender; one chunk
per sender; summary overwritten; answer time not counted; `shufa` predictions not saved; predictions in the wrong order; generation
flagged in train mode.

---

## sha256 of the files reviewed

```
6bf3a02c6dc1a34fb233f3528d581dac131161702e7f994286e08aed48ab0e9c  scripts/claude_v342/l8_msga.py
63e8cafbc50d21b7dbc3e22103ba8715f2bfd3f65ef7a7f67ff25f6aa2bc6b5d  scripts/claude_v342/test_l8_msga.py
```
Earlier versions read during this review: `l8_msga.py` `14fd9f8352cbbdd9119a5f1a19f4c6c3bb87ddb9a9873664fc8ea50532f324ef`;
`test_l8_msga.py` `d39f5045ed041ea2d0aae3305463e615cfb2b9fddb3dc77735340438c110b8bd`,
`23b27d58b1d692a88718b4a372d0f0b7eea379d9a0f4d93b4811a89c71a62721`.
Reused and unchanged: `l8_msg.py` `bf8bdd4f0a809118a85708de62e66fdce548fe8f1d90c1229be9778178b646fa`.
