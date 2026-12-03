LAUNCH OK

# Independent review of CEIL (D8-98 appendix 24): `l8_ceil.py` and `test_l8_ceil.py`

Reviewed files (uncommitted working copies, LF line endings, not modified by this review):

| file | sha256 |
|---|---|
| `scripts/claude_v342/l8_ceil.py` | `cc43904f3e023b46f7ccf872ab49207e29cfebd5755a52f3a26e69cf2d237bc4` |
| `scripts/claude_v342/test_l8_ceil.py` | `93815b8273befaa9aa41895a9fbbf806bd6a38e52cadbf057a59673c5da47187` |
| `scripts/claude_v342/l1_model.py` (reused, read) | `aa3a4eec71ea38b11b034282cd550c671c6358d037c2a7179c80ca4d438f5b86` |
| `scripts/claude_v342/l1_data.py` (reused, read) | `41d0db811e710579ddcdab76c8c622358984423da54a8e792716fa76c75263dd` |
| `scripts/claude_v342/l7_data.py` (reused, read) | `571a92688452a8d5e0ced6d6fac79ab1f40aeacf5f7549a3383c1bc57bfedb3d` |
| `scripts/claude_v342/l7_nagents.py` (reused, read) | `95fc55435951d59d196b88dd4e4ec4fc3689e31ab99facaa6d61b8dca7bad757` |
| `scripts/claude_v342/l8_bptr.py` (reused, read) | `cb55cc521bfb45059a72324b1c20360fdaf81725b2d4286b5c8f98e64d86a44e` |

What was run (local Windows python, torch, no peft, offline):
- `test_conditions`, `test_oracle_windows`: 2 passed. The three model tests were NOT run here (no peft); the "5 passed" is the author's.
- An independent randomized check (scratch script, not in the repo): 3,000 fake HotpotQA examples with random gold positions, the answer in the first / second / both / neither gold paragraph, out-of-range supporting-fact indices, shuffled supporting facts; each passed through `l1_data.shard_example` and `l7_data.reshard_row` for N = 2, 3, 4, 5. All five `read` document sets and both oracle windows were compared with expectations computed from the RAW example only: 12,000 N-agent rows + 3,000 splits_l1 rows, all equal.
- 14 mutations of `l8_ceil.py` against the two pure tests (results in the last section).
- The parser defaults for the two formal command lines were printed (values below).

## MUST-FIX

None found. Nothing in the two files makes a criterion number wrong or lets the run fail late in a way that loses data.

## What was checked and holds

1. Document sets (`l8_ceil.py:41-94`). `reshard_row` writes `gold_title` in context order, `gold_shards[k]` = shard of `gold_title[k]`, `sup[shard]` = supporting sentences of the gold paragraph in that shard, `answer_owner` = a shard index or None. `gold_info` pairs `gold_title[k]` with `gold_shards[k]` and reads `sup[shard]`, checks the title really is in that shard, and sorts by context index. `all` = the 10 paragraphs unchanged; `gold2` = the two gold paragraphs in context order; `gold2d2` = those + the first two non-gold paragraphs, re-sorted to context order; `sup` = title + supporting sentences; `ans1` = the gold paragraph of the `answer_owner` shard, None (left out, counted in `n_left_out`) when there is no owner. All confirmed by the randomized check, including answer-in-second-gold and splits_l1 rows whose `gold_title` is reversed.
2. Only variable = the document set. Every condition goes through the same `M.eval_plain` -> `Pair.pieces(batch, None, 'B4')` -> `make_pieces` -> `l1_data.full_prompt(row)` with only `row['all_paragraphs']` replaced (`l8_ceil.py:188-192`). `full_prompt` and `shrink_paragraphs` (mode B4) read nothing but `all_paragraphs`; no branch depends on the paragraph count. An empty sentence list gives `Title: X\n\n` and is counted in `empty_paragraphs`; in the shrink path it yields `['']` without error. Evaluation runs outside autocast, exactly as `l1_train.eval_pair` did for B4q.
3. Formal defaults (printed from `build_parser()` with the launcher's arguments): `read_ctx_tokens 2048, eval_batch 16, max_new_tokens 16, lora_r 16, lora_alpha 32, lora_dropout 0.0`; for orw `max_ctx_tokens 900, k_ev 32, sel_layer 18, gen_batch 16, score_batch 32`. B4q was launched as `--arm B4 --pair hetero --model Qwen/Qwen3-1.7B --max-ctx-tokens 2048 --keep-preds` with l1_train defaults (chain_day9_L1.sh:103,149,151,199): same context, batch, new tokens, rank, alpha. D8-97 used `--max-ctx-tokens 900 --k-ev 32 --sel-layer 18` (l7_prelaunch.sh:21): same as the defaults here.
4. `load_reader` (`l8_ceil.py:142-157`) cannot load nothing silently: arm and seed are checked, the nested state must have the key `Qwen/Qwen3-1.7B`, and the sorted LoRA names of the checkpoint must EQUAL the model's (`own != have` -> exit), then a strict copy. l1_train saves `state = {model name: trainable_state(pair)}` with names `agents.0.model....default.weight` from a one-agent B4 Pair; `build_pair('B4', 'hetero', model=name)` here builds the same module tree. The adapter is PEFT's `default`, active after `get_peft_model`; `Agent.generate` calls `self.model.generate` (the PeftModel). `copy_` casts to the model's LoRA dtype / device. `lora_dropout` 0.0 vs 0.05: no parameters, identity in eval mode — no effect.
5. `orw` (`l8_ceil.py:97-138, 211-244`). Gold holders send `" Title: <title>\n<sentences joined by a space>"` (supporting sentences / all sentences), the others `[]`. `OraclePrompter.windows` keeps the `(tag, agent, id)` cache contract of `Prompter.windows`; `eval_belief` calls it only through `round1_answers` (once per agent and question), then reuses the returned `wins` dict, so the counters are exact; they are reset per split and the cache is cleared per split. An empty window gives `hint_j + [] + "\n"`, token-for-token the shape of B-PTR's `ptrn` empty window. `doc_ctx` = 900 - 3 * (32 + 12) = 768, the same expression and arguments as `PtrPrompter` in `l8_bptr.py:155`.
6. `--sel-layer` does not matter for orw: its only use is `Prompter.windows` -> `attn_positions` (`l7_nagents.py:457`), which `OraclePrompter` overrides. `--k-ev` matters only through `doc_ctx` and the `bytes` readout (see notes).
7. Summary / JSON: no key collision in `dict(..., **res)` (res keys: `reader, model, conds` or `b0, recv, verify, model, kinds`); `n_agents` is 4 from the launcher (None would serialise as null); `truncation` has int keys (json writes them as strings); `jdump` handles numpy.
8. `d_vs_all` is computed on the same questions: `base` is the per-id EM of `all` of the same split, `em_all_same_questions` averages it over exactly the ids of the condition (`l8_ceil.py:196-202`); `--conds` must start with `all`.
9. Prediction files: `preds_<split>_read_<cond>.json` carry `id, pred, gold, em, f1, type, owner` in question order — enough for a paired bootstrap of (condition - all) joined by id, also by type. `preds_<split>_orw_<kind>.json` are `eval_belief` records (`id, ok.ver_sum, cands, ver_scores, owner, informed, ...`), the same format as B-PTR's `preds_<split>_ptr_k64.json`, so a paired comparison by id works if B-PTR was run with `--keep-preds`.

## SHOULD-FIX (none blocks the launch)

- S1 `l8_ceil.py:203-204, 238-242, 295-300` — the aggregates exist only in memory until `summary.json` is written at the very end. A Deadline (exit 3) or a crash in a later evaluation leaves the finished evaluations in `log.txt` and the preds files only (everything is recomputable from them, but a judge script that reads `summary.json` finds nothing). Fix: after each evaluation `M.jdump(dict(partial=True, results=res), os.path.join(args.out, 'partial.json'))`. Runtime risk is low: B-PTR N=4 (two configs x two splits, plus the pointer pass) took 4,313 / 4,779 s on a 5090; orw has longer prompts and a slower card, still well under 12,600 s; `tsup` (the criterion config) runs first.
- S2 `l8_ceil.py:284` — the sha256 of `--val` / `--fresh` is not recorded. ORACLE-POINTER-HEADROOM compares bigboy's orw with REF numbers produced on uk-linux / ic; "the only variable is the window source" holds only if bigboy's `val_N4.jsonl` is byte-identical (same shard assignment). Fix: `summary['data'] = {name: dict(path=..., sha256=M.file_sha256(path), n=len(rows))}`; before launch compare with `splits7_meta.json`.
- S3 `l8_ceil.py:144-157` — `load_reader` does not compare the checkpoint's `config` (`lora_r, lora_alpha, max_ctx_tokens, max_new_tokens`) with the arguments. A wrong `lora_alpha` cannot be seen from tensor shapes (and a rank-1 checkpoint would broadcast in `copy_`). The formal defaults are right, so this is a guard for non-default calls. Fix: compare those four keys of `ck['config']` and exit on a difference.
- S4 `l8_ceil.py:189, 204` — the preds rows carry no prompt length. In `all` at 2048 tokens some questions are truncated, and `shrink_paragraphs` cuts every paragraph, the gold ones included; on those questions `gold2 - all` measures truncation, not distraction. The summary reports the truncation counts per condition, but the judge cannot split by question. Fix: add `prompt_tokens=n_tok[k]` to each preds row (already computed) and report `d_vs_all` on the questions whose `all` prompt fits. (Recomputable offline with the tokenizer.)
- S5 Reproduction check — the script does not read the saved B4q numbers. B4q was run with `--keep-preds`, so `runs/l1/B4q-hetero-s<seed>/preds_val*.json` exist: the judge script should count per-question prediction differences against `preds_val_read_all.json` (stronger than |difference of EM| <= 0.5; a wrong context or alpha shows as hundreds of differences, GPU flips as a handful).

## Notes

- Oracle windows are not budgeted or truncated. `span_prompt` fits the own documents + question into `doc_ctx` = 768 and then appends the hints and windows unconditionally (`l7_nagents.py:476-483`); nothing downstream truncates (`assemble` pads to the longest, `generate` has only `max_new_tokens`). So `gold` prompts exceed 900 tokens (an agent without a gold paragraph reads two whole paragraphs); this is intended, costs only time and memory, and the reported `truncation` counts cover the own-document shrink only. `windows.tokens_mean_nonempty` is reported; the maximum is not.
- `out['truncation']` of the fresh split includes the VAL counts (`P.trunc` is never reset; `l7_nagents.py:961`; the same in B-PTR). Readout only.
- The `bytes` block of orw is meaningless: `belief_bytes` assumes `k_ev` = 32 tokens per window (`l7_nagents.py:948`). Do not report it.
- Empty windows: same prompt shape as `ptrn`, but `recv` / `verify` were trained on D8-97 windows that are always 32 tokens; the only precedent is the `ptrn` evaluation (VAL -2.1 / -1.5 vs `ptr`, fresh +1.1 / +0.8). In orw every prompt has one or two empty windows (N=4: 2 of 4 senders hold no gold). Appendix 24 section 8 names the long-window caveat; this one belongs next to it.
- orw has no in-run anchor. REF (60.10 / 60.50) and the centralized threshold (64.3 / 64.0) are numbers from other machines / GPUs; appendix 24 itself allows 0.5 of greedy flips for `read`. A `tsup` result within about 0.5 of either threshold should be decided by the paired per-question comparison with the saved B-PTR preds, or by rerunning `ptr/k64` on bigboy.
- Readouts of appendix 24 section 4 that are not in `summary.json` and must come from the preds files: `read` (condition - all) by question type (preds have `type`); `orw` by question type (the records have no `type`: join by id with `val_N4.jsonl`); `orw` per-agent round-1 own / other / none (derive from `ok['agent<i>']`, `owner`, `informed`; the summary's `em_by_owner` is keyed by the owner agent, not own / other / none). Round-1 per-agent EM, union any-correct and verifier AUROC are in the summary.
- `ans1` runs on a subset, so its batches (left padding) differ from `all`; under bf16 this can flip a few greedy answers. Negligible, but `ans1` is not bit-comparable to `all` the way the other conditions are.
- `--keep-preds` is ignored (the preds are always written). `--configs`, `--ptr-layer`, `--tsend-from`, `--train-stop-epoch` are inherited from `l8_bptr.build_parser` and unused; they appear in `config`.
- `read`: a missing `--reader-from` is detected only after the base model is loaded (about a minute), not at argument parsing.
- Degenerate case: a condition with zero questions (`ans1` under a tiny `--limit-eval`) crashes at the log line (`None` formatted with `:.2f`, `l8_ceil.py:205`). Not reachable in the formal run.
- Pre-launch checks on bigboy that the script cannot do for you: `runs/l1/B0-hetero-s<seed>`, `runs/l7/RECV-N4-s<seed>`, `runs/l7/VER-N4-s<seed>` present with the sha256 of the uk-linux originals (appendix 24 section 7 mentions only the B4q copy; the N=4 B-PTR runs were on uk-linux and ic); `hotpot/splits_l7/{val,fresh}_N4.jsonl` identical to uk-linux; `l8_ptr.py` present (imported through `l8_bptr`).

## Mutations the tests do not catch

Run against the two pure tests (survivors confirmed by execution; the randomized check above kills M1-M4):

- M1 `gold_info` returns the pairs unsorted (drop `sorted(..., key=index)`). Survives: the fixture `test_l7_nagents.raw_example` always puts the gold paragraphs at context positions 0 and 1, and the splits_l1 assertion only checks the set of shards. Harmless for splits_l7 rows (their `gold_title` is already in context order), wrong for splits_l1 rows.
- M2 `ans1` always returns the FIRST gold paragraph. Survives: in the fixture the answer is always in the first gold paragraph.
- M3 `gold2d2` = gold paragraphs followed by the distractors (no re-sort to context order). Survives for the same reason.
- M4 `gold2d2` = `paras[:4]`. Survives for the same reason.

Killed: distractors = last two; `sup` indexed by gold order instead of shard; window without the leading space; sentences joined without a space; windows not cached; owner 0 treated as none; `sup` = whole paragraphs; `gold` window = supporting sentences; splits_l1 default shards reversed; `gold2` reversed.

Survivors by reading (model tests not runnable here):

- The default of `--read-ctx-tokens` changed to 900 (or any default of the inherited parser changed): every CLI test passes explicit values; no test pins `build_parser().parse_args([])`.
- `job_read` ignoring `args.eval_batch` / `args.max_new_tokens`, or not passing `deadline` to `eval_plain`: the spy records only the pair's context and the rows. There is no Deadline -> `INCOMPLETE.json` / exit 3 test for either job.
- Dropping `P.span_cache.clear()` in `job_orw` (harmless: tags and ids differ per split).
- Anything in the truncation path: no test builds a prompt longer than the context, and no test has an empty supporting-sentence list (`empty_paragraphs` is asserted to be 0 only).
- `test_cli_tiny_read` compares the rows given to `eval_plain` with `CE.read_paragraphs` itself, so it pins the plumbing (order of conditions, the `ans1` filter, `d_vs_all` arithmetic from the preds files) but not the definitions; those rest on `test_conditions` and its fixture.

Suggested fixture fix for M1-M4: in `test_conditions`, build rows from a raw example whose gold paragraphs sit at random context positions with the answer in the second one (e.g. permute `context` of `raw_example` and move the answer sentence), and assert the document sets against the raw example.
