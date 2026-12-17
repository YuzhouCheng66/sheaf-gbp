# HotpotQA short-answer reader

Use the relay working directory for all commands. The primary reader panel is the first 384 questions staged by code/stage.py. Retrieval decisions are inputs to this program. Each input CSV uses a zero-based question index i, a policy name and two different zero-based article positions u and v. The program ignores indices at or above 384. It requires one row per selected policy and question. The names all10, closed and oracle are reserved. All other columns are ignored. A method with an abstention and a forced fallback pair measures the fallback unless removed from the input list.

## Setup and execution

The frozen [Qwen2.5-1.5B-Instruct snapshot](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) resides in ../field/models/Q15. Supply config.json, generation_config.json, model.safetensors, tokenizer.json and tokenizer_config.json, or set --model. The expected weight digest comes from ../field/hpc/checkpoints.py. The cluster uses CUDA, bf16, PyTorch 2.1.2, Transformers 4.48.3 and NumPy. Input validation only needs Python.

    python3 -B qa/run.py results/a.csv results/b.csv --stage plan
    python3 -Bu qa/run.py results/a.csv results/b.csv
    python3 -B qa/verify.py results/a.csv results/b.csv

Substitute the actual long tables. To select only some policies, add --policy name repeatedly to run.py, including the plan stage. Names in verify.py are picked up from the scored trace. The default single-process command scores after generation. The private audit uses its own answer scorer and the same tokenizer, reconstructing every prompt and rechecking the EM/F1 values and lengths against private token IDs. Add --field ../field to verify.py to check agreement with the earlier field/hot scorer too. It does not rerun generation or independently validate a device clock.

To submit a single reader job from the staged directory, export QA_FILES as space-separated paths without spaces. Optionally set QA_POLICIES to a space-separated list of names. Pass only exported variables to qsub.

    export QA_FILES='results/a.csv results/b.csv'
    qsub -v QA_FILES qa/read.pbs

For a four-way split, export QA_PARTS=4, submit qsub -J 0-3 -v QA_FILES,QA_PARTS qa/read.pbs, and run the following in the same environment after every shard has finished.

    python3 -Bu qa/run.py results/a.csv results/b.csv --stage score

Each shard processes indices shard::parts. Keep settings, checkpoint, CPU library versions and GPU type consistent. A shared filesystem is required. Resubmitting an incomplete job with the same inputs reuses completed questions. A same-index, same-token-sequence request can also be reused in a later policy schedule. Use a fresh --tag or QA_TAG for independent timings. Avoid concurrent jobs touching the same question under the same tag. Use --split confirm or QA_SPLIT=confirm for a separate confirmation run. Its default public directory is results/qa-confirm.

## Reader protocol

The question appears first. Supply zero, two or ten full title and passage strings, in increasing order of their pre-shuffled article positions. The final line gives the short-answer instruction used by field/hot. Apply the checkpoint chat template and generate greedily up to 12 new token positions with KV caching and one beam. No prompt truncation or postprocessing beyond decoding and stripping outer whitespace. Output lengths include the terminal EOS position if produced. Capped counts prompts reaching the limit without EOS. The [official HotpotQA answer scorer](https://raw.githubusercontent.com/hotpotqa/hotpot/master/hotpot_evaluate_v1.py) compares normalized strings and uses a token multiset for F1 with special handling for yes, no and noanswer. Scores are fractions. Complete evidence and recall concern paragraphs. All10 and oracle necessarily contain both reference articles, and closed has none.

Warm-up uses four synthetic prompts. An individual request is timed at batch size one with CUDA synchronization immediately before starting the clock and at completion. The timer covers template construction, tokenization, hashing the token sequence, device transfers, greedy generation and decoding. Uncharged operations include loading the checkpoint, file I/O, selector execution, cache checkpointing, validation and scoring. Times measure the reader alone. Adding the selector cost requires paired, aligned rows from exactly the same indices. Cross-policy sharing charges the same service time to each policy for identical requests. This is a replay of the same measured response. It is not an independent timing trial for each policy.

## CPU alternative

CPU fallback runs the identical document schedule, prompt, tokenizer, checkpoint, limit and scoring implementation using float32, batch size one and synchronous CPU inference. It has a distinct cache and output directory. Floating-point differences can change generated answers, so keep the two measurements separate. Select 2, 3 or 4 CPU threads per process, with a default of 3 and a common processor model across shards.

    python3 -Bu qa/cpu.py results/a.csv results/b.csv --threads 3 --tag cpu
    python3 -B qa/verify.py results/a.csv results/b.csv --tag cpu --out results/qa-cpu

To distribute it, add --shard J --parts P with one unique J from zero through P minus one per worker. Merge only after every worker has exited normally by running the cpu.py command with --stage score and no shard arguments.

## Files and disclosure

Do not distribute private/reader, private question files or answer keys. The private cache contains original input and generated token IDs, which can recover the original text. Results/qa (lowercase results on disk) contains only numerical outcomes, labels identifying policies, environment and configuration metadata, and digests. The public script below rechecks accounting and regenerates the summaries using just those traces and NumPy.

    python3 -B qa/report.py results/qa

- rows.csv gives the policy-level decisions and measured reader work. Times are nanoseconds.
- meta.json records the model, hardware, input and configuration digests.
- summary.csv gives per-policy mean outcomes, input and generated token totals, latency quantiles, and frequencies of empty and capped responses.
- paired.csv lists every contrast in alphabetical order as left minus right. Wins and losses measure EM changes. Intervals are paired percentile intervals from 5,000 question resamples. They are descriptive, conditional on the reader and timing run, and unadjusted for multiple comparisons.
- charges.json separates logical usage and distinct requests in the scored panel. It excludes synthetic warm-ups and any calls outside that panel.
