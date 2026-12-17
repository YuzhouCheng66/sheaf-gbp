# Listwise diagnostic

Run all commands from the district directory. This directory contains a test of whether comparisons obtained by scoring entire short candidate lists can be recovered as restrictions of one common score vector. It also compares ranking methods on the same questions.

## Replay on saved responses

With NumPy available and no network, run

    python3 -B context/verify.py

This independently refits a Gaussian model with explicit per-packet offsets by least squares. It tests the estimated minimum tolerances by shortest-path feasibility on item differences and checks each arm's ranking, timing sums, token counts and gold-title coverage from the numerical traces and results/hot-keys.npz. The traces record full-precision letter scores, numerical item identifiers, token counts, prompt token hashes and service times. They contain no question or passage text. Rerun the analysis in a separate copy to regenerate the numerical reports and table.

    python3 -B context/analyze.py

The report uses stored timing samples unless --timing is specified. Bootstrap intervals use 5,000 resamples of normalized question groups with a fixed random seed. Every arm in a contrast uses the same resampled groups. They are marginal descriptive intervals.

## New run

First stage HotpotQA with code/stage.py as in the main reproduction guide. Use [Qwen2.5-0.5B-Instruct at the pinned snapshot](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775), with config.json, generation_config.json, tokenizer_config.json, tokenizer.json and model.safetensors. The expected SHA256 of model.safetensors is fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe. Supply the directory via DISTRICT_Q05 or put it in ../field/models/Q05. The run uses CPU inference with PyTorch 2.1.2 and Transformers 4.48.3, with NumPy available. Reproduction does not require a GPU or text-generation service.

Use a fresh copy without context/runs for a new experiment. Re-running an interrupted shard resumes from its last complete item. Do not mix traces from different runs.

    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false TRANSFORMERS_OFFLINE=1
    for k in $(seq 0 15); do python3 -Bu context/listwise.py "$k" 16; done
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python3 -Bu context/analyze.py --timing
    python3 -Bu context/verify.py --tokens

The sixteen shard executions can run concurrently. Each loads a full model and uses two inference threads. The included PBS scripts adapt this sequence to the cluster used for measurement. The --tokens option reconstructs each prompt with the model tokenizer and verifies the recorded lengths and hashes. Finite precision and timing depend on hardware. A new run overwrites the analysis files and requires updating the prose if numerical results differ.

## Exploratory slot calibration

The design in BIAS.md was added after launching inference. This analysis uses the same traces and runs without a model. It uses the first complete set of normalized groups that fills 64 places for calibration, preserving dataset order when all groups are singletons. It assigns the other 64 questions to evaluation. The per-question fit uses original test logits only. All rules reuse their original slot correction when the order changes.

    python3 -B context/position.py

Use --timing on the first run without saved bias_time.json. The script replays held-out results into bias.csv and bias.json. It checks the rank of every reduced design and verifies the rectangle diagnostic independently by projecting the retained logits onto the design with item, worker and slot coefficients. It also verifies the shared fit by projecting out item and worker coefficients before fitting slot effects. The reported time of fitting slot offsets excludes the model calls, for which bias.json provides separate calibration and evaluation counts, tokens and seconds. All bootstrap comparisons use a single common set of 5,000 resampled groups on the 64 evaluation questions. They condition on the chosen calibration set.

The table in results.tex uses rows.tex and bias_rows.tex generated from the full-precision reports. The prose in findings.tex and bias_findings.tex describes the particular recorded run.
