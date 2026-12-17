# Which Score Should We Check Again?

Numerical supplement to *Adaptive Recovery of Relative Scores with Sheaf GBP*. On this branch, run the commands from `experiments/audits/`. Run the following from the directory containing this file. The offline checks do not download checkpoints, send prompts or need a scheduler.

    bash verify.sh > check.log
    tail -n 15 check.log

Use Python 3.12, NumPy 1.26.4 and SciPy 1.13.1. The release was checked on Linux. Keep Python assertions enabled. verify.sh checks the supplied files against MANIFEST.sha256, validates the historical tables and runs independent checks on the retrieval and speech panels and the listwise diagnostics. It also reruns numerical summaries in a temporary copy. It does not infer the original latency from a stored array or validate the upstream training of any checkpoint. Hash checks are expected to fail after editing the files.

## Results by question

| Question | Data | Implementation or independent check |
|---|---|---|
| Does the exact code survive small exhaustive tests? | results/finite.json | tests/falsify.py |
| Can ordinary Gaussian estimates reproduce audited decisions? | results/means.csv, against.csv and ten per-case CSVs | code/cover.py, panel.py and tests/retrieval.py |
| What if a score can move in either direction? | results/twins.csv | tests/shift.py, paired alternative worlds and equal prefixes |
| Does a real scorer agree across devices? | results/drift.csv and the six GPU score arrays | tests/shift.py |
| How much time is spent on inference? | results/live/, live.csv, livepaired.csv, gpu.csv and gpupaired.csv | code/live.py, report.py |
| How long does decoding alone take? | results/scaling.csv, bound.csv, net.csv and corresponding per-run CSVs | code/scaling.py, controls.py and net.py |
| What if a listwise LM lacks a fixed score? | context/diagnostics.csv, decisions.csv, bias.csv and runs/ | [Listwise guide](context/README.md) |
| Do additional measurements reduce timing errors? | audio/data, audio/follow and audio/third | [Acoustic guide](audio/README.md), check_second.py, check_third.py, exact_profile.py |
| Which prior results survive comparison? | archive/data/ledger.csv, families.csv and linked indices | [Evidence guide](archive/README.md) |

Diagnostic labels are kept as recorded. In the third speech panel random_pair is the fixed pair (0,6). In the live and replay results matched is ordinary Gaussian least squares after enumerating deletions followed by the identical consistency gate and inquiry. In the latency summaries d means Audit minus the indicated method. Primary retrieval quality is nDCG@10 on SciFact and NFCorpus, or both gold titles in the two positions on HotpotQA. Exact and keep instead refer to the clean rounded predictor. Archived LMs, supervised variants, synthetic faults, repeated views of a question and nested subsets are not independent replications. Missing measurement fields should stay missing.

## Regenerating numerical results

Use a disposable copy for regeneration. The following commands overwrite generated files and leave the released input archive unchanged.

    export PYTHONPATH="$PWD/code"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python3 -B tests/falsify.py
    python3 -B code/panel.py eval
    python3 -B code/report.py panel live gpu
    python3 -B tests/shift.py
    python3 -B tests/overload.py
    python3 -B tests/livecheck.py
    python3 -B code/scaling.py
    python3 -B code/controls.py
    python3 -B code/net.py

The exhaustive test is separate from the default checks because it enumerates millions of configurations. Timing runs are hardware dependent. Exact integer groups and small cases test design invariants. The Python timing and ranking routines use integer affine geometry for prime orders only. The finite tests implement the order-four extension separately. Floating-point least squares can select different minima on ties. The projection test in net.py uses bounded int64 inputs, as in the experiments. External calls are simulated on stored relative scores except where code/live.py explicitly runs the checkpoint. Plans and follow-up notes record the order of design decisions. They were internal notes. The paired two-world check, excess faults, extra timing controls, device comparison and position fits were added after initial results.

## Repeating model inference

Obtain datasets and checkpoints under the applicable upstream terms. No model weights, raw text corpora, speech waveforms, account credentials or prompt text are bundled. Consult the linked guides for the exact audio and listwise procedures. The direct retrieval measurements used pinned evaluations of [MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) and [BGE](https://huggingface.co/BAAI/bge-reranker-base). Stage SciFact and NFCorpus from [BEIR](https://github.com/beir-cellar/beir) and the HotpotQA distractor validation split. The scripts check input files and use numerical IDs or hashes in released tables. The pretrained rerankers read entire question-document pairs truncated at 256 tokens. The small listwise model sees short excerpts. Scores from these different experiments cannot measure a causal effect of the architecture.

    mkdir -p private logs results
    bash hpc/fetch.sh
    sha256sum -c logs/fetch.log
    curl --fail --location 'https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet' -o private/hp.validation.parquet
    python3 -B code/stage.py

The staging job used Arrow 17.0.0. Inference used PyTorch 2.1.2 with Transformers 4.48.3 and local fast tokenizers. Install the dependencies required by those checkpoints including safetensors, SentencePiece and tokenizers. For independent model scoring, use the following commands after staging. Running sequentially gives the numerical workflow. Recorded latency requires the concurrency in hpc/warm.pbs. The scripts are references for Imperial CX3. Adapt module names and point PYTHONPATH to the local environment on another machine. Run batch examples from this directory with the required inputs and output directories already present. No password or API key is required for offline verification.

    for k in {0..23}; do SCORER_DEVICE=cpu python3 -B code/score.py "$k" 24; done
    python3 -B code/panel.py merge eval
    SCORER_DEVICE=cuda python3 -B code/score.py
    for k in {0..23}; do SCORER_DEVICE=cpu python3 -B code/live.py "$k" 24 48; done
    SCORER_DEVICE=cuda python3 -B code/live.py 0 1 48
    python3 -B code/report.py panel live gpu

The GPU scoring command writes new arrays under private/gpu. To compare new outputs, copy each file ending in -0.npz from there to results with that suffix replaced by -gpu.npz in the disposable copy before running tests/shift.py. Otherwise the script deliberately uses the published arrays. Compare against checked-in results before interpreting timing differences. CPU times used a shared Rome node, 24 concurrent processes with three CPU threads each. GPU timing used one L40S worker. Batches concatenate all packets in the same wave, pad to 256 positions and preserve repeated items. A wave is a logical stage. A packet count is not a count of separate GPU launches. Accelerator contention, padding and network latency can reverse any work-based ordering.

## Provenance and scope

The clean scored inputs are stored as numeric arrays. See [data attribution and source notes](../SOURCES.md). The historical register gives source identifiers and commitments for the archived summaries, without redistributing earlier repositories, raw simulations or models. The release establishes no public leaderboard record. See the paper for references, constraints of each comparator and confidence intervals.
