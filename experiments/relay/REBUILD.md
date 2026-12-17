# Reproduce a run

Work in this directory. Keep assertions enabled. The published tables are measurements from the recorded runs. Do fresh training and model inference in an empty copy containing only code, theory scripts, qa and the plans. Do not reuse the release's results directory for a new run. The following instructions use Bash. Large jobs should run in a compute allocation.

## 1. Numerical checks

Use CPython 3.12, NumPy 1.26.4 and SciPy 1.13.1. No network, torch, raw texts or checkpoints are needed. On an unmodified release run `bash verify.sh`. It checks SHA-256 digests, independently reconstructs the rankings and gating calculations, reproduces the listwise decisions from numeric shards, and checks finite cases, reader statistics, token accounting, timings as recorded, the 5,000 masks and order effects. Generated tables are built in a temporary copy.

The offline boundary is the published score tables, label positions, timing traces, expert hits, agreement flags and reader metrics. The package cannot remeasure elapsed time, reproduce a model's original training or independently establish the mapping from a private question to the archived reference without downloading the raw sources. No per-question text, source question IDs, expert position file, original generations or model parameters are distributed here.

## 2. Training and source alignment

Use the numerical environment above with PyArrow 17.0.0 and scikit-learn 1.5.2. Use a single BLAS and OpenMP thread per worker. You also need git and curl for the public source files. See [stage.py](code/stage.py) and [paired.py](code/paired.py) for pinned digests. Run the following from a fresh experiment directory.

~~~bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p results private/models
bash code/get.sh
bash code/reference.sh
python3 -B code/stage.py
python3 -B code/target.py
python3 -B code/features.py 4 train dev test confirm
for a in plain rule doc pair edge cover linear full; do
    python3 -B code/learn.py "$a" fit test dev
    python3 -B code/learn.py "$a" frozen confirm
done
for a in full doc pair; do
    python3 -B code/learn.py "$a" frozen target
done
for s in test confirm; do
    python3 -B code/paired.py --split "$s" --compare results/"$s"-{plain,rule,pair,full,cover,edge,doc,linear}.csv
done
python3 -B code/paired.py --split target --n 2600 --compare results/target-{full,doc,pair}.csv
python3 -B code/route.py stage test confirm
python3 -B code/batch.py stage
python3 -B code/exact.py
python3 -B code/stable.py
python3 -B code/graph.py dev test confirm
for a in 142 143 144 145 146 facts report; do
    python3 -B code/replicate.py "$a"
done
python3 -B code/metrics.py test confirm
~~~

Only load pickles you have just trained. Bootstraps use whole questions. The query order and document shuffles are deterministic. For panel A use split test, panel B confirm and batch C target. A long decision CSV uses i for the zero-based question, u and v for the two shuffled article positions, ns for nanoseconds and tokens for the method-specific usage. See [PLAN](PLAN.md), [FOLLOWUP](FOLLOWUP.md), [TARGET](TARGET.md) and [ORDER](ORDER.md) for the sequence of decisions.

## 3. Actual ranking and reading

The recorded neural runs used PyTorch 2.1.2, Transformers 4.48.3 and safetensors, with CUDA 12.1 for accelerator jobs. Use an isolated compatible environment. These jobs download large public checkpoints. Keep the data and weights under private/. In this section code/checkpoints.py places the weights in private/models and the explicit flags override the original cluster defaults.

~~~bash
bash code/models.sh
python3 -B code/checkpoints.py private
export TOKENIZERS_PARALLELISM=false TRANSFORMERS_OFFLINE=1
python3 -B code/encoder.py
python3 -B code/metrics.py neural test confirm
export RELAY_Q05="$PWD/private/models/Q05"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for j in {0..31}; do python3 -B code/listwise.py infer "$j" 32 --all-orders; done
python3 -B code/listwise.py merge 32
python3 -B code/listwise.py check 32
mkdir -p results/cpu
for j in {0..7}; do python3 -B code/encoder.py --device cpu --parts 32 --shard "$j" --out results/cpu; done
~~~

The CPU encoder check covers a systematic 384-question subset (indices modulo 32 below eight), distinct from the 384-question reader subset. Above, distribute the worker indices over separate processes if available. Serial execution is much slower. The published listwise diagnostic uses all 32 shards. Every order is charged independently.

~~~bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
q=(--model private/models/Q15)
a=(results/test-{plain,doc,pair,full,rule,edge,cover,tilt,neural,graph}.csv private/paired-test.csv private/routed-test.csv --policy bm25 --policy doc --policy pair --policy full --policy gaussian --policy rule --policy edge --policy cover --policy beam_archive --policy mini --policy bge --policy bge2 --policy mini2 --policy tilt --policy cold --policy ppr --policy gate5 --policy gate10 --policy gate20)
b=(results/confirm-{plain,doc,pair,full,tilt,graph}.csv private/paired-confirm.csv private/routed-confirm.csv --split confirm --policy bm25 --policy doc --policy pair --policy full --policy gaussian --policy tilt --policy cold --policy ppr --policy beam_archive --policy gate5 --policy gate10 --policy gate20)
python3 -B qa/run.py "${a[@]}" "${q[@]}"
python3 -B qa/run.py "${b[@]}" "${q[@]}"
python3 -B qa/last.py "${a[@]}" "${q[@]}" --tag last --out results/last-test
python3 -B qa/last.py "${b[@]}" "${q[@]}" --tag last --out results/last-confirm
python3 -B qa/verify.py results/test-{plain,doc,pair,full,rule,edge,cover,tilt,neural,graph}.csv private/paired-test.csv private/routed-test.csv "${q[@]}"
python3 -B qa/checklast.py results/confirm-{plain,doc,pair,full,tilt,graph}.csv private/paired-confirm.csv private/routed-confirm.csv "${q[@]}" --out results/last-confirm --tag last
c=(results/test-{plain,doc,pair,full,rule,edge,cover}.csv private/paired-test.csv --policy bm25 --policy doc --policy pair --policy full --policy gaussian --policy rule --policy edge --policy cover --policy beam_archive)
for j in {0..23}; do python3 -B qa/cpu.py "${c[@]}" "${q[@]}" --threads 3 --parts 24 --shard "$j"; done
python3 -B qa/cpu.py "${c[@]}" "${q[@]}" --threads 3 --stage score
python3 -B code/device.py
python3 -B code/cost.py
~~~

The CPU and GPU schedules use different cache namespaces. Do not run concurrent workers on the same question and tag. The original reader calls were staged, with exact-token caching between stages. A fresh combined run can have different latency. The optional comparison to a second archived evaluator uses a separate project checkout and is unnecessary for the self-contained scorer. See [reader details](qa/README.md) and [reader plan](qa/PLAN.md). The question-last script differs in the position of the question alone. The two checkers reconstruct the respective prompt orders.

## Source credits

The [HotpotQA project](https://hotpotqa.github.io/) and the [dataset card](https://huggingface.co/datasets/hotpotqa/hotpot_qa) describe the original data and attribution. The benchmark is credited to Yang et al., EMNLP 2018. Preserve the upstream CC BY-SA terms for derived dataset material. The [Beam Retrieval publication](https://aclanthology.org/2024.naacl-long.96/) and [author repository](https://github.com/canghongjian/beam_retriever/tree/902980bfb5bd47a963569ab9c3621fd5ae81204a) are the reference for the archived decisions. The [MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), [BGE](https://huggingface.co/BAAI/bge-reranker-base), [Qwen 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [Qwen 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) model cards govern use of the respective weights. The raw checkpoints remain upstream.
