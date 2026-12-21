# Gaussian approximation and the spectrum of missed predictions

This experiment asks when fitting a better covariance model matters more than adding a nonlinear correction to Gaussian belief propagation (GBP). It compares matched Gaussian and exact binary predictors first on enumerated trees, then on archived model and agent evaluations. [The follow-up study](../gbp_trees/) covers structural counts, growing trees, label budgets and WebShop.

## Verify offline

In `experiments/spectrum`, run Python 3.11+ with assertions enabled. No packages, downloads or training are required.

```sh
python3 -B shift/src/prismverify.py
```

The final line starts with `PRISM verified`. The verifier checks [the release manifest](phase-prism.sha256), [28 historical manifests](results/shift/prism-sealed.csv), [14 completed jobs](results/shift/prism-jobs.csv) and the saved numerical contrasts. Of 290 historical checksum entries, 134 are present, 153 refer to omitted arrays or extracts and three refer to upstream split JSON files. Repeated references count separately. Downloaded split files can be checked against [their original digests](results/shift/prism-extraout.sha256). The offline check cannot authenticate inputs it cannot read.

## Synthetic mechanism

For an observed report pattern, subtract the moment-matched Gaussian mean from the exact discrete mean. Weight each residual vector by the square root of the pattern probability. The squared singular values of this matrix add up to the population excess squared error. Rank counts directions, while their weights say how costly the approximation is.

* [Direct enumeration](results/shift/prism-tree.csv) tested 472 positive Ising tree configurations with two to seven leaves. Gaussian messages, path covariances and the affine projection agreed within 1e−12. Of 456 cases with a nonzero residual rank, the median recovered fraction was 44.87% using the structure-selected terms and 97.84% using all second- and third-degree terms. See [the design](shift/PRISM-GAUSS.md) and [equal-width controls](results/shift/prism-anglesummary.csv).
* The [first weak-signal sweep](results/shift/prism-weak.csv) had 105 of 672 cases where at least one estimated slope differed by more than 0.1 from its limiting prediction. [Stable calculations](results/shift/prism-stable.csv) added 112 cases. At report reliability 0.1, the median fraction of available variance reduction missed by Gaussian prediction was 0.0288%. The median fraction **of the missed amount** left after cubic correction was 0.0443%. These are different denominators. [At reliability 0.5](results/shift/prism-regimes.csv) the respective fractions were 0.803% and 35.11%.
* [Three-leaf simulations](results/shift/prism-starsummary.csv) compare empirical and likelihood-based selection errors at five label budgets. [Principal-angle experiments](shift/PRISM-ANGLES.md) use an equal-weight sign prior. The numerical risk calculation covers that prior only.

The follow-up study reuses the direct and stable grids. Its results are dependent on these experiments.

## Transfer to model and agent evaluations

[The one-probe protocol](shift/PRISM-FIELD.md) uses the same candidate responses for all predictors. Each candidate is probed once, rotating the slot and averaging before scoring. Brier scores use the original target outcomes, with smaller values preferred. The Gaussian readout is a compiled affine map. The binary posterior is enumerated offline and read by lookup.

| Archive | Probes | Gaussian tree | Binary tree | All terms through degree 3 | Structured Gaussian | 2PL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PromptEval MMLU | 8 | 0.159353 | 0.160299 | 0.160365 | 0.146598 | 0.152394 |
| τ²-bench | 4 | 0.116811 | 0.115754 | 0.115745 | 0.110543 | 0.115104 |

[Scores and timings](results/shift/prism-fieldsumm.csv) · [matched contrasts](results/shift/prism-fieldpairs.csv) · [per-slot diagnostics](results/shift/prism-timing.csv)

The fitted tree comparison changes sign across datasets. The adjusted τ²-bench interval for Gaussian minus binary Brier spans zero. Structured Gaussian shrinkage obtained lower mean Brier than either fitted tree on both panels. On PromptEval the affine and binary readouts used 504 and 14,336 coefficient bytes, respectively, with median single-row readout times of 12.06 and 8.30 µs. Those timings exclude data acquisition and fitting. They describe these implementations and do not measure online model inference.

* [PromptEval](shift/PRISM-INPUTS.md) covers 57 equally weighted subjects, 64 training questions per subject and 10,394 total test questions. The experiment uses template positions 25–32 after a fixed permutation. Earlier evaluations reused questions and model roles.
* [τ²-bench](shift/PRISM-DATA.md) covers 70 complete held-out tasks in airline, retail and telecom. Average all 70 four-versus-four role assignments **within** each task. [Banking was excluded](shift/PRISM-AMEND.md) for inadequate coverage. No new API calls were made. This is prediction of archived rewards.
* [Repeated probes](shift/PRISM-LOCK.md) use a separate budget and estimand. See [allocation effects](results/shift/prism-design.csv), [query counts, costs and readout times](results/shift/prism-operational.csv) and [paired comparisons](results/shift/prism-pairs.csv). Missing costs are unknown. The [stronger controls](results/shift/prism-strongpairs.csv), [calibration gates](results/shift/prism-gatepairs.csv) and [controlled noise](results/shift/prism-probepairs.csv) reuse test rows and are exploratory.

## Rebuild in a fresh directory

From this directory on a compute node, prepare a separate workspace. The archived programs use relative paths and typically refuse to replace existing results.

```sh
set -eu
work=$(mktemp -d)
cp -R shift "$work/"
cd "$work"
mkdir -p results/shift
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
printf 'Results directory: %s/results/shift\n' "$work"
```

**Synthetic runs only.** These scripts use NumPy and no external data.

```sh
python3 -B shift/src/prismtree.py
python3 -B shift/src/prismangles.py
python3 -B shift/src/prismweak.py
python3 -B shift/src/prismstable.py
python3 -B shift/src/prismstar.py
PYTHONPATH=shift/src python3 -B -c 'from prismverify import mechanisms; mechanisms()' --write
```

**All panels.** Start in a separate fresh workspace. Follow [the input rebuild and first scoring commands](shift/PRISM-INPUTS.md), which include `prismtree.py`. Use Linux, Python 3.11, NumPy 1.x, SciPy, scikit-learn, PyArrow, MPI with mpi4py, a C++17 compiler and CatBoost for the cell-level controls. Check newly downloaded hashes and panel sizes against [the intake](results/shift/prism-intake.csv), [the extra configuration](results/shift/prism-extra.csv) and [the panels](results/shift/prism-panel.csv). Then run the remaining stages, adjusting MPI workers to the available CPU allocation.

```sh
mpirun -np 4 python3 -B shift/src/prismstrong.py
mpirun -np 4 python3 -B shift/src/prismgate.py
mpirun -np 4 python3 -B shift/src/prismprobe.py
python3 -B shift/src/prismchallenge.py --write
python3 -B shift/src/prismangles.py
python3 -B shift/src/prismweak.py
python3 -B shift/src/prismstable.py
python3 -B shift/src/prismstar.py
PYTHONPATH=shift/src python3 -B -c 'from prismverify import mechanisms; mechanisms()' --write
```

Use `--write` only for new scratch summaries. A fresh rebuild produces numeric results without the original scheduler receipts. Compare to the saved results by experiment keys, allowing for hardware and numerical differences. The [PBS recipes](hpc/) document the historical execution environment. The portable download path reconstructs older local caches and has not been independently replayed end to end. Job IDs, timestamps, upstream split JSON, raw trajectories, prompts and training arrays are omitted.
