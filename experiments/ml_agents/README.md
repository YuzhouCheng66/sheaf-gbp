# Predicting unobserved model and agent outcomes

This track tests a transfer of [short-form prediction](../short_forms/README.md) to evaluation with automatic feedback. Given a small set of observed pass/fail results, can we predict the probability of success on a separate set of model–template pairs or software issues? The inputs are archived outcomes with known answers. The experiments made no paid model calls, ran no software patches and measured no change in online routing or software repair ability.

[First comparison](results/shift/quest-pairs.csv) · [Matched inputs](results/shift/quest-secondpairs.csv) · [Coverage](results/shift/quest-coverpairs.csv) · [Third template set](results/shift/quest-boundpairs.csv) · [Agent sensitivity](results/shift/quest-sensitivity.csv)

## Why group the observations?

For model $g$, let $x_{gj}$ indicate whether template $j$ led to the correct answer. The restriction sends the vector of outcomes to its count $c_g = \sum_j x_{gj}$. With known group sizes, this preserves model identity while discarding the order of successes. If the covariance and cross-covariance with held-out targets are invariant under independent within-group permutations, the Gaussian linear predictor assigns equal coefficients within each group. A dense implementation then agrees with the count readout. Template-specific effects can break that symmetry.

The experiment varies which measurements are purchased and how correlations are estimated. The [Gaussian code](shift/src/questcore.py) compiles a conditional mean into an affine readout. Standard vector GBP with matched factors can compute that same mean. A matched dense check isolates compression. It cannot establish a new solver advantage.

## PromptEval MMLU

We use [archived correctness matrices](https://huggingface.co/datasets/PromptEval/PromptEval_MMLU_correctness/tree/1639d5ea14c362f6964f260ae81bd903af760187) for 57 subjects. Each subject has 15 models and 100 templates. We fit on 64 fully observed questions per subject. Each of the 10,394 remaining questions has eight candidate models, seven target models and 56 target outcomes. Three disjoint template sets share the same subject-specific model roles and questions, so they are dependent replications. The reported loss is per-outcome Brier score averaged equally across subjects, lower is better.

| Third template set | Observed outcomes per test question | Brier |
|---|---:|---:|
| Count readout, eight models × three templates | 24 | 0.144943 |
| Four models × eight templates, training-selected from all 70 subsets | 32 | 0.148366 |
| Total-score regression, same inputs | 24 | 0.151195 |
| Augmented grouped ridge with pooled targets, same inputs | 24 | 0.148577 |
| Calibrated probabilistic matrix factorization (PMF), same inputs | 24 | 0.147774 |
| PMF free to select individual cells | 24 | 0.146266 |
| Original questionnaire covariance | 24 | 0.145035 |

The [paired results](results/shift/quest-boundpairs.csv) show a mean gain of 0.003423 over the training-selected four-model design, with a family-adjusted 95% interval of [0.001758, 0.005087] and 48 wins in 57 subjects. Intervals against free-choice PMF and the original covariance include zero. The result supports spreading the budget across models in this cohort. The variance-based rule for deciding which design wins in each subject performed poorly.

**Efficiency and cost.** On the [second template set](results/shift/quest-secondsummary.csv), compare `count` and `dense_equiv` at `k=24`. Both obtain 0.143121 Brier. The count message uses 16 versus 24 bits and stores 896 versus 11,200 bytes of coefficients and intercepts. Median CPU time per single readout was **10.44 versus 7.64 µs**, so a smaller representation did not imply lower latency. These times exclude model calls. The 24-versus-32 design reduces held-out observations by 25%. Counting the full 64-question training matrix per subject reduces the proportional saving. The archive cannot resolve actual dollar costs across model families.

## SWE-bench Verified

The [public submission archive](https://github.com/SWE-bench/experiments/tree/40f164d5b8f1d249bf95a6df8b74b577fd8e519d/evaluation/verified) and [task metadata](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified/tree/c104f840cc67f8b6eec6f759ebc8b2693d585d4a) yield 173 usable submissions from 180 records. Seven unavailable records were excluded. We train on the first 64 submissions by date and evaluate the next 109. Each issue group contains eight tasks within a repository. Of 58 groups, 28 supply candidates and 30 supply 240 target outcomes. Half of the targets are Django issues. Scores average submissions within 37 team labels and then weight labels equally. The same underlying model or team can appear repeatedly.

| Identical 64 observed issues | Brier | Single CPU readout | Cached bytes |
|---|---:|---:|---:|
| Count and estimated-duration contrast (`main`) | 0.117461 | 10.29 µs | 32,640 |
| Count only (`morig`) | 0.118538 | 9.72 µs | 17,280 |
| Dense equivalent (`exact`) | 0.117461 | 10.23 µs | 124,800 |
| Matched PMF (`mpmf`) | 0.112181 | 38.13 µs | 124,816 |
| Matched two-parameter logistic IRT (`mirt`) | **0.106426** | 22.33 µs | 61,000 |

The extra direction improved over counts alone. The [full comparison](results/shift/quest-summary.csv) favors 2PL for predictive accuracy. Archived cost fields are available for only 40 later submissions of one agent family, so cost estimates do not extend to every submission. The time split and repository concentration limit generalization.

## Verify offline

Run with Python 3.11+ and assertions enabled from this directory.

```sh
python3 -B verify.py
```

The standard-library check verifies [CSV digests](SHA256SUMS), source manifests, date ordering, archive coverage, disjoint template sets, complete four-model subset coverage and paired statistics. It checks recorded equivalence diagnostics without downloading raw responses, retraining or timing. The [file list](shift/prompt-files.csv) contains names and hashes only. The [submission index](shift/swe-board.csv) identifies the public records. The release excludes model outputs, prompts, issue descriptions, patches, cluster logs and credentials.

## Refit on a Linux compute node

The [runner](replay.py) uses an unused output directory. The plan has no side effects. The second command requires network access, an allocated set of MPI ranks and the public sources under their respective terms.

```sh
python3 -B replay.py --plan ./scratch/preview
python3 -B replay.py --workers 8 ./scratch/new-evaluation
```

Use GNU C++17, Python 3.11+, MPI with `mpirun`, mpi4py, NumPy 1.x, SciPy, scikit-learn, CatBoost and PyArrow. The recorded environment included SciPy 1.12.0, scikit-learn 1.5.2, CatBoost 1.2.8, PyArrow 18.1.0 and mpi4py 3.1.4. The runner limits BLAS to one thread per process.

1. [Fetch correctness matrices](shift/src/questfetch.py), [read submission results](shift/src/questswe.py) and [recover detail records](shift/src/questcost.py). The runner compares source digests and coverage against the archive before fitting, so a failed download cannot silently change the cohort.
2. [Build panels](shift/src/questpanel.py), estimate Gaussian parameters and [score the first comparison](shift/src/questscore.py). The planner is compiled from [C++ source](shift/src/facetplan.cpp).
3. Run the [count ablations](shift/src/questcounts.py), [enumerate model subsets](shift/src/questcover.py), then [freeze and evaluate the third set](shift/src/questbound.py).
4. Recompute derived tables in the new directory and check internal consistency. Compare the new `results/shift/` summaries with the archived tables by method, budget and cohort. Timing and floating-point results can differ across hardware and libraries. Only the archived CSVs have release digests.

For the separate offline reward experiment on agent search trees, see [GBP on trees](../gbp_trees/).
