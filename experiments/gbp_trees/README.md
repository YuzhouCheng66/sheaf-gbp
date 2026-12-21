# What Gaussian messages miss on binary trees

How much predictive information survives if we replace a binary tree law with a Gaussian tree having the same first two moments? The matched Gaussian mean gives the best affine predictor under that law. Exact discrete BP can also use higher-order interactions. The experiments separate the number of omitted directions, the loss they account for and the cost of learning a correction.

See [the spectral experiments](../spectrum/) for the underlying enumeration. The same `prism-tree.csv` and `prism-stable.csv` appear in both directories so the two offline checks work independently. Count these configurations once.

## Check the saved experiments

Run in `experiments/gbp_trees` with Python 3.11+ and the standard library.

```sh
python3 -B shift/src/crownverify.py
```

A successful run ends in `PASS`. Leave assertions enabled. The verifier checks [the release manifest](phase-crown.sha256), the [55 original compute manifests](results/shift/crown-finalhash.csv), 193 publicly available entries, numerical identities and all six WebShop paired estimates. The 12 omitted inputs have archived checksums. This check reads saved outputs and does not authenticate absent inputs, execute training or prove the theory.

## Results and controls

| Question | Experiment | Finding |
| --- | --- | --- |
| How many directions are missing? | [784 fixed trees](results/shift/crown-forest.csv), [32 extra cases](results/shift/crown-special.csv) | The structural count agrees with the computed ranks. The grid contains 4,192 directions with predicted squared-loss order ε⁴ and 1,312 of order ε⁶. ε measures report reliability. |
| Does the bound give a useful certificate? | [4,704 projections](results/shift/crown-project.csv) and [bounds](results/shift/crown-certificate.csv) | All reported errors lie inside the numerical bounds within tolerance. At ε = 0.1, 764 of 784 product bounds are below 0.01. |
| Does a correction repay the labeling cost? | [Unknown star slopes](shift/CROWN-LEARN.md), [12,288 method rows](results/shift/crown-learn.csv) | With 2,048 leaves and 131,072 labeled training examples, mean spin MSE was 0.50210 for known-slope Gaussian, 0.46893 for fitted cubic and 0.45814 for fitted discrete BP. At one eighth as many labels as leaves, cubic lost to known-slope Gaussian at all three widths. |
| Can the preferred estimator reverse? | [Predictions](results/shift/crown-before.csv), [matched contrasts](results/shift/crown-after.csv), [sentiment check](results/shift/crown-reverse.csv) | Predicted signs agreed in 288 of 288 specified-law comparisons. On four selected sentiment contrasts, all four directions agreed and two intervals excluded zero. The development split came from the same archive after analysis of the test split. |

The [WebShop study](shift/CROWN-SHOP.md) hid terminal rewards in completed AgentRM search trees. The main comparison used 209 fitting, 52 calibration and 88 test trees. At four revealed rewards per mask the following results were measured.

| Method | Reward MSE ↓ | Batch readout, µs per mask ↓ | Setup, s |
| --- | ---: | ---: | ---: |
| Shuffled probe locations | 0.06587 | 0.060 | 0.00294 |
| Fitted Gaussian tree | 0.05625 | 0.063 | 0.01145 |
| Histogram gradient boosting | 0.03864 | 22.301 | 0.46096 |

[Per-tree scores](results/shift/crown-shopscore.csv) · [paired intervals](results/shift/crown-shoppairs.csv) · [timings](results/shift/crown-shoptime.csv)

For each tree, average over four hidden targets and 16 masks before comparing methods. The Gaussian readout uses cached weights, 128 bytes per mask here. Timings cover the measured implementation and exclude shared preprocessing from method-specific setup. The Gaussian predictor benefited from probe locations, while boosting achieved lower MSE. These are offline disclosures on a selected search archive. No new LLM calls or search rollouts were purchased.

## Recompute selected experiments

Use a fresh directory on a compute node. Historical scripts often refuse to replace existing output. From this checkout, create an isolated working tree for the following commands.

```sh
set -eu
work=$(mktemp -d)
cp -R shift "$work/"
cd "$work"
mkdir -p results/shift private/crown private/facet
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
printf 'Results directory: %s/results/shift\n' "$work"
```

**Synthetic, no downloads.** Install NumPy 1.x and SciPy in the active Python 3.11 environment. The first three programs rebuild the input grids and structural comparison. The last three compare growing stars, calculate their limits and fit estimators with 64 paired repetitions per condition.

```sh
python3 -B shift/src/prismtree.py
python3 -B shift/src/prismstable.py
python3 -B shift/src/crownforest.py
python3 -B shift/src/crowngrow.py
python3 -B shift/src/crownlimit.py
python3 -B shift/src/crownlearn.py
```

**WebShop only.** From the scratch setup, additionally install scikit-learn. The first command downloads checked JSON from the [pinned AgentRM mirror](shift/CROWN-DATA.md). Check eligibility and [the download index](results/shift/crown-download.csv) before comparing numbers.

```sh
python3 -B shift/src/crownshopfetch.py
python3 -B shift/src/crownshop.py
```

**Other runs.** All programs below live in [shift/src](shift/src/). Follow each row left to right. The [PBS recipes](hpc/) preserve the original resource settings and include site-specific modules, paths relative to the job directory and dependencies. Adapt them to the target machine. For parallel programs use an MPI installation and mpi4py, for example `mpirun -np 4 python3 -B shift/src/crowncert.py cert`.

| Protocol | Program order and extra inputs |
| --- | --- |
| [Sentiment trees](shift/CROWN-LOCK.md) and [shift](shift/CROWN-REVERSE.md) | `crownparse.py` downloads the pinned SST mirror with PyArrow. Then run `crownfit.py`, `crownscore.py`, `crowncal.py`, `crownnoise.py`, `crownreverse.py`. |
| [OpenAssistant and PRM800K](shift/CROWN-STAR.md) | `crownagent.py` downloads the pinned releases with PyArrow. Then run `crownstar.py`. |
| [Projection](shift/CROWN-PROJECTION.md), [certificate](shift/CROWN-CERT.md), [frame](shift/CROWN-FRAME.md) | Rebuild the tree grid. Compile the library below before `crownproj.py`. Run `crowncert.py` and `crownlarge.py`. The additional `crownframe.py` and `crownrational.py` also require parsed SST. |
| [Calibration](shift/CROWN-LABEL.md), [rotation](shift/CROWN-TURN.md), [crossover](shift/CROWN-CROSS.md), [tails](shift/CROWN-TAIL.md) | `crownlabel.py`, `crownturn.py`, `crowncross.py before`, `crowncross.py after`, `crowntail.py`. |
| [Fixed-pilot message budgets](shift/CROWN-BUDGET.md) | `crownbudget.py pre` followed by `crownbudget.py score`. Requires parsed SST and prepared LOOM, PULSE and GRAIN panels under `private/`. See [the input layout](shift/src/crownbudget.py), [frozen forecast](results/shift/crown-pre.csv) and [scores](results/shift/crown-score.csv). |

On Linux, for stages importing `portcore`, compile the local library in the scratch directory and install scikit-learn.

```sh
g++ -O3 -std=c++17 -fPIC -shared shift/src/facetplan.cpp -o private/facet/plan.so
```

[Job outcomes](results/shift/crown-finaljobs.csv) include 26 successes and three failed attempts. The original archive endpoint was unavailable, the first mirror parser failed on a single-word case and the first certificate implementation reused a variable. Use `crownparse.py` and `crowncert.py`. The original `crownfetch`, `crownmirror` and `crownreplica` recipes remain for provenance. Job IDs and timestamps are omitted. Human responses, phrase text, conversations, private panel arrays and compiled libraries are excluded. Rebuilt timings, row order and floating-point digits can vary.
