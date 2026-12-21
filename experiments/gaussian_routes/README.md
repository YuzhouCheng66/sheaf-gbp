# Routing Gaussian beliefs at matched posterior accuracy

[Prospective design](PLAN.md) · [Cavity implementation](protocol.py) · [Covariance requests](risk.py) · [Tree optimization](optree.py) · [Study outputs](results/)

The precision graph stays fixed. Each tree connects the same sites and carries the messages needed for Gaussian elimination. A site can request just its mean, its marginal variances, or its entire covariance block. Ordinary Gaussian factors implement the same messages as a sheaf with those restrictions. An edge count alone does not specify the payload.

## What changes when the requested output changes?

The [triangle control](results/triangle.json) has 4, 3 and 4 independent channels on edges sc, sl and cl. Site s privately changes its precision. Exactly two links are available. Every entry counts actual real coordinates in packets in both directions.

| Tree center | Means | + coordinate variances | + covariance blocks | Reusable cavities | Full uncached cavities |
|---|---:|---:|---:|---:|---:|
| c | **28** | 38 | 50 | 62 | 140 |
| s | 30 | **37** | **46** | **46** | 158 |
| l | 30 | 41 | 56 | 68 | 158 |

The optimum changes with the request. Keeping all three original links would let the separate pairs exchange 22 numbers for means, using feedback at s. A tree can cost more when there is no link budget.

The [15-site binary experiment](results/binary.json) uses 32,768 simulated draws in each of two precision regimes. Routing the fixed moment-matched model on its natural tree takes 28 scalars for means and 42 with variances. Permuting the same shape raises these to 54 and 68. Charging hops on a physical line changes the ordering. A path uses 84 scalar-hops for means and variances versus 189 on the natural tree. The natural discrete BP baseline uses 28 scalar messages for posterior spin means. The Gaussian approximation still misses nonlinear information. A cubic readout lowers the population root MSE from 0.461535 to 0.427227 under the equal mixture, at unchanged communication.

## Measured signals with simulated observation noise

The table uses fold 0, every update site, and 64 test rows per site, shared within each comparison. We fit one shrunk covariance and one rank-two-plus-diagonal covariance on training data only. Each test row has a unit precision observation at all sites and one extra random positive definite update at a single site. Reconstruct all coordinates. Counts are real scalars at degree at most three. The tree minimizes the cost for means plus variances. Full and reusable cavities provide more general outputs. Centralized traffic is an explicit alternative sending site inputs to s and returning local means and variances, optimized separately over eligible trees.

| Signals and prior | Means + variances | Reusable | Full | Centralized traffic | MSE | MSE ignoring the precision change at fixed information vector |
|---|---:|---:|---:|---:|---:|---:|
| [Six views](results/mfeat0.json), dense | 60 | 72 | 180 | 63 | .344121 | .406750 |
| Six views, rank two | 35 | 35 | 50 | 63 | .404430 | .466195 |
| [Seven joints](results/sarcos0.json), dense | 106 | 132 | 380 | 108 | .298036 | .359462 |
| Seven joints, rank two | 42 | 42 | 60 | 108 | .389627 | .449646 |

In the dense cases a mean-optimal tree can also minimize variance traffic. Other mean-optimal trees use up to 66 and 116 scalars at site zero. The rank-two fits tie across trees and increase reconstruction error. The stale comparison changes the assumed precision, so its gap does not measure a benefit of routing.

Across eight splits, 100 configurations and 6,400 item runs, maximum absolute deviation from a dense posterior was below 1.5e-14. Some rows and tasks overlap. The original synchronous block GBP mean iteration reached its change threshold in 165 of 200 spot checks, with 35 hitting 40 rounds. The change threshold alone does not certify correctness. See the per-run oracle residuals.

**Local cost.** For the dense priors, median per-site sums of median mean and variance times were 526 and 609 microseconds. Setup took 2.92 and 3.56 milliseconds, excluding tree search. Centralized inversion took 19 and 28 microseconds with all inputs already present. These single-process timings include Python dispatch and exclude transport. A deployment speed advantage remains unverified.

## Reproduce

Run these commands here with Python 3.10+ and assertions enabled. The saved-output check uses only the standard library. It checks checksums, the analytic triangle predictions and consistency of stored results. For a full rerun use NumPy and SciPy in a fresh directory with copies of the Python files, run.pbs and the inputs manifest.

~~~sh
python3 -B verify.py
shasum -a 256 -c results/inputs.sha256
~~~

For a rerun, set DATA_ROOT to a directory containing the published [Multiple Features archive](https://doi.org/10.24432/C5HC70) as ic/mfeat.zip and the [SARCOS files](https://gaussianprocess.org/gpml/data/) as branch/sarcos_inv.mat and branch/sarcos_inv_test.mat. [The loader](real_data.py) checks input hashes, reserves validation rows, removes 4,449 training rows whose inputs occur in the official SARCOS test set and fits transformations on training rows. Any remaining training rows with inputs shared by the validation tail are also excluded. See the recorded counts per fold. Each view uses three principal coordinates. Each joint has position, velocity, acceleration and torque. This is noisy reconstruction, with torque included.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B protocol.py
python3 -B optree.py
python3 -B risk.py
python3 -B binary.py > binary.json
python3 -B run.py
~~~

For PBS use the [job template](run.pbs), copy results/inputs.sha256 to the run directory, and pass DATA_ROOT via qsub -v. The original jobs used one CPU at Imperial. Timing fields vary on reruns. The six-view folds include held-out digit classes. SARCOS fold 1 uses file order. These stress splits are sensitivity checks and do not create independent populations.
