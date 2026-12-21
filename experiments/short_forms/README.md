# Short forms and compressed Gaussian prediction

How much of a survey or benchmark can we omit while still predicting the answers to other items? We fit a single form from complete training records and apply it to held-out respondents or models. The target is the response to each hidden item. No latent trait labels, clinical outcomes or changes in behavior under a shorter form were measured.

[Inventory](results/shift/loom-summary.csv) · [Whole bundles](results/shift/pulse-summary.csv) · [WinoGrande](results/shift/loom-lmsummary.csv) · [ARC and GSM8K](results/shift/grain-summary.csv) · [Calibration](results/shift/cal-pairs.csv)

## What is being tested

The [Gaussian estimator](shift/src/loomcore.py) uses the signed item key and the constant vector as local directions. It removes redundant directions and shrinks the cross-group covariance separately for key, level and mixed terms. If a whole group is queried, the two signed classes can be summarized by their counts. In the individual-item experiment, the estimator can instead select particular items. For a fixed query set $Q$ and target set $T$, the implementation evaluates

$$
\widehat y_T = \mu_T + \Sigma_{TQ}\Sigma_{QQ}^{-1}(y_Q - \mu_Q).
$$

Binary predictions are clipped to the unit interval. This is a compiled Gaussian conditional mean. An ordinary vector Gaussian factor graph with the same factors can implement the same readout. These experiments test the covariance estimate, the query design and the size of the transmitted summary. They do not measure an advantage over a matched GBP inference engine.

## Results and limits

The table uses unscaled per-item Brier loss, lower is better. It quotes particular baselines to isolate design choices. The links above include all methods, preparation times, batch times and size estimates. The reported timings are historical CPU measurements, excluding the time a respondent or model takes to answer.

| Evaluation | Proposed readout | Comparator | Observations and measured cost |
|---|---:|---:|---|
| 16-factor IPIP inventory, 64 blocks | 0.176372 | 0.176847, two-direction OAS | 36 versus 40 selected items. Cached coefficients occupy 23,680 versus 26,240 bytes. Median single prediction takes 7.20 versus 7.24 µs. |
| Same inventory, identical 40 items | 0.175538 | 0.176846, OAS. 0.184990, 2PL. 0.186949, TabPFN v2 | 80 targets per respondent. This fixes the query set. |
| OECD SSES, 73 blocks over 10 cities | 0.171882 | 0.177547, matched 2PL | Four groups of eight answers. Mean coded length 18.29 versus 32 bits. Median 12.15 versus 22.51 µs. |
| Which English, 68 blocks over 25 languages | 0.059584 | 0.060548, matched 2PL | Three groups of four answers. Nine versus 12 bits. Median 12.26 versus 21.62 µs. |
| WinoGrande, 32 blocks | 0.135078 | **0.127278**, probabilistic matrix factorization (PMF) | Both use 80 answers in one round. Median 34.59 versus 17.03 µs. |
| ARC / GSM8K, 24 blocks each | 0.095352 / 0.130987 | **0.088793 / 0.127748**, raw-bit ridge | 48 versus 80 response bits and 21,760 versus 103,680 cache bytes. The raw readout was faster on both. |

* **Estimator and acquisition.** The [short36 comparison](results/shift/loom-pairs.csv) against OAS gives a paired mean gain of 0.000475 with a family-adjusted 95% interval of [0.000188, 0.000762]. The same-form comparisons control for selection. See [repeat fits](results/shift/loom-mechanism.csv) and [training-size ablations](results/shift/loom-nestsummary.csv).
* **Grouping and inference.** The bundle experiments use 64 training and 128 held-out responses per primary block. They average blocks within city or language, then weight those units equally. The 256-example English condition reuses the held-out people. Use rows with `source=locked` and `n=64` for the main comparison. `own` permits a method to choose its form, while `same` fixes the proposed form. [Paired contrasts](results/shift/pulse-pairs.csv) separate these policies. Family-adjusted intervals use paired Student t approximations.
* **When counts fail.** The [training-only switch](results/shift/pulse-predictions.csv) missed all six primary blocks where the raw-bit gain exceeded the specified 0.001 penalty. In [ARC and GSM8K](results/shift/grain-pairs.csv), groups imposed by prompt length have weaker structure. Model identifiers overlap across benchmark archives, so the tasks are dependent. [Insertion of a calibrated PMF baseline](results/shift/cal-summary.csv) is exploratory.

In the tables, `split` is the structured Gaussian estimate, `oas` uses oracle approximating shrinkage, `c` and `r` denote count and raw-bit corrections, and `tab` and `ref` denote TabPFN and TabICL. The bit counts describe encoded observations. Query count, wall time, cached coefficient bytes and response bits have different units.

## Verify the release offline

From this directory with Python 3.11+ and assertions enabled, run

```sh
python3 -B verify.py
```

This checks the [CSV digests](SHA256SUMS), rebuilds summary statistics and compares them to the released tables. Twelve standard-library checks cover the inventory, repeat fits, diagnostics, bundle forecasts, language benchmarks, cost sensitivity and calibration. No model training, dataset downloads or timing runs take place. Original responses, question text, model weights, cluster logs and the earlier private development arrays are excluded.

## Refit on a Linux compute node

Use a fresh output path for each command. A dry run prints the planned stages without writing anything. The second command runs the inventory only. The last runs all three tracks and the extra foundation classifiers.

```sh
python3 -B replay.py --plan --track all ./scratch/preview
python3 -B replay.py --track inventory --workers 8 ./scratch/inventory
python3 -B replay.py --track all --workers 8 --weights /path/to/weights ./scratch/full
```

* The [runner](replay.py) compiles [the query planner](shift/src/facetplan.cpp) with GNU C++17. It expects Python 3.11+, MPI with `mpirun`, mpi4py, NumPy 1.x, SciPy, pandas, scikit-learn, CatBoost, PyArrow and pyreadstat. The study used CatBoost 1.2.8 and pyreadstat 1.2.8. Each MPI rank uses one BLAS thread. Reserve the required ranks before running. Use an internet-enabled compute environment with access to the public data sources under their respective terms.
* `--track inventory` uses the [Open Psychometrics 16PF archive](https://openpsychometrics.org/_rawdata/16PF.zip) and [item directions](shift/loom-key.csv). `--track bundles` reads [OECD SSES 2019](https://webfs.oecd.org/sses/INT_01_ST_%282021.04.14%29_Public.sav) and [Which English](https://osf.io/download/gw8fx/). `--track language` uses [MetaBench](https://zenodo.org/records/12819251) and [WinoGrande validation](https://huggingface.co/datasets/allenai/winogrande). The acquisition scripts verify data digests. `--track all` also runs calibration on the inventory and bundles.
* Without `--weights`, the inventory and bundle tracks write per-block results but omit the expensive TabPFN and TabICL fits and the two summaries that require them. The full option needs PyTorch, TabPFN 2.0.9, TabICL 2.2.1 and separately obtained files `tabpfn-v2-classifier-v2_default.ckpt` and `tabicl-classifier-v2-20260212.ckpt`. The runner checks their recorded hashes before use. Inventory alone only needs the first checkpoint for its full comparison.
* The runner writes inputs to `private/` and outputs to `results/shift/` **inside the new directory**. It never mixes frozen observations with fresh fits. Timing, tie breaking and floating-point results can vary across systems. Compare by task, block, method and policy.
* The earlier five-dataset development screen and cross-dataset diagnostics remain available as [development](results/shift/loom-devavg.csv), [mixed](results/shift/loom-mixsummary.csv), [edge](results/shift/loom-edgesummary.csv), [counts](results/shift/loom-countsummary.csv) and [historical transfer](results/shift/pulse-dev.csv) tables, with source and offline checks. Reconstructing those extensions requires earlier cohorts outside this release. The fresh runner uses `--core` in the relevant checks to keep these extensions separate.

For a different transfer test using models as groups and templates as repeats, see [ML and agent evaluation](../ml_agents/README.md).
