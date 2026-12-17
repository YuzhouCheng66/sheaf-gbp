# Relative delay experiment

## Reproduction

Run in the project root (the directory containing this folder), with a recent CPython, NumPy and SciPy. The directory passed to --out is overwritten. Use a fresh one and keep the archived measurement directory separate.

~~~sh
python3 -B audio/verify.py
python3 -B audio/analyze.py audio/data
bash audio/fetch.sh
python3 -Bu audio/run.py --workers 3 --out audio/new
python3 -B audio/verify.py audio/new
~~~

The first two commands need only the released tables and lag traces. The second recomputes the summaries in place. The remaining commands require the public speech dataset. The generator checks the Git revision of the ZIP and, if present, audio/test.sha256 over every original test file. Recreating a ZIP from the pinned commit may change archive-level bytes. The per-file digests do not depend on the ZIP wrapper. Always use a trusted release of NumPy with pickle loading disabled.

## Attribution and scope

Zohar Jackson and contributors, [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Sources are the official 0–4 test recordings. Each clip is windowed, filtered, delayed and mixed with synthetic noise during regeneration. The package has no original audio or simulated waveforms. Derived measurements from that dataset are supplied under the same license. The white-noise probes are independent synthetic signals. Recordings within speaker are related. Interpret bootstrap intervals conditionally on these voices.

See [PLAN.md](PLAN.md) for the design. The array model uses one scalar delay per channel with channel-specific gains, echoes and Gaussian noise. There is no scene localization metric, hardware microphone data, independent reacquisition, streaming clock process, or effect of room geometry. Failure of the injected worker occurs **after** local estimates are obtained. A suspect microphone poisoning every worker that sees it would violate this design.

## Methods and accounting

The code estimates integer lags by generalized cross-correlation with phase transform, see [Knapp and Carter (1976)](https://doi.org/10.1109/TASSP.1976.1162830). It uses no temporal interpolation at decoding. Fractional ground-truth delays are synthesized by a linear phase on a zero-padded Fourier grid. Each reported lag occupies two bytes. Externally known packet layouts, worker addressing, query IDs and record routing are excluded from payload costs. The returned channel estimates themselves are not transmitted over a network. Simulated workers execute in array batches on the CPU. Timing is for independently repeated in-process acquisition and estimation on resident raw channel windows. Network overhead may change comparisons involving an extra round.

| Policy | Description |
|---|---|
| reference | Partition the 24 non-anchor channels in groups of four with channel 0 as the common reference. |
| repeat | Query each such group twice in parallel. Upon a disagreement, repeat that group and take the coordinatewise median. |
| gbp | Exact block Gaussian elimination for row and column packets, with one free offset per packet and unit precision. |
| huber | Twelve packet IRLS updates, with inverse residual RMS weights above one sample. |
| trim | Remove each entire row or column in turn and minimize the retained sum of squares. |
| den1, den4 | Robust DeN+MC on the 40 measured channel pairs, with one or four undirected outliers. |
| seed | Align the rows and columns separately by transverse median witnesses. Select the fit with the smallest second-largest residual range. |
| adaptive | Select a fresh four-channel packet on a discrepancy above six samples, then correct its two nominees by nested medians. |
| adapt_gbp, adapt_trim | Fit all acquired charts with ordinary GBP or single-report trimming, including the same adaptive choice and its acquisition overhead. |
| fixed_trim | Trim after adding a fixed four-channel diagonal packet in the first round. |
| three_trim | Trim after acquiring rows, columns and a third parallel class, for 15 packets. |
| central, central_den | Compute all 300 lags centrally. Apply Gaussian projection or robust projection allowing one pair outlier. These arms bypass the five-channel limit. |

The robust matrix baselines alternate least squares on observed pairs and hard thresholding as in Eq. 47 of the [authors' manuscript of Velasco et al.](https://publications.idiap.ch/downloads/papers/2015/Velasco_IEEE_2015.pdf). Each unordered pair is stored once, automatically enforcing skew symmetry. The code stops at a maximum sparse-component update below 1e-7 samples or after 100 iterations. The reported x uses the final projection. For sparse input, a packet reference error can affect all four measured pairs. These controls use explicit edge differences, whereas GBP assumes isotropic noise after packet centering. They are independently implemented baselines under the current measurement policy.

## Audit files

- data/test.sha256 and data/environment.json identify all test inputs and the software environment.
- data/replay.npz stores one direct target, pre-fault all-pairs lag vector and injection choices per source and acoustic regime. The order is source-major, then integer, fractional, stress. Entries of lag are high-index minus low-index, in upper-triangle row order. The target records a channel index. uq gives a quantile among that channel's incident packets.
- data/trials.csv stores each measured outcome. osc is the largest absolute pairwise timing error in samples. rmse is the RMS over all unordered pair errors. within2 requires all absolute errors to be at most two samples. model checks whether the deliberately faulty report plus all honest reports outside tolerance 1 together use at most the one-fault allowance. This sufficient condition is conservative. It is not an oracle used by the solver.
- data/summary.csv reports means, timing medians, timing p95 and error p95. data/paired.csv reports clip-paired means and pointwise 95% bootstrap intervals for adaptive minus each comparator. The 3,000 resamples within each cell share clip weights across arms and metrics.
- verify.py independently recomputes the preliminary fit, marked points, rescue, repeat baseline and both ordinary Gaussian predictions. The latter use an explicit offset variable for every packet and a grounded reference score. It checks all payload accounting along with the theorem's honest tolerance and conclusion when applicable. The audit does not measure times or independently implement each robust baseline.

## Two follow-up studies

[SECOND.md](SECOND.md) uses recordings 5–9 of each speaker and digit. [THIRD.md](THIRD.md) uses recordings 10–14. These are previously unused clips in the FSDD training partition and no predictors were trained on them. Both blocks use the same six speakers and have fresh simulated channels. The attribution, waveform restrictions and timing conventions above apply. Neither block includes the white-noise probes.

Run the checks below from the project root. Use CPython 3.12.3 and NumPy 1.26.4 for the closest numerical match. Pin the BLAS thread count to one. Minor backend differences can affect singular-value, threshold-tie and low-order floating-point behavior. Use the original recorded rows as the reference for latency.

~~~sh
python3 -B audio/check_second.py --out audio/recheck_second
python3 -B audio/check_third.py --out audio/recheck_third
python3 -B audio/exact_profile.py
~~~

The first command checks the second block from follow/audit.npz and follow/perclip.csv. The corresponding third-block inputs reside in third/. All measured policies undergo cost, outcome and execution-order checks, including probe IDs where recorded. None of these commands reruns the acoustics or verifies the recorded durations. Scores are checked by their recorded error diameters and success flags. The archive does not store the full reconstructed channel vectors. For the ordinary and sparse Gaussian updates the checks additionally compare full vectors across independent algebraic forms modulo a common translation.

- second_checks/selector.csv records the measured floating-point order and the exact integer alternative. The h16 column holds sixteen times the estimated signed perturbation. An inactive case has no operative location even if a floating-point argmax differs in the last few bits. Filter active=1 when counting location changes. second_checks/stable.csv gives the exact first-index and row-at-tie rerun separately. The measured pass counts remain authoritative for the timed policy.
- third_checks/counts.csv and profiles.csv distinguish a tied profile loss from a tie on the extrema defining the next measurement. The arm named random_pair in these traces always queries the **fixed** pair (0,6). A blank probe denotes a skipped query. The data-dependent profile uses the first extremum of each sign after nine-decimal rounding. The zero-based deletion index is meaningful only for a probed case. The check uses floating point with an explicit packet offset and the grounded first score.
- exact_profile.py implements the linear-time formula independently. It uses bounded int64 intermediate arrays, rational ordering of all posterior losses and a guard against overflow. This code is an algebraic check. The measured implementation in third.py instead precomputes the conditional matrices. No timing from the integer audit enters the acoustic table.

To regenerate the measurements, work from a **separate fresh copy** of the code. The following drivers write directly to follow/ and third/ and would replace results in those directories. Run on Linux with at least three CPU cores. Compare the generated manifest.json files against their archived copies, then rerun the three verification commands above.

~~~sh
bash audio/fetch.sh
python3 -Bu audio/second.py
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B audio/stats.py
python3 -Bu audio/third.py
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B audio/stats3.py
~~~

Each stats.csv gives means and 5,000-resample paired intervals conditional on speaker. Difference columns use the cell rule (second block) or selected profile (third block) minus the comparator in that row. Reaction to a disagreement in a duplicate anchor batch consists of a single pair, preserving the deterministic first candidate consistent with that pair. Across blocks the order, timings, environment draws and available policies differ.
