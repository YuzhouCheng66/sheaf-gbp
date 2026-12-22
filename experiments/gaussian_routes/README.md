# Routing Gaussian beliefs at matched posterior accuracy

[Paper 2 manuscript](../../papers/unified/MANUSCRIPT.md) · [中文索引](../../papers/README.zh-CN.md) · [Follow-up audit](check_followups.py)

[Prospective design](PLAN.md) · [Cavity implementation](protocol.py) · [Covariance requests](risk.py) · [Tree optimization](optree.py) · [Study outputs](results/)

The precision graph stays fixed. Each tree connects the same sites and carries the messages needed for Gaussian elimination. A site can request just its mean, its marginal variances, or its entire covariance block. Ordinary Gaussian factors implement the same messages as a sheaf with those restrictions. An edge count alone does not specify the payload.

## Main paper · Which communication budget limits the posterior?

[Graph design](CYCLES.md) · [Budget design](BATCH.md) · [Verifier](check_cycles.py) · [Technical supplement](../../papers/unified/SUPPLEMENT.md)

| Study in the [experimental record](../../papers/unified/EXPERIMENTS.md) | Implementation and data | Finding |
|---|---|---|
| 5.1 | [Cut enumeration](cut_audit.py) and [117 primal/dual certificates](cuts/cuts.json) | The three missing-neighbor networks admit a strict reduction. All 72 random graphs, 36 grids and six additional controls tie. The verifier checks the rational inequalities and optimum equality exactly. |
| 5.2 | [Packet encoder and decoder](relay_moments.py) and [traces](moments/moments.json) | Of nine binary64 settings the busiest link improves in all nine. Including 16-byte headers reduces total bits in only one. At 8, 12 and 16 bits no setting wins on total bytes. |
| 5.3 | [Budget policy](batch_replay.py), [official test](batch/batch0.json), [file order](batch/batch1.json) | At 32 frames and fixed binary64 precision, coding lowers noisy reconstruction MSE by 1.09% on the official test at the specified breakpoint. A binary32 tree matches its risk to within 1.4e-10 while using less bandwidth. |
| 5.3 | [Independent implementation](independent.py) and [local posterior checks](independent/independent.json) | Compare directly to inversion of the full 28-coordinate precision on the first 32 test rows under each of 35 eligible sets and both splits. |
| 5.4 | [MPI controls](SPLIT.md) and [assignment experiment](OWNER.md) | Two physical hosts. These timings concern a separate topology and do not estimate latency of cyclic coding. |
| 5.5 | [Peak protocol](PEAK.md), [optimizer](peak.py), [exact certificates](peak/peak.json), [check](check_peak.py) | 351 optima. Strict gains on 90/117 graphs versus a single tree, 75 versus dense sharing, six versus sparse sharing. |
| 5.6 | [Cyclic MPI](relay_mpi.py) · [first](rc1/relay_mpi.json) · [second](rc2/relay_mpi.json) · [third](rc3/relay_mpi.json) · [check](check_relay.py) | Seven workers on two hosts. A coded implementation minimizes peak bytes in 24/24 comparisons. Native Allreduce, free to ignore the graph, wins on latency throughout. |
| 5.7 | [Fixed-point protocol](DIGITAL.md), [mixed-radix code](digital.py), [results](digital/digital.json), [check](check_digital.py) | Exhaust all 50 spanning trees for the required sums. With 16-bit sources and 32 frames, coding uses 7,121 vs 7,180 bytes. All five single-frame cases lose after headers. |
| 5.8 | [Risk protocol](SCORE.md), [code](score.py), [curves](score/score.json), [check](check_score.py) | The code beats a favorable tree reference at four of six budgets on a constructed 15-site graph. The 24.45% reduction at 16,000 bits is only about 2.64e-12 nats. |
| 5.9 | [Prospective geometry](GEOMETRY.md), [generator](geometry.py), [certificates](geom/geometry.json), [check](check_geometry.py) | 98/2,700 gateway and 0/300 ordinary geometric layouts improve over the tree optimum. The verifier regenerates the geometry and validates the rational optima. |
| 5.10 | [Bandwidth design](BANDWIDTH.md), [routing and inference](bandwidth.py), [grids](bw/bandwidth.json), [check](check_bandwidth.py) | Two datasets and two splits each. At equal per-link capacity on SARCOS the packed solution reduces KL from .151706 to .000334 but spends 168 vs 72 total bytes. An equal-total control favors the single tree. |
| 5.11 | [Cut-size accounting](check_compact.py) on [archived grids](bw/bandwidth.json) | All 1,183 and 384 feasible fixed trees repriced. The KL comparison reverses when aggregate traffic replaces peak traffic. |
| 5.12 | [Bridge design](BRIDGE.md), [two-region GBP](bridge.py), [measurements](bridge/bridge.json), [slope checks](check_bridge.py) | A rank-one bridge needs two cavity coordinates. Only joint routing and compression increase the KL exponent at ranks one and two. Rank three gives a tie in exponents. |
| 5.13 | [Measured design](FIELD_BRIDGE.md), [regional model](field_bridge.py), [validation grids](field/field_bridge.json), [offline verification](check_field_bridge.py) | Rank two on the official split. At 24 bits the rotating projected policy lowers MSE from .47771 to .45684, mostly due to rotation. |
| 5.14 | [Post hoc control](RIDGE.md), [code](task_ridge.py), [results](task/task_ridge.json), [checks](check_task_ridge.py) | Task-specific distributed ridge scores .32081 at 188.13 total bits. A trained local readout over rotating projected GBP scores .38154 on the KL-selected schedule. |
| 5.15 | [Decisions](DECISIONS.md), [Gaussian model](decisions.py), [grids](decisions/decisions.json), [audit](check_decisions.py) | At the 24-bit peak cap rotating stars score .088395 with the full unrotated correction and .078788 with a rank-three canonical view. The model and task differ from 5.13. |
| 5.16 | [Direction weighting](MENU.md), [updates](menu.py), [curves](menu/menu.json), [checks](check_views.py) | Model regret drops with tangent updates. Official quantized Brier increases slightly. |
| 5.17 | [Per-link matching](MATCHED.md), [allocations](matched.py), [selections](matched/matched.json), [checks](check_views.py) | At 374.33 bits, tuned native coordinates score .078736 against .078282 for decision-weighted views. The order reverses on the second split. |
| 5.18 | [Design](FORECAST.md), [messages](forecast_wire.py), [timing](forecast.py), [one-host](wiretest/wiretest.json) and [two-host results](forecast/forecast.json), [checks](check_forecast.py) | At a 24-bit peak, rotation permits six instead of two bits per broadcast coordinate. With full corrections energy falls from .770 to .594. Median time rises from 1.13 to 1.36 ms per 120 frames on separated hosts. |
| 5.19 | [Continuous covariance](CONTINUOUS.md), [code](continuous.py), [outputs](continuous/continuous.json), [audit](check_continuous.py), [range changes](TAILS.md), [curves](tails/tails.json) | The joint rank-two slope on the official split is .00123 with clipping and .34289 with a wider finite grid. |
| 5.20 | [Transfer](TRANSFER.md), [decomposition](transfer.py), [scores](transfer/transfer.json), [checks](check_transfer.py) | Of four nontrivial incremental restriction comparisons, predicted and observed scores have opposite signs in three. |
| 5.21 | [Finite unbounded-input code](COMPAND.md), [compander](compand.py), [curves](compand/compand.json), [checks](check_transfer.py) | At equal prices with rotation and restriction the rank-two posterior KL at cap 90 drops by factors of 28.94 and 3.35 on the two splits. Measured torque energy worsens slightly. |
| 5.22 | [Wide control](GRID.md), [implementation](grid.py), [matched curves](grid/grid.json), [audit](check_grid.py) | With neither code clipping, rank-two KL improves by factors of 5.10 and 15.86 under companding. Integer widths explain most of the gap between .344 and the limiting slope 1/3. |
| 5.23 | [Forecast design](LOGSCORE.md), [learner and code](logscore.py), [results](logscore/logscore.json), [audit](check_logscore.py) | Outcome-wise log loss relative to an uncompressed predictor decreases with measured slopes near two for independent unbiased rounding and one for a protected deterministic code. |
| 5.24 | [Shift test](SHIFT.md), [conditional laws](shift.py), [results](shift/shift.json), [audit](check_shift.py) | For nearest rounding the slope drops from two to one as the shift allowance grows. The normalized maximum likelihood decoder also yields slope one for unrestricted labels. |
| 5.25 | [Cycle and tree constructions](../../papers/unified/SUPPLEMENT.md#l2-a-pair-of-opposite-traversals), [packet and cost checks](check_coin_cycle.py) | All seed choices on 6,784 integer inputs. The cycle beats the best tree in the stated format on 5 of 24 payload and 4 of 24 block comparisons. |
| 5.26 | [Original plan](POWER.md), [fit](power.py), [direct evaluation](power/power.json), [numerical audit plan](POWER_AUDIT.md), [stable evaluation](stable.py), [results](stable/stable.json), [checks](check_power.py) | Two halves of a power plant dataset. Exact enumeration of responses to randomized packets, numerical cancellation checks, extended width curves and a smaller correction. |
| 5.27 | [Plan](EQUAL_RISK.md), [simulation](equal.py), [prices and scores](equal/equal.json), [matched risk](check_equal.py), [uniform seed bound](check_uniform.py) | Seven-site matched risk comparison including centered corrections, cheapest mixed-radix tree, path, header and block length. A follow-up allows public mixtures of widths. |
| Appendix H.1 | [Unequal distances](STRETCH.md), [solver](stretch.py), [795 assignments](stretch/stretch.json), [audit](check_stretch.py) | Ordered chains certify all 155 shortest-root controls and 375 of 512 binary assignments. |
| Appendix H.1 | [Constructive test](check_schedule.py), [HPC grid](schedule/counts.txt), [proof](../../papers/unified/SUPPLEMENT.md#h1-different-distances-and-cyclic-two-port-networks) | All 105,938 admissible grid cases pass. The analytic result covers every distance when each relay has degree at most three. Two pairs of neighbors can obstruct the schedule at degree four. |
| Appendix H.2 | [All lengths](CONE.md), [cone enumeration](cone.py), [witnesses](cone/cone.json), [rational verification](check_cone.py) | For three relays on neighborhoods 012, 013, 023, all 104 inequality classes pass. This includes the 137 binary cases missed by anchoring. |
| Appendix H.2 | [Four relays](FOUR.md), [price reduction](price/price.json), [rays and rational multipliers](four/four.json), [independent audit](check_cone.py) | Check the stronger rank relaxation on the cube without the auxiliary group sums used in H.1. |
| Appendix H.4 | [Entropy design](ENTROPY.md), [solver](entropy.py), [certificates](entropy/entropy.json), [rational verifier](check_entropy.py) | All 76 networks meet the fractional optimum. The last one improves on a tree. |
| Appendix G | [Design](HYPERGRAPH.md), [enumeration](clutter.py), [rational certificates](clut/clutter.json), [checker](check_clutter.py) | All 175 classes admit a restricted entropy certificate, with 26 strict fractional improvements. The analytic bound in Appendix G.4 removes the size limitation. |

Use the offline commands below from this folder. The checker uses Python 3.10+ standard library, including exact fractions for the cut LP. The measured signals use the public SARCOS files described below. The graph and the extra observation process are simulated. The checker validates saved experimental outputs and does not rerun network jobs.

## Earlier controls · What changes when the requested output changes?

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

## Further studies in the [archived extensions](../../papers/unified/EXTENSIONS.md)

| Section | Question and code | Results and scope |
|---|---|---|
| 7.4 | [Full block updates](MULTI.md) and [latent solver](latent.py) | [Eight splits](multisite/). On sparse update sets, changing the tree saves around 4.5–4.9% over the best fixed compressed tree. All trees tie if all sites update. |
| 7.5 | [Scalar selection](selection.py), [degree control](degree_control.py) and [probe replay](ports.py) | [Subset and signal results](design/) and [labeled-degree control](scale/degree.json). The second subset run extends the original with a control. It does not add independent samples. |
| 7.6 | [Joint protocol](JOINT.md) and [implementation](joint.py) | [84 budget cases](joint/). A movable star matches the joint optimum at all four primary breakpoints. Both greedy methods match on all tested signal cases. |
| 7.7 | [Physical grids](physical.py) | [114 simulations](physical/physical.json). Reuse of public precisions saves 30.02% over full packets in the sparse layouts. Rewiring adds 2.33% over fixed compression. Broadcasting a route for just one frame can cost more than it saves. |
| 7.8 | [Near-collinear directions](spectral.py) | [320 code settings](scale/spectral.json). Logical packet savings can reverse under physical forwarding. |
| 7.9 | [Support-aware Gaussian likelihoods](spin_ports.py) | [Two spin problems](spin/spin.json). The quotient saves coordinates. The exact discrete readout accounts for the reduction in squared error. |
| 7.10 | [MPI protocol](MPI.md) and [code](mpi_gbp.py) | [Job 1](mpi/mpi.json) · [Job 2](mpi2/mpi.json) · [Job 3](mpi3/mpi.json). MPI Allreduce wins all 18 message-stage comparisons by median of medians. |
| 7.10 | [Balanced solves](SPLIT.md) and [code](split_mpi.py) | [Job 1](split1/split.json) · [Job 2](split2/split.json) · [Job 3](split3/split.json). Compare against ordinary parallel posterior calculation and separate dense reductions. |
| 7.10 | [Solve assignment](OWNER.md) and [code](owner.py) | [Job 1](owner1/owner.json) · [Job 2](owner2/owner.json) · [Job 3](owner3/owner.json). Direct delivery reaches the precision-leg count in Proposition 8. At 16 dimensions and 512 or 2,048 frames it beats the separate dense median in all 12 sparse allocation comparisons. It loses at 32 frames in all sparse cases. |

### Offline verification and reproduction

~~~sh
python3 -B check_cycles.py
python3 -B check_peak.py
python3 -B check_relay.py
python3 -B check_digital.py
python3 -B check_score.py
python3 -B check_geometry.py
python3 -B check_bandwidth.py
python3 -B check_compact.py
python3 -B check_clutter.py
python3 -B check_bridge.py
python3 -B check_entropy.py
python3 -B check_stretch.py
python3 -B check_cone.py
python3 -B check_cone.py four
python3 -B check_schedule.py | diff - schedule/counts.txt
python3 -B check_field_bridge.py
python3 -B check_task_ridge.py
python3 -B check_decisions.py
python3 -B check_views.py
python3 -B check_forecast.py wiretest
python3 -B check_forecast.py
python3 -B check_continuous.py
python3 -B check_transfer.py
python3 -B check_grid.py --all
python3 -B check_logscore.py
python3 -B check_shift.py
python3 -B check_coin_cycle.py
python3 -B check_power.py
python3 -B check_uniform.py
python3 -B check_equal.py
python3 -B verify.py
python3 -B check_followups.py
~~~

The checks require Python 3.10 or later and the standard library. They recompute SHA-256 for the original input scripts and output files, check packet counts, numerical error limits and controls, and recalculate MPI medians and 95th percentiles from raw trial times. They do not resubmit jobs.

Each experiment used a clean working directory. To replay a study, copy the files named by its inputs.sha256 from this directory, plus that manifest itself. Use the PBS template named there with the modules configured for your machine. For example, on a compatible PBS system, from this directory:

~~~sh
run=$(mktemp -d "$PWD/replay.XXXXXXXX")
cp owner1/inputs.sha256 "$run/"
while read -r digest file; do cp "$file" "$run/"; done < owner1/inputs.sha256
(cd "$run" && shasum -a 256 -c inputs.sha256 && qsub owner.pbs)
~~~

The [schedule grid](schedule.pbs) and cube audit are CPU-intensive relative to the other checks. Use a compute node for them. For the cube first run [the price reduction](price.pbs) on the inputs in `price/inputs.sha256`. In a new directory copy the inputs in `four/inputs.sha256`, that manifest, and `price/price.json` as `price.json`. Run the [12-task job](sparse.pbs) in this directory, then [merge](four_merge.pbs) after all tasks succeed. To use the original primal solver as an optional initializer, run [its array](four.pbs) first and retain only verified cache entries. Our run reused 22 cache entries and lowered the sparse job memory request to 2 GB per task. Place the merged output, result digest and inputs manifest alone under `four/`. Keep the input price file under `price/`. The checker rejects additional JSON files there or in `four/`. Different LP bases can give different exact certificates. It is the verified inequality that is reproducible across bases.

For the [task-specific ridge job](task_ridge.pbs), also copy field/field_bridge.json into the job directory as field_bridge.json. Its SHA-256 is checked by the submission script. Reproduce the [measured torque job](field_bridge.pbs) first if needed. The [entropy program](entropy.pbs) uses SciPy. The checker verifies rational certificates independently of LP optimality tolerances.

The [clutter job](clutter.pbs) uses SciPy for candidate LP solutions and Python fractions for certificate checks. The [Gaussian bridge job](bridge.pbs) uses NumPy and imports the tree schedules from bandwidth.py. The offline checks recompute the prices and slopes from saved data. Repeat the jobs for new simulated data or likelihoods.

The [geometric job](geometry.pbs) needs Python, NumPy and SciPy. The [all-active job](bandwidth.pbs) uses both datasets and the same loader as the earlier studies. Its checker also reconstructs the post hoc total-byte comparison from archived validation and test grids. Long-run budgets refer to the largest directed load or the aggregate bytes, depending on the comparison. These runs do not measure physical delay.

To reproduce the peak certificates, also copy `cuts/cuts.json` into the new working directory as `cuts.json`. This external input is checked by the cuts manifest. Use the [peak template](peak.pbs). Numerical LP solutions can have different supports. The offline check accepts any rational feasibility and matching dual certificate for these graphs. The [seven-rank script](cyclic.pbs) requests two hosts with four slots and launches seven workers, using four slots on one host and three on the other. The [fixed-point study](digital.pbs) uses the same SARCOS directory as the budget replay. The [synthetic score study](score.pbs) uses no external data. Its verifier recomputes every price, checks the integer bases, certifies the supporting lines against all 961 width pairs and reconstructs the test curves from the integrated components. The statistical simulations themselves require the original Python scripts.

For study 5.16 also copy `decisions/decisions.json` into the job directory as `decisions.json`. The menu PBS script checks its exact hash. Studies 5.15 and 5.17 only need the scripts and design listed in their manifests plus the same SARCOS files. All three use one CPU thread. The two test splits reuse data and serve as a sensitivity check.

For study 5.18 copy `decisions/decisions.json` and `matched/matched.json` to each run directory as `decisions.json` and `matched.json`. Use the same DATA_ROOT. [One-host validation](wiretest.pbs) and the [two-host replay](forecast.pbs) use seven processes. The latter requires two distinct hosts with four slots each. Its allocation was shortened from 20 to 10 minutes in the scheduler. [Quadrature checks](energy.py) run before both studies. Offline verification recomputes the directed prices and timing quantiles. The empty collective traffic dictionary and zero placeholders mean unmetered bytes.

For 5.19–5.21 each of [continuous](continuous.pbs), [tails](tails.pbs), [transfer](transfer.pbs) and [compand](compand.pbs) expects its own clean manifest directory and the same SARCOS files. They use one CPU thread each. The unbounded integer diagnostic in tails is deliberately infeasible under the bit cap. Offline verification uses all four archives and retains the label reversals. Rates are computed, without new MPI timing.

For 5.22–5.24 use [grid](grid.pbs), [logscore](logscore.pbs) and [shift](shift.pbs) in separate manifest directories with the same SARCOS files. All use one CPU thread. The last two refit 14 convex models, one per target and split. The checkers use archived summaries for model outputs. They separately recompute the communication and risk-curve statistics, test a small exact rounding example and compare four normalized envelopes against numerical integration. The finite-grid prices include application headers and do not measure latency.

The measured-signal jobs need DATA_ROOT as specified above. Synthetic studies use no private data. For the earlier eight-worker MPI runs, use two separate hosts with four ranks each, one BLAS thread, Python, NumPy and mpi4py. Reproduce each timing study in three separate allocations. MPI library choice, hardware, scheduling and timing fields can vary. Application bytes are available for explicit point-to-point operations. No physical switch counters or latency measurements from live robots were collected.


### Power plant rerun

For 5.26 download the [UCI Combined Cycle Power Plant archive](https://archive.ics.uci.edu/static/public/294/combined+cycle+power+plant.zip), Tüfekci and Kaya, 2014, [DOI 10.24432/C5002N](https://doi.org/10.24432/C5002N), CC BY 4.0. Set POWER_ZIP to its absolute path. SHA-256 must be `cc7b2a4977c0a44e8221c91d9a7e5746b3c68186cff7e5c61c70af6432b98c7a`. The data are held outside the repository. Use files in [the first manifest](power/inputs.sha256) or [the second manifest](stable/inputs.sha256) and run the corresponding driver with the same SciPy environment as for 5.23. The [first PBS script](power.pbs) and [second PBS script](stable.pbs) take POWER_ZIP from the job environment. The first attempt assumed seven sites and stopped during fitting. Jobs 280186 and 280190 use the two-site fit. Use the second record for the signs of near-zero precision gaps. The offline checks compare both records and their hashes without needing input data. Study 5.25 has no external data or dependencies.

### Equal risk on seven sites

[The PBS job](equal.pbs) uses the same DATA_ROOT as 5.23. Run it with the [matching files](equal/inputs.sha256) in a separate directory. Job 280216 completed the 14 fits and evaluated both deterministic executions per input on each of the 22 widths. The offline checker validates the optimizer summaries against 5.23, branch identities on integer inputs, the costs and the lower envelope over widths. At very small risk the simulation computes loss from parameter errors. A direct comparison of floating point predictions would lose these differences. Each split reuses the data from the earlier torque work.
