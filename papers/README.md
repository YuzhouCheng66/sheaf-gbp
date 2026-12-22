# Papers and experiments

[中文对照表](README.zh-CN.md) · [Experiment archive](../experiments/MAINLINE.md) · [Nine PDF and source entries](catalog.csv)

## Paper 2 · Gaussian belief propagation under communication budgets

[9-page reading copy](unified/reading.pdf) · [68-page preprint](unified/main.pdf) · [LaTeX ZIP](unified/source.zip) · [LaTeX source](unified/src/main.tex) · [Guide to the 8-page main text and supplements](unified/README.md) · [Research manuscript](unified/MANUSCRIPT.md) · [Technical supplement](unified/SUPPLEMENT.md) · [Experimental record](unified/EXPERIMENTS.md) · [Experiment guide](../experiments/gaussian_routes/README.md) · [Main checks](../experiments/gaussian_routes/check_cycles.py) · [Supplement checks](../experiments/gaussian_routes/check_followups.py)

[Studies 5.25 and 5.26](unified/EXPERIMENTS.md#525-messages-on-a-cycle-with-one-shared-bit) test the finite-randomness form of Theorem E. [Appendix L](unified/SUPPLEMENT.md#l-when-a-cycle-beats-every-tree-in-total-traffic) prices a path and a ring with a fixed number of choices. The [packet replay](../experiments/gaussian_routes/check_coin_cycle.py) includes headers. A [nonlinear power forecast](../experiments/gaussian_routes/check_power.py) illustrates the difference between a guarantee for arbitrary labels and loss on a measured label. [Study 5.27](unified/EXPERIMENTS.md#527-when-do-cycle-packets-save-bits-at-matched-risk) compares the same torque models at matched risk. [Uniform seed bounds](unified/SUPPLEMENT.md#l4-a-uniform-bound-with-a-fixed-number-of-packet-fields) apply even as the seed grows with prediction accuracy. The archive contains 27 studies, several of which reuse observations or graphs.

The five main results concern real-valued loads, digital costs, peak bandwidth, regional posteriors and forecast protection. The [measured torque test](../experiments/gaussian_routes/FIELD_BRIDGE.md) and [prediction-only control](../experiments/gaussian_routes/RIDGE.md) show why the output matters. Appendix H also contains [76 exact checks](../experiments/gaussian_routes/check_entropy.py) on networks with adjacent relays. The [analytic proof](unified/SUPPLEMENT.md#h1-different-distances-and-cyclic-two-port-networks) covers arbitrary positive port distances on bipartite skeletons of any size with relay degree at most three. This includes all [795 labeled assignments](../experiments/gaussian_routes/check_stretch.py). Separate [exact rank certificates](../experiments/gaussian_routes/check_cone.py) give a stronger statement without auxiliary group sums on the seven-site graph and the cube. The main manuscript derives sheaf restrictions from interactive protocols. Section 3 gives the exact amortized load region, the leading bit cost on relay networks, the all-active bandwidth law and the associated posterior log-loss exponents. Section 5 separates posterior accuracy, application bytes and latency. The [two-region experiment](../experiments/gaussian_routes/BRIDGE.md) tests when regional routing needs a low-rank Gaussian bridge to improve the error exponent. The [small-graph certificates](../experiments/gaussian_routes/check_clutter.py) independently test a restricted form of the converse for sparse updates without adjacent relays. [Appendices A–L](unified/SUPPLEMENT.md) contain the proofs and risk calculations. [Related models and controls](unified/EXTENSIONS.md) use independent numbering, including the earlier MPI studies in Section 7.10.

[Studies 5.15–5.17](unified/EXPERIMENTS.md#515-private-decisions-after-communication) test private threshold decisions revealed after the messages arrive. Appendix J proves a rate law under the Gaussian model. On measured labels, [tuning the bit allocation](../experiments/gaussian_routes/MATCHED.md) recovers most of the apparent projection gain. [Offline checks](../experiments/gaussian_routes/check_views.py) cover both overlapping splits. [Study 5.18](unified/EXPERIMENTS.md#518-post-communication-distributional-forecasting) retains the same widths and scores post-communication quantile predictions. A [two-host replay](../experiments/gaussian_routes/forecast/forecast.json) includes headers and packet serialization. Rotation permits more accurate forecasts at higher total traffic and latency. Unrestricted Allgather wins on the official split.

[Studies 5.19–5.21](unified/EXPERIMENTS.md#519-continuous-instrument-reliability-on-measured-inputs) test Theorem D with continuously perturbed measurements. [Range ablations](../experiments/gaussian_routes/TAILS.md) explain why the initial code failed, [a matched code comparison](../experiments/gaussian_routes/COMPAND.md) tests a quantizer for unbounded readings, and [paired scores](../experiments/gaussian_routes/TRANSFER.md) measure the difference between forecast fidelity and label performance. Appendix H.5 proves a universal bound on the excess bit cost. Appendix I.1 extends the peak law to inputs with finite fourth moments and bounded likelihood precisions on a fixed batch. Appendix J.4 bounds the effect of model error on the sign of a change in energy score.

[Studies 5.22–5.24](unified/EXPERIMENTS.md#522-matching-the-range-and-the-aggregation-rule) include a wide-range finite-code comparison and two studies of [Theorem E](unified/SUPPLEMENT.md#k-protecting-log-loss-without-trusting-the-label-law). [Prediction on measured responses](../experiments/gaussian_routes/logscore.py) uses learned scalar Gaussian factors for seven torque tasks. [Distribution shift](../experiments/gaussian_routes/shift.py) compares nominal loss, four conditional shift radii and a normalized maximum likelihood decoder. The advantage is in expected protection of an existing forecast, with the outcome fixed before packet rounding. The [checks](../experiments/gaussian_routes/check_shift.py) preserve both data splits and include the cases where measured loss favors deterministic rounding.

These four earlier studies support the [ongoing research branch](https://github.com/YuzhouCheng66/sheaf-gbp/tree/YulinSheafGBP). They examine what Gaussian messages predict, which directions reach a receiver and which of those directions the receiver needs. Count shared experiments only once.

| Starting point | PDF | LaTeX | Experiments |
|---|---|---|---|
| What Gaussian Messages Miss on Binary Trees | [Main](gbp_trees/main.pdf) · [Extended](gbp_trees/extended.pdf) | [Main](gbp_trees/src/main.tex) · [Extended](gbp_trees/extended/main.tex) | [Binary trees](../experiments/gbp_trees/) · [Short forms](../experiments/short_forms/) |
| When Do Restrictions Help Gaussian Belief Propagation? | [Paper](restrictions/main.pdf) | [Source](restrictions/main.tex) | [Restrictions and sensing](restrictions/README.md) |
| Can tree rewiring relieve over-squashing? | [Chinese report](graph_rewiring/main.pdf) | [Source](graph_rewiring/main.tex) | [Routes and GBP](../experiments/graph_rewiring/) |
| Designing Predictive Messages When Width and Task Direction Are Unknown | [Paper](design/width/main.pdf) | [Source](design/width/main.tex) | [Width and receivers](../experiments/design/relay/S/) · [Appendix E](design/width/README.md) |

## Paper 1 · When Can Every Objective Improve? Exact Safety in Learning to Pair

Both editions and the supporting experiments are frozen at commit 117e459. Each question gets two model reports. When each model's marginal selection probability stays fixed, can a change in pairing reduce both the error in estimating mean correctness and the expected wait?

| Edition | PDF | LaTeX entry point | Contents |
|---|---|---|---|
| Preprint | [17 pages](safe_pairing/preprint.pdf) | [preprint.tex](safe_pairing/src/preprint.tex) | Recommended reading copy. Appendix G connects the problem to GBP, graph rewiring and local robot interfaces. |
| Anonymous conference draft | [16 pages](safe_pairing/main.pdf) | [main.tex](safe_pairing/src/main.tex) | Same study and experiments, without Appendix G. |

### Pairing experiments

| Paper location | Question | Evidence |
|---|---|---|
| Section 5 and Appendix C, Tables 2–4 | How do error and waiting time change on four-model panels? | [Panels](../experiments/safe_pairing/panels.csv) · [2,970 records](../experiments/safe_pairing/results/shift/linden-joint0.csv) · [Validation protocol](../experiments/safe_pairing/shift/LINDEN-GATE.md) |
| Appendix D, Table 5 | How can the solutions be checked in exact rational arithmetic? | [Certificate checker](../experiments/safe_pairing/cert.py) · [Independent and adaptive solutions](../experiments/safe_pairing/results/shift/linden-opt1.csv) · [Preplanned solutions](../experiments/safe_pairing/results/shift/linden-blind1.csv) |
| Appendix E, Tables 6–7 | How do updates and nomination rules perform over longer horizons? | [Results](../experiments/safe_pairing/extension.csv) · [Simulation design](../experiments/safe_pairing/shift/LINDEN-LONG.md) |

Check absolute changes in error alongside the fourth-round coefficient. Gains in the coefficient can correspond to small changes in absolute error. [Appendix G](safe_pairing/src/bridge.tex) gives context for the research. Tables 2–7 evaluate pairing policies and do not establish a general advantage for a GBP solver.

## Build and verify

Build Paper 2 with `python3 papers/build.py unified unified_reading --output build/unified` in a new output directory. For the pairing paper on Overleaf, upload the contents of [src/](safe_pairing/src/) and choose either entry point above with pdfLaTeX. For a local build, use Python 3.9+, Poppler's pdfinfo, TeX Live, BibTeX, TikZ and latexmk. Run these commands from the repository root with a new output directory.

The rewiring report uses XeLaTeX. See the study guides above for dependencies and individual builds.

~~~sh
python3 papers/build.py
python3 papers/build.py --all --output build/papers
~~~

The first command checks [catalogue entries](catalog.csv), page counts, source and experiment paths. The second compiles all nine entries and preserves the archived PDFs. See the [source guide](safe_pairing/README.md) for individual builds.
