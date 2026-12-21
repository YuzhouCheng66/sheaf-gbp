# Gaussian belief propagation under observation and communication budgets

[When Can Cycles Beat Trees in Gaussian Belief Propagation?](../papers/unified/MANUSCRIPT.md) · [Technical supplement](../papers/unified/SUPPLEMENT.md) · [Experiment guide](gaussian_routes/README.md) · [Main checks](gaussian_routes/check_cycles.py) · [Supplement checks](gaussian_routes/check_followups.py)

The new studies below the gaussian_routes directory report exact posterior checks, costs of choosing a tree, and two-host MPI timings. The eight historical groups keep their original scope and checksums.

**[Paper 2 foundations and evidence](../papers/README.md)** · [Trees](gbp_trees/) · [Rewiring](graph_rewiring/) · [Sheaf applications](sheaf_robotics/) · [Frozen Paper 1](../papers/safe_pairing/)

[中文导览](MAINLINE.zh-CN.md) · [All eight offline checks](check_mainline.py) · [Checksums](mainline.sha256) · [Earlier two-hop study](relay/README.md) · [Earlier score and audit experiments](README.md)

**Which observations should we buy, which routes can carry them, and what does each receiver need?** These studies separate the three decisions. Ordinary Gaussian belief propagation (GBP) is a baseline for inference. Rewiring changes connectivity. Sheaf restriction maps choose the coordinates that an edge compares or transmits. Matched Gaussian factors can give the same estimate in both implementations.

## Results at a glance

| Experiment | Effect on prediction | Time or communication cost | Scope and comparison |
|---|---|---|---|
| [Questionnaires and short forms](short_forms/) | OECD SSES Brier 0.171882 vs 0.177547 for matched 2PL | 12.15 vs 22.51 µs, mean 18.29 vs 32 bits | The result reverses against PMF on WinoGrande. |
| [Model and agent evaluation](ml_agents/) | PromptEval third template set Brier 0.144943 vs 0.148366 | 24 vs 32 observed answers | 57 subjects. The compact readout was slower than its dense equivalent in a separate timed comparison. 2PL led on SWE-bench Verified. |
| [Gaussian versus discrete trees](gbp_trees/) | On 88 WebShop test trees, reward MSE 0.05625 vs 0.06587 with shuffled probes. Boosting reached 0.03864. | Four rewards revealed. Batch readout 0.063 vs 22.301 µs per mask for Gaussian vs boosting | Archived completed searches. The timing excludes deployment. |
| [Residual spectrum](spectrum/) | Enumerated binary trees and fitted predictors on PromptEval and τ²-bench | Vary label budgets and the dimensions of the correction | The τ²-bench Gaussian versus binary interval includes zero. Shared grids also appear in the tree directory. |
| [Graph rewiring and over-squashing](graph_rewiring/) | Permutation MSE 0.94960 on the original graph vs 0.00297 on a supervised task tree | On three matched seeds the task tree transmits 122 scalars per frame with GBP, 1,098 with a linear MPNN | The MPNN is more accurate on those seeds. The same tree harms a shared sum. See FoSR, resistance, shuffled-edge and direct regression controls. |
| [Sheaf robotics and six views](sheaf_robotics/) | Paired simulation success 75.44% vs 75.15% for the 8-bit reduced tree | 96 vs 480 payload bits and 1 vs 8 rounds per active tick | 2,048 paired episodes. The success difference interval crosses zero. A matched Gaussian implementation reproduces the projection. |
| [Observation and message design](design/) | An earlier hint reduced normalized MSE by 8.96% on REALDISP and 5.77% on HuGaDB | Same two devices, separate one-bit hint | Nine participants each. This index covers 14 studies including partial packets, digital trees, judge panels and earlier pairing methods. |
| [Protected pairing](safe_pairing/) | The optimal common coefficient increases from 27/16 to 81/32. Mean MSE reduction is only 0.2820 × 10⁻⁶ for the adaptive fourth round. | Two reports per round at fixed exposure. Wait is the maximum of normalized recorded times. | 2,970 overlapping four-model panels. The twelve-model transfer study has mixed results. This gain concerns query design. |

Each row uses the units and data split in its own README. Lower Brier and MSE are better. A logical scalar, a physical hop, a bit and a model call are different costs. Time depends on batching, implementation and hardware. Hardware timings, repeated histories and overlapping panels should not be pooled across studies.

## Offline checks

Run from the repository root. Python 3.11 or later is required. The full suite uses NumPy for robotics. Other tracks and the file-only pass use the standard library. Leave assertions enabled. No test submits jobs or downloads inputs.

~~~sh
python3 -B experiments/check_mainline.py --files-only
python3 -B experiments/check_mainline.py --track graph_rewiring
python3 -B experiments/check_mainline.py --track safe_pairing
python3 -B experiments/check_mainline.py
~~~

The checker verifies the SHA-256 inventory for the selected directories and invokes their offline numerical checks. For `design` it checks selected feedback contrasts, operator and panel counts, image-study outputs and reconstruction metadata. It does not retrain models, rerun simulations, remeasure time or validate every historical statistic. A digest confirms agreement with the deposited bytes. Provenance of external files must be checked against the source providers.

## Fresh runs

Start with the README of the relevant track. Use separate scratch storage on a Linux compute node. The original experiment scripts and data references are in each directory. The following commands **only print the replay plans**.

~~~sh
python3 -B experiments/short_forms/replay.py --plan /scratch/forms-new
python3 -B experiments/ml_agents/replay.py --plan /scratch/agents-new
python3 -B experiments/safe_pairing/reproduce.py --plan --panels /scratch/panels-new
~~~

Third-party examples, private caches, model weights, site credentials and unpublished manuscripts are excluded. Some replay paths require source archives, checkpoints, a pinned simulator or previously prepared arrays. The three large single-objective pairing studies provide source code, input records and aggregate outcomes. Per-history tables for those studies are generated during replay. The [design index](design/) documents these boundaries.

## Earlier work on this branch

The [relative-score examples and audits](README.md), [two-hop retrieval](relay/), [historical register](audits/archive/data/ledger.csv) and [mapping work](../README.md#sheaf-gbp) remain available. Their protocols predate the eight-track inventory above.
