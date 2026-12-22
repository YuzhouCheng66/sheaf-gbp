# YulinSheafGBP

**[Paper 2 · Gaussian Belief Propagation under Communication Budgets](papers/unified/main.pdf)** · [9-page reading copy](papers/unified/reading.pdf) · [LaTeX ZIP](papers/unified/source.zip) · [LaTeX](papers/unified/src/main.tex) · [Reading guide](papers/unified/README.md) · [Frozen archive](https://github.com/YuzhouCheng66/sheaf-gbp/tree/YulinExperiments)

[中文论文与实验索引](papers/README.zh-CN.md) · [Papers and experiment links](papers/README.md) · [Rebuild the PDFs](papers/build.py)

## Paper 2 · Gaussian belief propagation under communication budgets

[Gaussian Belief Propagation under Communication Budgets](papers/unified/MANUSCRIPT.md) · [Proofs](papers/unified/SUPPLEMENT.md) · [Experimental record](papers/unified/EXPERIMENTS.md) · [Experiment guide](experiments/gaussian_routes/README.md) · [Main checks](experiments/gaussian_routes/check_cycles.py) · [Supplement checks](experiments/gaussian_routes/check_followups.py)

The [preprint](papers/unified/main.pdf) has eight pages of main text, references through page 9, an appendix map on page 10 and proofs and detailed experimental records on pages 11–68. It asks when changing the route of a Gaussian message can improve a posterior. The answer depends on which cost is limited. Under 48 bits per directed link per frame, distributing traffic among trees reduces latent posterior KL from .1517 to .000334 on a SARCOS replay, raising aggregate traffic from 72 to 168 bytes. A single tree wins when total bytes are held fixed. A matched vector GBP implementation shares these gains. Coding across precision coordinates has a smaller incremental effect. It improves the leading total-cost coefficient in 98 of 2,700 random gateway layouts.

| Question | Main result | Check |
|---|---|---|
| Which Gaussian statistics must cross the graph? | Theorem A extracts a sheaf from interactive protocols and gives the full amortized real load region. | [117 networks](experiments/gaussian_routes/check_cycles.py) |
| When is coding cheaper than a tree? | Theorem B uses the same graph relaxation to bound posterior KL under a total bit cap. It is sharp without adjacent relays and in the extensions of Appendix H. | [Adjacent relays](experiments/gaussian_routes/check_entropy.py) · [All distances](experiments/gaussian_routes/check_cone.py) |
| When should we spread traffic? | Theorem C identifies the symmetric peak law. Appendix D.2 treats one-way rings with unequal capacities. | [All feasible fixed trees](experiments/gaussian_routes/check_compact.py) |
| When does routing depend on the receiver? | Theorem D prices the rank of a Gaussian bridge between regions. Projection and packing can be complementary. | [Synthetic transitions](experiments/gaussian_routes/check_bridge.py) · [SARCOS torque](experiments/gaussian_routes/check_field_bridge.py) |
| How much does preserving log loss cost if labels can shift? | Theorem E shows when randomization halves the leading cost and when the advantage disappears. | [Forecasts](experiments/gaussian_routes/check_logscore.py) · [Label shift](experiments/gaussian_routes/check_shift.py) |
| Can one logged random bit make a cycle useful? | [Appendix L](papers/unified/SUPPLEMENT.md#l-when-a-cycle-beats-every-tree-in-total-traffic) gives a strict total-bit separation for fixed finite hidden choice. The separation vanishes at both endpoints. | [Cycle replay](experiments/gaussian_routes/check_coin_cycle.py) · [Power plant](experiments/gaussian_routes/check_power.py) |
| What if the question arrives later? | Appendix J transfers leading communication costs to regret for private threshold and quantile decisions. | [Forecast audit](experiments/gaussian_routes/check_decisions.py) · [Identical packets](experiments/gaussian_routes/check_views.py) |

[Matched-risk test](papers/unified/EXPERIMENTS.md#527-when-do-cycle-packets-save-bits-at-matched-risk) · On seven torque tasks, allowing public width mixtures over 840-frame blocks moves the first tested saving from a ring to a worst-label excess of $2^{-48}$ nats. Trees cost less at ordinary precision. One shared bit is a constraint on replayable protocols, and private randomness changes the comparison. The [uniform rate](papers/unified/SUPPLEMENT.md#l4-a-uniform-bound-with-a-fixed-number-of-packet-fields) prices this transition.

[Two-host replay](papers/unified/EXPERIMENTS.md#518-post-communication-distributional-forecasting) · At a 24-bit directed peak limit, rotating the hub permits six bits per broadcast coordinate, up from two. With full corrections the official torque energy score improves from .770 to .594 while total bits rise from 236 to 371 per frame. The unrestricted MPI collective is faster and more accurate. The replay charges application headers. The physical network is unrestricted.

**Prediction under label shift.** [Theorem E](papers/unified/MANUSCRIPT.md#35-the-price-of-protecting-a-forecast-against-label-shift) separates the graph price from the precision needed to protect a fixed forecast. For a fixed positive allowance for label shift, the leading communication cost falls by half if the label law is chosen before packet rounding and loss is averaged over the rounding. An adversary who sees the report removes the advantage. In [the seven torque tasks](papers/unified/EXPERIMENTS.md#523-preserving-a-learned-forecast-on-measured-labels) unbiased rounding reaches .001 nats mean worst-label excess at 8.30 peak and 349 aggregate bits. A normalized maximum likelihood decoder with deterministic packets needs 11.73 peak and 493 aggregate on the official split. Actual labels can favor nearest rounding. The two test splits favor different uncompressed predictors.

**Continuous reliability.** In the [measured-input replay](papers/unified/EXPERIMENTS.md#519-continuous-instrument-reliability-on-measured-inputs) actual kinematics are perturbed by noise of variable simulated covariance. A uniform grid clips and initially fails the predicted high-rate slope. A [finite code for unbounded inputs](experiments/gaussian_routes/compand.py) gives slopes of .222, .222, .223 and .344 across the four rank-two protocols. To reach posterior KL of one part per million on the official split, restricting the rotating route reduces the first successful peak cap from 126 to 90 bits and total bits from 2,454 to 1,742. A fixed restricted route uses fewer aggregate bits at a higher cap. [True label comparisons](experiments/gaussian_routes/transfer/transfer.json) can reverse a predicted improvement.

**Which graph families does the theory cover?** Start with an arbitrary connected bipartite graph of terminals and relays of degree at most three on the relay side. Replace each incidence by any two-port network, allowing cycles, with disjoint inactive interiors. [The analytic proof](papers/unified/SUPPLEMENT.md#h1-different-distances-and-cyclic-two-port-networks) gives the sharp leading cost at all positive port distances. The [schedule checker](experiments/gaussian_routes/check_schedule.py) also exhibits a four-neighbor obstruction to this proof method. [A separate calculation](papers/unified/SUPPLEMENT.md#h2-a-finite-certificate-for-infinitely-many-lengths) tests a stronger rank condition without auxiliary sums. On [every connected graph](papers/unified/SUPPLEMENT.md#h5-a-universal-lower-bound-on-the-excess-cost) the digital lower bound covers at least one quarter of the additional cost due to dispersion of the updating sites. The exact coefficient remains open in general.

**Task boundary.** At the 24-bit peak cap on the official torque test, rotating trees and a rank-two bridge improve Gaussian posterior fidelity and torque MSE over a fixed tree. For torque prediction alone, [distributed ridge](experiments/gaussian_routes/RIDGE.md) wins on both MSE and aggregate bits. For [regional private decisions](experiments/gaussian_routes/DECISIONS.md), we change the fit and hold it constant across messages. Per-link budget matching with [unequal coordinate widths](experiments/gaussian_routes/MATCHED.md) leaves a small projection gain on the official split that reverses in file order. Reusing identical maps and routes in ordinary vector GBP ties Sheaf GBP. All these results belong to the same research manuscript. [Paper 1](papers/safe_pairing/preprint.pdf) is the separate frozen pairing study.

[Geometric networks](experiments/gaussian_routes/GEOMETRY.md) · [Measured signals](experiments/gaussian_routes/BANDWIDTH.md) · [Peak certificates](experiments/gaussian_routes/peak/peak.json) · [Seven-rank MPI](experiments/gaussian_routes/check_relay.py) · [Fixed-point inference](experiments/gaussian_routes/digital/digital.json) · [Log-score curves](experiments/gaussian_routes/score/score.json) · [Earlier controls](papers/unified/EXTENSIONS.md)

Which observations are worth collecting, what can cross a bottleneck and which coordinates does each receiver need? We study rewiring as a way to deliver Gaussian messages. Holding the Gaussian factors fixed isolates routing and interface costs. MPNNs are comparators. The four works below are the foundations of the unified study on [YulinSheafGBP](https://github.com/YuzhouCheng66/sheaf-gbp/tree/YulinSheafGBP).

| Starting point | PDF | LaTeX | Experiments |
|---|---|---|---|
| What Gaussian Messages Miss on Binary Trees | [Main](papers/gbp_trees/main.pdf) · [Extended](papers/gbp_trees/extended.pdf) | [Main](papers/gbp_trees/src/main.tex) · [Extended](papers/gbp_trees/extended/main.tex) | [Binary trees](experiments/gbp_trees/) · [Short forms](experiments/short_forms/) |
| When Do Restrictions Help Gaussian Belief Propagation? | [Paper](papers/restrictions/main.pdf) | [Source](papers/restrictions/main.tex) | [Restrictions and sensing](papers/restrictions/README.md) |
| Can tree rewiring relieve over-squashing? | [Chinese report](papers/graph_rewiring/main.pdf) | [Source](papers/graph_rewiring/main.tex) | [Routes and GBP](experiments/graph_rewiring/) |
| Designing Predictive Messages When Width and Task Direction Are Unknown | [Paper](papers/design/width/main.pdf) | [Source](papers/design/width/main.tex) | [Width and receivers](experiments/design/relay/S/) · [Appendix E](papers/design/width/README.md) |

## Paper 1 · Independent study, frozen at revision 117e459

**[When Can Every Objective Improve? Exact Safety in Learning to Pair](papers/safe_pairing/preprint.pdf)**

[Preprint (17 pages)](papers/safe_pairing/preprint.pdf) · [Anonymous draft (16 pages)](papers/safe_pairing/main.pdf) · [LaTeX](papers/safe_pairing/src/) · [Tables 2–7](papers/safe_pairing/README.md)

The two editions study adaptive sampling with fixed model exposure. Their evidence concerns estimation error and waiting time. We keep those results separate from GBP solver comparisons.

## Experiment archive

**[GBP and Sheaf GBP experiments](experiments/MAINLINE.md)** · **[中文实验导览](experiments/MAINLINE.zh-CN.md)** · [Offline checks](experiments/check_mainline.py)

Which observations should we buy, how should we route them and what must each receiver see? The eight tracks compare predictive error, runtime and communication or query cost. Start with the [results and limitations](experiments/MAINLINE.md#results-at-a-glance).

| Research question | Experiments |
|---|---|
| When is Gaussian inference sufficient? | [Binary and Gaussian trees](experiments/gbp_trees/) · [Residual spectrum](experiments/spectrum/) |
| Can fewer observations support prediction? | [Questionnaires and benchmarks](experiments/short_forms/) · [Models and agents](experiments/ml_agents/) |
| Where does communication constrain recovery? | [Rewiring and MPNNs](experiments/graph_rewiring/) · [Sheaf robotics and six views](experiments/sheaf_robotics/) |
| Which measurement policy is worth its cost? | [14 supporting studies](experiments/design/) · [Two-objective pairing](experiments/safe_pairing/) |

For a first offline check, use Python 3.11+ from the repository root. The full command also needs NumPy.

~~~sh
python3 -B experiments/check_mainline.py --track graph_rewiring
python3 -B experiments/check_mainline.py
~~~

## Earlier experiments

[**Two-hop experiments**](experiments/relay/README.md) · [中文结论](experiments/relay/README.zh-CN.md) · [跨领域对照](experiments/relay/DOMAINS.zh-CN.md)

In the 1,536-question confirmation panel, the local joint model recovered 1,415 gold pairs. Consulting an archived expert on 400 questions raised this to 1,492, matching the count for always using the expert. An ordinary Gaussian readout with transformed observations was competitive. The experiments distinguish measured latency from estimated expert costs.

**[Experiment guide and results](experiments/README.md)** | [Chinese overview](experiments/README.zh-CN.md) | [Reproduce the numerical checks](experiments/audits/README.md) | [126 historical entries](experiments/audits/archive/data/ledger.csv)

This branch adds reproducible studies of relative scores, faulty observations and the costs of asking another agent. It retains the original mapping project below. Start with a six-report example that exposes an ambiguity ordinary averaging cannot resolve.

```sh
python3 -B experiments/examples/relative_scores.py
```

---

# Sheaf-GBP

Multi-agent map compression and fusion with a hard bottleneck: every agent describes its 2D occupancy map with **64 Gaussian variables and 64 diagonal precisions**. Agents exchange these over a radio forest, fuse them with Sheaf-GBP max-precision selection (a lattice join, so the result is exact on cycles, duplicates and stale packets), and decode the fused posterior back into a map. The decoder reads only the bottleneck.

Full history, pre-registered criteria and independent reviews are in [`claude_handoff/`](claude_handoff/). Start with [HANDOFF_20261023.md](claude_handoff/HANDOFF_20261023.md) and [BEST_RESULTS_20261023.md](claude_handoff/BEST_RESULTS_20261023.md).

## Results (wall F1, 2026-10-23)

K0 = decode from the agent's own code. R8 = decode after eight rounds of fusion. Two seeds. TRAIN fits, VALIDATION selects, TEST is sealed and never generated.

| World | VAL R8 | VAL K0 | Notes |
|---|---|---|---|
| HouseExpo (real floor plans) | .893 / .901 | .918 / .920 | house-fitted square chart, 14,400 TRAIN houses, three cosine cycles |
| HouseExpo, decoder channels x2 | .905 / .909 | .935 / .930 | same schedule; +1.2 / +0.8 pp vs the row above (pre-registered verdict: ambiguous, all 8 paired comparisons positive) |
| HouseExpo, decoder channels x2 + public-frame conditioning (current working baseline) | .915 / .913 | .939 / .937 | same schedule; +1.0 / +0.4 pp vs the row above (pre-registered verdict: ambiguous, all 8 paired comparisons positive, fresh panel +1.9 / +1.6) |
| Synthetic v293 | .937 / .946 / .942 | ~.954 | three seeds; dynamic CRDT memory at t5: .937 |
| 3D synthetic buildings, 64^3 voxels (256 means + 256 precisions per agent) | surface F1 .916 / .927, variable-structure F1 .864 / .888 | surface F1 .938 / .945 | first 3D batch (v400): 4-storey buildings, 8 agents, 512 B per message |
| 3D synthetic buildings, 128^3 voxels (same 512 B code, block-readout decoder) | surface F1 .890 / .887, variable-structure F1 .815 / .815 | surface F1 .924 / .916 | batch 3D-B (v401); fusion costs ~3 pp at this resolution |

Compression on v293: rate-term training (lambda 0.01) plus real arithmetic coding brings a self message from 27.2 B to 14.1 B at a cost of 0.3 to 0.9 pp R8.

What moved HouseExpo from R8 .64 to .90, one variable at a time: fit the chart to the house (+10 pp), more training houses (+5 to +10 pp), longer training (+2.4 pp for the second cosine cycle, +1.0 to +1.3 pp for the third). More bits per coordinate and rectangular charts did not help.

## Demo

![Eight agents random-walk in their own rooms and corridor segments, exchange sheaf vectors with radio neighbours every six steps, and decode the fused posterior](claude_handoff/figures/demo_v385/walk_r12n8_i0_radio5.gif)

Eight agents random-walk inside their own rooms or corridor segments of a synthetic v293 world. Every six steps, agents within 5 m exchange their 64-dimensional sheaf vectors (one gossip round, diff-coded packets), so codes from distant agents arrive over several hops and several communication events. Panel a shows the ground truth, trajectories and active radio links; b each agent's own cumulative observation; c the map each agent decodes from its fused posterior, with the number of agents whose code has reached it; d mean wall F1 and cumulative payload. Rendered by `scripts/claude_v342/demo_v385_walk.py` with the trained `ldynft-s342202` model; MP4s for 5 m and 8 m radio are in the same folder.

## Layout

| Path | Contents |
|---|---|
| `scripts/claude_v342/` | trainers (`train_v378.py` is current), data modules, cache generators, byte and rate evaluators, chain scripts for each batch |
| `claude_handoff/` | handoff notes, nightly report, best results, code reviews, figures, sealed v310 source snapshot |
| `configs/`, `exploration_grid/`, `archive/` | earlier experiment records |
| `src/piano_movers/`, `docs/piano_movers.md` | the earlier PianoMovers manipulation demo kept in this repo |

Model weights and run outputs stay on the GPU host under `/mnt/datasets/yuzhou-sheaf-gbp-research/claude-diag-20261021/runs/`; HouseExpo source data is not redistributed here.

## Running

Training needs the sealed v310 source tree and a CUDA GPU; see any `scripts/claude_v342/chain_day4_*.sh` for the exact command line and the pre-registered reading written before launch. Tests run on CPU:

```bash
python -m pytest -q scripts/claude_v342/test_v378_rect.py scripts/claude_v342/test_v375_stream.py
```

The earlier repository state is kept at [sheaf-gbp-control](https://github.com/YuzhouCheng66/sheaf-gbp-control).
