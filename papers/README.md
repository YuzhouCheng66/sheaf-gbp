# Papers and experiments

[中文索引](README.zh-CN.md) · [Experimental results](../experiments/MAINLINE.md) · [Machine-readable catalogue](catalog.csv) · [Build tool](build.py)

The collection contains **24 research manuscripts and three Chinese technical reports**. There are 30 reading PDFs because three titles have two editions. The two additional PDF files in the monotone study are figure inputs. Shared controls appear in multiple papers. Count each cohort once.

Start with [the tree study](gbp_trees/main.pdf) for the limits of Gaussian inference, [the restriction study](restrictions/main.pdf) for communication constraints, and [the pairing preprint](safe_pairing/preprint.pdf) for learning which reports to buy. These papers study different interventions. A better query policy alone cannot establish an advantage for a particular inference engine.

Click a **title** for its evidence map and build instructions. Each edition has its own PDF and editable TeX entry point. The last column links to the relevant experiment directory and a representative result file.

## Main tracks

| Paper or technical report | PDF and LaTeX root (pages) | Experiments and results |
|---|---|---|
| [What Gaussian Messages Miss on Binary Trees](gbp_trees/README.md) | [PDF (40)](gbp_trees/main.pdf) · [TeX](gbp_trees/src/main.tex)<br>[Extended (78)](gbp_trees/extended.pdf) · [TeX](gbp_trees/extended/main.tex) | [Binary trees, matched discrete BP and WebShop](../experiments/gbp_trees/) · [Tree grid](../experiments/gbp_trees/results/shift/crown-forest.csv) |
| [什么时候普通高斯 BP 就够了？](spectrum/README.md) | [PDF (4)](spectrum/main.pdf) · [TeX](spectrum/main.tex) | [Residual rank, calibration, PromptEval and τ²-bench](../experiments/spectrum/) · [Paired results](../experiments/spectrum/results/shift/prism-pairs.csv) |
| [When Do Two Counts Suffice? Sheaf Gaussian Belief Propagation for Short Forms](short_forms/README.md) | [PDF (15)](short_forms/main.pdf) · [TeX](short_forms/src/main.tex) | [IPIP, OECD SSES, Which English and model benchmarks](../experiments/short_forms/) · [Inventory](../experiments/short_forms/results/shift/loom-summary.csv) |
| [从问卷到模型评测，少问几次还能预测什么](ml_agents/README.md) | [PDF (10)](ml_agents/main.pdf) · [TeX](ml_agents/main.tex) | [PromptEval and SWE-bench Verified](../experiments/ml_agents/) · [PromptEval](../experiments/ml_agents/results/shift/quest-boundpairs.csv) |
| [把图重连成树能缓解 over-squashing 吗？](graph_rewiring/README.md) | [PDF (9)](graph_rewiring/main.pdf) · [TeX](graph_rewiring/main.tex) | [Target-aware shortcuts, MPNN, GraphSAGE and road sensors](../experiments/graph_rewiring/) · [MSE and timing](../experiments/graph_rewiring/results/shift/twig-summary.csv) |
| [When Do Restrictions Help Gaussian Belief Propagation?](restrictions/README.md) | [PDF (37)](restrictions/main.pdf) · [TeX](restrictions/main.tex) | [S01–S15, shared vs edge-specific coordinates and cut constraints](../experiments/audits/archive/) · [Register](../experiments/audits/archive/data/families.csv) |
| [Task-Specific Communication for Sheaf Gaussian Belief Propagation](sheaf_robotics/README.md) | [PDF (32)](sheaf_robotics/main.pdf) · [TeX](sheaf_robotics/main.tex) | [Cooperative actuation, matched Gaussian factors and six views](../experiments/sheaf_robotics/) · [Payload and success](../experiments/sheaf_robotics/control/compact/summary.json) |
| [When Can Every Objective Improve? Exact Safety in Learning to Pair](safe_pairing/README.md) | [Preprint (17)](safe_pairing/preprint.pdf) · [TeX](safe_pairing/src/preprint.tex)<br>[Preview (16)](safe_pairing/main.pdf) · [TeX](safe_pairing/src/main.tex) | [Fourth-round feedback, equal exposure and two protected metrics](../experiments/safe_pairing/) · [2,970 panels](../experiments/safe_pairing/panels.csv) |

The tree editions reuse the spectral grid. The Chinese reports present experimental evidence on graph rewiring, model evaluation and residual spectra. The pairing preview and preprint share a numerical study. The preprint adds a discussion of the relationship to routing and local interfaces. The separate [twelve-model comparison](../experiments/safe_pairing/summary.csv) has a different target.

## Earlier agent studies and expert routing

| Paper or technical report | PDF and LaTeX root (pages) | Experiments and results |
|---|---|---|
| [When Local Scores Disagree](relative_scores/README.md) | [PDF (42)](relative_scores/main.pdf) · [TeX](relative_scores/main.tex) | [A01–A16, relative scores across judges and classifiers](../experiments/audits/archive/) · [Register](../experiments/audits/archive/data/families.csv) |
| [When Can Agents Stop Asking?](selective_agents/README.md) | [PDF (38)](selective_agents/main.pdf) · [TeX](selective_agents/main.tex)<br>[Extended (79)](selective_agents/extended/main.pdf) · [TeX](selective_agents/extended/main.tex) | [F01–F15, selective queries, science QA and scheduling](../experiments/audits/archive/) · [Science QA](../experiments/audits/archive/data/science.csv) |
| [Which Score Should We Check Again?](audits/README.md) | [PDF (40)](audits/main.pdf) · [TeX](audits/main.tex) | [Additional comparisons, retrieval, speech and listwise controls](../experiments/audits/) · [Retrieval](../experiments/audits/results/means.csv) |
| [When Should Agents Share a Key?](two_hop/README.md) | [PDF (37)](two_hop/main.pdf) · [TeX](two_hop/main.tex) | [Shared-key retrieval and selective expert calls on HotpotQA](../experiments/relay/) · [First panel](../experiments/relay/results/test-summary.csv) |
| [The Value of a Ranking in Audited Expert Routing](expert_routing/README.md) | [PDF (121)](expert_routing/main.pdf) · [TeX](expert_routing/main.tex) | [Rankings, learned restrictions and service cost on later batches](../papers/expert_routing/tables/) · [Service table](../papers/expert_routing/tables/neuralclock.tex) |

For early studies the [historical register](../experiments/audits/archive/data/families.csv) identifies comparison families. Some are preserved as summaries only. The extended agent paper also contains earlier relative-score experiments. The expert-routing paper includes its own [empirical tables](expert_routing/tables/) and uses later batches. Its full service replay and model archive are separate from the two-hop experiment.

## Observation, communication and pair selection

| Paper or technical report | PDF and LaTeX root (pages) | Experiments and results |
|---|---|---|
| [Designing Predictive Messages When Width and Task Direction Are Unknown](design/width/README.md) | [PDF (48)](design/width/main.pdf) · [TeX](design/width/main.tex) | [Unknown width and direction, images and network timing](../experiments/design/relay/S/) · [Image shard](../experiments/design/relay/S/results/shift/loom2-imgstat0.csv) |
| [What Should a Sender Know Before It Measures? Prediction at Unknown Message Widths](design/relay/README.md) | [PDF (42)](design/relay/main.pdf) · [TeX](design/relay/main.tex) | [Joint sensing and relay choices](../experiments/design/relay/) · [Paired shard](../experiments/design/relay/results/shift/grove-noticepair0.csv) |
| [What Is One Bit Worth Before Sensing? Task-Aware Acquisition under a Communication Budget](design/feedback/README.md) | [PDF (24)](design/feedback/main.pdf) · [TeX](design/feedback/main.tex) | [Early hints on REALDISP, HuGaDB and DSADS](../experiments/design/feedback/) · [Participants](../experiments/design/feedback/paired.csv) |
| [What Should a Tree Remember? Gaussian Messages for an Unknown Output Width](design/linear_tree/README.md) | [PDF (31)](design/linear_tree/main.pdf) · [TeX](design/linear_tree/main.tex) | [Real-valued streams on trees](../experiments/design/linear_tree/) · [Retention](../experiments/design/linear_tree/summary.csv) |
| [What Should a Tree Remember? Gaussian Message Design for an Unknown Output Width](design/digital_tree/README.md) | [PDF (27)](design/digital_tree/main.pdf) · [TeX](design/digital_tree/main.tex) | [Quantized trees and learned codebooks](../experiments/design/digital_tree/) · [Summary](../experiments/design/digital_tree/summary.csv) |
| [The Price of Late Bandwidth in Distributed Estimation](design/late_budget/README.md) | [PDF (44)](design/late_budget/main.pdf) · [TeX](design/late_budget/main.tex) | [Late width information and discrete constraints](../experiments/design/late_budget/) · [Summary](../experiments/design/late_budget/summary.csv) |
| [Designing Messages Before the Bandwidth Is Known](design/coding/README.md) | [PDF (65)](design/coding/main.pdf) · [TeX](design/coding/main.tex) | [Digital message design and traffic data](../experiments/design/coding/) · [Summary](../experiments/design/coding/summary.csv) |
| [Where Is Information Lost in Truncated Messages?](design/truncation/README.md) | [PDF (89)](design/truncation/main.pdf) · [TeX](design/truncation/main.tex) | [Packet history and truncation loss](../experiments/design/truncation/) · [Losses](../experiments/design/truncation/summary.csv) |
| [Which Prediction Errors Can Be Repaired from Partial Messages?](design/overlap/README.md) | [PDF (20)](design/overlap/main.pdf) · [TeX](design/overlap/main.tex) | [Peer overlap, corrections and direct solver comparisons](../experiments/design/overlap/) · [Results](../experiments/design/overlap/summary.csv) |
| [When Can a Few Judges Represent a Panel? Learning from Overlapping Queries](design/judges/README.md) | [PDF (22)](design/judges/main.pdf) · [TeX](design/judges/main.tex) | [Two judges, panel mean and human labels](../experiments/design/judges/) · [Comparisons](../experiments/design/judges/summary.csv) |
| [Learning Which Messages to Request Without Seeing the Target](design/unlabelled/README.md) | [PDF (25)](design/unlabelled/main.pdf) · [TeX](design/unlabelled/main.tex) | [Feedback from two reports without ground truth](../experiments/design/unlabelled/) · [Outcomes](../experiments/design/unlabelled/summary.csv) |
| [Which Two Models Should We Query? The Price of Safe Rewiring](design/rewiring/README.md) | [PDF (16)](design/rewiring/main.pdf) · [TeX](design/rewiring/main.tex) | [Reweighting which two models are queried](../experiments/design/rewiring/) · [Policies](../experiments/design/rewiring/summary.csv) |
| [Learning Better Pairs Without Losing to the Incumbent](design/incumbent/README.md) | [PDF (19)](design/incumbent/main.pdf) · [TeX](design/incumbent/main.tex) | [Guarantees relative to an incumbent sampler](../experiments/design/incumbent/) · [Comparisons](../experiments/design/incumbent/summary.csv) |
| [Learning Which Pairs to Query with Monotone Risk Guarantees](design/monotone/README.md) | [PDF (24)](design/monotone/main.pdf) · [TeX](design/monotone/main.tex) | [Monotone risk and finite-iteration GBP controls](../experiments/design/monotone/) · [Policies](../experiments/design/monotone/summary.csv) |

These 14 entries are complete LaTeX editions of the archived working manuscripts, including their technical appendices. Some are successive treatments of a common problem. In particular, the two tree-design manuscripts study real-valued and finite-alphabet messages. Rewiring the *pair distribution* changes who is sampled together. The [physical graph experiment](../experiments/graph_rewiring/) changes communication routes. See the [study index](../experiments/design/) for shared data, omitted upstream inputs and replay boundaries.

## Build and verify

Use Python 3.11+, Poppler's §pdfinfo§, a full TeX Live installation with latexmk, BibTeX, pdfLaTeX and XeLaTeX. The Chinese source files use XeLaTeX. All other entries use pdfLaTeX. Compile in a temporary copy so the archived PDF stays untouched. From the repository root, the first command checks file paths and PDF page counts. The other commands need a new destination outside §papers/§.

~~~sh
python3 -B papers/build.py
python3 -B papers/build.py gbp_trees graph_rewiring safe_pairing_preprint --output /tmp/gbp-selected
python3 -B papers/build.py --all --output /tmp/gbp-all
~~~

For Overleaf, copy the entire directory containing the chosen TeX entry point, preserving subdirectories and bibliography files. Set that entry point as the main document. The complete edition list and compiler names are in [catalog.csv](catalog.csv). PDF and TeX paths in that file are relative to this folder. Experiment and evidence paths are relative to the repository root.

Building the papers requires no datasets or paid model calls. [Offline numerical checks](../experiments/MAINLINE.md#offline-checks) and full experimental replays are different operations. The original LaTeX releases and their PDFs were preserved where available. The three Chinese reports and 14 supporting manuscripts were typeset from existing research records. These are research drafts. A conference template indicates formatting only.
