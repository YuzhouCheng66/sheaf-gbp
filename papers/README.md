# Main paper and experiments

[中文对照表](README.zh-CN.md) · [Pairing experiments](../experiments/safe_pairing/) · [Experiment archive](../experiments/MAINLINE.md)

## When Can Every Objective Improve? Exact Safety in Learning to Pair

This directory contains one paper in two editions. Each question gets two model reports. When each model's marginal selection probability stays fixed, can a change in pairing reduce both the error in estimating mean correctness and the expected wait?

| Edition | PDF | LaTeX entry point | Contents |
|---|---|---|---|
| Preprint | [17 pages](safe_pairing/preprint.pdf) | [preprint.tex](safe_pairing/src/preprint.tex) | Recommended reading copy. Appendix G connects the problem to GBP, graph rewiring and local robot interfaces. |
| Anonymous conference draft | [16 pages](safe_pairing/main.pdf) | [main.tex](safe_pairing/src/main.tex) | Same study and experiments, without Appendix G. |

## From tables to experiments

| Paper location | Question | Evidence |
|---|---|---|
| Section 5 and Appendix C, Tables 2–4 | How do error and waiting time change on four-model panels? | [Panels](../experiments/safe_pairing/panels.csv) · [2,970 records](../experiments/safe_pairing/results/shift/linden-joint0.csv) · [Validation protocol](../experiments/safe_pairing/shift/LINDEN-GATE.md) |
| Appendix D, Table 5 | How can the solutions be checked in exact rational arithmetic? | [Certificate checker](../experiments/safe_pairing/cert.py) · [Independent and adaptive solutions](../experiments/safe_pairing/results/shift/linden-opt1.csv) · [Preplanned solutions](../experiments/safe_pairing/results/shift/linden-blind1.csv) |
| Appendix E, Tables 6–7 | How do updates and nomination rules perform over longer horizons? | [Results](../experiments/safe_pairing/extension.csv) · [Simulation design](../experiments/safe_pairing/shift/LINDEN-LONG.md) |

Check absolute changes in error alongside the fourth-round coefficient. Gains in the coefficient can correspond to small changes in absolute error. [Appendix G](safe_pairing/src/bridge.tex) gives context for the research. Tables 2–7 evaluate pairing policies and do not establish a general advantage for a GBP solver.

## Build and verify

For Overleaf, upload the contents of [src/](safe_pairing/src/) and choose either entry point above with pdfLaTeX. For a local build, use Python 3.9+, Poppler's pdfinfo, TeX Live, BibTeX, TikZ and latexmk. Run these commands from the repository root with a new output directory.

~~~sh
python3 papers/build.py
python3 papers/build.py --all --output build/pairing
~~~

The first command checks [catalogue entries](catalog.csv), page counts, source and experiment paths. The second compiles both editions and preserves the archived PDFs. See the [source guide](safe_pairing/README.md) for individual builds.
