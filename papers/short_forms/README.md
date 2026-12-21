# When Do Two Counts Suffice? Sheaf Gaussian Belief Propagation for Short Forms

[PDF, 15 pages](main.pdf) · [LaTeX source](src/main.tex) · [Experiments and replay instructions](../../experiments/short_forms/)

The [model](src/method.tex) uses a keyed sum and a total to represent a group of binary answers. The experiments separate the choice of questions from the choice of predictor. They include cases where the individual bits still matter. Ordinary vector GBP can implement the same fitted Gaussian conditional mean.

## Find the evidence

| Manuscript | Experiment and data |
|---|---|
| [Section 4](src/evidence.tex), Tables 1–2 | IPIP 16-scale [forms and operating costs](../../experiments/short_forms/results/shift/loom-summary.csv), [paired comparisons](../../experiments/short_forms/results/shift/loom-pairs.csv) and [retraining decomposition](../../experiments/short_forms/results/shift/loom-risk.csv) |
| Section 4, Table 3 | [OECD SSES and Which English](../../experiments/short_forms/results/shift/pulse-summary.csv) and [matched contrasts](../../experiments/short_forms/results/shift/pulse-pairs.csv) |
| [Section 5](src/boundary.tex), Figure 2 and Table 4 | [Switching rule](../../experiments/short_forms/results/shift/pulse-predictions.csv), [ARC and GSM8K forecasts](../../experiments/short_forms/results/shift/grain-forecast.csv) and [test scores](../../experiments/short_forms/results/shift/grain-summary.csv) |
| [Protocols and calibration](src/appendix_protocols.tex) | [Calibrated matrix factorization](../../experiments/short_forms/results/shift/cal-summary.csv) and [earlier WinoGrande experiment](../../experiments/short_forms/results/shift/loom-lmsummary.csv) |

The [extended tree manuscript](../gbp_trees/extended.pdf) reuses some short-form results. The [model and agent study](../../experiments/ml_agents/) tests a separate transfer to PromptEval and SWE-bench Verified.

## Build

With TeX Live, pdfLaTeX, BibTeX, TikZ and latexmk, run from this directory.

~~~sh
cd src
latexmk -pdf -halt-on-error main.tex
~~~

The output is `src/main.pdf`. On Overleaf use the contents of `src/` and select `main.tex`. Sources include the [bibliography](src/paperrefs.bib) and local style files. The anonymous draft uses a dated footer. Set `TZ=UTC SOURCE_DATE_EPOCH=1797768000 FORCE_SOURCE_DATE=1` in the build environment to reproduce the archived date in TeX Live.
