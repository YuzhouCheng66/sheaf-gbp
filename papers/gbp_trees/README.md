# What Gaussian Messages Miss on Binary Trees

[Main PDF, 40 pages](main.pdf) · [Extended PDF, 78 pages](extended.pdf) · [Experiment guide](../../experiments/gbp_trees/)

The [main manuscript](src/main.tex), *Sparse Tests and Low-Degree Prediction*, studies which nonlinear directions remain after matching the first two moments of a binary tree. The [extended manuscript](extended/main.tex), *Posterior rank, polynomial correction and the cost of pooling*, adds a study of compression, short questionnaires, search trees and finite training sets. Both drafts use some of the same experiments. Count those results once.

## Find the evidence

Table numbers below refer to the extended version.

| Manuscript | Experiment and data |
|---|---|
| [Direction counts](extended/spectrum.tex) and [numerical tests](extended/numerical.tex), Tables 1–3 | [Tree grid](../../experiments/gbp_trees/results/shift/crown-forest.csv), [projections](../../experiments/gbp_trees/results/shift/crown-project.csv), [exact bounds](../../experiments/gbp_trees/results/shift/crown-rational.csv) and [unknown signs](../../experiments/gbp_trees/results/shift/crown-learn.csv). The [earlier spectral study](../../experiments/spectrum/) supplies shared grids. |
| [Calibration](extended/label.tex), Tables 4–8 | [Label budget results](../../experiments/gbp_trees/results/shift/crown-labelsum.csv), [paired contrasts](../../experiments/gbp_trees/results/shift/crown-labelpairs.csv), [shift controls](../../experiments/gbp_trees/results/shift/crown-turnsum.csv) and [tail controls](../../experiments/gbp_trees/results/shift/crown-tail.csv) |
| [Questionnaires](extended/inventory.tex), Table 9 | [Short-form study](../../experiments/short_forms/) and [ML and agent comparisons](../../experiments/ml_agents/) |
| [Sentiment trees](extended/sst.tex) and [misspecification](extended/mismatch.tex), Tables 10–14 | [SST estimates](../../experiments/gbp_trees/results/shift/crown-sst.csv), [paired differences](../../experiments/gbp_trees/results/shift/crown-adj.csv) and [reversal check](../../experiments/gbp_trees/results/shift/crown-reverse.csv) |
| [Archived search trees and ratings](extended/agent.tex), Tables 15–16 | [WebShop scores](../../experiments/gbp_trees/results/shift/crown-shopscore.csv), [timings](../../experiments/gbp_trees/results/shift/crown-shoptime.csv) and [OpenAssistant and PRM800K results](../../experiments/gbp_trees/results/shift/crown-star.csv) |
| [Finite training sets](extended/finite.tex), Tables 17–19 | [Forecasts](../../experiments/gbp_trees/results/shift/crown-pre.csv) and [held-out scores](../../experiments/gbp_trees/results/shift/crown-score.csv) |

## Build

Each directory contains an independent LaTeX project. With TeX Live, pdfLaTeX, BibTeX, TikZ and latexmk, run from this directory.

~~~sh
(cd src && latexmk -pdf -halt-on-error main.tex)
(cd extended && latexmk -pdf -halt-on-error main.tex)
~~~

The outputs are `src/main.pdf` and `extended/main.pdf`. For Overleaf use one directory at a time and select its `main.tex`. The main version uses an automatically dated preprint footer. Set `TZ=UTC SOURCE_DATE_EPOCH=1797768000 FORCE_SOURCE_DATE=1` in the build environment to reproduce the archived date in TeX Live. Both files are anonymous drafts.
