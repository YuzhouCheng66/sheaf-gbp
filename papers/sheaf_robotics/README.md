# Task-Specific Communication for Sheaf Gaussian Belief Propagation

Joint actuation, map reconstruction and latent evidence transfer

[Read the PDF, 32 pages](main.pdf) · [LaTeX source](main.tex) · [Compiled bibliography](main.bbl)

## Experiments

A robot handle supplies a force and an associated moment. The paper asks how much of the remaining demand must reach a second handle. The [realization argument](paper/realization.tex) gives the dimension of the required message under the stated model.

* [Transport code and numerical checks](../../experiments/sheaf_robotics/) cover the base simulation, new holdout, compact tree and force allocation studies. Compare the [matched-factor result](../../experiments/sheaf_robotics/results/compare_plain_gbp.json) with the [compact-tree comparison](../../experiments/sheaf_robotics/control/compact/summary.json) and [effort analysis](../../experiments/sheaf_robotics/control/effort/summary.json).
* The abstract compares the full tree with the scalar policy on 4,608 paired episodes. The separate 2,048-episode comparison uses an eight-bit reduced tree. The two controls have different payloads and should be reported separately.
* In the [historical register](../../experiments/audits/archive/data/families.csv), G01–G05 cover actuation, G06–G08 cover mapping and G09–G13 cover language-model evidence transfer. For the latter two groups the repository provides historical comparisons. Some original training inputs are unavailable.

## Build

Use a recent full TeX Live installation with pdfLaTeX, BibTeX and latexmk. From a copy of this directory, run

~~~sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error main.tex
~~~

The output is **main.pdf**. The source tree includes all inputs for typesetting. Compiling does not rerun the experiments or fetch data.

Bibliography sources · [related.bib](evidence/related.bib)
