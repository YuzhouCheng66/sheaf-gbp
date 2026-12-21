# What Should a Tree Remember? Gaussian Messages for an Unknown Output Width

[PDF, 31 pages](main.pdf) · [LaTeX](main.tex) · [All papers](../../README.md)

## Experiments

Reusable directions on Gaussian trees. Compare with the subsequent digital study.

Start with Sections 4–5. The [experiment guide](../../../experiments/design/linear_tree/README.md) gives the protocol and replay scope. [Panel retention](../../../experiments/design/linear_tree/summary.csv) provides a starting point for the numerical evidence. See the [programs](../../../experiments/design/linear_tree/shift/src/) and [result files](../../../experiments/design/linear_tree/results/shift/) for the individual comparisons.

## Edition and build

This working paper was typeset from the full research manuscript with its technical appendices. Earlier evidence can recur in later manuscripts. The publication status and experimental splits are unchanged.

Use a recent full TeX Live installation. Run twice in a scratch copy of this directory or use the [collection build tool](../../build.py).

~~~sh
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
~~~
