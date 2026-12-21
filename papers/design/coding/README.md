# Designing Messages Before the Bandwidth Is Known

[PDF, 65 pages](main.pdf) · [LaTeX](main.tex) · [All papers](../../README.md)

## Experiments

Measurements on traffic data, affine recovery and certificate checks.

Start with Sections 5–6 and Appendices H–J. The [experiment guide](../../../experiments/design/coding/README.md) gives the protocol and replay scope. [Message comparisons](../../../experiments/design/coding/summary.csv) provides a starting point for the numerical evidence. See the [programs](../../../experiments/design/coding/shift/src/) and [result files](../../../experiments/design/coding/results/shift/) for the individual comparisons.

## Edition and build

This working paper was typeset from the full research manuscript with its technical appendices. Earlier evidence can recur in later manuscripts. The publication status and experimental splits are unchanged.

Use a recent full TeX Live installation. Run twice in a scratch copy of this directory or use the [collection build tool](../../build.py).

~~~sh
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
~~~
