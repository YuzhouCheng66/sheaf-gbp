# Learning Which Messages to Request Without Seeing the Target

[PDF, 25 pages](main.pdf) · [LaTeX](main.tex) · [All papers](../../README.md)

## Experiments

Two purchased reports, feedback without a target and transfer to new panels.

Start with Sections 4–5 and Appendix F. The [experiment guide](../../../experiments/design/unlabelled/README.md) gives the protocol and replay scope. [Online evaluation](../../../experiments/design/unlabelled/summary.csv) provides a starting point for the numerical evidence. See the [programs](../../../experiments/design/unlabelled/shift/src/) and [result files](../../../experiments/design/unlabelled/results/shift/) for the individual comparisons.

## Edition and build

This working paper was typeset from the full research manuscript with its technical appendices. Earlier evidence can recur in later manuscripts. The publication status and experimental splits are unchanged.

Use a recent full TeX Live installation. Run twice in a scratch copy of this directory or use the [collection build tool](../../build.py).

~~~sh
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
~~~
