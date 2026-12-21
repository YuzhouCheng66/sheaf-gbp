# Which Prediction Errors Can Be Repaired from Partial Messages?

[PDF, 20 pages](main.pdf) · [LaTeX](main.tex) · [All papers](../../README.md)

## Experiments

Reconstructing partial packets and comparing block GBP with direct solvers.

Start with Sections 4–5 and Appendix C. The [experiment guide](../../../experiments/design/overlap/README.md) gives the protocol and replay scope. [Prediction and solver results](../../../experiments/design/overlap/summary.csv) provides a starting point for the numerical evidence. See the [programs](../../../experiments/design/overlap/shift/src/) and [result files](../../../experiments/design/overlap/results/shift/) for the individual comparisons.

## Edition and build

This working paper was typeset from the full research manuscript with its technical appendices. Earlier evidence can recur in later manuscripts. The publication status and experimental splits are unchanged.

Use a recent full TeX Live installation. Run twice in a scratch copy of this directory or use the [collection build tool](../../build.py).

~~~sh
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
~~~
