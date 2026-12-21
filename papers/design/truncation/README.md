# Where Is Information Lost in Truncated Messages?

[PDF, 89 pages](main.pdf) · [LaTeX](main.tex) · [All papers](../../README.md)

## Experiments

Truncation, receiver history and timing under a fixed message budget.

Start with Sections 3–5 and Appendices L–M. The [experiment guide](../../../experiments/design/truncation/README.md) gives the protocol and replay scope. [Loss decomposition](../../../experiments/design/truncation/summary.csv) provides a starting point for the numerical evidence. See the [programs](../../../experiments/design/truncation/shift/src/) and [result files](../../../experiments/design/truncation/results/shift/) for the individual comparisons.

## Edition and build

This working paper was typeset from the full research manuscript with its technical appendices. Earlier evidence can recur in later manuscripts. The publication status and experimental splits are unchanged.

Use a recent full TeX Live installation. Run twice in a scratch copy of this directory or use the [collection build tool](../../build.py).

~~~sh
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
~~~
