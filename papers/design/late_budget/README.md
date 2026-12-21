# The Price of Late Bandwidth in Distributed Estimation

[PDF, 44 pages](main.pdf) · [LaTeX](main.tex) · [All papers](../../README.md)

## Experiments

Width-aware and committed designs, finite alphabets and integer certificates.

Start with Sections 3–5. The [experiment guide](../../../experiments/design/late_budget/README.md) gives the protocol and replay scope. [Benchmark summary](../../../experiments/design/late_budget/summary.csv) provides a starting point for the numerical evidence. See the [programs](../../../experiments/design/late_budget/shift/src/) and [result files](../../../experiments/design/late_budget/results/shift/) for the individual comparisons.

## Edition and build

This working paper was typeset from the full research manuscript with its technical appendices. Earlier evidence can recur in later manuscripts. The publication status and experimental splits are unchanged.

Use a recent full TeX Live installation. Run twice in a scratch copy of this directory or use the [collection build tool](../../build.py).

~~~sh
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
~~~
