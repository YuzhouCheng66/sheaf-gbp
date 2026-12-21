# When Can a Few Judges Represent a Panel? Learning from Overlapping Queries

[PDF, 22 pages](main.pdf) · [LaTeX](main.tex) · [All papers](../../README.md)

## Experiments

Judge panels, human targets and calibration costs.

Start with Sections 3–4 and Appendix B. The [experiment guide](../../../experiments/design/judges/README.md) gives the protocol and replay scope. [Judge and teacher comparisons](../../../experiments/design/judges/summary.csv) provides a starting point for the numerical evidence. See the [programs](../../../experiments/design/judges/shift/src/) and [result files](../../../experiments/design/judges/results/shift/) for the individual comparisons.

## Edition and build

This working paper was typeset from the full research manuscript with its technical appendices. Earlier evidence can recur in later manuscripts. The publication status and experimental splits are unchanged.

Use a recent full TeX Live installation. Run twice in a scratch copy of this directory or use the [collection build tool](../../build.py).

~~~sh
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
~~~
