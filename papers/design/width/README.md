# Designing Predictive Messages When Width and Task Direction Are Unknown

[PDF, 48 pages](main.pdf) · [LaTeX](main.tex) · [All papers](../../README.md)

## Experiments

Task direction and width, acquisition cost and packet deadlines.

Appendix E connects [moment-matched trees](../../../experiments/gbp_trees/), [network cuts and routes](../../../experiments/graph_rewiring/) and [robot interfaces](../../../experiments/sheaf_robotics/). These examples overlap with the separate studies.

For the original width experiments, start with Section 6 and Appendix F. The [experiment guide](../../../experiments/design/relay/S/README.md) gives the protocol and replay scope. [Image and cross-view controls](../../../experiments/design/relay/S/results/shift/loom2-imgstat0.csv) provides a starting point for the numerical evidence. See the [programs](../../../experiments/design/relay/S/shift/src/) and [result files](../../../experiments/design/relay/S/results/shift/) for the individual comparisons.

## Edition and build

This working paper was typeset from the full research manuscript with its technical appendices. Earlier evidence can recur in later manuscripts. The publication status and experimental splits are unchanged.

Use a recent full TeX Live installation. Run twice in a scratch copy of this directory or use the [collection build tool](../../build.py).

~~~sh
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
~~~
