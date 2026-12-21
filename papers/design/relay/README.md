# What Should a Sender Know Before It Measures? Prediction at Unknown Message Widths

[PDF, 42 pages](main.pdf) · [LaTeX](main.tex) · [All papers](../../README.md)

## Experiments

Multiple receivers, fixed sensing budgets and task-dependent relay choices.

Start with Sections 6 and Appendix D. The [experiment guide](../../../experiments/design/relay/README.md) gives the protocol and replay scope. [Paired notification test](../../../experiments/design/relay/results/shift/grove-noticepair0.csv) provides a starting point for the numerical evidence. See the [programs](../../../experiments/design/relay/shift/src/) and [result files](../../../experiments/design/relay/results/shift/) for the individual comparisons.

## Edition and build

This working paper was typeset from the full research manuscript with its technical appendices. Earlier evidence can recur in later manuscripts. The publication status and experimental splits are unchanged.

Use a recent full TeX Live installation. Run twice in a scratch copy of this directory or use the [collection build tool](../../build.py).

~~~sh
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
~~~
