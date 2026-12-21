# What Should a Tree Remember? Gaussian Message Design for an Unknown Output Width

[PDF, 27 pages](main.pdf) · [LaTeX](main.tex) · [All papers](../../README.md)

## Experiments

Quantization, lookup tables, pruning and learned comparisons extend the real-valued study.

Start with Sections 3–4 and Appendix B. The [experiment guide](../../../experiments/design/digital_tree/README.md) gives the protocol and replay scope. [Digital controls](../../../experiments/design/digital_tree/summary.csv) provides a starting point for the numerical evidence. See the [programs](../../../experiments/design/digital_tree/shift/src/) and [result files](../../../experiments/design/digital_tree/results/shift/) for the individual comparisons.

## Edition and build

This working paper was typeset from the full research manuscript with its technical appendices. Earlier evidence can recur in later manuscripts. The publication status and experimental splits are unchanged.

Use a recent full TeX Live installation. Run twice in a scratch copy of this directory or use the [collection build tool](../../build.py).

~~~sh
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
~~~
