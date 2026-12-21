# What Is One Bit Worth Before Sensing? Task-Aware Acquisition under a Communication Budget

[PDF, 24 pages](main.pdf) · [LaTeX](main.tex) · [All papers](../../README.md)

## Experiments

REALDISP, HuGaDB and DSADS with the timing of a feedback bit varied.

Start with Sections 4 and Appendix A. The [experiment guide](../../../experiments/design/feedback/README.md) gives the protocol and replay scope. [Participant contrasts](../../../experiments/design/feedback/paired.csv) provides a starting point for the numerical evidence. See the [programs](../../../experiments/design/feedback/shift/src/) and [result files](../../../experiments/design/feedback/results/shift/) for the individual comparisons.

The [additional bibliography](fieldprior.bib) is included for reference. Citations in the text link to their source records.

## Edition and build

This working paper was typeset from the full research manuscript with its technical appendices. Earlier evidence can recur in later manuscripts. The publication status and experimental splits are unchanged.

Use a recent full TeX Live installation. Run twice in a scratch copy of this directory or use the [collection build tool](../../build.py).

~~~sh
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
~~~
