# When Do Restrictions Help Gaussian Belief Propagation?

Cut ranks, communication rates and task-specific inference on graph sheaves

[Read the PDF, 37 pages](main.pdf) · [LaTeX source](main.tex) · [Compiled bibliography](main.bbl)

## Experiments

Which parts of a Gaussian state must a sender actually communicate? The [model](paper/model.tex) explains why ordinary vector GBP can match the same Gaussian factors. The [coding analysis](paper/rate.tex) studies the separate constraints on the message dimension, number of bits and communication rounds.

* The [experiment register](../../experiments/audits/archive/data/families.csv) identifies the factor, coupling and coding tests as S01–S12. S13 covers the six synthetic sensing trees. These are archived comparisons.
* The [six-view experiment](../../experiments/sheaf_robotics/previous/mfeat/README.md) covers S14 and S15. The [primary results](../../experiments/sheaf_robotics/previous/mfeat/scores.json) and [repeat splits](../../experiments/sheaf_robotics/previous/mfeat/repeat.json) test whether receiver-specific projections help on the UCI Multiple Features descriptors.
* [Robot experiments](../../experiments/sheaf_robotics/) extend the directional design to a joint control problem. The shared examples count only once.

## Build

Use a recent full TeX Live installation with pdfLaTeX, BibTeX and latexmk. From a copy of this directory, run

~~~sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error main.tex
~~~

The output is **main.pdf**. The source tree includes all inputs for typesetting. Compiling does not rerun the experiments or fetch data.

Bibliography sources · [related.bib](prior/related.bib)
