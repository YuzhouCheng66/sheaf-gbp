# Which Score Should We Check Again?

Adaptive Recovery of Relative Scores with Sheaf GBP

[Read the PDF, 40 pages](main.pdf) · [LaTeX source](main.tex) · [Compiled bibliography](main.bbl)

## Experiments

A relative report can agree internally and still contain a faulty comparison. The [recovery argument](doc/exact.tex) and [repair construction](doc/repair.tex) give the cost of resolving the ambiguity in the common-score model.

* [Experiment code and verification guide](../../experiments/audits/) cover finite examples, paired world constructions and the numerical tests. The [small example](../../experiments/examples/relative_scores.py) can be run without external data.
* Compare [retrieval quality](../../experiments/audits/results/means.csv) and [GPU time](../../experiments/audits/results/gpu.csv) at matched audit rules. The [speech experiment](../../experiments/audits/audio/) changes the measurement process.
* The [listwise controls](../../experiments/audits/context/) document a setting in which a fixed latent score fails to explain the reports. The [historical register](../../experiments/audits/archive/) covers earlier studies as separate evidence.

## Build

Use a recent full TeX Live installation with pdfLaTeX, BibTeX and latexmk. From a copy of this directory, run

~~~sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error main.tex
~~~

The output is **main.pdf**. The source tree includes all inputs for typesetting. Compiling does not rerun the experiments or fetch data.

Bibliography sources · [graph.bib](bib/graph.bib) · [library.bib](bib/library.bib) · [retrieval.bib](bib/retrieval.bib) · [audio.bib](audio/audio.bib)
