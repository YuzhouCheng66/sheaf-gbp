# When Local Scores Disagree

Sheaf Gaussian Belief Propagation for Classifiers and Language Model Judges

[Read the PDF, 42 pages](main.pdf) · [LaTeX source](main.tex) · [Compiled bibliography](main.bbl)

## Experiments

Each specialist reports a subset of the labels on a local scale. The [theory](theory/theory.tex) asks which comparisons identify a common ranking. The [factor comparison](gbp/bridge.tex) links the sheaf representation to ordinary Gaussian updates.

* In the [historical register](../../experiments/audits/archive/data/families.csv), A01–A06 cover the design tests. A07–A12 cover image specialists and transfer, A13–A15 concern ARC, and A16 records an erasure test on Emotion where the identifiable design lost.
* Read the [archive guide](../../experiments/audits/archive/) for the retained results, repeated examples and unavailable raw inputs. The [follow-up audit study](../audits/) asks which comparison can resolve ambiguity after a faulty reply.

## Build

Use a recent full TeX Live installation with pdfLaTeX, BibTeX and latexmk. From a copy of this directory, run

~~~sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error main.tex
~~~

The output is **main.pdf**. The source tree includes all inputs for typesetting. Compiling does not rerun the experiments or fetch data.

Bibliography sources · [references.bib](literature/references.bib)
