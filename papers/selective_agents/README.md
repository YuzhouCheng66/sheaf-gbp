# When Can Agents Stop Asking?

A Sheaf Model for Selective Gaussian Belief Propagation

[Read the PDF, 38 pages](main.pdf) · [LaTeX source](main.tex) · [Compiled bibliography](main.bbl)

[Extended PDF, 79 pages](extended/main.pdf) · [Extended LaTeX](extended/main.tex)

The extended edition includes the earlier [relative-score study](../relative_scores/) and its [transfer experiments](extended/classify/transfer.tex). These comparisons overlap with the [historical register](../../experiments/audits/archive/data/families.csv). Build the extended edition from the extended directory using the same command below.

## Experiments

The paper asks when a fixed protocol can skip unread reviews while preserving its original decision. The [innovation bound](paper/innovation.tex) depends on how much unobserved replies can move a score contrast. Different unrestricted protocols may still use fewer resources or achieve higher accuracy.

* The [experiment register](../../experiments/audits/archive/data/families.csv) lists decision checks and science QA as F01–F08, two HotpotQA protocols as F09–F11, calendar scheduling as F12–F13 and GPU service measurements as F14–F15.
* The branch preserves [science QA outcomes and cost](../../experiments/audits/archive/data/science.csv), [paired changes](../../experiments/audits/archive/data/active_minus.csv) and [fault controls](../../experiments/audits/archive/data/stress.csv). Read the [archive guide](../../experiments/audits/archive/) for the scope of these tables.
* The later [two-hop study](../two_hop/) uses different evaluation panels and separately measures the effect of an expert retriever.

## Build

Use a recent full TeX Live installation with pdfLaTeX, BibTeX and latexmk. From a copy of this directory, run

~~~sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error main.tex
~~~

The output is **main.pdf**. The source tree includes all inputs for typesetting. Compiling does not rerun the experiments or fetch data.

Bibliography sources · [references.bib](literature/references.bib) · [refs.bib](docs/refs.bib) · [prior.bib](design/prior.bib)
