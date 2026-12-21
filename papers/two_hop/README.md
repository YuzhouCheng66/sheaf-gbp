# When Should Agents Share a Key?

Evidence Selection with Sheaf GBP and a Budgeted Expert

[Read the PDF, 37 pages](main.pdf) · [LaTeX source](main.tex) · [Compiled bibliography](main.bbl)

## Experiments

The [joint model](paper/model.tex) uses a link between two documents and the [deployment analysis](paper/deploy.tex) asks when to query an expert. An ordinary Gaussian readout also uses the same link in the matched controls.

* The [HotpotQA study](../../experiments/relay/) compares two panels of 1,536 questions each. See [panel A](../../experiments/relay/results/test-summary.csv), [panel B](../../experiments/relay/results/confirm-summary.csv) and [matched feature ablations](../../experiments/relay/results/confirm-factorial.csv).
* The [reader intervention](../../experiments/relay/results/confirm-order.csv) varies the question position. A separate [batch audit](../../experiments/relay/results/target-routing.csv) on 2,600 questions estimates how many archived expert decisions can be omitted. Expert calls are an accounting unit. Online service costs were unavailable.
* See [numerical replay and inference](../../experiments/relay/REBUILD.md) for input versions and the scope of the archived results.

## Build

Use a recent full TeX Live installation with pdfLaTeX, BibTeX and latexmk. From a copy of this directory, run

~~~sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error main.tex
~~~

The output is **main.pdf**. The source tree includes all inputs for typesetting. Compiling does not rerun the experiments or fetch data.

Bibliography sources · [bridge.bib](theory/bridge.bib) · [routing.bib](theory/routing.bib) · [refs.bib](lit/refs.bib) · [method.bib](lit/method.bib)
