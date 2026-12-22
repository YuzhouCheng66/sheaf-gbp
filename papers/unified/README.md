# Gaussian Belief Propagation under Communication Budgets

[9-page reading copy](reading.pdf) · [68-page preprint](main.pdf) · [LaTeX ZIP](source.zip) · [LaTeX sources](src/) · [Experiment archive](../../experiments/gaussian_routes/README.md) · [中文索引](../README.zh-CN.md)

This is the unified GBP paper. It studies how to route and encode Gaussian statistics while keeping the probability model fixed. Rewiring changes the paths available for inference. Sheaf restrictions identify which changes the receiver needs to distinguish. An ordinary vector GBP implementation with the same linear maps and schedule reproduces the messages. The [pairing preprint](../safe_pairing/preprint.pdf) is a separate study.

## Reading order

| Pages in the archived PDF | Contents | Evidence |
|---|---|---|
| 1–8 | Model, results, comparisons and limitations | [Research text](MANUSCRIPT.md) |
| 8–9 | References | [Bibliography](src/references.bib) |
| 10 | Clickable map of proofs and experiments | [Guide](src/guide.tex) |
| 11–47 | Appendices A–L, including conditions on digital converses and randomization | [Proofs](SUPPLEMENT.md) |
| 48–68 | Appendix M, 27 studies and additional certificate checks | [Experiments](EXPERIMENTS.md) |

The full source is self-contained for typesetting. The paper links to [research snapshot a8514ed](https://github.com/YuzhouCheng66/sheaf-gbp/tree/a8514ed6a6f2637688c4d500acf6314341e2666f/papers/unified) for the original claims and experiment records. The PDF condenses the exposition and adds a schematic and plots. It is an author-withheld preprint with public project links. No publication or acceptance is implied. The separate [exploratory record](EXTENSIONS.md) uses independent numbering.

## Evidence behind the figures

* [Figure 1](src/overview.tex) depicts the regional bottleneck experiment specified in [the study design](../../experiments/gaussian_routes/BRIDGE.md).
* [Figure 2](src/experiments.tex) plots the rank-two mean posterior KL in [the bridge results](../../experiments/gaussian_routes/bridge/bridge.json). The graph uses minus log base two. Table 1 uses [the shift audit](../../experiments/gaussian_routes/check_shift.py).
* [Figure 3](src/crossover.tex) plots the official split of [the matched-risk comparison](../../experiments/gaussian_routes/check_equal.py). It includes the post hoc control that allows width mixtures in both families. The saving appears only at extremely small risks in this replay.

## Compile

Use pdfLaTeX with BibTeX and the included ICML 2027 preprint style. On Overleaf upload [source.zip](source.zip) and choose [main.tex](src/main.tex). The repository also provides [reading.tex](src/reading.tex), a one-line wrapper for the short PDF. From the repository root, choose a fresh destination.

~~~sh
python3 papers/build.py unified unified_reading --output build/unified
~~~

To build the reading copy from the ZIP alone, run the following in the extracted directory. Both editions use the same main text.

~~~sh
printf '%s\n' '\def\ReadingCopy{1}\input{main}' > reading.tex
latexmk -pdf -halt-on-error reading.tex
~~~

The data, simulation programs and cluster logs are not needed for compilation. [The reproduction guide](../../experiments/gaussian_routes/README.md) distinguishes independent arithmetic checks from replaying fits on source datasets.
