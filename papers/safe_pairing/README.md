# When Can Every Objective Improve? Exact Safety in Learning to Pair

[Reading copy, 17 pages](preprint.pdf) · [Anonymous preview, 16 pages](main.pdf) · [LaTeX source](src/) · [Experiments](../../experiments/safe_pairing/)

Both drafts consider a policy that buys two reports while keeping each model's exposure fixed. They ask when a policy can improve two expected objectives simultaneously. In the four-model study these objectives are error in estimating mean correctness and normalized waiting time. An improvement in the fourth-round coefficient can correspond to a very small change in absolute error.

## Find the evidence

| Manuscript | Experiment and data |
|---|---|
| Section 5 and Appendix C, Tables 2–4 | [Four-model panels](../../experiments/safe_pairing/panels.csv), [2,970 panel records](../../experiments/safe_pairing/results/shift/linden-joint0.csv) and [validation protocol](../../experiments/safe_pairing/shift/LINDEN-GATE.md) |
| Appendix D, Table 5 | [Exact certificate checker](../../experiments/safe_pairing/cert.py), [independent and adaptive solutions](../../experiments/safe_pairing/results/shift/linden-opt1.csv) and [preplanned solutions](../../experiments/safe_pairing/results/shift/linden-blind1.csv) |
| Appendix E, Tables 6–7 | [Update and nomination results](../../experiments/safe_pairing/extension.csv) and [simulation design](../../experiments/safe_pairing/shift/LINDEN-LONG.md) |

The reading copy adds [Appendix G](src/bridge.tex). Its linear examples connect sampling with [graph rewiring](../../experiments/graph_rewiring/) and [local robot interfaces](../../experiments/sheaf_robotics/). The examples explain the research context. The pairing experiments measure the effect of a sampling policy. The [twelve-model transfer study](../../experiments/safe_pairing/summary.csv) has a different objective and scale.

## Build

Use TeX Live with pdfLaTeX, BibTeX, TikZ and latexmk. Run from this directory. Both commands leave their outputs in `src/` and preserve the archived copies above.

~~~sh
cd src
latexmk -pdf -halt-on-error main.tex
latexmk -pdf -halt-on-error preprint.tex
~~~

On Overleaf, use the contents of `src/` and select [preprint.tex](src/preprint.tex) or [main.tex](src/main.tex) as the root. Both share [body.tex](src/body.tex), [supplement.tex](src/supplement.tex) and [references.bib](src/references.bib). The date on the reading copy follows the build date. Set `TZ=UTC SOURCE_DATE_EPOCH=1797854400 FORCE_SOURCE_DATE=1` in the environment to reproduce the archived date in TeX Live.

These are anonymous research drafts. The layout does not imply submission or acceptance.
