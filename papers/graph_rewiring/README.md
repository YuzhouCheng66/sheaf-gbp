# 把图重连成树能缓解 over-squashing 吗？

[Chinese technical report](main.pdf) · [Editable LaTeX](main.tex) · [Experiments](../../experiments/graph_rewiring/)

This edition reproduces the graph rewiring report, its two rank arguments and its ten tables. The layout preserves separate comparisons over all seeds and the smaller common subset. Scheduler identifiers have been removed.

| Report | Evidence |
|---|---|
| Sections 1–2, Tables 1–5 | [Topology and readout controls](../../experiments/graph_rewiring/shift/TWIG-PLAN.md) and [residual GraphSAGE](../../experiments/graph_rewiring/shift/TWIG-NEURAL.md) |
| Section 3, Tables 6–9 | [PeMS04 and PeMS08 summaries](../../experiments/graph_rewiring/results/shift/twig-summary.csv) and [paired contrasts](../../experiments/graph_rewiring/results/shift/twig-paired.csv) |
| Sections 4–5, Table 10 | [Widths and layouts](../../experiments/graph_rewiring/shift/TWIG-FOLLOW.md) and [early prediction](../../experiments/graph_rewiring/shift/TWIG-STOP.md) |

The permutation and shared-sum tasks ask for different directions across the same cut. The route chosen with training labels must be distinguished from the solver applied afterward. The road study tests simultaneous sensor reconstruction, with a custom split and target.

## Build

Run twice from this directory with XeLaTeX and a full TeX Live installation (tested with TeX Live 2023). The document uses CTeX with Fandol fonts, Libertinus Serif and Math, and Source Sans Pro. All tables and formulas are editable in the source. Compilation needs no benchmark downloads or external bibliography.

~~~sh
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
~~~
