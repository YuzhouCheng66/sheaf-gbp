# 什么时候普通高斯 BP 就够了？

[Chinese companion report](main.pdf) · [Editable LaTeX](main.tex) · [Experiments](../../experiments/spectrum/) · [Tree manuscript with proofs](../gbp_trees/extended.pdf)

This report presents the archived synthetic and applied comparisons. For the binary-tree derivations see the [extended manuscript source](../gbp_trees/extended/spectrum.tex). The [tree experiments](../../experiments/gbp_trees/) share the original enumeration and stability grid. These are overlapping results.

| Report | Evidence |
|---|---|
| Sections 1–2, Table 1 | [Enumeration](../../experiments/spectrum/results/shift/prism-tree.csv), [stability](../../experiments/spectrum/results/shift/prism-stable.csv) and [calibration](../../experiments/spectrum/results/shift/prism-starsummary.csv) |
| Section 3, Tables 2–3 | [Gaussian and discrete prediction](../../experiments/spectrum/results/shift/prism-fieldpairs.csv), [repeated probes](../../experiments/spectrum/results/shift/prism-pairs.csv) and [time and storage](../../experiments/spectrum/results/shift/prism-operational.csv) |
| Section 4, Table 4 | [Controlled report noise](../../experiments/spectrum/results/shift/prism-probepairs.csv) |
| Sections 5–6 | [Budget allocation](../../experiments/spectrum/results/shift/prism-design.csv) and [domain sensitivity](../../experiments/spectrum/results/shift/prism-sensitivity.csv) |

The fourth PromptEval template set retains the earlier questions and roles. The τ²-bench replay uses the covered tasks in three domains. The noise study changes the observation process on those same records.

## Build

Run twice from this directory with XeLaTeX and a full TeX Live installation (tested with TeX Live 2023). The document uses CTeX with Fandol fonts, Libertinus Serif and Math, and Source Sans Pro. All tables and formulas are editable in the source. Compilation needs no benchmark downloads or external bibliography.

~~~sh
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
~~~
