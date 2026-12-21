# 从问卷到模型评测，少问几次还能预测什么

[Chinese report and mathematical appendix](main.pdf) · [Editable LaTeX](main.tex) · [Experiments](../../experiments/ml_agents/)

This report typesets the recorded transfer study and its mathematical note. It uses archived correctness and test outcomes to predict unobserved entries. It does not measure improvements in the underlying models or run code patches.

| Report | Evidence |
|---|---|
| Sections 1–2, Tables 1–4 | [PromptEval comparisons](../../experiments/ml_agents/results/shift/quest-pairs.csv) and [matched observations](../../experiments/ml_agents/results/shift/quest-secondpairs.csv) |
| Section 2, Tables 5–6 | [Subset coverage](../../experiments/ml_agents/results/shift/quest-coverpairs.csv), [third template set](../../experiments/ml_agents/results/shift/quest-boundpairs.csv) and [predicted reversals](../../experiments/ml_agents/results/shift/quest-boundsubjects.csv) |
| Section 3, Table 7 | [SWE-bench Verified comparisons](../../experiments/ml_agents/results/shift/quest-summary.csv) and [split sensitivity](../../experiments/ml_agents/results/shift/quest-sensitivity.csv) |
| Section 4, Table 8 | [Brier, readout time and coefficient storage](../../experiments/ml_agents/results/shift/quest-secondsummary.csv) |
| Appendix A | [Gaussian readout implementation](../../experiments/ml_agents/shift/src/questcore.py) and [questionnaire experiments](../../experiments/short_forms/) |

The three template sets reuse questions and model roles. The matched 2PL comparison on archived programming submissions favors 2PL. The [spectrum report](../spectrum/) uses a fourth template set.

## Build

Run twice from this directory with XeLaTeX and a full TeX Live installation (tested with TeX Live 2023). The document uses CTeX with Fandol fonts, Libertinus Serif and Math, and Source Sans Pro. All tables and formulas are editable in the source. Compilation needs no benchmark downloads or external bibliography.

~~~sh
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
~~~
