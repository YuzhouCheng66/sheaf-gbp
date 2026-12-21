# 主线论文与实验对照

[English](README.md) · [配对实验](../experiments/safe_pairing/) · [全部实验档案](../experiments/MAINLINE.zh-CN.md)

## When Can Every Objective Improve? Exact Safety in Learning to Pair

本分支只收录这一篇主线论文。每道题只取两份模型报告，且每个模型被选中的边际概率固定。论文研究在什么条件下，调整模型配对方式可以同时降低平均正确率的估计误差和预期等待时间。

| 版本 | PDF | LaTeX 入口 | 阅读建议 |
|---|---|---|---|
| 预印本 | [17 页](safe_pairing/preprint.pdf) | [preprint.tex](safe_pairing/src/preprint.tex) | 建议先读。附录 G 补充了与 GBP、图重连和机器人局部信息传递的联系。 |
| 匿名会议格式稿 | [16 页](safe_pairing/main.pdf) | [main.tex](safe_pairing/src/main.tex) | 与预印本共用正文和实验，省略附录 G。 |

## 从论文查实验

| 论文位置 | 回答的问题 | 数据与复核入口 |
|---|---|---|
| 第 5 节、附录 C，表 2–4 | 在四模型组合上，误差与等待时间如何变化？ | [组合清单](../experiments/safe_pairing/panels.csv) · [2,970 条记录](../experiments/safe_pairing/results/shift/linden-joint0.csv) · [验证方案](../experiments/safe_pairing/shift/LINDEN-GATE.md) |
| 附录 D，表 5 | 如何用有理数精确验证优化结果？ | [验证程序](../experiments/safe_pairing/cert.py) · [独立与自适应方案](../experiments/safe_pairing/results/shift/linden-opt1.csv) · [预先规划方案](../experiments/safe_pairing/results/shift/linden-blind1.csv) |
| 附录 E，表 6–7 | 更新策略与提名规则在更长时域内表现如何？ | [结果表](../experiments/safe_pairing/extension.csv) · [模拟设计](../experiments/safe_pairing/shift/LINDEN-LONG.md) |

解读误差时，请同时查看绝对变化。第四轮系数的改善可能只对应很小的绝对误差收益。[附录 G](safe_pairing/src/bridge.tex) 中的图重连与机器人例子用于解释研究背景。表 2–7 检验的是配对策略，不能据此推断某个 GBP 求解器普遍更优。

## 编译与核验

将[完整源码目录](safe_pairing/src/)中的文件上传到 Overleaf，选择上表对应的入口文件并使用 pdfLaTeX。也可以在仓库根目录运行以下命令。需要 Python 3.9+、Poppler 的 pdfinfo、TeX Live、BibTeX、TikZ 和 latexmk。输出目录应为新目录。

~~~sh
python3 papers/build.py
python3 papers/build.py --all --output build/pairing
~~~

第一条命令核对[版本清单](catalog.csv)、PDF 页数、源码和实验路径。第二条命令编译两个版本，保留仓库中的原始 PDF。
