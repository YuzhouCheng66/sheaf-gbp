# 论文与实验对照表

[English](README.md) · [实验总览](../experiments/MAINLINE.zh-CN.md) · [可筛选目录](catalog.csv) · [编译脚本](build.py)

这里收录 **24 篇研究稿和 3 份中文技术报告**。其中 3 个题目有两个版本，共 30 份正文 PDF。单调风险论文的两张 PDF 矢量图是编译素材。同一批实验可能出现在多篇论文里，请按数据和实验协议去重。

建议先读[普通 GBP 的树上推断边界](gbp_trees/main.pdf)、[限制映射与通信约束](restrictions/main.pdf)和[双目标配对预印本](safe_pairing/preprint.pdf)。三篇分别回答怎样推断、消息该保留什么、该向谁购买信息。查询策略的收益需要与求解器的收益分开归因。

点击**论文标题**可查逐篇编译方法和实验说明。中间列给出各版本 PDF、页数和可编辑的 LaTeX 主文件，最后一列直达实验目录和代表性结果。

## 主要研究

| 论文或实验报告 | PDF 和 LaTeX 主文件（页数） | 对应实验与结果 |
|---|---|---|
| [What Gaussian Messages Miss on Binary Trees](gbp_trees/README.md) | [PDF (40)](gbp_trees/main.pdf) · [TeX](gbp_trees/src/main.tex)<br>[扩展版 (78)](gbp_trees/extended.pdf) · [TeX](gbp_trees/extended/main.tex) | [二元树、离散 BP 对照及 WebShop](../experiments/gbp_trees/) · [树网格](../experiments/gbp_trees/results/shift/crown-forest.csv) |
| [什么时候普通高斯 BP 就够了？](spectrum/README.md) | [PDF (4)](spectrum/main.pdf) · [TeX](spectrum/main.tex) | [残差秩、校准、PromptEval 与 τ²-bench](../experiments/spectrum/) · [配对结果](../experiments/spectrum/results/shift/prism-pairs.csv) |
| [When Do Two Counts Suffice? Sheaf Gaussian Belief Propagation for Short Forms](short_forms/README.md) | [PDF (15)](short_forms/main.pdf) · [TeX](short_forms/src/main.tex) | [问卷与模型评测的预测及编码成本](../experiments/short_forms/) · [问卷汇总](../experiments/short_forms/results/shift/loom-summary.csv) |
| [从问卷到模型评测，少问几次还能预测什么](ml_agents/README.md) | [PDF (10)](ml_agents/main.pdf) · [TeX](ml_agents/main.tex) | [模型与 Agent 评测迁移](../experiments/ml_agents/) · [模板对照](../experiments/ml_agents/results/shift/quest-boundpairs.csv) |
| [把图重连成树能缓解 over-squashing 吗？](graph_rewiring/README.md) | [PDF (9)](graph_rewiring/main.pdf) · [TeX](graph_rewiring/main.tex) | [任务捷径、MPNN、GraphSAGE 与路网传感器](../experiments/graph_rewiring/) · [误差与计时](../experiments/graph_rewiring/results/shift/twig-summary.csv) |
| [When Do Restrictions Help Gaussian Belief Propagation?](restrictions/README.md) | [PDF (37)](restrictions/main.pdf) · [TeX](restrictions/main.tex) | [S01–S15，共享映射、边映射与割约束](../experiments/audits/archive/) · [台账](../experiments/audits/archive/data/families.csv) |
| [Task-Specific Communication for Sheaf Gaussian Belief Propagation](sheaf_robotics/README.md) | [PDF (32)](sheaf_robotics/main.pdf) · [TeX](sheaf_robotics/main.tex) | [协作控制、同因子对照及六视图](../experiments/sheaf_robotics/) · [载荷及成功率](../experiments/sheaf_robotics/control/compact/summary.json) |
| [When Can Every Objective Improve? Exact Safety in Learning to Pair](safe_pairing/README.md) | [预印本 (17)](safe_pairing/preprint.pdf) · [TeX](safe_pairing/src/preprint.tex)<br>[匿名稿 (16)](safe_pairing/main.pdf) · [TeX](safe_pairing/src/main.tex) | [公平曝光、第四轮反馈与双指标保护](../experiments/safe_pairing/) · [2,970 个面板](../experiments/safe_pairing/panels.csv) |

树模型的两个版本共用了谱实验网格。中文报告分别整理图重连、模型评测和非线性残差的实验。配对论文的两个版本使用同一组四模型结果，预印本另有路由与局部接口的讨论。[十二模型迁移实验](../experiments/safe_pairing/summary.csv)的目标不同，应单独解读。

## 早期智能体实验和专家路由

| 论文或实验报告 | PDF 和 LaTeX 主文件（页数） | 对应实验与结果 |
|---|---|---|
| [When Local Scores Disagree](relative_scores/README.md) | [PDF (42)](relative_scores/main.pdf) · [TeX](relative_scores/main.tex) | [A01–A16，分类器与评审的相对评分](../experiments/audits/archive/) · [台账](../experiments/audits/archive/data/families.csv) |
| [When Can Agents Stop Asking?](selective_agents/README.md) | [PDF (38)](selective_agents/main.pdf) · [TeX](selective_agents/main.tex)<br>[扩展版 (79)](selective_agents/extended/main.pdf) · [TeX](selective_agents/extended/main.tex) | [F01–F15，提前停止、科学问答与调度](../experiments/audits/archive/) · [科学问答](../experiments/audits/archive/data/science.csv) |
| [Which Score Should We Check Again?](audits/README.md) | [PDF (40)](audits/main.pdf) · [TeX](audits/main.tex) | [额外观测、检索、语音与列表打分](../experiments/audits/) · [检索对照](../experiments/audits/results/means.csv) |
| [When Should Agents Share a Key?](two_hop/README.md) | [PDF (37)](two_hop/main.pdf) · [TeX](two_hop/main.tex) | [HotpotQA 共享键检索与按需专家调用](../experiments/relay/) · [第一批面板](../experiments/relay/results/test-summary.csv) |
| [The Value of a Ranking in Audited Expert Routing](expert_routing/README.md) | [PDF (121)](expert_routing/main.pdf) · [TeX](expert_routing/main.tex) | [后续批次的排序、可学习限制映射与服务成本](../papers/expert_routing/tables/) · [服务成本表](../papers/expert_routing/tables/neuralclock.tex) |

部分早期实验只在[历史台账](../experiments/audits/archive/data/families.csv)中保留汇总。提前停止的扩展版还收录了较早的相对分数实验。专家路由论文使用另一批样本，本次收录的是论文的[完整表格源文件](expert_routing/tables/)。此前双跳检索目录不能单独复现后续的服务实验，后续完整回放包与模型未随论文上传。

## 采集、通信与配对设计

| 论文或实验报告 | PDF 和 LaTeX 主文件（页数） | 对应实验与结果 |
|---|---|---|
| [Designing Predictive Messages When Width and Task Direction Are Unknown](design/width/README.md) | [PDF (48)](design/width/main.pdf) · [TeX](design/width/main.tex) | [宽度与方向不确定、图像和网络计时](../experiments/design/relay/S/) · [图像分片](../experiments/design/relay/S/results/shift/loom2-imgstat0.csv) |
| [What Should a Sender Know Before It Measures? Prediction at Unknown Message Widths](design/relay/README.md) | [PDF (42)](design/relay/main.pdf) · [TeX](design/relay/main.tex) | [联合采集与中继选择](../experiments/design/relay/) · [配对分片](../experiments/design/relay/results/shift/grove-noticepair0.csv) |
| [What Is One Bit Worth Before Sensing? Task-Aware Acquisition under a Communication Budget](design/feedback/README.md) | [PDF (24)](design/feedback/main.pdf) · [TeX](design/feedback/main.tex) | [穿戴传感器采集前的任务提示](../experiments/design/feedback/) · [参与者对照](../experiments/design/feedback/paired.csv) |
| [What Should a Tree Remember? Gaussian Messages for an Unknown Output Width](design/linear_tree/README.md) | [PDF (31)](design/linear_tree/main.pdf) · [TeX](design/linear_tree/main.tex) | [实数消息树与宽度适应性](../experiments/design/linear_tree/) · [保留率](../experiments/design/linear_tree/summary.csv) |
| [What Should a Tree Remember? Gaussian Message Design for an Unknown Output Width](design/digital_tree/README.md) | [PDF (27)](design/digital_tree/main.pdf) · [TeX](design/digital_tree/main.tex) | [量化消息树与学习码本](../experiments/design/digital_tree/) · [汇总](../experiments/design/digital_tree/summary.csv) |
| [The Price of Late Bandwidth in Distributed Estimation](design/late_budget/README.md) | [PDF (44)](design/late_budget/main.pdf) · [TeX](design/late_budget/main.tex) | [延迟获知带宽及离散约束](../experiments/design/late_budget/) · [汇总](../experiments/design/late_budget/summary.csv) |
| [Designing Messages Before the Bandwidth Is Known](design/coding/README.md) | [PDF (65)](design/coding/main.pdf) · [TeX](design/coding/main.tex) | [数字消息设计及交通数据](../experiments/design/coding/) · [汇总](../experiments/design/coding/summary.csv) |
| [Where Is Information Lost in Truncated Messages?](design/truncation/README.md) | [PDF (89)](design/truncation/main.pdf) · [TeX](design/truncation/main.tex) | [历史包与截断损失](../experiments/design/truncation/) · [损失](../experiments/design/truncation/summary.csv) |
| [Which Prediction Errors Can Be Repaired from Partial Messages?](design/overlap/README.md) | [PDF (20)](design/overlap/main.pdf) · [TeX](design/overlap/main.tex) | [消息重叠、修正与直接求解器对照](../experiments/design/overlap/) · [结果](../experiments/design/overlap/summary.csv) |
| [When Can a Few Judges Represent a Panel? Learning from Overlapping Queries](design/judges/README.md) | [PDF (22)](design/judges/main.pdf) · [TeX](design/judges/main.tex) | [双评审、面板均值与人类标签](../experiments/design/judges/) · [对照](../experiments/design/judges/summary.csv) |
| [Learning Which Messages to Request Without Seeing the Target](design/unlabelled/README.md) | [PDF (25)](design/unlabelled/main.pdf) · [TeX](design/unlabelled/main.tex) | [无真值时如何利用两份报告](../experiments/design/unlabelled/) · [结果](../experiments/design/unlabelled/summary.csv) |
| [Which Two Models Should We Query? The Price of Safe Rewiring](design/rewiring/README.md) | [PDF (16)](design/rewiring/main.pdf) · [TeX](design/rewiring/main.tex) | [重分配两个模型被同时查询的概率](../experiments/design/rewiring/) · [策略](../experiments/design/rewiring/summary.csv) |
| [Learning Better Pairs Without Losing to the Incumbent](design/incumbent/README.md) | [PDF (19)](design/incumbent/main.pdf) · [TeX](design/incumbent/main.tex) | [相对原采样策略的保护条件](../experiments/design/incumbent/) · [对照](../experiments/design/incumbent/summary.csv) |
| [Learning Which Pairs to Query with Monotone Risk Guarantees](design/monotone/README.md) | [PDF (24)](design/monotone/main.pdf) · [TeX](design/monotone/main.tex) | [单调风险与有限轮 GBP 对照](../experiments/design/monotone/) · [策略](../experiments/design/monotone/summary.csv) |

以上 14 篇是从已有完整研究稿转排的 LaTeX 版本，保留技术附录。部分研究沿用前作的数据和论证。例如两篇树上消息设计稿分别研究实数通信和有限字母表。配对重连改变模型被同时查询的概率，[物理图重连](../experiments/graph_rewiring/)改变可用通信路径。各组数据的重叠、未随附的输入和重跑条件见[支撑研究索引](../experiments/design/)。

## 编译与核对

准备 Python 3.11 或更新版本、Poppler 的 §pdfinfo§ 和完整 TeX Live（含 latexmk、BibTeX、pdfLaTeX、XeLaTeX）。三份中文报告选 XeLaTeX，其余选 pdfLaTeX。脚本在临时目录中编译，保留归档 PDF。在仓库根目录执行，第一条只核对路径和页数，后两条需要指定 §papers/§ 之外尚不存在的输出目录。

~~~sh
python3 -B papers/build.py
python3 -B papers/build.py gbp_trees graph_rewiring safe_pairing_preprint --output /tmp/gbp-selected
python3 -B papers/build.py --all --output /tmp/gbp-all
~~~

在 Overleaf 中上传所选 TeX 主文件所在的整个文件夹，保留子目录、参考文献和插图，再指定主文件。[目录表](catalog.csv)中的 PDF、TeX 路径相对于本目录，实验和结果路径相对于仓库根目录。

编译论文无需下载数据集或付费调用模型。[核验存档数值](../experiments/MAINLINE.zh-CN.md)和完整重跑实验需要另行执行。已有 LaTeX 包的论文保留原始源码及 PDF。三份中文报告与 14 篇支撑研究由原有研究记录转排。本目录收录研究稿，会议模板不代表已投稿或已录用。
