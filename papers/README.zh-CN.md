# 论文与实验对照

[English](README.md) · [全部实验档案](../experiments/MAINLINE.zh-CN.md) · [九份 PDF 与源码清单](catalog.csv)

## Paper 2 · 通信预算下的 GBP 与 Sheaf GBP

[9 页阅读版](unified/reading.pdf) · [68 页预印本](unified/main.pdf) · [LaTeX 源码包](unified/source.zip) · [LaTeX 源文件](unified/src/main.tex) · [编译和阅读指南](unified/README.md) · [统一研究稿 · 通信预算下的高斯信念传播](unified/MANUSCRIPT.md) · [技术附录](unified/SUPPLEMENT.md) · [27 组实验记录](unified/EXPERIMENTS.md) · [实验与复现](../experiments/gaussian_routes/README.md) · [主文核验](../experiments/gaussian_routes/check_cycles.py) · [附录核验](../experiments/gaussian_routes/check_followups.py)

主文的五个定理分别回答链路负载、总比特、峰值带宽、区域后验和标签分布偏移下的预测保护问题。主文、技术附录与实验记录构成一篇研究稿。附录 H 的[相邻中继实验](../experiments/gaussian_routes/check_entropy.py)通过 76 组有理数核验。[真实关节力矩实验](../experiments/gaussian_routes/FIELD_BRIDGE.md)中，重连与投影改善了后验精度。若只需预测力矩，[分布式岭回归](../experiments/gaussian_routes/RIDGE.md)在官方测试集上用更少的比特实现了更低的均方误差。

[附录 H.1](unified/SUPPLEMENT.md#h1-different-distances-and-cyclic-two-port-networks) 对任意规模的连通二部骨架给出了一个充分条件。若每个中继最多连接三个终端，每条连接都可以替换成任意长度、内部允许有环的双端网络，内部节点互不共用且不提供私有精度更新。数字通信代价首项仍然精确。这一解析证明覆盖全部 [795 组不等长实验](../experiments/gaussian_routes/check_stretch.py)。另有 [105,938 组有限网格核验](../experiments/gaussian_routes/schedule/counts.txt)和一个四邻居反例，说明调度证明的边界。附录 H.2 在七节点图和立方体图上进一步证明去掉辅助变量后的路由性质，提供[精确有理数核验](../experiments/gaussian_routes/check_cone.py)。附录 H.3 说明哪些结构可以在割点处拼接。[附录 H.5](unified/SUPPLEMENT.md#h5-a-universal-lower-bound-on-the-excess-cost) 对任意连通图证明了额外通信代价的四分之一下界。这个比例只针对超过活跃节点连通时基准的部分。

如果各关节在通信后才知道要做哪项阈值决策，附录 J 证明在指定的高斯模型下，期望决策遗憾与后验 KL 所需比特数的首项相同。[真实数据回放](../experiments/gaussian_routes/DECISIONS.md)改用了完整联合高斯模型。[逐链路同成本对照](../experiments/gaussian_routes/MATCHED.md)表明，给原始坐标分配不同位宽后，学习投影剩余的优势很小，换一种数据划分后还会反转。[离线核验](../experiments/gaussian_routes/check_views.py)保留全部分配结果。

[实验 5.18](unified/EXPERIMENTS.md#518-post-communication-distributional-forecasting)用相同的位宽和力矩数据检验了通信后才指定预测方向和分位数的任务。[双机实测](../experiments/gaussian_routes/forecast/forecast.json)中，固定与轮换星形的完整消息方案分别得到 0.770 和 0.594 的能量分数，越低越好。每 120 帧耗时中位数从 1.13 增至 1.36 毫秒。逻辑链路峰值受限时，轮换能让广播从 2 位提高至 6 位。物理网络没有限速，无约束 Allgather 更快且官方划分上的分数更低。

[实验 5.19–5.21](unified/EXPERIMENTS.md#519-continuous-instrument-reliability-on-measured-inputs) 在实测运动数据上加入连续变化的模拟传感噪声。初始位宽增加时出现误差平台，去除截断与扩大范围两组对照解释了原因。采用定长压扩编码后，秩二的轮换路由用五个桥接字段替代九个字段，官方划分上达到后验 KL 不超过百万分之一所需的最低测试峰值预算从 126 降至 90，总流量从 2454 降至 1742 比特。相同消息可由普通向量 GBP 实现。[决策收益核对](../experiments/gaussian_routes/check_transfer.py)也记录了后验误差更小而真实标签得分更差的情况。

[实验 5.22](unified/EXPERIMENTS.md#522-matching-the-range-and-the-aggregation-rule) 补齐了相同聚合规则的宽量程对照。在两种方案都无截断时，压扩编码的后验 KL 分别约为宽量程对照的 1/5 和 1/16。真实力矩预测仍略差。

[附录 L](unified/SUPPLEMENT.md#l-when-a-cycle-beats-every-tree-in-total-traffic) 解释为何在所有站点都提供完整信息的模型里，只用一个共享随机位有时会改变最优路由。在七站点例子里，给定最坏标签下的期望超额损失，环把总通信量的首项系数从 18 降至 15.5。在确定性协议和不限随机位的协议中，环与树的首项分别同为 24 和 12。[实验 5.25–5.26](unified/EXPERIMENTS.md#525-messages-on-a-cycle-with-one-shared-bit) 包含[逐包整数核算](../experiments/gaussian_routes/check_coin_cycle.py)与[电厂数据核算](../experiments/gaussian_routes/check_power.py)。计入包头后单帧传输的 24 组对照全部由树胜出。控制最坏标签的方案在实测标签上有时会增加损失。[实验 5.27](unified/EXPERIMENTS.md#527-when-do-cycle-packets-save-bits-at-matched-risk) 用七个关节的真实数据比较相同风险下的总通信量。在每组 840 帧、允许不同组使用不同位宽时，只有在极低风险门槛下环才首次省下 12 至 13 比特。这 27 组研究包含复用数据的对照与消融。

[定理 E](unified/SUPPLEMENT.md#k-protecting-log-loss-without-trusting-the-label-law) 研究在标签分布可能偏离模型时，如何用有限比特保护既有预测。若允许固定的正偏移半径，标签在消息随机舍入前确定，且取舍入的期望损失，则最优通信代价首项减半。若标签可以根据报告选取，这一优势消失。[实验 5.23–5.24](unified/EXPERIMENTS.md#523-preserving-a-learned-forecast-on-measured-labels) 直接使用七个关节的实测输入和力矩。达到平均最坏标签超额损失 0.001 纳特时，轮换路由的随机方案每帧约 349 比特，采用归一化极大似然解码器的确定性对照为 493 或 517 比特。真实标签上最近舍入有时更好。相关的[独立核算](../experiments/gaussian_routes/check_shift.py)包括位宽、分布偏移和非高斯解码器。

主论文第 3 节从高斯推断所需的充分统计量出发，证明双向链路负载的可达范围，并给出一类中继图上后验误差随比特预算衰减的速率。第 5 节区分了路由、消息编码和数值精度的贡献。117 张图里，90 张比单树降低峰值负载，允许多棵树分摊流量后仍有 6 张能靠编码进一步降低峰值。[数字消息核验](../experiments/gaussian_routes/check_digital.py)和[预测曲线核验](../experiments/gaussian_routes/check_score.py)可离线运行。[几何图实验](../experiments/gaussian_routes/check_geometry.py)新增 3,000 张图，2,700 张网关图中有 98 张的总通信量可通过编码进一步降低。全活跃的[每链路预算实验](../experiments/gaussian_routes/check_bandwidth.py)表明，多树调度在链路受限时能提高后验精度，改为总字节受限后排序会反转。在桥连接的两个区域，[事前预测](../experiments/gaussian_routes/BRIDGE.md)和[双区域实验](../experiments/gaussian_routes/check_bridge.py)明确区分图重连、低秩消息和两者的组合。桥的秩为 1、2 时，只有组合改变了合成任务的后验误差衰减指数。秩为 3 时指数优势消失。[按切分大小计费](../experiments/gaussian_routes/check_compact.py)复核了单树对照。附录 A–L 给出证明、积分计算和 All-Reduce 对照，并说明中继彼此不直接相连时，实数和数字消息的最优系数如何统一。[小图核验](../experiments/gaussian_routes/check_clutter.py)检查全部 175 个同构类的有理数证书。[早期实验与模型扩展](unified/EXTENSIONS.md)独立编号。配对论文单独冻结。

矩匹配的高斯消息能预测什么？给定时间和带宽，哪些信息可以送达？接收方究竟需要哪些坐标？[研究分支](https://github.com/YuzhouCheng66/sheaf-gbp/tree/YulinSheafGBP)继续发展统一论文。这里保留四份基础稿，重叠实验只计一次。

| 研究 | PDF 与 LaTeX | 证据与边界 |
|---|---|---|
| 二元树上的高斯近似 | [正文](gbp_trees/main.pdf) · [源码](gbp_trees/src/main.tex) · [长稿](gbp_trees/extended.pdf) · [长稿源码](gbp_trees/extended/main.tex) | [树上预测](gbp_trees/README.md) · [问卷](../experiments/short_forms/) · [模型与 Agent](../experiments/ml_agents/)。对照最佳仿射预测和离散 BP。 |
| Sheaf 限制映射 | [论文](restrictions/main.pdf) · [源码](restrictions/main.tex) | [割秩与六视图](restrictions/README.md) · [机器人](../experiments/sheaf_robotics/)。同因子的普通向量 GBP 可给出相同消息。 |
| 服务于 GBP 的图重连 | [中文技术报告](graph_rewiring/main.pdf) · [源码](graph_rewiring/main.tex) | [十张表与实验](graph_rewiring/README.md)。比较原图、删边、任务捷径和 MPNN，分开训练监督和路由成本。 |
| 带宽与任务方向 | [论文](design/width/main.pdf) · [源码](design/width/main.tex) | [附录 E 和预测实验](design/width/README.md)连接三条路线。逐边容量、总载荷和广播计价可能给出不同结论。 |

## Paper 1 · When Can Every Objective Improve? Exact Safety in Learning to Pair

本篇独立保留，正文和数据冻结在 117e459 版本。每道题只取两份模型报告，且每个模型被选中的边际概率固定。论文研究在什么条件下，调整模型配对方式可以同时降低平均正确率的估计误差和预期等待时间。

| 版本 | PDF | LaTeX 入口 | 阅读建议 |
|---|---|---|---|
| 预印本 | [17 页](safe_pairing/preprint.pdf) | [preprint.tex](safe_pairing/src/preprint.tex) | 建议先读。附录 G 补充了与 GBP、图重连和机器人局部信息传递的联系。 |
| 匿名会议格式稿 | [16 页](safe_pairing/main.pdf) | [main.tex](safe_pairing/src/main.tex) | 与预印本共用正文和实验，省略附录 G。 |

### 配对实验

| 论文位置 | 回答的问题 | 数据与复核入口 |
|---|---|---|
| 第 5 节、附录 C，表 2–4 | 在四模型组合上，误差与等待时间如何变化？ | [组合清单](../experiments/safe_pairing/panels.csv) · [2,970 条记录](../experiments/safe_pairing/results/shift/linden-joint0.csv) · [验证方案](../experiments/safe_pairing/shift/LINDEN-GATE.md) |
| 附录 D，表 5 | 如何用有理数精确验证优化结果？ | [验证程序](../experiments/safe_pairing/cert.py) · [独立与自适应方案](../experiments/safe_pairing/results/shift/linden-opt1.csv) · [预先规划方案](../experiments/safe_pairing/results/shift/linden-blind1.csv) |
| 附录 E，表 6–7 | 更新策略与提名规则在更长时域内表现如何？ | [结果表](../experiments/safe_pairing/extension.csv) · [模拟设计](../experiments/safe_pairing/shift/LINDEN-LONG.md) |

解读误差时，请同时查看绝对变化。第四轮系数的改善可能只对应很小的绝对误差收益。[附录 G](safe_pairing/src/bridge.tex) 中的图重连与机器人例子用于解释研究背景。表 2–7 检验的是配对策略，不能据此推断某个 GBP 求解器普遍更优。

## 编译与核验

统一论文共 68 页，正文与讨论在前 8 页，第 9 页结束参考文献。第 10 页的目录可以跳转到证明和对应实验。将 [src](unified/src/) 中的全部文件上传至 Overleaf，选择 `main.tex` 和 pdfLaTeX 即可编译。也可在仓库根目录运行 `python3 papers/build.py unified unified_reading --output build/unified`，输出到新目录。

复现配对稿时，将[完整源码目录](safe_pairing/src/)中的文件上传到 Overleaf，选择上表对应的入口文件并使用 pdfLaTeX。也可以在仓库根目录运行以下命令。需要 Python 3.9+、Poppler 的 pdfinfo、TeX Live、BibTeX、TikZ 和 latexmk。输出目录应为新目录。

图重连报告使用 XeLaTeX，单篇编译方法见上表链接的实验说明。

~~~sh
python3 papers/build.py
python3 papers/build.py --all --output build/papers
~~~

第一条命令核对[版本清单](catalog.csv)、PDF 页数、源码和实验路径。第二条命令编译目录中的九个版本，保留仓库中的原始 PDF。
