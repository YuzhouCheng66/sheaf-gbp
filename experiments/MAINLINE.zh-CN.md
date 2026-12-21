# 观测和通信预算下的高斯置信传播

[统一研究稿 · GBP 什么时候能用环路胜过最优树？](../papers/unified/MANUSCRIPT.md) · [技术附录](../papers/unified/SUPPLEMENT.md) · [实验与复现](gaussian_routes/README.md) · [主文核验](gaussian_routes/check_cycles.py) · [附录核验](gaussian_routes/check_followups.py)

新增实验放在 gaussian_routes 目录，包含后验核对、重连与消息压缩的独立对照、双机 MPI 计时。原八组实验的校验范围不变。

**[Paper 2 四份基础稿与实验对照](../papers/README.zh-CN.md)** · [树上推断](gbp_trees/) · [重连](graph_rewiring/) · [Sheaf 应用](sheaf_robotics/) · [独立保留的 Paper 1](../papers/safe_pairing/)

[English](MAINLINE.md) · [一键离线核验](check_mainline.py) · [文件清单](mainline.sha256) · [前期双跳检索](relay/README.zh-CN.md) · [相对评分与审计](README.zh-CN.md)

**预算有限时，该问谁，信息走哪条路，每个接收者需要什么？** 普通高斯置信传播（GBP）负责给定因子后的推断。重连改变通信路径。Sheaf 的限制映射决定每条边比较或传递哪些坐标。如果普通向量 GBP 使用相同的高斯因子，两者可以得到相同的估计。因此每组实验都需要分清收益来自采集策略、消息表示、图结构还是求解器。

## 八组实验从哪里看

| 实验与代码 | 效果 | 效率与成本 | 结论边界 |
|---|---|---|---|
| [短问卷与模型评测](short_forms/) | OECD SSES 的 Brier 损失为 0.171882，匹配的 2PL 为 0.177547 | 单次读出 12.15 对 22.51 微秒，平均编码 18.29 对 32 比特 | WinoGrande 上 PMF 更准也更快。 |
| [ML 与 Agent](ml_agents/) | PromptEval 第三组模板上，分组计数 0.144943，训练选出的四模型方案 0.148366 | 每题读取 24 对 32 个结果 | 第二组模板压缩了缓存，单次读出反而更慢。SWE-bench Verified 的 173 份存档提交中，2PL 预测更准。 |
| [树上高斯与离散 BP](gbp_trees/) | WebShop 的 88 棵测试树上，奖励 MSE 从打乱探测位置的 0.06587 降到 0.05625。梯度提升为 0.03864 | 同样揭示 4 个奖励，批量读出每个掩码为 0.063 对 22.301 微秒 | 已完成的搜索树回放，计时不含重新执行智能体。 |
| [非线性残差与谱](spectrum/) | 枚举二元树，并在 PromptEval 和 τ²-bench 比较预测器 | 分析标注预算和修正维度 | τ²-bench 上高斯与二元树差值区间跨零。和上一组共享的网格只计一次。 |
| [图重连与过压缩](graph_rewiring/) | 16 路置换、8 个种子下，原图 GBP 的 MSE 为 0.94960，任务树为 0.00297，打乱捷径终点后为 0.92856 | 另取共同的 3 个种子，任务树上 GBP 每帧传 122 个逻辑标量，线性 MPNN 传 1,098 个 | 选边用了训练标签，线性 MPNN 更准。共享求和任务中，原图反而更好。保留 FoSR、降电阻和直接回归对照。 |
| [Sheaf 机器人与六视图](sheaf_robotics/) | 2,048 对仿真中，力矩残差法成功率 75.44%，8 比特降维树为 75.15% | 每个活跃控制步 96 对 480 比特，1 对 8 轮 | 成功率差的 95% 区间为 −0.64 至 +1.22 个百分点。证据支持节省通信，匹配因子的普通 GBP 可以复现投影。 |
| [采集、编码与中继设计](design/) | 提前给任务提示，REALDISP 和 HuGaDB 归一化 MSE 分别下降 8.96% 和 5.77% | 同样读取两台设备，另计一比特反馈 | 各 9 名受试者。目录包含 14 项支撑研究，涵盖截断消息、数字树、评审面板和早期配对。 |
| [双目标保护配对](safe_pairing/README.zh-CN.md) | 第四轮最优共同系数从 27/16 提至 81/32，自适应策略的平均 MSE 降幅仅 0.2820 × 10⁻⁶ | 每轮两份报告，固定曝光率，考察并行等待 | 2,970 个面板相互重叠。收益来自反馈配对。十二模型迁移对强基线没有普遍优势。 |

Brier 损失和均方误差越低越好。逻辑标量、物理跳数、载荷比特和模型调用次数分别计量。不要把跨硬件计时、同一数据集的不同切分或重叠面板合并成一项胜率。

## 离线核验

在仓库根目录使用 Python 3.11 或更新版本。完整检查需要 NumPy 读取机器人实验数组，其他组仅需标准库。请保留 Python 断言。下列命令不会联网、训练或提交计算作业。

~~~sh
python3 -B experiments/check_mainline.py --files-only
python3 -B experiments/check_mainline.py --track graph_rewiring
python3 -B experiments/check_mainline.py --track safe_pairing
python3 -B experiments/check_mainline.py
~~~

第一条核验文件摘要。中间两条分别核对单组实验。最后一条依次调用八组检查入口。支撑研究检查反馈差值、GBP 诊断记录数、树面板数量、图像结果摘要和重建输入清单。核验范围不包括重新拟合所有历史模型、重新测量耗时或确认外部数据源仍可下载。

## 在计算节点重新运行

每个目录的 README 给出依赖、数据来源、运行顺序和结果字段。先在独立的 Linux 计算目录查看计划，下面三条命令只打印步骤。

~~~sh
python3 -B experiments/short_forms/replay.py --plan /scratch/forms-new
python3 -B experiments/ml_agents/replay.py --plan /scratch/agents-new
python3 -B experiments/safe_pairing/reproduce.py --plan --panels /scratch/panels-new
~~~

第三方原始样本、私有缓存、模型权重、集群凭据和未发表论文没有随代码发布。部分实验需要另外取得指定版本的模拟器、模型权重、历史数据或中间数组。前三项单目标配对研究保留可重跑代码、输入信息和汇总，体量较大的逐次回放表由脚本生成。详见[支撑实验索引](design/README.md)。

此前的[实验台账](audits/archive/data/ledger.csv)、[跨领域对照](relay/DOMAINS.zh-CN.md)和[地图压缩项目](../README.md#sheaf-gbp)仍保留原有入口。
