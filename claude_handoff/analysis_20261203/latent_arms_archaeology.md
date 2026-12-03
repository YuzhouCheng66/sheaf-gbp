# 隐态臂考古与开发者简报（2026-12-03）

范围：只读。读了 `scripts/claude_v342/` 下 L1–L7 的模型、训练、链、测试文件，以及 `claude_handoff/OVERNIGHT_REPORT_20261021.md` 的 D8-82 至 D8-97（约 4075–5135 行）。没有运行任何模型或训练代码，没有用 git，没有 ssh。下文的"文件:行"指本地文件；"报告:行"指 `OVERNIGHT_REPORT_20261021.md`。凡是推断都标了"推断"，凡是没能确定的都列在第 6 节。

---

## 1. 对导师问题的直接回答

问题：那些隐态臂是不是在答案**末尾**（下一个 token 只是 EOS）读发送端隐态，而本应在**第一个答案 token 被产生的位置**（提示最后一个 token，紧跟问题之后）读？

1. **没有任何一个臂定点读过"答案起始位置"（提示最后一个 token，其输出是第一个答案 token）。** 这个位置在 L1 / L1b / L1c（只跑提示）和 L1d / L1e / L1f（提示 + 自答）里只是交叉注意力约 900 个可选键中的一个；从 L1h 起的"对齐读取"把它排除在外。
2. **没有任何一个臂读过 EOS 位置。** 所有发送端前向的输入都不含 EOS（`l1d_model.py:81` 用 `' ' + 文本` 重新分词，`l1d_model.py:141` 的 pieces 是 `(提示, 答案 ids, [])`），所以不存在"EOS 位置的隐态"。
3. **从 L1h 起，所有"答案发送端"读的是答案 token 作为输入的位置**：槽 k 读位置 `a0 + k`（`a0` = 提示长度，k = 0…n−1，n ≤ 8），见 `l1h_model.py:87` 与 `l3_model.py:227`。模型预测第 k 个答案 token 的位置是 `a0 + k − 1`（`l1_model.py:541` 的损失索引）。两者差一位。
   - 槽 0 读的是"第一个生成的答案 token 作为输入"的位置，它的输出预测的是第二个答案 token（答案只有一个 token 时预测 EOS）。
   - 最后一个实槽读的位置，其下一个 token 正是 EOS。所以导师说的"在答案末尾读"对每道题的最后一个实槽成立；对单 token 答案，它是唯一的实槽。VAL 上金标答案（Qwen 分词，带前导空格）18.9 % 是单 token（报告:4586 的 `n_by_slot` = [2000, 1622, …]；这是金标长度，发送端自答的长度分布没有单独报告）。
4. 所以导师的怀疑**方向是对的，字面不完全对**：这些臂读的是"已经把答案写出来之后"的位置（答案 token 的输入位），不是"还没写、正要写第一个 token"的位置；但也不是只读末尾一个位置。"在答案起始位置读信念"这个实验**从未做过**。
5. 层：全部读 `hidden_states[floor(0.6667 × 层数)]`，Qwen3-1.7B 是 28 层里的第 18 层，Llama-3.2-1B 是 16 层里的第 10 层（`l1_model.py:72, 435`）。只有一次改过层：Hu-L9 读第 9 层，EM 与复制率和第 18 层逐数相同（报告:4667）。
6. 对照：唯一两种子都过线的部件——验证器——恰好是在"判决起始位置"读的：末层（`last_hidden_state`）、判决提示最后一个 token（`Verdict:` 的冒号）、经 `lm_head` 取 `logit(' yes') − logit(' no')`（`l6_verifier.py:297-307`，`l7_nagents.py:496-505`）。

---

## 2. 位置的精确定义（后文统一用这套记号）

发送端前向都用 `Agent.assemble(pieces, None, 'right', embeds=False)`，右填充，所以序列从位置 0 开始。

| 记号 | 位置索引 | 含义 |
|---|---|---|
| pos0 | 0 | 第一个真实 token。有 BOS 的模型（Llama）是 BOS。Qwen 上按报告:4656 是 "Documents"（即分词器不加 BOS；本次没有加载分词器核对，见第 6 节）。这是注意力汇位置 |
| 文档区 | `[nb, nb + 文档 token 数)` | `nb` = 有 BOS 时为 1（`l2_model.py:122-126`） |
| 问题区 | 文档之后到 `a0 − 1` | 含 "Question: …\nAnswer:" |
| **起始位** | `a0 − 1` | 提示最后一个 token（"Answer:" 的冒号）。输出 = 第一个答案 token。导师建议读的位置 |
| 答案输入位 k | `a0 + k` | 输入是第 k 个答案 token，输出预测第 k+1 个（最后一个预测 EOS） |
| EOS 位 | — | 发送端前向里不存在 |

`a0` 在只跑提示的前向里等于序列长度（之后没有 token）；在"提示 + 自答"的前向里等于提示长度。

---

## 3. 逐臂事实

基线（VAL EM，种子 342101 / 342202）：无通信 B0 42.35 / 42.65（异构对）；同模型对的就地 none 基线 42.00 / 43.20；一轮文字 T（异构，64 token）58.25 / 56.75；全文档 B4 61.7 / 60.8（报告:4175, 4249, 4613, 4668）。两轮文字 T2（同模型对）54.60 / 56.25（L3）与 55.20 / 56.45（L4）（报告:4759, 4818）。

### 3.1 总表

| 臂（批次） | 发送端前向 | 可读位置与选取方式 | 层 | 消息 | 接收端如何用 | VAL EM | 对无通信 | 对文字 |
|---|---|---|---|---|---|---|---|---|
| S1（L1，异构） | 只跑提示（文档 + 问题），带梯度，LoRA 可训 | 全部有效位置（含 pos0、文档、问题、起始位）；32 个学习查询，单层 4 头交叉注意力 | 18 / 10 | 32 × 256 的 z + 32 × 256 的 λ，fp16；每题双向 65,536 B | Reader（Linear + LN）→ 32 个软 token，放在文档与问题之间的输入嵌入层 | 42.30 / 41.90 | −0.05 / −0.75 | −15.95 / −14.85 |
| S1b（L1b，异构，只跑种子 1） | 同 S1 | 同 S1 | 同 | 同 | 同，软 token 乘固定尺度 s_i；另加答案后的辅助重建段 | 43.95 | +1.60（other 桶 17.7 = B0） | −14.30 |
| Cu（L1c，异构，种子 1） | 只跑提示，LoRA **关闭**，无梯度 | 全部有效位置；32 个查询，2 块（槽自注意力 + 交叉注意力 + MLP） | 18 / 10 | 32 × 256 | Decoder：过接收方词表的 softmax 再对词嵌入取凸组合（软，判据）或 argmax 取真词向量（硬） | 软 30.75；硬 42.25 | −11.60；−0.10 | 软 −27.5 |
| Du（L1d，异构，种子 1） | 提示 + 自己贪心生成的答案（teacher-forced），B0 LoRA 开启，无梯度 | 全部有效位置（含 pos0、起始位、答案输入位）；8 个查询，2 块 | 18 / 10 | 8 × 256 | 8 个硬 token 放进模板 "Hint from the other agent: the answer is ___.\n"，位于文档与问题之间 | 41.75（none 42.20） | −0.45 | −16.5 |
| Eu（L1e，异构，种子 1） | 同 Du | 同 Du，但隐态先过逐位置 LayerNorm，**pos0 被屏蔽** | 18 / 10 | 8 × 256 | 同 Du | 41.55（none 42.20） | −0.65 | −16.7 |
| Fu（L1f，同模型对，种子 1） | 同 Eu | 同 Eu | 18 | 8 × 256 | 同 Du | 41.35（none 42.00） | −0.65 | — |
| Gu / Gs（L1g） | 代码已写，报告里没有结果节，按报告没有跑 | — | — | — | — | — | — | — |
| **Hu**（L1h，同模型对） | 提示 + 自答，B0 LoRA 开启，无梯度 | **定点**：槽 k = 答案输入位 `a0 + k`，k < 答案长度（≤ 8）；其余槽用可学的空槽向量。无查询、无注意力 | 18 | 8 × 256 | 同 Du | 44.85 / 44.70 | +2.85 / +1.50（other +8.79 / +6.69） | — |
| Hs（L2 E3a，种子 1） | 同 Hu | 同 Hu；加 λ 头与 w，GBP 共识 | 18 | 8 × 256 + λ | 同 Du | 45.30 | +3.30（对 Hu +0.45） | — |
| Hu-d32（L2 E3b，种子 1） | 同 Hu | 同 Hu | 18 | 8 × 32 | 同 Du | 42.85 | +0.85 | — |
| Hu-L9（L2 E3c，种子 1） | 同 Hu | 同 Hu | **9** | 8 × 256 | 同 Du | 44.85 | +2.85 | — |
| Hu-hetero（L2 E5） | 同 Hu，异构对 | 同 Hu | 18 / 10 | 8 × 256 | 同 Du | 44.45 / 44.45 | +2.25 / +1.80 | −13.8 / −12.3 |
| R1（L2 E1，同模型对） | 冻结的 Hu 发送端 | 同 Hu | 18 | 8 × 256 | 同 Du，但接收方 `recv` LoRA 在硬提示上训练 | 50.80 / 51.15 | +8.80 / +7.95 | — |
| R1-hetero（L2 E5） | 冻结的 Hu-hetero 发送端 | 同 Hu | 18 / 10 | 8 × 256 | 同 R1 | 47.60 / 48.50 | +5.40 / +5.85 | −10.65 / −8.25 |
| **V1**（L2 E2，同模型对） | 只跑提示（文档 + 问题），B0 LoRA，无梯度 | **定点**：文档区里连续 32 个**文档 token** 的位置。训练用金标支撑句位置；评估用问题区 token 在第 18 层对文档区的注意力求和最大的 32 窗（前 2 个文档位置置零） | 18（读）；注意力选位也用第 18 层 | 32 × 256（16 KB） | 32 个硬 token 放进 "From the other agent's documents: ___\n"；接收方 `recv` LoRA 训练 | 51.80 / 52.30（金标位置上限 55.35 / 57.00） | +9.80 / +9.10 | — |
| V1s（L2 附录 3） | 同 V1 | 同 V1；加 λ 头与 w | 18 | 32 × 256 + λ | 同 V1 | 51.75 / 52.05 | +9.75 / +8.85（对 V1 −0.05 / −0.25） | — |
| V2（L3） | 同 V1 | 同 V1，但评估位置由线性选句头（原始第 18 层隐态 → 1 个 logit）给出 | 18 | 32 × 256 | 同 V1 | 44.20 / 45.40 | +2.2 / +2.2 | — |
| V3（L4） | 同 V1 | 同 V2，选句头前加 LayerNorm | 18 | 32 × 256 | 同 V1 | 43.65 / 45.90 | +1.65 / +2.70 | — |
| S2a / S2b（L3） | 第一轮 = 冻结 V2。第二轮：第一轮提示（文档 + 对方证据 + 问题）+ 自己第一轮答案，`recv` LoRA，无梯度 | **定点**：答案输入位 `a0 + k`（同 Hu），K = 8，带 λ 头 | 18 | 8 × 256 + λ，在 256 维码上做 fuse_direct 共识 | 共识经 Decoder2 → 8 个硬 token 放进 "Consensus answer of both agents: ___.\n"（证据模板之后、问题之前）；S2b 再训 `recv` | S2b 50.55 / 51.30（共识直接解码的答案只有 35–36） | 对 V2 +6.35 / +5.90 | 对 T2 −4.05 / −4.95 |
| S3a / S3b（L4） | 同 S2，第一轮 = 冻结 V3 | 同 S2 | 18 | 8 × 256 → 每槽对数概率，按校准头的标量 λ 加权求和 | 同 S2 | S3a 47.30 / 49.60；S3b 50.75 / 51.55（共识直接解码 33.4 / 34.5） | 对 V3 +7.10 / +5.65 | 对 T2 −4.45 / −4.90 |

数字出处：S1 报告:4147, 4168；S1b 报告:4265-4267；Cu 报告:4342-4343；Du 报告:4405；Eu 报告:4457；Fu 报告:4537；Hu 报告:4583, 4668；L2 各项 报告:4662-4682 与汇总表 4686-4696；L3 报告:4753-4759；L4 报告:4810-4819。

没有跑过的臂：L1 的 U 与 S1L1（代码在，报告:4181 说推迟）；L1b 的 Ub、S1L1b；L1c 的 Cs；L1d 的 Ds；L1e 的 Es；L1f 的 Fs；L1g 全部；Hs 的种子 2；V2d（"直通隐态"，报告:4720 预注册为可选，代码里没有这个臂，`grep V2d` 在 `scripts/claude_v342/l*.py` 无命中）。

### 3.2 逐臂的代码依据

**L1 S1（`l1_model.py`）**
- 前向：`Agent.encode`（515-523）对 `[(p, s, [])]` 即 [BOS?] 文档 | 问题做一次前向，**没有软 token、没有答案**（519），取 `out.hidden_states[self.layer]`（520-521）。这次前向不在 `no_grad` 下（文件头 21-22 行的说明；`Pair.step` 715），所以答案损失经融合回传到发送端的 LoRA。
- 位置：`SenderAdapter.forward`（370-389）把 `h` 直接送进 `k_proj` / `v_proj`（377-378），注意力掩码只排除填充（379-380）。所以 pos0、文档、问题、起始位都可读；32 个固定查询（354）自己学去哪。
- 消息：`K_SLOTS = 32`、`D_E = 256`（66-67）；精度头 `lam_head`（366-368）给 λ；`fuse_direct`（665）融合。
- 接收端：`Reader`（392-403）Linear + LayerNorm → 软 token；`assemble`（494, 506-510）把它们放在 `pre`（文档）之后、`suf`（问题）之前的输入嵌入位置。没有任何中间层注入（全目录 `grep` 无 forward hook、无 `past_key_values`）。
- 训练：底座冻结（414-415）；LoRA r 16、α 32、dropout .05，目标模块 q/k/v/o/gate/up/down（70-71, 419-424），lr 2e-4；适配器、读头、w 可训，lr 1e-3。可训练 33.3 M（报告:4147）。

**L1b S1b（`l1b_model.py`）**：发送端与读取位置完全沿用 L1（`PairB.step` 135 调 `encode_both`）。改动只有 `ReaderB` 的固定尺度（52-61）和答案之后的辅助段损失（`loss_aux` 74-104，`AUX_PROMPT` 35）。

**L1c Cu（`l1c_model.py`）**：`AgentC.encode`（174-185）在 `self.model.disable_adapter()` 与 `no_grad` 下跑提示（177-181），即读的是纯预训练模型的第 L 层。`SenderAdapter2`（79-108）= 2 个 `_Block`（47-76），仍把未归一化的 `h` 送进 `k_proj`（72）。`Decoder`（112-147）：`LN(Wx) · Eᵀ` → softmax @ E（软）或 `E[argmax]`（硬）。损失 = 32 个位置对"对方金标支撑句 token"的交叉熵（`PairC.step` 270-292）；接收方 LLM 在训练中从不前向。

**L1d Du（`l1d_model.py`）**
- `own_answers`（66-85）：B0 模型贪心生成 ≤ 16 token，取首行、去首尾空白，再用 `' ' + t` 重新分词（81）。不含 EOS。
- `PairD.encode_both`（135-147）：pieces = `(B0 提示, 答案 ids, [])`（141）；`AgentD.encode`（87-95）做 teacher-forced 前向，LoRA 开启、`no_grad`。
- 读取：`SenderAdapter2`，K = 8（`K_HINT` 30），全部位置可读，含 pos0。
- 目标：金标答案在接收方分词器下的前 8 个 token，空格填充（`target_ids` 97-100）。**注意目标是金标，而读的是发送方自己的答案**；发送方答错的那一半题被迫学成别的东西（报告:4667 自己指出了这一点）。
- 接收端：`PairD.pieces`（118-127）把 8 槽包进模板；判据用硬渲染（`eval_render` 194-204）。

**L1e Eu（`l1e_model.py`）**：`SenderAdapter3`（31-52）= SenderAdapter2 + `ln_h = LayerNorm(d_model)`（36, 41）+ `m[:, 0] = 0`（42-43）。其余全部继承 L1d。

**L1f Fu（`l1f_model.py`）**：同 L1e，换成两个独立的 Qwen 实例（`PairF` 32-48），B0 的 Qwen LoRA 复制给两个实例（`remap_receiver_state` 51-59）。

**L1g（`l1g_model.py`、`l1g_pretrain.py`）**：预训练样本的发送端输入是 "[BOS?] Documents:\n段落（截到 256 token）\nAnswer:" + `' ' + 片段`（`l1g_pretrain.py:95-99`），仍用 SenderAdapter3。报告里 D8-90 只有预注册（4502-4531），没有结果节；租约 19 给了 L1h，租约 20 给了 L2 的 R1。

**L1h Hu / Hs（`l1h_model.py`）**
- `AgentH.answer_positions`（80-88）：`pos[b, :n] = A['start'][b] + len(p) + torch.arange(n)`（87），`p` 是整段 B0 提示，`n = min(答案长度, K)`；其余为 −1。
- `AlignedSender.forward`（53-69）：`g = hf[arange(B)[:, None], idx]`（60），`x = ln_in(proj(g))`（61），空槽换成 `self.empty`（62-63），再过 `ln_out`。没有查询，没有注意力。LayerNorm 在投影之后（256 维上），所以不受注意力汇影响；pos0 从不被读。
- 可训练 2.12 M（两侧 AlignedSender + 解码器；报告:4572）。

**L2（`l2_model.py`、`l2_train.py`）**
- `AgentL2`（65-239）：两套 LoRA，`default` = 冻结 B0（发送端角色），`recv` = 从 B0 复制、可训练（`enable_recv` 80-103，`use` 134-144）。
- 答案模式：`encode`（190-196）默认位置 = `answer_positions`，与 L1h 相同。
- 证据模式（V1 等）：`doc_pieces`（285-294）给 `(pre = [BOS] 文档, suf = 问题, [])`，只跑提示；`encode_both`（397-411）在 `span_positions` 给出的位置上做对齐读取。位置都落在文档区：
  - `span_oracle`：金标支撑句 token 在提示里的位置（`locate` 296-320）。
  - `span_attn`：`attn_positions`（209-239）取 `out.attentions[layer]`，查询行是 `qlo … last`（225-232），即从问题区第一个 token 到提示最后一个 token（**含起始位的注意力行**），对头与查询位置取平均，文档区前 `SINK_SKIP = 2` 个位置置零（44, 233），取求和最大的 32 窗（`best_window` 198-207）。
  - `span_sel`：选句头 `Linear(d_model, 1)`（V2）或 `LayerNorm → Linear`（V3）（`enable_selector` 105-113）在第 18 层隐态上打分。
- 证据模式的训练目标是**发送方所读位置上的 token 本身**（`targets` 413-428），即把文档 token 逐个复制过信道；复制率 ≥ 0.96（报告:4663, 4689）。
- 第二阶段 `step_recv`（487-503）：接收方在对方硬渲染提示上的答案交叉熵，发送端 `no_grad`。
- 步数：`STAGE1_STEPS` / `STAGE2_STEPS`（`l2_train.py:35-36`）；判据模式 `crit_mode`（316）。
- Hs、Hu-d32、Hu-L9 用 `l1h_train.py` 跑（`chain_day17_L2.sh:135-137`，参数 `--arm Hs`、`--d-e 32`、`--layer-frac 0.34`）。

**L3 / L4（`l3_model.py`、`l3_train.py`）**
- `PairL3.beliefs`（213-231）：pieces = `(第一轮提示 pre + suf, 自己第一轮答案 ids, [])`（220），`hidden_with(ag, pcs, 'recv')`（74-80, 221）取第 `ag.layer` 层；位置 `A['start'][b] + len(p) + arange(n)`（227）——与 L1h 相同的答案输入位，K = 8（`K_ANS` 38）。
- 共识：`code` 模式在 256 维码上 `fuse_direct`（233-235）；`logprob` 模式（`fused` 254-270）每方 `log_softmax(dec2(z))`，按 `lam_head` 的标量 λ 加权平均。
- 接收端：`pieces_r2`（328-335）+ `soft2`（317-326）给硬 token。
- 训练：第三阶段只训 `ans_senders`、`dec2`、`lam_head`、`w2`（`trainable_sets` 426-440）；第四阶段只训 `recv` LoRA。`STAGE3_STEPS = 1500`、`STAGE4_STEPS = 1000`（`l3_train.py:29-30`）。
- 另：`answer_logprob`（83-101）在 `start + k − 1`（96）读末层 logits，算答案 token 的平均概率 p。这是**起始位对齐**的，但只压成一个标量，用作 T2 的置信度和 S3 的 λ 特征，不是隐态消息。

### 3.3 "答案发送端"能看哪些位置，注意力实际去了哪里

"答案发送端读自答隐态"有两种实现：

1. **交叉注意力版（L1d Du、L1e Eu、L1f Fu）**：可看"B0 提示 + 自答"的全部位置。L1d 含 pos0；L1e / L1f 屏蔽 pos0。起始位 `a0 − 1` 与全部答案输入位都在可选范围内。
2. **对齐读取版（L1h 起）**：只看答案输入位 `a0 … a0 + n − 1`。起始位不在其中。

注意力诊断（`diag_adapter_attn.py`，只对 L1d 与 L1e 的检查点做过，各 16 道 VAL 题）：

| 检查点 | 侧 | pos0 质量 | 末尾 6 位质量 | 熵（均匀 ≈ 6.56 nat） | z 的样本间相对离散度 | 出处 |
|---|---|---|---|---|---|---|
| L1d Du s1 | Qwen，两块 | 0.562 / 0.812 | 0.000 | 0.00 | 0.027（消息对所有题几乎相同） | 报告:4414 |
| L1d Du s1 | Llama | 块 0：0.531 | 块 1：0.586 | 0.42 | 0.55 | 报告:4414 |
| L1d 全新初始化 | Qwen | 0.375 / 0.696 | — | 2.67 / 1.34 | — | 报告:4414 |
| L1e 400 步 | Qwen 块 1 | 0（屏蔽） | 0.277 | 0.15 | 0.473 | 报告:4449 |
| L1e 400 步 | Llama 块 0 | 0 | 0.190 | 1.33 | 0.155 | 报告:4449 |
| L1e 终点 | Qwen 块 1 / Llama 块 0 | 0 | 0.219 / 0.253 | 0.03–0.08 | 0.674 / 0.572 | 报告:4463 |

隐态范数（报告:4413）：Qwen 第 18 层 pos0 的范数 16,760，中位位置 385（43.6 倍），维度 1793 与 1999 的值为 14,208 与 8,832；Llama 第 10 层 792 对 7.3（109 倍）。

读这张表要注意三点：
- **"末尾 6 位"不等于"答案 token"。** 代码量的是序列最后 `--tail`（默认 6）个位置的质量（`diag_adapter_attn.py:63, 105`）。答案短于 6 个 token 时，这 6 个位置里包含问题结尾、"Answer"、冒号（即起始位）。报告把这一栏写成"对末尾答案 token 的质量"（4412, 4414, 4463），代码分不出答案 token 与起始位。
- **修好之后，落在末尾 6 位的也只有约四分之一。** L1e 终点熵 0.03–0.08 nat，说明每个（头，槽）几乎只看一个位置；末尾质量 0.22 / 0.25 说明约四分之一的（头，槽）锁在末尾 6 位，其余四分之三锁在别处的单个位置。别处是哪里，报告没有写。
- 汇的塌缩只在 L1d（检查点与初始化）和 L1e 上直接量过。L1 / L1b / L1c 的"Qwen 侧消息是常量"是报告根据相同的适配器结构与旁证（L1b 换消息损失不变，报告:4285）作的推断（报告:4415），不是直接测量。

对齐读取版没有注意力，位置是写死的；诊断是逐槽复制率（报告:4586）：对发送方自答 [0.901, 0.713, 0.642, 0.638, 0.658, 0.602, 0.626, 0.673]，对金标 [0.525, 0.393, 0.329, …]。

### 3.4 这个通道实际传的是什么（推断，供导师判断）

- 槽 k 读位置 `a0 + k`，训练目标是金标答案的第 k 个 token。发送方答对时，目标 token 就是该位置的**输入 token 本身**。也就是说，学到的映射主要是"从残差流里读出当前输入 token 是哪个"，不是"读出模型对答案的信念"。
- 旁证一：读第 9 层与读第 18 层，EM 与逐槽复制率逐数相同（报告:4667）。信念在各层应当不同，输入 token 的身份在各层都在。
- 旁证二：证据模式（V1）用同一个 AlignedSender 复制文档 token，复制率 ≥ 0.96；报告自己的结论是"对齐之后，隐态码就是可靠的 token 码"（4663）。D8-97 据此把线上载体改成 token id（报告:5093）。
- 所以"在答案起始位置读一个尚未落笔的信念"与已做过的所有臂在性质上不同，现有负结果不能直接套用到它上面。这一条是推断：没有做过"同一位置上，当前 token 与下一个 token 各自的线性可解码度"的探针。

### 3.5 起始位信息以标量形式用过的地方

这些都读末层、经 `lm_head`，是标量读数，不是隐态消息：
- `first_token_entropy`：第一个答案 token 分布的熵（`l1_model.py:549-550, 574-577`），L1 里只作读数。
- 平均 token 概率 p：`l3_model.answer_logprob`（83-101）、`l5_belief.score_candidates`（243-263）、`l7_nagents.mean_token_prob`（518-534），位置都是 `a0 + j − 1`。p 对第一轮对错的 AUROC 0.72–0.74（报告:4756, 4814）。T2 的"置信度"、select_p、S3 的 λ 特征都是它。
- 验证器分数 s：见下一节。

---

## 4. 验证器在哪里读（对照）

- 输入：`verify_pieces`（`l6_verifier.py:292-294`；`l7_nagents.py:492-493`）= `(第一轮提示, [], ' ' + 候选 的 ids + 判决提示 ids)`。判决提示 `VERIFY_CUE = '\nIs the answer above correct? Reply yes or no.\nVerdict:'`（两文件均为第 41 行），15 个 token（报告:4953）。
- 读取：`verify_logits`（`l6_verifier.py:297-307`；`l7_nagents.py:496-505`）取 `self.decoder(...).last_hidden_state`（末层，已过最终归一化），位置 `A['ans_start'][b] + len(a) − 1`，即序列最后一个真实 token = `Verdict:` 的冒号 = 判决的起始位。再过 `lm_head`，`s = logit(' yes') − logit(' no')`（Qwen 上是单 token 9834 / 902，报告:4953）。
- 训练：LoRA `verify`（从 `recv` 复制初始化）用 BCE 训练；其余全部冻结。没有新增参数头。
- 共识：`S(c) = Σ_i s_i(c)`，argmax（`l7_nagents.judge` 157-158）。
- 结果（D8-96，同模型对，N = 2，VAL）：ver_sum 57.0 / 60.1，对 select_p 53.0 / 57.3（+4.0 / +2.8），对 T2 55.20 / 56.45，对一轮文字 58.25 / 56.75；AUROC（全部候选）0.865–0.871（报告:4969-4994）。
- D8-97（N = 4 与 N = 2）：报告里只有预注册与发射附录（5023-5135），**没有结果节**。协调者备忘里记的数字是 N = 4：B 58.2 / 58.5 对 T 52.4 / 51.4；N = 2：B 57.8 / 58.0 对 T 60.15 / 59.2。本次没有对照 `summary.json` 核对。

---

## 5. 代码与报告不一致之处

1. **注意力诊断的"答案 token 质量"**：代码量的是末尾 6 个位置（`diag_adapter_attn.py:63, 105`），含起始位与问题结尾；报告称之为答案 token 的质量（4412, 4414, 4463）。见 3.3。
2. **"信念集中在 Answer: 之后的位置"**（报告:4350）：按代码，模型预测第一个答案 token 的位置是 "Answer:" 的冒号本身（`a0 − 1`，`l1_model.py:541`），不是其后。L1h 的预注册写的是 "Answer: 之后第 k 个答案 token 位置"（报告:4546, 4557），代码与之一致（`l1h_model.py:87`）。即报告与代码一致地选了答案输入位；不一致的是"信念在那里"这个说法与模型实际的预测位置。
3. **V1 的注意力选位规则**：预注册正文写"最后一个 token 的注意力 argmax，向前 8 个 token 起取 32 个"（报告:4617）；代码是"问题区全部 token（含最后一个）的平均注意力，文档区前 2 位置零，取求和最大的 32 窗"（`l2_model.py:209-239`）。报告附记 1（4657）记录了这次修改，所以是有记录的偏离，不是遗漏。
4. **D8-97 预注册的训练预算**：正文写 recv "2,000 步 × 2 例"、验证器 "batch 2"（报告:5054）；链里是 2,500 步 × batch 4 或 8、验证器每步 16 行（`chain_day22_L7.sh:73-77`）。附录 1 的"实现层面的决定"（报告:5113）记录了。
5. **`l7_nagents.py:390, 394, 398` 的行尾注释**写的提示格式（"Context:\n…"、"Facts my partner needs:"）是 `_FallbackData` 的；正式运行用 `l1_data.py`，格式是 "Documents:\nTitle: …" 与 "Write the sentences from the documents that help answer the question:"（`l1_data.py:175-209`）。只是注释与实际不符。
6. **`assemble` 的签名**：任务描述里写的是 `assemble(pieces, slots, side)`，实际是 `assemble(self, pieces, soft=None, side='right', embeds=True)`（`l1_model.py:482`），返回的字典里**没有 `labels` 键**（见 7.1）。

---

## 6. 没能确定的事

1. 交叉注意力版答案发送端的注意力在末尾 6 位内部落在起始位还是答案 token 上；末尾 6 位之外的约四分之三落在哪里。诊断 JSON 里存了每块每题的 `top_position_per_example` 与 `lens`（`diag_adapter_attn.py:107-112`），文件在 uk-linux 的 `runs/diag_adapter_attn/`、`runs/diag_adapter_attn_l1e_final/`，本地没有副本。读这几个文件即可定论，不需要 GPU。
2. Qwen3-1.7B 分词器的 `bos_token_id` 是否为 None。依据是报告:4656（"argmax 全落在第 0 个 token（'Documents'）"）；本次没有加载分词器核对。`l7_nagents` 的日志会打印 `bos`（1083）。
3. L1g 是否在 uk-linux 上跑过。报告没有 D8-90 的结果节，租约 19、20 另有用途；本次没有查 `runs/l1g/`。
4. 发送端自答的 token 长度分布。报告的 `n_by_slot` 数的是金标答案长度（`l1h_model.py:182-184`）。
5. D8-97 的结果数字（见第 4 节末）。
6. 3.4 节的推断（对齐读取读到的主要是输入 token 身份）没有直接的探针支持。
7. L1 / L1b / L1c 的汇塌缩是推断（见 3.3 末）。

---

## 7. 开发者简报：按现有风格写新实验代码

### 7.1 `l1_model.py`

**常量（66-86）**：`K_SLOTS = 32`、`D_E = 256`、`N_HEADS = 4`、`LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05`、`LORA_TARGETS`（7 个线性层名）、`LAYER_FRAC = 0.6667`、`ANSWER_MAX_NEW = 16`、`EDGES = [(0, 1)]`、`N_AGENTS = 2`、`MODELS`（`'hetero'`: Qwen3-1.7B + Llama-3.2-1B-Instruct；`'same'`: Qwen3-1.7B × 2）、`TINY_NAMES = ('tiny-a', 'tiny-b')`。

**工具（90-190）**：`utc()`、`file_sha256(path)`、`scripts_sha(names)`、`jload(path)`、`jdump(obj, path)`（先写 `.tmp` 再 `os.replace`，张量经 `tolist`）、`seed_all(seed)`、`sync(device)`、`chunks(seq, n)`、`epoch_order(n, seed, epoch=0)`、`batch_stream(examples, batch, seed)`（无限生成器，每轮重洗）、`pearson`、`softplus_inv`、`class Log(path)`（同时写 stdout 与文件，带 UTC 时间戳）、`class Deadline(RuntimeError)`、`check_deadline(deadline, where)`。

**数据接口（193-340）**
- `DATA = l1_data`（可导入时），否则 `_FallbackData`；`DATA_IS_FALLBACK`（263-264）。正式运行拒绝回退数据，除非 `--tiny` 或 `--allow-fallback-data`。
- `DATA` 上用到的函数：`read_jsonl`、`latent_prompt(ex, i) -> (prefix, suffix)`、`no_comm_prompt(ex, i)`、`full_prompt(ex)`、`text_sender_prompt(ex, i)`、`text_sender_target(ex, i)`、`text_receiver_prompt(ex, i, message)`、`answer_target(ex)`（= `' ' + ex['answer']`）、`normalize_answer`、`exact_match(pred, gold)`、`f1_score(pred, gold)`。
- `prompt_parts(ex, agent, mode, message=None) -> (prefix 文本, suffix 文本)`（267-280），mode ∈ `'latent' | 'B0' | 'B4' | 'sender' | 'receiver'`。只有 `'latent'` 的 suffix 非空（问题）。
- `shrink_paragraphs(agent, ex, agent_idx, mode, over)`（287-307）：把该分片（B4 是全部 10 段）每段按比例截短，共去掉约 `over` 个 token；每段合成一个句子。返回新的 `ex`。
- `make_pieces(agent, ex, agent_idx, mode, max_ctx=None, target='answer', message=None) -> ((pre, suf, ans), 截断码)`（310-340）。截断码 0 = 未截，1 = 按段收缩，2 = 收缩后仍超长、硬切 prefix 尾部。

**pieces 三元组 `(pre, suf, ans)`**：三个 token id 列表。
- `pre`：前缀，有 BOS 时以 BOS 开头（338）。
- `suf`：后缀。隐态臂里是问题；多数其他用法里是空列表。
- `ans`：目标 token + EOS（339）；不需要答案时为 `[]`。
- 软 token 插在 `pre` 与 `suf` 之间。

**数据行 schema（`l1_data.shard_example`，79-108）**：`id, question, answer, type, level, all_paragraphs [[title, [句子…]]…], shards [2 个分片], gold_title [2], answer_owner (0 / 1 / None), sup [每分片的金标支撑句列表]`。L7 的行另有 `gold_shards [2], n_agents, shard_sizes`（`l7_data.reshard_row` 55-96）。

**`class Agent(nn.Module)`（406-580）**
- 构造（409-411）：`Agent(model, tokenizer, name, *, lora=True, comm=True, k=K_SLOTS, d_e=D_E, n_heads=N_HEADS, fixed_lam=False, layer_frac=LAYER_FRAC, grad_ckpt=True, lora_r=…, lora_alpha=…, lora_dropout=…, lora_targets=…)`。
  - 底座全部 `requires_grad_(False)`（414-415）；`grad_ckpt` 时开梯度检查点（`use_reentrant=False`，416-417）；`model.config.use_cache = False`（418）。
  - LoRA（419-424）：`peft.LoraConfig(r, lora_alpha, lora_dropout, target_modules, bias='none', task_type=CAUSAL_LM)`，`self.model = get_peft_model(model, cfg)`，`self.lm = self.model.base_model.model`。适配器名是 PEFT 默认的 `'default'`。
  - 属性：`self.decoder`（不含 LM 头的主干，429）、`self.lm_head`（430）、`self.embed`（431）、`self.n_layers`、`self.d_model`、`self.layer = floor(layer_frac × n_layers)`（435）、`self.k`、`self.d_e`、`self.comm`、`self.adapter` / `self.reader`（`comm=False` 时为 None）、`self.bos`（可能为 None）、`self.eos`、`self.pad`（无 pad 时用 eos，443-447）、`self.tok`、`self.name`。
- 类方法：`from_pretrained_objects(model, tokenizer, name, **kw)`（453-454）；`from_pretrained(name, device, hf_cache=None, **kw)`（457-463；CUDA 上 bf16，`attn_implementation='sdpa'`）。
- `device`、`dtype` 属性（465-471）；`ids(text) -> list[int]`（473-476，`add_special_tokens=False`，空串返回 `[]`）；`trainable_names()`。
- `assemble(pieces, soft=None, side='right', embeds=True) -> dict`（482-512）
  - 每行序列 = `pre + [pad] × k + suf + ans`，`k = soft.shape[1]`（无软 token 时为 0）。
  - `side='right'`：从位置 0 起，右侧填充（训练、读隐态）。`side='left'`：左侧填充（生成）。
  - 返回键：`ids (B, T)`、`mask (B, T)`、`start`（每行第一个真实 token 的位置）、`ans_start`（= `start + len(pre) + k + len(suf)`）、`k`、`lens`，以及 `embeds=True` 时的 `embeds (B, T, d_model)`。**没有 `labels`**；损失函数自己从 `pieces` 里取目标。
  - 软 token 的拼接（506-510）：先 `emb = self.embed(ids)`，再用 `index_put` 造一张与 `emb` 同形的张量，把 `soft` 放在 `[start + len(pre), start + len(pre) + k)`，用 `torch.where(sel, full, emb)` 替换。`soft` 的形状必须是 `(B, k, d_model)`，会被转成 `emb.dtype`。
- `encode(pieces) -> (z, lam)`（515-523）：L1 的第 1 次前向。
- `loss(pieces, soft=None) -> (loss, dict(per_example, first_token_entropy, n_tokens))`（526-551）：右填充；`self.decoder(inputs_embeds=…).last_hidden_state`；只在答案位置过 `lm_head`（省显存）；预测答案第 j 个 token 的位置是 `ans_start + j − 1`（541）。训练模式下若 `emb` 不带梯度会 `emb.requires_grad_(True)`（531-532），否则梯度检查点下 LoRA 收不到梯度。
- `generate(pieces, soft=None, max_new_tokens=16, want_logits=False, first_line=True) -> (texts, dict(ids, steps, first_token_entropy, new_tokens))`（554-580）：贪心，左填充，`self.model.generate(inputs_embeds=…, use_cache=True)`；只返回新 token；按 EOS 截断；`first_line` 时取首行并去空白。

**`SenderAdapter`（344-389）、`Reader`（392-403）**：见 3.2。两者都在 `autocast(enabled=False)` 下以 float32 运行。

**`class Pair(nn.Module)`（583-724）**：`Pair(agents, pair, arm, max_ctx=None)`；`agent(i)`、`w`、`pieces(batch, i, mode, target='answer', messages=None)`、`encode_both(batch)`、`soft_from_train`、`soft_from_eval`、`step(batch, arm=None, train=True, drop=None) -> (loss, info)`。两方写死（`N_AGENTS = 2`）。

**tiny 模式（736-797）**
- `tiny_vocab(examples, cap=200)`：从例子的问题、答案、标题、句子里取最常见的 200 个小写词，再加模板词。
- `tiny_model_and_tokenizer(words, hidden, seed, bos=True, layers=2, heads=2, inter=64)`：随机初始化的 `LlamaForCausalLM` + WordLevel 分词器（小写、按空白切），特殊符号 `[PAD] [BOS] [EOS] [UNK]`。
- `tiny_models(examples, seed) -> {'tiny-a': (model, tok), 'tiny-b': (model, tok)}`：tiny-a 隐藏维 32、有 BOS；tiny-b 隐藏维 48、**没有 BOS**（专门覆盖 Qwen 那种情况）。2 层时 `layer = 1`。
- `build_pair(arm, pair, device, model=None, hf_cache=None, tiny=None, lora=True, grad_ckpt=True, max_ctx=None, **agent_kw)`。

**优化与检查点（801-892）**：`param_groups(module, lr_lora, lr_adapter)`（名字含 `lora_` 的进 LoRA 组）、`build_optimizer(module, lr_lora, lr_adapter, steps, warmup, weight_decay) -> (opt, sched, counts)`（AdamW，线性预热 + 余弦）、`count_params`、`trainable_state(module)`、`load_trainable_state(module, state, strict=True)`、`train_steps(module, step_fn, stream, steps, lr_lora, lr_adapter, warmup, clip, device, log, log_every=50, deadline=None, label='train', weight_decay=0.0, extra_log=None)`（CUDA 上 bf16 autocast；每步检查截止时间）。

**评估（902-1058）**：`summarise(recs)`、`_record(ex, i, model, pred, steps, ent, rel)`、`eval_plain`、`eval_latent`、`absence_curve`。

### 7.2 以往怎样取某一层的隐态，怎样处理注意力汇

- **取隐态**：一律是单独的一次无 KV 缓存前向，`self.decoder(input_ids=A['ids'], attention_mask=A['mask'], output_hidden_states=True, use_cache=False)`，然后 `out.hidden_states[self.layer]`（`l1_model.py:520-521`；`l1c_model.py:180-181`；`l1d_model.py:91-92`；`l1h_model.py:93-94`；`l2_model.py:186-187`；`l3_model.py:79-80`）。`hidden_states[0]` 是嵌入，`hidden_states[L]` 是第 L 个块的输出，未过最终归一化。没有用过 forward hook，也没有在生成过程中取隐态。
- **取注意力**：`output_attentions=True`，`out.attentions[layer]`（`l2_model.py:221-222`；`l7_nagents.py:301-302`）。每层都留着，所以按 `ATTN_SUB_BATCH = 4` 分小批。注意 `attentions[18]` 是下标 18 的块（第 19 个）的注意力，而 `hidden_states[18]` 是第 18 个块的输出。
- **定点索引**：右填充下 `start = 0`。提示最后一个 token（起始位）在只跑提示的前向里是 `A['start'][b] + A['lens'][b] − 1`；在 pieces 为 `(提示 p, 答案 ids, [])` 的前向里是 `A['start'][b] + len(p) − 1`。答案第 k 个 token 的输入位是 `A['start'][b] + len(p) + k`（`l1h_model.py:87`）。批量取用 `h[torch.arange(B)[:, None], idx]`（`l1h_model.py:60`）。现有代码里没有任何一处取过起始位的隐态。
- **注意力汇**：
  - 问题：pos0 的隐态范数是中位位置的 40–110 倍。原始隐态直接进键 / 值投影或线性头都会被它主导。
  - 交叉注意力：`SenderAdapter3` 先过 `LayerNorm(d_model)` 再投影，并把 pos0 从掩码里去掉（`l1e_model.py:36-43`）。
  - 定点读取：`AlignedSender` 先 `Linear` 再 `LayerNorm(d_e)`（`l1h_model.py:61`），且从不读 pos0。
  - 线性头：V2 的选句头直接接原始隐态，V3 前面加了 `LayerNorm`（`l2_model.py:105-113`）；两者都没学起来（overlap 0.36 / 0.34–0.36），所以 LN 不是那里的瓶颈（报告:4800）。
  - 注意力选位：把文档区前 `SINK_SKIP = 2` 个位置的注意力置零（`l2_model.py:44, 233`；`l7_nagents.py:39, 313`）。
- **适配器切换的坑**：PEFT 的 `set_adapter()` 和 `disable_adapter()` 退出时都会把 LoRA 的 `requires_grad` 置回 True。现有代码每次切换后重新冻结（`l1c_model.py:168-172, 182-183`；`l2_model.py:134-144`；`l7_nagents.py:269-277`）。

### 7.3 `l7_nagents.py`

一份底座模型，N 个 agent 共用同一组 LoRA；agent 只是分片下标 `ex['shards'][i]`。

**常量（33-50）**：`JOBS = ('tsend', 'trecv', 'recv', 'gen', 'ver')`、`ROLE_OF`、`BUDGET = 64`、`K_EV = 32`、`SINK_SKIP = 2`、`ATTN_SUB_BATCH = 4`、`VERIFY_CUE`、`YES, NO = ' yes', ' no'`、`SPAN_PRE = "From agent {j}'s documents:"`、`SPAN_POST = '\n'`、`MSG_LINE = 'Agent {j} says:{m}\n'`、`PRIOR_PRE = 'Question: {q}\nAnswer:'`、`STAGE2_EXAMPLES = 5000`、`SCRIPTS`、`TINY_WORDS`（tiny 词表必须含模板里的词）。

**纯函数（53-234，CPU 可测）**：`norm`、`em`、`union(cands)`（按归一化字串去重、保序）、`auroc`、`sigmoid`、`argmax_first`（平手取前者）、`majority(tops)`、`informed_of(ex)`（持金标段的 agent）、`owner_label(ex)`、`pick_pairs(row, n_agents, rng)`（每行 2 条训练序列，有正有负时一正一负）、`judge(ex, cands, C, S, S0, p, own_cands, C_own, S_own)`、`aggregate(rows, N)`、`belief_bytes(N, k_ev, cands, C)`。

**`class AgentN(M.Agent)`（238-323）**
- 构造强制 `comm=False`、要求 LoRA；`self.roles = {'default': [...]}`；`self.active`。
- `add_role(name, init_from=None) -> 复制的张量数`（247-267）：`self.model.add_adapter(name, peft_config['default'])`；`init_from` 为 None 时是 PEFT 初始化（`lora_B = 0`，等于底座），否则逐张量复制另一个角色。
- `use(name, train=False)`（269-277）：`set_adapter(name)`，然后把所有角色的参数设为"只有当前角色且 `train=True` 时可求导"。
- `role_state(name) -> {参数名: 张量}`（279-280）；`load_role_state(name, state) -> 张量数`（282-288），缺张量即报错。
- `attn_positions(pieces, doc_lens, layer, k) -> (B, k) 位置，−1 = 无`（290-323）：与 `l2_model.AgentL2.attn_positions` 同逻辑，用 `default`（B0）适配器。
- 角色：`default`（冻结的 B0）、`tsend` / `trecv`（文字臂，全新 LoRA）、`recv`（第一轮读者，从 `default` 复制）、`verify`（从 `recv` 复制）。

**装载（326-360）**
- `load_b0(ag, path) -> dict`：读 `runs/l1/B0-hetero-s<seed>/trainable.pt` 里 `agents.0.*` 的 LoRA 张量，装进 `default`。
- `build_agent(args, tiny, device) -> (ag, b0)`：tiny 时用 `tiny[TINY_NAMES[0]]`；否则加载 `MODELS['same'][0]`。校验 `--b0-from` 的 arm 与 seed。
- `load_role_ckpt(ag, path, role, job, seed, n_agents) -> dict`：校验检查点的 `job / role / seed / n_agents` 后 `add_role` + `load_role_state`。

**提示与 pieces（364-488）**
- `fit_pieces(ag, ex, i, build, max_ctx, target=None) -> ((pre 带 BOS, suf, ans), 截断码)`：`build(ex) -> (prefix 文本, suffix 文本)`；超长时最多 4 次 `shrink_paragraphs`，仍超长则硬切。`ans = ids(target) + [eos]` 或 `[]`。
- `doc_parts(ex, i)` = `prompt_parts(ex, i, 'latent')`；`sender_parts` = `'sender'`；`own_parts` = `'B0'`；`receiver_parts(ex, i, msgs)`：文档 + 逐条 "Agent j says: …" + 问题。
- `class Prompter(ag, n_agents, max_ctx, k_ev, sel_layer, trunc=None)`（408-488）
  - `doc_ctx = max_ctx − (N − 1) × (k_ev + 12)`：给 N − 1 个窗口及其提示语留位置（413）。
  - `pieces(batch, i, kind, target=None, msgs=None)`：`kind` ∈ `'own' | 'sender' | 'treceiver'`；`target` ∈ `'answer' | 'sender' | None`。
  - `windows(batch, i, tag='') -> [每例的 token id 列表]`：agent i 自己文档里注意力选出的 `k_ev` 个 token；按 `(tag, i, 例 id)` 缓存。
  - `all_windows(batch, tag='') -> [agent][b]`。
  - `span_prompt(batch, i, wins, target=None) -> pieces`：`pre = [BOS] 自己的文档 + 对每个 j ≠ i: ids(SPAN_PRE) + 窗口 j + ids(SPAN_POST)`，`suf = 问题`。这是第一轮提示。
  - `prior_prompt(ex) -> ids`：无文档、只有问题的提示（先验 s_0 用）。

**模型调用（491-541）**
- `verify_pieces(ag, prompt, cand, cue)`、`verify_logits(ag, pieces, yn, train=False) -> (B,)`、`score_verify(ag, prompts, cands, cue, yn, batch_size=32) -> list[float]`：见第 4 节。调用前要自己 `ag.use('verify')`。
- `mean_token_prob(ag, prompts, cand_ids, batch_size=16) -> list[float]`：teacher-forced 的平均 token 概率（不含 EOS；空候选时取 EOS 的概率）。
- `greedy(ag, pieces, role, max_new, want_logits=False) -> (texts, g)`：先 `ag.use(role)`。
- `gen_messages(ag, P, examples, budget, batch, deadline, log, label) -> dict(texts [N][n], token_ids, n_tokens, seconds_per_example, n, budget)`；`gold_message(ag, ex, j, budget)`。

**`train_loop(ag, role, step_fn, stream, steps, args, device, log, label, deadline=None, soft_stop=None, lr=None) -> dict`（573-616）**
- `ag.use(role, train=True)`；`M.build_optimizer`；断言只有 LoRA 参数可训（579-580）。
- 每步先 `check_deadline`（硬截止，抛 `Deadline`），再看 `soft_stop`（到时 `break`，记 `stopped`）。
- 返回 `steps_done, steps_planned, seconds, step_time_s, loss_first100, loss_last100, history, stopped, param_counts, complete`。

**五个作业**（每个接收上下文字典 `C`，键：`args, ag, P, log, N, train, val, fresh, device, deadline, soft_stop`）

| 作业 | 需要 | 做什么 | 写出的文件 | 返回进 summary 的键 |
|---|---|---|---|---|
| `job_tsend`（625-651） | — | 训练 `tsend`（目标 = 自己分片的金标支撑句，没有则 " (none)"）；为 VAL、fresh、阶段 2 子集生成 ≤ `--budget` token 的消息 | `trainable.pt`；`messages.json`（`job, n_agents, seed, budget, subset{idx, example_ids}, messages{val, fresh, subset}, stats`） | `train, train_complete, messages, val{sender_s_per_example, message_f1_vs_gold, chars_mean_per_message}, timings` |
| `job_trecv`（691-739） | `--tsend-from` | 训练 `trecv`：阶段 1 金标消息，阶段 2 生成的消息；`eval_text` 评估 | `trainable.pt`；`preds_val.json` / `preds_fresh.json`（每例 `id, gold, owner, tops, em_agent, vote, either, informed_either, msg_chars`） | `train{stage1, stage2}, train_complete, tsend_from, val, fresh, channel, timings` |
| `job_recv`（770-788） | — | `recv` 从 `default` 复制，训练读 N − 1 个窗口作答；`round1_answers` 在 VAL 上评估 | `trainable.pt` | `train, train_complete, val{n, em_agent, either_correct, em, timing}, timings` |
| `job_gen`（791-823） | `--recv-from` | 对每个训练行生成窗口与各方贪心答案。内部自己接住 `Deadline`：写出已完成的行，`complete=False` | `cands_train.json`（`job, n_agents, seed, n, complete, k_ev, sel_layer, recv_from, rows`；每行 `id, gold, owner, gold_shards, cands, union, wins`） | `(dict(n_rows, gen{…}, recv_from, timings), complete)` |
| `job_ver`（966-1003） | `--recv-from --cands-from` | `verify` 从 `recv` 复制；`train_verifier`（826-869，BCE）；`eval_belief` 在 VAL、fresh 上评估 | `trainable.pt`；`preds_val.json` / `preds_fresh.json` | `train, train_complete, steps, steps_planned, recv_from, cands, val, fresh, channel, timings` |

`trainable.pt` 的顶层键：`job, role, n_agents, seed, state, config`，外加各作业自己的（`train`、`tsend_from`、`recv_from`、`cands`）。`state` 只含该角色的 LoRA 张量。

**`round1_answers(C, examples, tag, deadline=None, log=None, label='') -> (wins, cands, cids, timing)`（742-767）**：`wins[id] = [N 个窗口 id 列表]`，`cands[id] = [[答案串] × N]`，`cids[id] = [答案 ids × N]`，`timing = {windows_s_per_example, gen_s_per_example}`。

**`eval_belief(C, examples, cue, yn, label) -> (out, records)`（872-963）**。顺序：第一轮答案 → 验证分 `S[i][b][ci]`（`verify`，各方自己的第一轮提示）→ 先验 `S0[b][ci]`（`verify`，无文档提示）→ `p[i][b]`（`recv`）→ 无证据臂（`default` 贪心答案 + `verify` 在自己文档提示下打分）→ `judge`。

`--keep-preds` 时 `preds_val.json` 是 `records` 列表，每例的键（950-953）：

| 键 | 内容 |
|---|---|
| `id` | 例 id |
| `gold` | 金标答案 |
| `owner` | `'agent<i>'` 或 `'none'` |
| `informed` | 持金标段的 agent 下标列表 |
| `cands` | `[[第一轮贪心答案] × N]` |
| `union` | 候选并集（保序去重） |
| `p` | 每个 agent 自己 top-1 的平均 token 概率（`recv`） |
| `ver_scores` | `[N][|union|]`，`s_i(c)`，保留 4 位小数 |
| `prior_scores` | `[|union|]`，`s_0(c)` |
| `own_cands` | 无证据臂各方答案 `[[串] × N]` |
| `own_union` | 无证据臂的并集 |
| `own_scores` | `[N][|own_union|]` |
| `picks` | 每个变体选中的**候选串**（不是下标） |
| `ok` | 每个变体的 EM（0.0 / 1.0） |

`picks` / `ok` 的变体：`ver_sum`、`ver_self<i>`、`agent<i>`、`ver_select`、`ver_prior`、`ver_prior_half`、`ver_informed`、`ver_owner`、`select_p`、`vote`（`judge` 158-169）。

**没有存进去的东西**：窗口 token id、提示、任何隐态或 logits、每候选的 token 概率（只有各方自己 top-1 的 p）。要离线分析这些，得重跑前向。

**`summary.json` 的布局（1100-1106）**：`job, arm（= job 的大写）, n_agents, seed, batch_name, prereg, complete, b0, model` + 作业返回的键 + `timings`（作业的 + `load_s, total_s, peak_gpu_gb`）+ `config`（`vars(args)` + `lora_targets, device, torch, gpu`）+ `scripts_sha, utc_end, pid`。

`ver` 作业的 `val`（`aggregate` 189-225，再加 959-962）：`n, n_agents, em_variants{…}, em（= ver_sum）, round1{em_agent, either_correct, informed_either, all_correct, agree_all, vote, select_p}, union{any_correct, size_mean}, know{n, know_wins, select_p_correct, vote_correct, informed_either}, em_by_owner{…}, verifier{by_rel{informed, ignorant, all → n, auroc, abs_s_median, s_median, p_yes_pos, p_yes_neg}, positive_rate, flat_when_ignorant, prior{n, auroc, s_median}}, own{em_agent, ver_sum, vote, any_union, size_mean}, bytes{span_bytes, cand_bytes, score_bytes_int8, score_bytes_f32, message_bytes, wire_bytes}, timing{windows_, gen_, verify_, total_, prior_, p_, own_arm_ s_per_example}, truncation, examples`。

**截止时间与 INCOMPLETE**
- `--deadline-epoch`：硬截止。任何 `check_deadline` 抛 `M.Deadline` → `main` 写 `INCOMPLETE.json`（`incomplete, reason, utc`），退出码 3，**不写 `summary.json`**（1096-1099）。例外是 `job_gen`，见上表。
- `--train-stop-epoch`：软截止，只作用于训练循环。训练提前停，`train_complete = False`，评估照跑，`summary.json` 照写。
- `summary.json` 已存在时拒绝运行（"never overwrite"，1053-1055）。

**CLI（1007-1039）**

| 标志 | 默认 | 说明 |
|---|---|---|
| `--job` | 必填 | `tsend / trecv / recv / gen / ver` |
| `--n-agents` | 必填 | 每个数据行的分片数必须等于它 |
| `--seed` | 必填 | |
| `--train --val --fresh` | 必填 | jsonl |
| `--out` | 必填 | |
| `--b0-from` | None | 非 `--tiny` 时必填 |
| `--tsend-from --recv-from --cands-from` | None | 作业间依赖 |
| `--sel-layer` | None | recv / gen / ver 必填；注意力选位的层 |
| `--k-ev` | 32 | |
| `--budget` | 64 | |
| `--steps` | 2500 | ver：0 = 把全部行过一遍 |
| `--stage2-steps` | 625 | |
| `--stage2-examples` | 5000 | |
| `--batch` | 8 | ver：每步的行数，每行 2 条序列 |
| `--lr-lora` | 2e-4 | tsend / trecv |
| `--lr-recv` | 1e-4 | |
| `--lr-verify` | 1e-4 | |
| `--warmup` | 100 | |
| `--clip` | 1.0 | |
| `--weight-decay` | 0.0 | |
| `--log-every` | 50 | |
| `--eval-batch` | 16 | |
| `--gen-batch` | 8 | |
| `--score-batch` | 32 | |
| `--max-new-tokens` | 16 | |
| `--max-ctx-tokens` | 900 | |
| `--limit-train --limit-eval` | 0 | ver 的 `--limit-train` 截的是候选行 |
| `--train-stop-epoch` | 0.0 | 软截止 |
| `--no-grad-ckpt` | 关 | |
| `--layer-frac` | 0.6667 | 传给 `Agent`，L7 里没有任何地方用到 `ag.layer` |
| `--lora-r --lora-alpha` | 16, 32 | |
| `--lora-dropout` | 0.0 | |
| `--tiny` | 关 | |
| `--hf-cache` | None | |
| `--deadline-epoch` | 0.0 | 硬截止 |
| `--keep-preds` | 关 | |
| `--allow-fallback-data` | 关 | |

### 7.4 链脚本约定

**`chain_day22_L7.sh`**
- 调用：`chain_day22_L7.sh D8-97 "<用户 GPU 批准原文与时间>" --lease N [--est-tsend 100 --est-trecv 90 --est-recv 90 --est-gen 95 --est-ver 100]`（24-40）。第一个参数必须等于预注册号。
- 一次发射 = 一个租约 = 一个作业（文件头 9-15）。租约号在所有批次间连续，不重用。
- **sha 钉子**（53-67）：每个脚本、数据文件、B0 检查点一个变量。仓库里的版本留 `FILL_…` 占位，协调者在单测与冒烟之后把实际 sha 填进 uk-linux 上的副本；链发现任何 `FILL_` 就中止（83）。`check_shas`（85-102）在启动时、GPU 等待之后、作业发射前、GPU 工作结束后各跑一次。
- **锁**：`mkdir $RUNS.lock`，`trap … EXIT` 时 `rmdir`（104-105）；其他阶梯的锁存在则中止（107）。
- **租约号查重**（106）：任何历史 `runs/*/lease_$LEASE.json` 存在即中止。
- **其他前置检查**：磁盘 ≥ 5,000 MB（108-109）；模型在 HF 缓存里（110，链从不下载；`HF_HUB_OFFLINE=1`）；CPU 上的导入自检（112-113）。
- **忙碌守卫** `busy()`（115-117）：别的链、任何项目训练器或诊断进程、GPU 上任何计算进程。等待而不抢占。注意不能匹配 `scripts/l7_`，否则会匹配到队列自己。
- **租约表**（123-129）：`case "$LEASE"` 给出 `KIND / NAG / SEED`；63–82 之外"不分配作业"。
- **条件**（136-146）：依赖的上游目录里要有 `summary.json`（及 `messages.json` / `trainable.pt` / `cands_train.json`，gen 还要 `"complete": true`）。不满足 → 写 `lease_<N>_skipped.json`，退出 0，队列继续（147-152）。
- **不覆盖**（153-154）：`$OUT/summary.json` 存在或 `$OUT` 存在但没有 summary，都不启动。
- **租约时间**（158-159）：`START = now`；`DT = START + 7150`（kill）；`DL = DT − 60`（传给 `--deadline-epoch`）。软截止 `--train-stop-epoch $((START + STOP))`。
- **软截止旋钮**（78）：`STOP_TSEND=3700; STOP_TRECV=4800; STOP_RECV=5100; STOP_VER=4500`（租约开始后的秒数）；gen 没有。
- **其他旋钮**（69-79）：`CTX=900; SEL_LAYER=18; K_EV=32; BUDGET=64; STEPS=2500; STAGE2_STEPS=625; BATCH_N2=8; BATCH_N4=4; SUB_N2=5000; SUB_N4=2500; VER_BATCH=16`；`L7_FLAGS` 汇总其余标志。
- **发射**（171-183）：估时超过剩余时间则不启动（`STOPPED=1`）。否则 `timeout -k 30 $((DT-now)) $P -B $RUNNER $ARGS $EXTRA $COMMON $L7_FLAGS --out $OUT --deadline-epoch $DL > $RUNS/$NAME.log 2>&1`。只对自己的子进程用 `timeout`，从不 `pkill`。
- **记录**：`lease_<N>.json`（160-168：时间、批准原文、作业、参数、全部 sha）；`lease_end_<N>.json`（185）。
- **闸门**（188-191）：GPU 工作结束后在 CPU 上跑 `l7_gate.py --job $NAME --runs $RUNS --out $RUNS/gates`，写 `GATE_<job>_<verdict>` 标记文件。
- 只写 `/mnt/datasets/…/runs/l7/`；数据、HF 缓存、`runs/l1` 只读。

**`l7_leases.sh`**：`l7_leases.sh <first> <last> "<批准>" [链参数]`。对每个 N 依次 `bash scripts/chain_day22_L7.sh D8-97 "$APPROVAL" --lease "$N" "$@" > runs/chain_day22_L7_lease$N.out`。输出文件已存在 → 停（"never relaunch a lease number"，16）。链退出码 2（中止）→ 停（21）。租约间 `sleep 30`。结束时追加 `runs/l7/QUEUE_DONE`。用 `setsid nohup … &` 脱离终端启动（文件头第 8 行）。

**`l7_prelaunch.sh`**：发射前在 uk-linux 上脱机跑。顺序：CPU 上 `pytest test_l7_nagents.py`（15-17，失败即中止）→ 数据文件齐全（18）→ GPU 空闲且没有链在跑（19-20）→ 各作业的小规模冒烟（48 个训练行、24 个评估例、12 或 6 步），输出到 `runs/l7_smoke/`（不在 `runs/l7/`，不会被正式链当成已完成）。`run()`（22-31）跳过已存在的冒烟目录，并从日志里 grep 关键行。冒烟的实测步时用来校正链里的 `EST_*` 与 `STOP_*`。

**`l7_gate.py`**：`--job <KIND>-N<N>-s<seed> --runs DIR --out DIR`。非 VER：`<KIND>-DONE` 或 `<KIND>-TRAIN-STOPPED`。VER：需要同 N 同种子的 TRECV；`B − T ≥ +2` → `BELIEF-BEATS-TEXT-N<N>`，`≤ −2` → `TEXT-BEATS-BELIEF-N<N>`，否则 `TIE-N<N>`；`FASTER / SLOWER`；N ≠ 2 时加趋势与 `IGNORANT-FLAT / NOT-FLAT`（50-117）。差值先 `round(·, 6)`（`_r` 27-28）。

### 7.5 测试约定（`test_l7_nagents.py`）

- 运行：`python -B -m pytest scripts/claude_v342/test_l7_nagents.py -q -p no:cacheprovider`。全部在 CPU 上。
- **假数据**：`raw_example(k, rng)`（25-31）造一个 HotpotQA 格式的例子——20 个希腊字母词里取 10 个各成一段（标题 "<词> title"，两句话），支撑事实在第 0、1 段，答案 = 第 0 段的词。`rows_for(n, n_agents, seed=5)`（34-41）= `D.shard_example` 再 `L7D.reshard_row`。
- **三个测试**：
  - `test_data`（44-87）：分片规则（分片数、大小、两段金标在不同分片、`sup` 与 `gold_shards` 一致、确定性）；`make_splits7` 在临时目录里端到端（排除 id、文件集合、N = 2 不写 val / fresh）。
  - `test_pure`（90-118）：`auroc`、`majority`、`argmax_first`、`pick_pairs`、手工构造的 `judge` 用例（逐项断言每个变体的对错）、`belief_bytes`、`aggregate`、闸门的 `labels`。
  - `test_cli_tiny`（128-203）：N = 3，6 个假例（4 训练、1 VAL、1 fresh；给 VAL / fresh 的 id 加后缀避免重复），写成 jsonl，然后**用子进程调 CLI**（`run(args, cwd)` 121-125：`[sys.executable, '-B'] + args`，环境 `PYTHONDONTWRITEBYTECODE=1`、`CUDA_VISIBLE_DEVICES=''`，断言退出码 0）。依次跑 tsend → trecv → recv → gen → ver → 五个闸门，每步读回 `summary.json` / `messages.json` / `cands_train.json` / `trainable.pt` / `preds_val.json` 断言键与形状；再造假的 N = 2 summary 测趋势标签；最后重跑 gen 断言非零退出且输出含 "never overwrite"。
- **tiny 的公共参数**（141-143）：`--tiny --keep-preds --allow-fallback-data --eval-batch 2 --gen-batch 2 --score-batch 4 --warmup 1 --log-every 1 --max-ctx-tokens 400 --k-ev 4 --budget 8 --max-new-tokens 3 --sel-layer 1`，训练 `--steps 2 --batch 2`。
- tiny 模型由 `M.tiny_models(train + val + fresh + [TINY_WORDS], seed)` 在 CLI 内部构建（`l7_nagents.py:1075`）；新脚本若引入新的模板词，要把它们加进类似 `TINY_WORDS` 的字典，否则会被分成 `[UNK]`。tiny 词表里 `' yes'` 与 `' no'` 可能是同一个 token，代码只打警告（`l7_nagents.py:983-984`）。
- 更早的测试（`test_l1_model.py` 等）用同样的套路：tiny 模型上的单元断言 + 子进程跑 CLI + 读 summary 校验 schema + 对链脚本的静态检查（`test_chain_static`，595 行）。

### 7.6 写新代码时容易踩的地方

1. `Agent.loss` 与所有打分函数的 logits 位置是 `ans_start + j − 1`；`AlignedSender` 的读取位置是 `start + len(p) + k`。两者差一位，新代码里要明确自己要哪一个。
2. 梯度检查点下，若底座全冻结，必须让 `inputs_embeds` 带梯度（`emb.requires_grad_(True)`），否则 LoRA 没有梯度（`l1_model.py:531-532`；`l7_nagents.py:499-500`）。用 `input_ids` 的前向（如取隐态）在现有代码里都是 `no_grad` 的。
3. 自定义模块在 `autocast(enabled=False)` 下以 float32 运行，输出再转回模型 dtype（`l1_model.py:374, 401-403`）。
4. 生成用左填充，取隐态与算损失用右填充；位置索引只在右填充下从 0 起。
5. 发送端的自答是"解码成文本再重新分词"的（`' ' + t`），与生成时的 id 序列不保证逐 token 相同。
6. `max_ctx` 截断的是文档；模板、槽位、候选、判决提示都加在上面。`Prompter.doc_ctx` 给窗口预留了位置，判决提示没有预留。
7. 每个运行目录的不变式：先存 `trainable.pt` 再评估；`summary.json` 只写一次、永不覆盖；截止时写 `INCOMPLETE.json` 并以 3 退出；`scripts_sha` 进 summary。
8. 链里新增训练器时，要把它的进程名加进之后所有链的 `busy()`，并把它的运行目录加进租约号查重循环（L1e、L1f 各漏过一次，报告:4448, 4500）。
