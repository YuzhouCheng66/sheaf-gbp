# L8（D8-98）代码审查：l8_onset.py / l8_ptr.py / l8_lease.sh / l8_queue.sh / test_l8_onset.py

审查日期 2026-12-03。只读审查：逐行读了五个被审文件，以及它们调用的 `l1_model.py`（`Agent.assemble / loss / generate`、`param_groups / build_optimizer`、`shrink_paragraphs`、`prompt_parts`）、`l7_nagents.py`（`AgentN.use / add_role / role_state`、`Prompter`、`fit_pieces`、`greedy`、`gen_messages`、`load_role_ckpt`、`attn_positions`）、`l1_data.py`、`l7_data.py`，对照预注册 D8-98 正文与附录 1、2。没有运行任何模型代码，只做了 Python 语法解析与 `bash -n`（都通过）。

**结论：LAUNCH OK AFTER FIXES。**
- 主臂（RECV8 的 onset / end / onset_s，以及 shuf / zero 对照）没有发现会使 H_pos 判据失效或偏向某一臂的缺陷，**正在跑的队列不必停**。
- 有两处已确认的缺陷影响次要读数，修好并用新租约补跑之前，对应数字不能引用：E0 探针最顶层（第 28 层）的 logit lens；PTR 的 `ptrq`、`b0win` 两个参照来源（附录 1 的三条判据里有两条用到它们）。
- 有三件事看不到远端文件、无法确认，需要现在就在机器上核对（见下一节）。
- **队列跑完之前不要改 uk-linux 上的 `l8_onset.py` / `l8_ptr.py`**：`l8_lease.sh:25,41` 每个租约开工前都核对钉子，文件一变后面的租约全部中止；而且 85（onset）与 88（end）必须是同一份代码。

审查依据与看不到的东西：
- 本地五个文件的 sha256 前缀与附录 2 记的钉子一致（`l8_onset.py` e858951f、`l8_ptr.py` 0362ed09、`l7_nagents.py` 95fc5543、`l1_model.py` aa3a4eec），审的就是在跑的版本。
- 看不到：远端的 `runs/l8/queue_uk_a.txt`、`scripts/l8_pins.txt`、ic 与 bigboy 的环境。
- PEFT 源码本机没有；`set_adapter` 会把 `requires_grad` 置回 True 这一点按 L7 既有写法与考古文档 7.2 的记录推断，没有读源码确认。
- `hidden_states` 的装配方式读了本机 transformers 5.14.1 的 `models/qwen3/modeling_qwen3.py` 与 `utils/output_capturing.py`。

---

## 0. 现在就该在机器上核对的三件事（各一条命令）

1. **队列文件最后一行有没有换行符**：`tail -c1 runs/l8/queue_uk_a.txt | od -c`。没有的话，最后一行（租约 88 `RECV8-end-N2`，主判据的对照臂）会被静默丢掉，见 A3。补救有两种：往文件末尾追加一个换行（`echo >> 文件`；bash 对普通文件是读完一行就把文件位置停在行尾，按这个读法追加是安全的，但我没有实测）；或者什么都不动，等队列结束后在同一台机器上用 `l8_lease.sh` 手工补发 88，后者没有任何风险。
2. **队列各行的参数**：`cat runs/l8/queue_uk_a.txt`，确认 (a) `after:OWN-N2-s342101;` 写在第 6 个字段（参数栏）里并带分号；(b) 租约 88 带 `--arm end --answers-from runs/l8/OWN-N2-s342101`；(c) 85 与 88 都带 `--keep-preds`（否则附录 1 说的配对自助法区间算不出来）；(d) `--train` 是 `train7_N2.jsonl` 而不是 `splits_l1/train.jsonl`（B0 在后者上训练过，用错了发送方就在训练题上"见过答案"）；(e) `--b0-from` 是同一种子的 B0。
3. **钉子文件覆盖了哪些脚本**：`cat scripts/l8_pins.txt`。附录 2 只列了四个；`l1_data.py`（全部提示模板与 EM 归一化）和 `l7_data.py` 若不在里面，建议加上（下一条队列起）。

---

## A. 已确认的缺陷（按严重程度）

### A1［中］E0 探针在最顶层把最终归一化做了两遍；预注册对"第 28 层"的描述也不准

- **位置**：`l8_onset.py:298`（`norm_f = getattr(ag.decoder, 'norm', None)`）、`l8_onset.py:331`（`lg = ag.lm_head(norm_f(h) ...)`）；相关的还有 `l8_onset.py:105`（各臂取 `out.hidden_states[int(l)]`）。
- **问题**：Hugging Face 的 Llama / Qwen 系模型里，`hidden_states[0]` 是词嵌入，`hidden_states[l]`（1 ≤ l < n_layers）是第 l 个块的输出（未归一化），但 **`hidden_states[n_layers]` 是过了最终 RMSNorm 之后的 `last_hidden_state`**，不是"末块的原始输出"。本机读到的 5.14.1 是用 `last_hidden_state` 覆盖最后一项（`output_capturing.py:269-277`，`tie_last_hidden_states=True` 为默认，`modeling_qwen3.py:376,434` 没有关掉它）；更早的版本按我对源码的记忆是在循环后先 `hidden_states = self.norm(...)` 再追加，结论相同，但三台机器上装的版本我没有逐一读过。在任一台机器上可以一行验证：`torch.equal(out.hidden_states[-1], out.last_hidden_state)`。
  - 对探针：层表里含 `ag.n_layers`（`l8_onset.py:297`），第 331 行对它又过了一次 `norm_f`，等于 RMSNorm 做两遍（第二遍相当于把权重平方），logits 的 argmax 会变。
  - 对训练臂：`--layers 6,12,18,24,28` 里的 28 取到的是归一化后的状态。五层里只有它过了最终归一化。
- **会出错的具体情形**：Qwen3-1.7B，onset 位、第 28 层的 `logit_lens_own_first` 理应接近 100%（它就是贪心解码首 token 的那组 logits，只差左右填充的数值噪声与"解码再分词"的少量不一致）。这是在真模型上验证"读取位置算对了"的唯一现成对账点。现在这个数会偏低，读的人要么误判位置算错，要么误读成"末层起始位都不指向自己的答案"。第 0–26 层的 logit lens、全部层的 AUROC / 余弦 / 有效秩不受影响。
- **对判据的影响**：无。onset 与 end 取的是同一组层，投影第一步就是 LayerNorm（`l8_onset.py:70`）。但报告里"28 是末块输出"要改成"28 是末块输出再过最终归一化（即直接进 lm_head 的那个向量）"。考古文档 7.2 的同一句话也要改。
- **最小修复**：第 331 行改为 `lg = ag.lm_head(h if (norm_f is None or layers[li] == ag.n_layers) else norm_f(h)).float()`。探针不存特征，离线补不了，需要用新租约重跑一次 probe（约 10 分钟）；重跑前第 28 层的两条 logit lens 读数作废。
- **顺带的单测**：tiny 模型上断言"顶层、onset 位的 logit lens 命中率 = 100%"（CPU float32 下应严格成立），它同时能抓住位置差一位和这个重复归一化。现在的断言只是 `0 <= x <= 100`（`test_l8_onset.py:148`）。

### A2［中偏低］PTR 的 `ptrq` 与 `b0win` 把文档最后一个 token 的注意力行也平均了进去；`b0win` 并不"等同 D8-97 的选窗"

- **位置**：`l8_ptr.py:60`（`n_doc = len(ids(doc_t)) - 1`）、`l8_ptr.py:94`（`hi = s + nb + n_doc`）、`l8_ptr.py:100`（`q_lo = last if source == 'ptr' else hi`）、`l8_ptr.py:169`（传的是 `C['P'].max_ctx`）。
- **问题**：
  1. 文档区被故意少算一个 token（边界 token），于是下标 `hi` 正是文档的最后一个 token（末段结尾的换行）。`ptrq` / `b0win` 的行范围从 `hi` 起，多平均了一行"文档 token 看文档"的注意力。这一行看不到问题，去掉前 2 个汇点后它的质量基本落在文档尾部附近。`ptr` 只用 `last` 一行，不受影响。
  2. D8-97 的选窗（`l7_nagents.py:306` 的 `qlo = start + len(pre)`，`l7_nagents.py:454-456` 的文档区 = 整个前缀、预算 = `doc_ctx`）与这里有三处不同：行多一行、列少一列、截断预算是 900 而不是 `doc_ctx`（N=2 为 856，N=4 为 768）。层（`--sel-layer` 18）与版式是一致的。
- **会出错的具体情形**：Qwen 无 BOS，文档前缀 400 个 token：列是 [0, 399)，行从 399 到 `last`。`b0win` 约 25 行、`ptrq` 约 40 行取平均时，第 399 行给文档尾部加了一份与问题无关的质量（它的注意力全在文档上，问题行只有一部分在文档上，所以它的文档区质量比一条问题行大，我估计是 1–3 倍，未测）。问题区注意力比较平的题，64-token 窗口会被拉到文档末尾。结果是两个参照来源略微变差，`ptr − ptrq`（ONSET-ATTENTION-ADDS）和 `ptr − b0win`（PLAN-POINTER-ADDS）两条判据被朝 `ptr` 有利的方向推了一点。量级没法不跑就给出，我估计在 1 个点以内；`ptr` 对 `gen` 的 POINTER-FREE 判据不受影响。
- **最小修复**：第 100 行改成 `q_lo = last if source == 'ptr' else min(last, hi + 1)`。若要保留"等同 D8-97"的说法，`b0win` 还要用 `C['P'].doc_ctx` 作预算、文档区取整个前缀（不减 1）；否则把附录里的"等同"改成"同层同版式的近似"。修后 PTR 的 N=2、N=4 用新租约各补跑一次（两个种子用同一版）。若不补跑，凡是这两条判据的差值落在阈值 ±1 以内，都应判为未定。
- **说明**：边界 token 少算一个的理由（"可能与下一片合并"）在 Qwen 分词器上不成立——文档以换行结尾、下一个字符是字母 `Q`，预分词必在此处断开——所以减 1 只是保守，本身无害，害处来自行范围。

### A3［中偏低，是否触发取决于队列文件］`l8_queue.sh` 会静默丢掉没有换行符结尾的最后一行

- **位置**：`l8_queue.sh:13`（`while IFS='|' read -r ...; do ... done < "$QF"`）。
- **问题**：文件最后一行若没有 `\n`，`read` 把内容读进变量但返回非零，循环体不执行。
- **会出错的具体情形**：`queue_uk_a.txt` 的最后一行是租约 88 `RECV8-end-N2`。若它没有换行符结尾，队列跑完 87 后直接写 `QUEUE_DONE_queue_uk_a.txt`，`chain.log` 里没有任何报错，要到早上看结果才发现主判据缺了对照臂。
- **最小修复**：`while IFS='|' read -r LEASE NAME CAP SOFT RUNNER ARGS || [ -n "$LEASE" ]; do`。当前队列按第 0 节第 1 条核对即可。

### A4［低］`after:` 依赖的写法，文件头说的和代码做的不一样；只支持一个依赖

- **位置**：`l8_queue.sh:7`（注释："A lease whose line starts with `after:<run name>;`"）对 `l8_queue.sh:18`（只在第 6 个字段 `$ARGS` 里找 `after:`）。
- **会出错的具体情形**：按注释把 `after:OWN-N2-s342101;` 写在行首，则 `LEASE` 变成 `after:OWN-N2-s342101; 88`，依赖检查不生效，租约照常启动，`lease_*.json` 的文件名和 JSON 都是坏的。分号漏写时 `DEP` 为空，`after:...` 原样传给 runner，argparse 报错退出（这一种是立刻失败，不会静默）。写两个 `after:` 时只认最后一个，另一个残留在参数里同样让 runner 报错。
- **最小修复**：把注释改成"写在参数栏里"；`sed` 去除时加 `g`；`DEP` 解析为空而 `$ARGS` 仍含 `after:` 时直接记为 skipped。

### A5［低］缓存答案（job own → `--answers-from`）的核对项不全；`sender_answers_cached_rate` 不分臂

- **位置**：`l8_onset.py:288`（写出的字段）、`l8_onset.py:511`（核对）、`l8_onset.py:233-234`（计数）。
- **已核对的**：`n_agents`、`seed`、B0 的 sha256、`max_new_tokens`。检查点、种子、答案 token 预算三项都拦得住。
- **没核对的**：`--max-ctx-tokens`（发送方提示的截断预算）、训练文件的 sha（只按题目 id 匹配）、机器与 torch / transformers 版本（`own_answers.json` 里没有 host；预注册明说三台机器版本不同）、`job` 字段。
- **会出错的具体情形**：把 uk-linux 上的 `OWN-N2-s342101` 拷到另一台机器给 end 臂用，四项核对全过，但训练时读的是别的库版本下的贪心答案，评估时现场生成的是本机版本的答案。
- **另一处**：`stats['cached']` 在调用 `sender_states` 之前累加，与臂无关，onset 臂带了 `--answers-from` 也会报 1.0，这个数不能证明缓存真的被用了。
- **最小修复**：`own_answers.json` 加 `max_ctx_tokens`、`train_sha256`、`host`、`torch`、`transformers`，加载时比对；`cached` 只在 `a.arm in ('end', 'first')` 时计数。
- **与现场生成是否相等**：文本层面同一条路径（`L7.greedy` → 首行 → strip），单测在 CPU 上断言了损失一致（`test_l8_onset.py:121-131`）。GPU 上缓存是在无 autocast、batch 16 下生成的，训练中现场生成则在 bf16 autocast、batch 8 下，个别近似平手的题可能不同；评估时的现场生成与缓存同条件，所以用缓存反而更一致。没有问题。

### A6［低］对照臂：预测没有存；zero 的实际含义；shuf 的边界情形

- **位置**：`l8_onset.py:258`（`res, _ = eval_round1(...)`，记录被丢弃）、`l8_onset.py:191`、`l8_onset.py:184`。
- **预测没存**：shuf / zero 只留汇总 EM。预注册的"ONSET 与 SHUF 的差 < 2 则作废"只能看点估计，做不了配对区间。修复：`--keep-preds` 时把两个对照的 `recs` 也写成 `preds_val_shuf.json` / `preds_val_zero.json`。
- **zero**：置零的是进入投影之前的状态（`torch.zeros_like(H)`），不是软 token。LayerNorm(0) = 它的偏置，所以接收方读到的是"投影偏置 × scale + 层嵌入 + 发送方序号嵌入"这个与输入无关的学到的常量，训练前恰为零向量，训练后不是。作为"无内容消息"的对照是成立的，但结果附录里要写成"发送方状态置零（软 token 为学到的常量）"，不要写成"槽置零"。
- **shuf**：`(k + 7) % n`。n = 1,000 时每道题都拿到另一道题的状态，接收方自己的文档和问题不变，正确。n 为 1 或 7 时退化成不打乱（只有 `--limit-eval 7` 会碰到）；加一句 `assert n > 7 and n % 7` 即可。

### A7［低］可追溯性上的缺口

- `summary.json` 不记训练 / VAL / fresh 文件的 sha256（D8-97 的链钉了数据文件；`l8_lease.sh` 不钉，runner 也不记，只有路径）。传错训练文件不会被任何检查发现。修复：main 里对三个文件算 sha 写进 summary。
- `P.trunc`（截断码计数）没有写进 L8 的 summary。发送方的 `own` / `sender` 提示整段都是前缀，截断码 2 会把问题和 `Answer:` 一起切掉（`l7_nagents.py:382-384`），这时 onset 位落在文档 token 上。应当极少，但现在看不到次数。修复：`job_recv` / `job_probe` 的返回里加 `truncation=dict(P.trunc)`。
- 投影以 fp16 存盘（`l8_onset.py:245`），而评估用的是内存里的 fp32；从 `trainable.pt` 重新评估不会逐数复现。又没有只评估的作业，评估阶段撞上硬截止就只剩 `INCOMPLETE.json`。按估时（训练 81 分钟 + 评估 12–18 分钟对 119 分钟的截止）余量够，记录在案即可。
- L8 两个 parser 没有 `allow_abbrev=False`（L7 有）。参数名的前缀会被接受，目前没有会误配的组合。

### A8［低］`l8_lease.sh` / `l8_queue.sh` 的健壮性

- **锁被占时是中止而不是等待，而队列遇到中止会继续**（`l8_lease.sh:32`、`l8_queue.sh:27`）：同一块 GPU 上启动第二条队列，它的每个租约都立刻以 2 退出，20 秒一个，整条队列几分钟内"跑完"并写下 QUEUE_DONE，实际一个都没跑。租约号没被占用（`lease_N.json` 未写），可以重排，但容易被当成跑完了。修复：队列里连续两次 RC=2 就停。
- **被跳过的租约号可以被再次使用**：查重只看 `lease_$LEASE.json`（`l8_lease.sh:27`），不看 `lease_${LEASE}_skipped.json`。与"租约号不重用"的规矩有出入。跨机器的租约号也无从查重（每台机器各有自己的 `runs/`）。
- **lease 结束时恒 `exit 0`**（`l8_lease.sh:55`）：runner 崩溃、超时被杀，队列都看不出来，只靠 `summary.json` 是否存在来拦依赖。有依赖的租约会被正确跳过；没有依赖的后续租约照跑，这是合理的，但 `chain.log` 之外没有汇总。
- **循环里的子进程继承了队列文件作为标准输入**（`l8_queue.sh:25`）。目前没有任何子进程读标准输入，所以没出事；给 lease 调用加 `< /dev/null` 可以根除。
- **`$ARGS` 不加引号展开**（`l8_queue.sh:25`）：按空白切词，这是需要的；同时会做通配展开，参数里一旦出现 `*`、`?`、`[` 就可能被当前目录的文件名替换。现有参数没有这些字符。`IFS='|'` 只作用于 `read`，循环体内切词用的是默认 IFS，没有问题。
- **字段用 `xargs` 去空白**：字段里有引号时 xargs 报错并输出空串；`LEASE` 变空则该行被静默跳过。现有字段没有引号。

### A9［低］单测的缺口（第 10 项）

见 C 节第 10 项。

---

## B. 未能确认的疑点

- **B1 onset 与 end 可能在不同步数上软截止。** 实测 1.95 s/步 × 2,500 = 4,875 s，加模型装载约 4,930 s，对 5,100 s 的软截止只有约 3% 的余量（D8-97 的 TSEND-N2 就在 2,277 步被截）。两臂若停在不同步数，"其余全部相同"就不成立。结果出来后先比 `train.steps_done` 与 `train_complete`。end 臂还要看 `sender_empty_rate_train`（空答案会退回 onset 位，比例高了等于给 end 臂掺了 onset 的状态）。
- **B2 onset_s 的发送方在训练题上"见过"。** tsend 是在 train7 上训练出来的（约一遍），B0 没见过 train7。于是 onset_s 的接收方在训练题上读到的状态，比在 VAL 上的更有信息量；onset 臂没有这层落差。这会让 H_plan（ONSET_S − ONSET）偏保守。属于设计层面，不是代码错误；D8-97 文字臂第二阶段有同样的情况。
- **B3 PTR 在 ic / bigboy 上能否取到注意力。** 模型以 `attn_implementation='sdpa'` 装载（`l1_model.py:461`），`output_attentions=True` 能否回退到 eager 取决于 transformers 版本。uk-linux 上冒烟通过。别的机器上若不支持，会在 `out.attentions[layer]` 处报错退出（立刻失败，不会静默给错数）。在那台机器上先冒烟。
- **B4 `nvidia-smi --query-compute-apps` 在某些环境（容器、权限受限）下列不出别人的进程。** 那样 `busy()` 永远为假，脚本会在别人占用时直接开工。uk-linux 上 D8-97 用过同样的判断，应当可用；ic 与 bigboy 上跑一次命令确认。另外它看不到"正在装载模型、还没建 CUDA 上下文"的进程，两个作业可能同时起在一块卡上（后果是变慢并触发软截止，见 B1）。
- **B5 探针的 5 折没有按题目分组。** 同一道题的两方各占一行，可能分在不同折；`owner_me` 的标签在两方之间互补。64 维 PCA 上的线性探针很难利用这一点，我估计影响可以忽略，但没有验证。
- **B6 第一支撑句短于 40 个归一化字符时，PTR 的"窗口含金标句开头"读数会偏低**（`l8_ptr.py:178`：真实数据里没有 `' . '` 分隔，`first` 取的是全部支撑句拼接后的前 40 个字符，可能跨到第二句；两句在原文不相邻时即使窗口含第一句也判为未命中）。只影响读数，对各来源一视同仁。
- **B7 `none_id` 取的是 `' (none)'` 的第一个 token**（`l8_ptr.py:82`，在 Qwen 上应是 `' ('`）：任何以左括号开头的消息都会被判为 none。支撑句以括号开头的很少。N=2 时每个分片都有金标段，tsend 几乎没学过 `(none)`，这个判定基本不会触发；N=4 才起作用。

---

## C. 逐项核对结论

**1. 位置算术**（`sender_states`，`l8_onset.py:75-106`；`job_probe`，`l8_onset.py:319-321`）——正确，除 A1。
- 右填充下 `A['start'][b]` 恒为 0（`l1_model.py:495,498`），它的含义是"该行第一个真实 token 的列号"；序列是 `提示 + 答案`，填充在右边，因果掩码保证真实位置不受填充影响。
- onset / onset_s：`s + pl − 1`，提示最后一个 token。end：`s + pl + al − 1`，最后一个答案 token 作输入。first：`s + pl`。空答案（`al == 0`）退回 `s + pl − 1` 并计入 `n_empty`。四条都对。
- `job_probe` 另写了一遍：onset = `start + len(prompt) − 1`，first = onset + 1（空答案时 = onset），end = onset + `len(ans)`。与上面等价。
- 发送方的答案是"贪心解码 → 取首行 → strip → `' ' + 文本` 重新分词"，与生成时的 id 序列不保证逐 token 相同；end 位的下一个 token 在多数情况下是 EOS，但首行之后还有内容或 16 token 截断时不是。与预注册的描述相符，属已知性质。
- `hidden_states[l]`：0 = 词嵌入；1…n_layers−1 = 第 l 块输出；**n_layers = 最终归一化之后**（A1）。

**2. 软 token 的位置**——正确。
- `recv_pieces`（`l8_onset.py:109-117`）给出 `pre = [BOS?] 文档 + HINT`、`suf = '\n' + 问题 + Answer:`。`Agent.assemble`（`l1_model.py:494,507`）把软 token 放在 `[start + len(pre), + k)`，左右填充用的是同一个公式，所以训练（`Agent.loss`，右填充）与生成（`Agent.generate`，左填充）里软 token 都紧跟 HINT、在问题之前。`ans_start` 把 k 计入（`l1_model.py:499`），损失位置 `ans_start + j − 1` 正确。
- 文档预算用 `P.doc_ctx`，与 D8-97 窗口读者相同；HINT + 软 token + 换行约 12 个位置，在预留的 44 个之内。
- `stack_others`（`l8_onset.py:120-121`）按 agent 下标升序排列其余发送方；`SlotProj.forward`（`l8_onset.py:70-71`）里 `sender_emb[None]` 沿第 1 维广播，第 s 个嵌入对应第 s 个"其余发送方"，输出按"发送方为主、层为次"展平。顺序一致。它编码的是名次而不是 agent 编号，与预注册"发送方序号嵌入"的说法一致。

**3. 角色切换与优化器**——正确。
- 每步：`sender_states` 里 `ag.use(role)`（全部 LoRA 的 `requires_grad` 为 False）+ `ag.eval()`，整个函数在 `no_grad` 下；随后 `ag.use('lrecv', train=True)` + `ag.train()`（`l8_onset.py:239-240`），再算损失。算损失时生效的适配器是 lrecv，且只有它可求导。
- 发送方参数冻结：前向在 `no_grad` 下，`H` 不带梯度，且 `use` 把非当前角色全部置为不可求导（`l7_nagents.py:274-276`）。底座参数在 `Agent.__init__` 里已冻结。梯度到不了底座或别的适配器。
- 每步来回切换 `requires_grad` 不影响优化器：AdamW 按参数对象持有状态，`backward` 与 `opt.step()` 时 lrecv 都是可求导且有梯度的。
- 投影参数：`ag.slot_proj = proj`（`l8_onset.py:504`）把它注册成 `ag` 的子模块，`param_groups`（`l1_model.py:801-812`）按名字里有没有 `lora_` 分组，投影进 `adapter` 组、学习率 `--lr-proj` 1e-3，lrecv 进 `lora` 组、1e-4；两组共用预热 + 余弦。`train_loop8` 在两组任一为空时报错。
- 梯度检查点：软 token 带梯度，经 `torch.where` 进入 `inputs_embeds`，检查点下 LoRA 能收到梯度。
- 训练时发送方前向在 bf16 autocast 里，评估时不在；模型权重本身是 bf16，RMSNorm 内部自己转 fp32，差别只是数值噪声，且各臂相同。

**4. 对照与分桶**——正确，注意 A6 的两点说明。
- shuf：发送方状态来自 `examples[(k+7) % n]`（同一道"别的题"的各方分片与问题），接收方的文档、问题、金标都还是第 k 题的。
- zero：见 A6。
- 分桶（`l8_onset.py:209-213`）：`owner_label` 为 none → none；等于 `agent{i}`（i 是接收方）→ own；否则 other。每道题贡献 N 个数。`l7_data.reshard_row` 对 N=4 重算了 `answer_owner`。正确。

**5. 缓存答案**——见 A5。检查点、种子、token 预算拦得住；截断预算、训练文件、机器没拦。

**6. 泄漏与公平性**——没有发现泄漏。
- 训练只用 `C['train']`；金标答案只作为接收方的交叉熵目标；发送方提示不含答案（`target=None`）。VAL / fresh 只在评估与探针里出现；没有用 VAL 做任何选择（固定步数）。PTR 的选层只用训练文件前 150 题。
- onset 与 end：同一个 `own` 提示、同一个截断预算（900）、同一个数据顺序（`a.seed + 3`）、同一个初始化（投影恒等、lrecv 复制 B0），唯一差别是读取位置。接收方各臂都用 `doc_ctx`。
- 需要留意的不对称只有 B1（软截止步数）与 B2（onset_s）。
- train7 与 splits_l1 的 id 不相交（`l7_data.py:128`），所以 B0 在训练题上与在 VAL 上一样是"没见过"，这一点是对的——前提是队列传的确实是 train7（第 0 节第 2 条）。

**7. `l8_ptr.py`**——主体正确，A2 两处除外。
- `fit_with_doc`：收缩循环与 `fit_pieces` 相同；截断分支 `ids[:n_doc − cut] + ids[n_doc:]` 切的是文档尾部，保留边界 token、问题和提示语，长度正好回到 `max_ctx − nb`，`n_doc` 同步更新。正确（比 `fit_pieces` 对整段提示的硬切更合理；两者只在截断码 2 的极少数题上不同）。
- 行与列：列 = 文档区（少一个边界 token），前 2 个位置置零，各头平均。`ptr` 只取 `last` 一行，正确；`ptrq` / `b0win` 见 A2。
- `(none)`：用 `last_hidden_state`（已归一化，只过一次）过 `lm_head` 取 argmax，与 `' (none)'` 的首 token 比较；只对 tsend 的两个来源做。正确（B7）。
- 解码与放置：窗口 id → `decode` → 换行换成空格 → strip；经 `P.pieces(..., 'treceiver')` 进 `Agent j says: …` 行，与 `eval_text` 及 trecv 两个训练阶段是同一个函数、同一个预算（900）。none 时用 `(none)`，与 trecv 第一阶段见过的字面一致。接收方提示与训练时一致。
- 选层：每个来源取它的最大窗口，在训练文件前 150 题上逐层跑完整管线，按经 trecv 的 EM 选最大（平手取较低层）；`b0win` 固定用 `--sel-layer`。与附录 2 一致。`attentions[l]` 是下标 l 的块。
- 金标句读数：见 B6。
- `gen` 参照在同一进程重算，应当复现 D8-97 的 TRECV 数字（N=2 VAL 60.15 / 59.2），这是 `answers_with` 的现成对账点。

**8. `l8_lease.sh` / `l8_queue.sh`**——没有会杀掉或干扰别人进程的地方。
- 钉子：开工前与等 GPU 之后各核一次，且要求 runner 本身在钉子文件里（`l8_lease.sh:25-26,41`）。正确。覆盖面见第 0 节第 3 条。
- 租约号查重：扫 `runs/*/lease_N.json`。正确，漏洞见 A8。
- 不覆盖：`$OUT` 存在即中止（lease），`summary.json` 存在即退出（runner）。正确。
- 锁：`mkdir` 取锁，取到之后才设 `trap … EXIT`，所以因"锁被占"而中止的那次不会删掉别人的锁。正确。被 SIGKILL 或重启会留下死锁，后果是后面全部中止（安全侧）。
- GPU 忙：只读 `nvidia-smi`，每 30 秒看一次，最多等 60 分钟后中止；从不杀进程。`timeout -k 30` 只作用于自己的子进程。正确。
- 截止时间：`START` 取在等待之后；硬截止 `START + CAP − 60` 传给 runner，`timeout` 在 `START + CAP` 发 TERM、再过 30 秒 KILL；软截止 `START + SOFT`。算术正确。
- 参数传递：见 A4、A8。
- 退出码：前置检查失败为 2，其余恒为 0。见 A8。

**9. 与预注册的一致性**——一致，下列出入需要在结果附录里写明。
- 一致的：臂（onset / end / onset_s；first 只是额外的可选臂）、层 6,12,18,24,28、2,500 步、batch 8、lr 1e-4 / 1e-3、warmup 100、clip 1.0、投影的结构与初始化、损失、贪心 16 token、VAL 与 fresh 各评一遍、对照只在 VAL 上、分桶、任一正确、每例时间、空答案计数；E0 的三个位置、偶数层、三类读数；PTR 的来源、窗口、层集合 {12,16,20,24}、前 150 题。
- 出入：(a) 第 28 层是归一化后的状态（A1）；(b) zero 的实际含义（A6）；(c) `b0win` 不严格等同 D8-97（A2）；(d) 对照臂没有逐题预测、主臂的逐题预测依赖队列里带 `--keep-preds`（A6、第 0 节）；(e) summary 不含截断统计与数据文件 sha（A7）。

**10. 单测**——能抓住代码里位置公式的差一位，抓不住"公式本身是否对应生成"；重要行为大多没有断言。
- onset：`test_l8_onset.py:68-77` 用一次独立前向在 `len(prompt) − 1` 处取状态与 `sender_states` 的输出比对，差一位会失败。有效。
- first / end：只有 `test_l8_onset.py:55-67` 的公式断言（`pos == pl`、`pos == pl + al − 1`），取数那几行与 onset 共用，所以代码写错能抓到。但没有断言至少有一个非空答案——tiny 随机模型若全部生成空串，这两条断言一次都不执行；空答案回退分支同理，覆盖与否全凭运气。
- 没有的断言：
  - 功能性对账：顶层、onset 位过 `lm_head` 的 argmax 等于 `generate` 的第一个 token；end 位的 argmax 等于 EOS（答案自然结束时）。这一条同时检验位置、左右填充一致性和 A1。
  - `job_probe` 的位置算术（只查了 schema 和取值范围）。
  - 无 BOS 的分词器（Qwen 就是无 BOS；测试全用带 BOS 的 tiny-a，`tiny-b` 现成可用）。
  - 截断分支（`fit_pieces` 的码 1 / 2，`fit_with_doc` 的截断）。
  - 训练确实只改了 lrecv 与投影：训练后 `default` / `tsend` / 底座的张量不变，lrecv 与投影变了。现在只断言了参数个数 > 0。
  - 生成路径上软 token 的位置（例如：同一批输入，损失路径在 `ans_start − 1` 的 logits 与生成路径第一步的 logits 一致）。
  - 对照臂的语义（shuf 确实用了别的题的状态、zero 确实不依赖输入）；现在只断言了 `controls` 里有这两个键。
  - 缓存确实被用了（改坏缓存里一个答案，损失应当变）；现在的相等性断言在"缓存被忽略、照旧现场生成"时同样通过。
  - PTR：各来源的行范围、none 判定、窗口确实是质量最大的那一段；现在只断言窗口是文档区的一个连续片段（重复 token 多的 tiny 语料上几乎必然成立，空窗口也算通过）。
  - 两个 shell 脚本没有任何测试（旧链有 `test_chain_static`）。队列解析、末行、依赖、锁都适合用假 runner 在 CPU 上测。

---

## D. 结果出来后先对的几个数

1. PROBE：`own_answer_em` 应与 D8-97 无证据臂的 `own.em_agent` 同一水平；第 26 层 onset 位的 `logit_lens_own_first` 应当很高（第 28 层的读数在 A1 修复前不要看）。
2. PTR：`gen` 的 VAL EM 应复现 D8-97 的 TRECV（N=2：60.15 / 59.2）。差得多说明接收方这条路有问题，其余 PTR 数字都不可信。
3. RECV8-onset 与 RECV8-end：`train.steps_done` 相等、`train_complete` 都为真；end 的 `sender_answers_cached_rate` = 1.0、`sender_empty_rate_train` 很小；两个 summary 的 `host` 相同、`scripts_sha` 相同。
4. zero 与 shuf 两个对照里，接收方都没有得到本题的任何外来信息，它们的 EM 不应明显高于"只读自己文档"的水平（PROBE 的 `own_answer_em`；lrecv 比 B0 多训练了一遍，略高一点是正常的）。明显更高说明评估里有信息走了别的路。onset 比 shuf 高不到 2 点时，按预注册整批判 CHANNEL-NO。
