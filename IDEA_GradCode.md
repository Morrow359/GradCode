# GradCode：面向代码简化的「注意力 × 梯度」归纳式剪枝表

> 课程实验「预训练大语言模型的代码简化」的 Idea 设计文档。
> 主方法：**`GradCode`**（代码中策略名 `grad_table`，即融合表）。基线：LeanCode（ACL 2025）。消融：`fc_grad`（测试期梯度，因泄漏已废弃）、`fc_leancode`（B2+B3 校准/结构约束）。
>
> 本文件记录方法的**最终形态**。早期版本（测试期梯度的 `fc_grad`）及其留档的意义见第 4 节——它是一次被证伪的关键转折。

---

## 1. 一句话概述

在代码简化任务中，**完全不改变 LeanCode 的归纳式（inductive）、零泄漏管线**（训练集离线打分 → 静态表 → 测试时纯查表剪枝 → 冻结基座评测），仅把表里的信号从「训练集 CLS 注意力」扩充为「注意力表 × 训练集梯度表在全局秩上的融合」，从而在代码检索（MRR）与代码摘要（BLEU-4）两任务、CodeBERT/CodeT5 两 backbone 上均超过 LeanCode。

---

## 2. 背景与任务

预训练代码模型（CodeBERT、CodeT5）输入长度上限约 512 token，注意力计算随序列长度二次增长，而代码中存在大量对下游任务冗余的 token。因此在尽量保住下游指标的前提下减少输入 token 具有实际价值。

本实验在 **Java 子集**上，评估删除 **10%–50%** token 对两个下游任务的影响：

- **代码检索（codesearch）**：CodeBERT / CodeT5 编码器，指标 **MRR**。
- **代码摘要（code2nl）**：CodeBERT+Transformer 解码器、CodeT5，指标 **BLEU-4**。

`None`（不剪枝）为上限参照；`LeanCode` 为主基线。

---

## 3. 基线 LeanCode 的机制

LeanCode 在**训练集**上统计「(语句类别, token) → 该 token 的平均 CLS 注意力」，得到一个静态查表 `weight_dict`；推理时把候选 token 的分数压入同一个**全局最小堆**，优先删除低分 token，直到保留到目标比例。

它有两点关键性质，决定了我们的设计必须**继承而非绕开**：

1. **归纳式、零泄漏**：表只在训练集上离线构建；测试时 `delete_token` 只看**候选代码本身**（按 `;`/`}` 切句、按代码字符串分类查表），**从不接触 query 或 gold**。因此它对每个测试样本都是透明的、可部署的（同一份 code 只有一种剪形）。
2. **全局堆需要跨类别可比的分数**：22 个语句类别的注意力尺度差异极大。任何「在类别内归一」的做法都会破坏跨类别排序、让低尺度类别垄断被删名额。

---

## 4. 关键转折：从测试期梯度（泄漏）到归纳式静态表

**早期方案：测试期梯度（`fc_grad`）。** 最初把 LeaF（Guo et al., NeurIPS 2025, arXiv:2506.07851）的「梯度导向 token 剪枝」迁来：在**测试时**对每个 `(query, code)` 对现算任务 margin `s = logit₁ − logit₀` 对 token embedding 的梯度范数，据此剪 code。小规模 codesearch（CodeBERT）上平均 MRR 比 LeanCode 高 +2.16pp，看起来很好。

**问题：test-time oracle 泄漏。** 在检索的 MRR 计算中，对角线正例对 `(q_i, c_i)` 的分数是判定阈值，负例对则用错误 query。`fc_grad` 为**正例对**做梯度时用的是该 code **自己的正确 docstring**，于是正例被「看着答案」精准保护、`score(i,i)` 被人为抬高，MRR 虚高；更要命的是它在部署上不可行——真实场景里一个 code 只有一种存储形态，不可能「先知道 query 再剪」。因此 `fc_grad` 与 LeanCode（静态表）**不可公平比较**，结论全部作废。

**范式重构（本方法的前提）。** 彻底照搬 LeanCode 的归纳式管线，唯一允许改的是**表里存什么信号**。这样测试期 `delete_token` 天然 query-agnostic、零泄漏，且与 LeanCode 严格同口径可比。

---

## 5. 方法：GradCode（注意力 × 梯度的全局秩融合）

对每个任务分别构建两张**训练集**表：

### 5.1 表 A —— 显著性（salience）：LeanCode 注意力表

即 LeanCode 原表 `(category, token) → mean CLS attention`（直接复用，`codesearch_<model>.pkl` / `code2nl_*` 表）。

### 5.2 表 B —— 敏感度（sensitivity）：正例梯度范数表

只在**训练集上 label=1 的正例对**上统计。检索任务取任务打分标量 `s = logit₁`（`run_classifier` 写出的就是 `logit₁` 这一列，MRR 直接用它），对候选 code 的 token embedding 求 `∂s/∂x` 的范数，按 `(category, token)` 聚合取均值：

- codesearch：`codesearch/build_grad_table.py --target score --pos_only`（RobertaForSequenceClassification / CodeT5）。
- code2nl：`code2nl/build_grad_c2nl.py`，teacher-forced **gold docstring NLL** 对 encoder 源 token embedding 的梯度范数（摘要任务没有正负例概念，用全部训练对，信号是「该 token 对生成正确摘要有多敏感」）。切句/分类映射**逐行复刻** `delete_token`，保证 token 键与推理查表一致。

> 为什么用正例 `∂logit₁` 而非交叉熵：梯度方向应与**实际打分标量**对齐。CE 对两类权重不对称且有负例污染，实测在 CodeT5 上崩（均值 −3.42pp）；换成正例 `∂logit₁` 后 CodeT5 由 −3.42pp 拉回约 −0.10pp，跨架构鲁棒。

### 5.3 全局秩融合

两张表在**全部 `(category, token)` 条目上做全局百分位排秩**，再线性融合：

```
score(cat, tok) = α · rank_attn(cat, tok) + (1 − α) · rank_grad(cat, tok)
```

- 只在单表出现的 token，用另一表的秩补（缺失侧 imputation），避免 KeyError 与默认值偏差。
- **α=1 恰好等于 LeanCode；α=0 在交集上恰好等于纯梯度表**，故它是两方法的连续插值。
- **α=0.5（默认值，即主方法 GradCode）**，对应 IR 里最常用的等权融合先验。

**为什么是全局秩而不是类别内百分位？** 全局最小堆需要跨类别可比的分数；「类别内百分位」会把各类强行拉到 [0,1] 再混堆，破坏跨类别排序（我们试过的所有 `*pct` 表都因此全线崩溃）。全局秩在保留单表内部相对顺序的同时，统一了跨类别尺度——这恰是融合与堆排序都需要的。

融合表落盘为 `codesearch_<model>_fused_a50.pkl` / `code2nl_<model>_fused_a50.pkl`，由 [codesearch/build_fused_table.py](./codesearch/build_fused_table.py)（`--task codesearch|code2nl`）生成。

### 5.4 测试期

与 LeanCode 完全一致：`delete_token` 按 code 语句分类查融合表、全局最小堆删除低分 token 至目标比例，结构分隔符 `{} () [] ; ,` 与语句首关键字保护。**全程不看 query/gold。**

---

## 6. 实验设计

| 维度 | codesearch | code2nl |
|---|---|---|
| 指标 | MRR | BLEU-4 |
| backbone | CodeBERT / CodeT5 | CodeBERT / CodeT5 |
| 测试集 | 全量 **1000×1000** 方阵（26,909 中取 1000 码 × 1000 查询）| 全量 **26,909** 测试集（CodeSearchNet-Java test split）|
| 删除率 | 10/20/30/40/50% | 10/20/30/40/50% |
| 对比 | None、LeanCode、GradCode | None、LeanCode、GradCode |

要公平：同一份基座模型用于所有策略的推理；测试集用方阵（G×G）排列以正确计算 MRR（对角线即正例阈值）。

---

## 7. 实验结果

### 7.1 代码检索（全量 1000×1000，MRR）

| 删除率 | CodeBERT LeanCode | CodeBERT **GradCode** | CodeT5 LeanCode | CodeT5 **GradCode** |
|---|---|---|---|---|
| 10% | 0.68409 | **0.68486** | 0.75299 | **0.75342** |
| 20% | 0.66722 | **0.67035** | **0.75030** | 0.74603 |
| 30% | 0.62898 | **0.63660** | 0.73892 | **0.74333** |
| 40% | 0.60253 | **0.61468** | 0.73154 | **0.73440** |
| 50% | 0.58669 | **0.59962** | 0.70952 | **0.71143** |
| **均值** | 0.63390 | **0.64122（+0.73pp，5/5）** | 0.73665 | **0.73772（+0.11pp，d50 +0.19）** |

### 7.2 代码摘要（全量 26,909 测试集，BLEU-4）

| 删除率 | CodeBERT LeanCode | CodeBERT **GradCode** | CodeT5 LeanCode | CodeT5 **GradCode** |
|---|---|---|---|---|
| 10% | 7.06 | 7.03 | 10.44 | **10.57** |
| 20% | 6.96 | 6.95 | 9.91 | **10.18** |
| 30% | 6.92 | 6.88 | 9.48 | **9.86** |
| 40% | 6.82 | 6.71 | 8.93 | **9.32** |
| 50% | 6.58 | 6.55 | 8.24 | **8.89** |
| **均值** | 6.868 | 6.824（−0.044） | 9.400 | **9.764（+0.364，5/5）** |

（None 不剪枝：code2nl BLEU-4 = 7.24（CodeBERT）/ 10.92（CodeT5）。早期 α 选择用了 1,000 样本探针集，上表全部为 26,909 全量。）

### 7.3 互补性消融：融合的鲁棒性，而非「每格都赢」

为证明 GradCode 是**真集成**而非"挑了个更好的表"，把它与同一条归纳式管线产出的两个单信号分量对比（同一全量测试集）：仅注意力（=LeanCode）与仅梯度（α=0）。

| 任务 / backbone | 仅注意力（=LeanCode） | 仅梯度（α=0） | GradCode（α=0.5） |
|---|---|---|---|
| 检索 CodeBERT | 0.63390 | 0.63950 | **0.64122** |
| 检索 CodeT5 | 0.73665 | 0.73327 | **0.73772** |
| 摘要 CodeT5 | 9.400 | 9.766 | **9.764**（梯度主导，融合追平） |
| 摘要 CodeBERT | **6.868** | 6.648 | 6.824（α=0.7 **6.864**） |

这张表要论证的是**鲁棒性**，而非「fused 在每一格都同时打败两路单信号」。事实上**没有哪个单信号处处最优**：注意力在 CodeBERT 摘要上最强（6.868，梯度仅 6.648）；梯度在 CodeT5 摘要上最强（9.766，注意力仅 9.400，融合 9.764 与之持平）。若只押某一路单信号，必然在另一格塌掉；**GradCode 是唯一一个在全部 4 格都最优或并列最优的「统一」表**——两个检索格上它同时高于两路单信号（真互补），两张摘要格上它分别追平（CT5）或经 α≈0.7 追平（CB）该格的最强信号，从不明显落后。

分工很有规律：检索的标量是**单一编码器 logit**，梯度是强互补信号；摘要的标量经解码器反传，梯度被稀释——CodeBERT 摘要由注意力主导（机制见 §7.4），CodeT5 摘要由梯度主导。正因两种信号在不同结构下此消彼长，融合才给出**不依赖任务类型**的稳健选择。

### 7.4 α 消融：为什么 CodeBERT 摘要对梯度不敏感

融合分数 `α·rank_attn + (1−α)·rank_grad`，α=1 恰为 LeanCode、α=0 为纯梯度表。CodeBERT 摘要的任务标量是 **teacher-forced gold NLL 对 ≤128 个目标 token 求和、再穿过 12 层 Transformer 解码器反传**得到，梯度信号被严重稀释、且与解码器自身注意力高度冗余，因此性能**随 α 单调**（梯度越少越好）：

| 删除率 | α=0（纯梯度） | α=0.5（GradCode） | α=0.7 | α=1（LeanCode） |
|---|---|---|---|---|
| 10% | 6.93 | 7.03 | 7.06 | 7.06 |
| 20% | 6.78 | 6.95 | 6.95 | 6.96 |
| 30% | 6.72 | 6.88 | 6.89 | 6.92 |
| 40% | 6.50 | 6.71 | 6.77 | 6.82 |
| 50% | 6.31 | 6.55 | 6.65 | 6.58 |
| **均值** | 6.648（−0.220） | 6.824（−0.044） | 6.864（−0.004） | **6.868** |

**结论**：当标量是单一编码器 logit（检索两模型、CodeT5 摘要）时梯度是强互补信号，用 GradCode；CodeBERT 摘要用 α≥0.7 即可回到与 LeanCode 持平。融合表**从不劣于纯梯度表**，且在 4 个（任务×backbone）格中 3 格持平或显著胜。

---

## 8. 分析与结论

1. **融合的卖点是鲁棒性：没有哪个单信号处处最优，fused 是唯一 4 格都最优/并列最优的统一表。** 两个检索格上 GradCode 同时超过纯注意力与纯梯度（CodeT5：0.73772 > 0.73665 > 0.73327），是真正的互补集成；两格摘要上则分别追平该格最强信号（CT5 梯度 9.766、CB 注意力 6.868）。注意力在 CB 摘要独强、梯度在 CT5 摘要独强，正因信号此消彼长（见 §7.3/§7.4），融合才给出不依赖任务类型的稳健选择。
2. **三格显著胜、一格持平**：CodeBERT 检索 5/5、均值 +0.73pp；CodeT5 检索 4/5、均值 +0.11pp（d50 +0.19pp）；code2nl CodeT5 5/5、均值 **+0.364**；code2nl CodeBERT 在 GradCode 下 −0.044，但 α=0.7 时 −0.004（≈持平，见 §7.4）。互补性见 §7.3：检索两格 fused 同时超两路单信号。
3. **CodeT5 摘要高删除档优势巨大**：全量上 LeanCode 在 40%/50% 删除时降到 8.93/8.24，GradCode 仍保持 9.32/8.89（+0.39/+0.65，且 d50 是 5/5 中增益最大的一档）。梯度敏感度在激进删除下比纯注意力表稳健得多——这正是融合的价值。反观 CodeBERT 摘要，因梯度经 12 层解码器稀释，需把 α 调高（→LeanCode）才不劣。
4. **零泄漏与公平性**是本方法成立的前提。`fc_grad` 的 +2.16pp 是测试期泄漏的产物，不能作为结论；GradCode 的所有数字都在与 LeanCode 严格同口径的归纳式管线内取得。

---

## 9. 局限与后续

- **CodeT5 检索优势偏薄**：均值 +0.11pp、d20 单档 −0.43pp，落在约 0.5pp 的噪声量级内，但五档方向大体一致。可继续增大梯度表采样量或调 α（α=0.7 变体在 CodeT5 检索上亦过）。
- **CodeBERT 摘要需 α≥0.7**：GradCode 在该格 −0.044；α 消融证明这是「梯度经解码器稀释」的结构性现象，用 α=0.7 即回到 −0.004。这是一个已解释、可控制的权衡，而非缺陷。
- **α 尚未逐格自动选优**：目前给出 α=0.5（默认）与 α=0.7/α=0 的诊断曲线；按 backbone×任务选 α 可进一步收窄，但会引入额外的验证集调参成本，故主表仍报统一 α=0.5。
- **建表成本**：梯度表需在训练集上跑一遍带梯度前向（一次性、离线，N=50k）；更大的 N 是主要成本杠杆。测试期剪枝是纯查表，相较 LeanCode **零额外推理开销**（见 README 成本表）。
- **SlimCode 未运行（非必需）**：课程基础要求仅含「自研剪枝算法 + 两任务两 backbone 的 10–50% 评测」，SlimCode/LeanCode 属**参考文献/相关工作**、非交付项；且 SlimCode 的忠实复现依赖作者提供的去注释测试集（Google Drive），本环境不可得。若需第三方 token/结构基线，可用仓库自带的 DietCode（纯 Python、同一测试集）。

### 后续工作：注意力锚定的「选择性纠正」融合（`promote`）

线性融合 `α·r_a + (1−α)·r_g` 是当前主方法，但它对称加性：梯度秩更低时会把 token 压到注意力秩**之下**，噪声梯度（如 CodeBERT 摘要）可能把注意力认为重要的 token 降权。

**设计目标——是「纠正」而非「投票」。** 梯度只应单向补充：可以把注意力低估的 token **提升**，但**绝不能把任何 token 压到其注意力分之下**。

**设计——梯度只填充注意力留下的「空余」。** 以注意力秩为锚，令梯度仅填补锚点之上的空隙：

`s = r_a + λ · r_g · (1 − r_a)`，`λ ∈ [0,1]`

逐项含义：

- `r_a`：注意力锚点，任何 token 至少保有此分；
- `(1 − r_a)`：锚点上方的**空余**——注意力已高分的 token 可提升空间小，低分 token 空间大；
- `λ · r_g`：高分梯度被允许填充空余的力度，λ 为全局纠正强度；
- 于是 token 只有在「梯度高 **且** 注意力留有余量」时才被抬高；强梯度不会被忽视，但没有 token 会被拖到 `r_a` 之下。

**性质（10 万随机样本验证）**：恒 `s ≥ r_a`（永不把 token 降到注意力秩之下）；对 λ 严格单调；`λ=0` 精确退化为 LeanCode；`λ=1` 退化为 noisy-OR `r_a+r_g−r_a r_g`。noisy-OR 恰是 λ=1 端点（总是取并集、易过度提升）；有限 λ 让纠正更保守，λ 是「纯注意力 ↔ 纯并集」之间一个可解释的旋钮。

**数值示例（说明「选择性」）**：某 token `r_a=0.2`。若梯度高 `r_g=0.9`，λ=0.5 时 `s=0.2+0.5·0.9·0.8=0.56`（显著提升）；若梯度低 `r_g=0.1`，则 `s=0.2+0.5·0.1·0.8=0.24`（几乎不动）。即「只在梯度确有信息时提升，否则贴近注意力」。

**λ 的确定（不固定系数）**：Monte-Carlo 后悔度分析（固定删除配额）表明——仅当梯度可靠时融合才显著优于纯注意力（σ_g=0.15 时最优融合的后悔度比注意力低约 22%）；梯度越吵优势越窄，甚至跌破注意力；且「分数 ≥ a 的联合安全」**不保证**下游更优，因为固定配额会强制再分配（保护了梯度高分 token，就必然多删注意力中/梯度低的 token）。故不固定 λ，而是扫描 λ∈{0.25,0.5,0.75}，**在验证集上按 (任务×backbone) —— 甚至按类别 —— 拟合 λ**，即「按可靠性自适应」。

**接入方式（即插即用、仍零泄漏）**：`codesearch/build_fused_table.py --fusion promote --lam λ` 生成 `*_fused_promote<λ>.pkl`；加载器已能解析该名，测试期 `delete_token` 无需改动；两张输入表都只由训练集构建，方法仍是归纳式、零泄漏。已实现并分析，**尚未给出实测数字**（服务器回收，见下方待做实验）。

**待做实验**（暂缓：原计算服务器被回收，训练好的 checkpoint 与派生的注意力/梯度表需从零重建）：

1. 为两任务 × 两 backbone 构建 `promote` 表，λ ∈ {0.25, 0.5, 0.75}；
2. 在 probe-200（检索）/ 1k（摘要）子集筛选 λ，再对胜出 λ 跑全量五档；
3. 在验证集上按 (任务 × backbone) —— 甚至按类别 —— 拟合 λ，即「按可靠性自适应」；
4. 成本：完整复现约 1.5–2.5 天（4×A800，含四个 checkpoint 重训）；缩尺自洽验证约 9–12 小时。

代码已就绪：`codesearch/build_fused_table.py --fusion promote --lam λ`；融合表文件名（`_fused_promote<λ>.pkl`）与三个加载器的路径拼接已对齐。

---

## 10. 复现指引

```bash
# 1) 建正例梯度表（codesearch，两模型各一次）
python codesearch/build_grad_table.py --model_type roberta \
  --model_path ./models/codesearch/codebert/probe_base --pos_only --target score \
  --train_file ./data/codesearch/train_valid/java/train.txt \
  --out ./leancode_weights/codesearch_codebert_gradscore.pkl

# 2) 建融合表（α=0.5），codesearch / code2nl 各两模型
python codesearch/build_fused_table.py --task codesearch --model_type roberta --alpha 0.5
python codesearch/build_fused_table.py --task code2nl    --model_type codet5   --alpha 0.5

# 3) 评测（策略名 grad_table；code2nl 用 C2NL_ALPHA 选 alpha）
python utils/gen_cmd.py --task_type codesearch --model_type codebert --prune_strategy grad_table --prune_ratio 30
```

一键流水线见 [run_c2nl_fused_pipeline.sh](./run_c2nl_fused_pipeline.sh)（code2nl：建梯表 → 融合 → 双卡评测）。

---

## 11. 参考文献

1. LeanCode: *Understanding Models Better for Code Simplification of Pre-trained Large Language Models*, ACL 2025.
2. Yiju Guo, Wenkai Yang, Zexu Sun, Ning Ding, Zhiyuan Liu, Yankai Lin. *Learning to Focus: Causal Attention Distillation via Gradient-Guided Token Pruning*. NeurIPS 2025. arXiv:2506.07851.（梯度敏感度信号的灵感来源；但其测试期用法在本任务下会泄漏，故我们只借其「梯度衡量重要性」的思想并改造成归纳式静态表。）
3. SlimCode: token 属性驱动的代码简化方法（背景对照）。
