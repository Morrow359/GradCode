# GradCode：面向代码简化的梯度导向 Token 剪枝

> 课程实验「预训练大语言模型的代码简化」的 Idea 设计文档。
> 主方法：**GradCode**（代码中策略名保持 `fc_grad`）。基线：LeanCode（ACL 2025）。消融：FC-LeanCode 的 B2/B3 校准与结构约束。

---

## 1. 一句话概述

在代码简化任务中，把 LeanCode 的「静态 (token, 类别) 注意力查表」替换为 **LeaF 式、由任务梯度驱动的实例级 token 重要性打分**（GradCode），在保持推理期无标签、低成本的前提下，让重要性估计对每个样本自适应、跨语句类别可比、且不受长尾 token 拖累。

---

## 2. 背景与任务

预训练代码模型（CodeBERT、CodeT5）输入长度上限约 512 token，且注意力计算随序列长度二次增长。代码中存在大量对下游任务冗余的 token，因此在尽量保住下游效果的前提下减少输入 token 具有实际价值。

本实验在 Java 子集上，评估删除 10%–50% token 对两个下游任务的影响：

- **代码检索（codesearch）**：CodeBERT 编码器，指标 MRR。
- **代码摘要（code2nl）**：CodeBERT+Transformer 解码器、CodeT5，指标 BLEU-4。

现有方法分两类：基于 token 属性的 SlimCode、基于模型知识的 LeanCode。LeanCode 通常更强，但存在结构性的弱点，正是本工作的切入点。

---

## 3. 基线 LeanCode 的机制与弱点

**机制**：在训练集上统计「(语句类别, token) → 该 token 的平均 CLS 注意力」，得到一个静态查表 `weight_dict`；推理时把候选 token 的分数压入同一个全局最小堆，优先删除低分 token。

**弱点**：

1. **静态、非实例自适应**：同一 token 在任何代码片段中的重要性被固定，忽略上下文。
2. **单层 / 平均注意力有噪声**：平均 CLS 注意力不一定反映该 token 对当前任务的贡献。
3. **跨类别不可比**：22 个语句类别的注意力量纲差异极大（如 `method` 类的中位数约为 `case` 类的 ~40 倍），直接混入一个全局堆会让低 scale 类别几乎垄断被删名额。
4. **长尾 / 未见 token 不可靠**：查表缺失的 token 往往被赋予固定默认值，删/留都不合理。

---

## 4. Idea：迁移 LeaF 的「梯度导向 Token 剪枝」模块

**来源论文**
- *Learning to Focus: Causal Attention Distillation via Gradient-Guided Token Pruning*（LeaF）
- 作者：Yiju Guo, Wenkai Yang, Zexu Sun, Ning Ding, Zhiyuan Liu, Yankai Lin
- 会议：NeurIPS 2025（arXiv:2506.07851）

**LeaF 原本做什么**：用梯度对比定位与因果关联有关的 *confounding tokens*，在蒸馏过程中删除这些 token 作为干预，引导 student 把注意力对齐到 teacher 真正关注的关键上下文。

**我们迁移的模块**：只取其**「以梯度敏感度衡量 token 重要性、并据此剪枝」**这一核心模块，而非整套 teacher–student 因果蒸馏框架。把它作为代码简化的 token 重要性打分器，替换 LeanCode 的静态查表。

**动机**：梯度敏感度是**样本级、任务导向、推理期无标签**的信号。它在一次前向中按当前样本现算，天然同时缓解上面的四个弱点——实例自适应、反映真实任务贡献、按实例归一化后跨类别可比、对未见 token 同样有定义。

---

## 5. 方法设计

### 5.1 主方法 GradCode（策略名 `fc_grad`）

实现见 [`codesearch/grad_prune.py`](./codesearch/grad_prune.py)。

1. **候选集合**：第二序列（候选代码）的真实 token，排除开头的 `[CLS]` 与末尾的 `[SEP]`。
2. **重要性打分**：对输入执行一次**带梯度**前向，取任务信号
   `s = logit₁ − logit₀`（codesearch 的匹配决策 margin），对 token embedding 求梯度，取每个 token 的梯度范数 `‖∂s/∂x_i‖` 作为重要性。`s` 是模型自身预测构造的，**不需要标签**（LeaF 原方法是 teacher–student 对比，我们改造为单模型自监督）。
3. **实例内归一化**：对同一实例候选 token 的重要性做 min-max 归一化，得到 [0,1] 分数，消除实例间尺度差异。
4. **删除**：按分数从低到高删除，使候选 token 保留到 `ratio` 比例（如删除 30% 即 `ratio=0.7`）。
5. **结构保护**：由 `{} () [] ; ,` 等纯结构分隔符组成的 token 硬保护，保证语法骨架不被破坏。
6. **两次前向**：第一次带梯度算重要性，第二遍在剪枝后的输入上取任务 logits，保证下游预测基于真实简化后的序列。

### 5.2 消融模块 FC-LeanCode（策略名 `fc_leancode`，**不作为主方法**）

在 LeanCode 的静态查表框架内做两点改造，用于验证「只改打分/保护、不换信号来源」是否足够：

- **B2 跨类别校准**：把每个 token 的分数换为其**类别内百分位**（scale-free），使 22 类可比；查表缺失的未见 token 赋 0.3 百分位（当作「可删」而非钉死）。
- **B3 结构约束**：结构分隔符、`<s>/</s>`、以及语句首 token（`if`/`return`/`public` 等承载语义的关键字）设为最高分，仅作最后才删的后备。

**结论先行**：B2+B3 与 LeanCode 基本持平（见第 7、8 节），说明**仅做校准与结构保护不足以提升**，真正带来增益的是 GradCode 更换了重要性信号的来源。因此 B2+B3 保留为消融证据，主方法定为 GradCode。

---

## 6. 实验设计（小规模对比）

| 维度 | 设置 |
|---|---|
| 任务 | codesearch（Java） |
| 模型 | CodeBERT-base，`max_seq_length=512` |
| 指标 | MRR |
| 训练 / 验证 | 12,400 对 / 1,000 对 |
| 测试 | 100 query × 100 code = 10,000 对 |
| 训练 | 3 epoch，lr=1e-5，batch=16，seed=42 |
| 删除率 | 10% / 20% / 30% / 40% / 50% |
| 对比 | None（不剪枝）、LeanCode、FC-LeanCode(B2+B3)、GradCode |

设计要点：测试集采用方阵（G×G）排列以正确计算 MRR；同一份训练好的基座模型用于所有剪枝策略的推理，确保对比公平。

---

## 7. 实验结果（MRR）

| 删除率 | 无剪枝 None | LeanCode | FC-LeanCode (B2+B3) | **GradCode（主方法）** |
|---|---|---|---|---|
| 0% | **0.5645** | — | — | — |
| 10% | | 0.5441 | 0.5528 | **0.5961** |
| 20% | | 0.5414 | 0.5351 | **0.5517** |
| 30% | | 0.5398 | 0.5247 | **0.5513** |
| 40% | | 0.4875 | 0.4952 | **0.5236** |
| 50% | | 0.4986 | 0.4990 | 0.4971 |
| **平均** | | 0.5223 | 0.5213 | **0.5439** |

相对 LeanCode 的增益（百分点，正为更好）：

| 删除率 | FC-LeanCode (B2+B3) | GradCode |
|---|---|---|
| 10% | +0.87 | **+5.20** |
| 20% | −0.64 | **+1.02** |
| 30% | −1.52 | **+1.15** |
| 40% | +0.77 | **+3.61** |
| 50% | +0.04 | −0.15 |
| 平均 | −0.10 | **+2.16** |

---

## 8. 分析与结论

1. **GradCode 是增益主来源**：5 档中 4 档优于 LeanCode，平均 +2.16pp；10% 删除时 MRR 0.5961 甚至**超过不剪枝基线 0.5645**，说明适度删除冗余 token 具有去噪 / 正则作用。
2. **B2+B3 单独无效**：与 LeanCode 持平，30% 时反而略低。这说明问题不在「分数怎么归一 / 结构怎么保护」，而在**重要性信号本身是否忠实于任务**。换用实例级任务梯度后效果显著提升，验证了我们的假设。
3. **高删除率趋同**：50% 时各策略 MRR 都收敛到 ~0.497–0.499，此时退化主要由信息破坏决定，打分方式差异被淹没。

---

## 9. 局限与后续工作

- **覆盖不全**：目前仅完成 codesearch + CodeBERT；code2nl 与 CodeT5 尚未跑，结论以趋势表述为宜。
- **规模较小**：12.4k 训练 / 1 万测试对，存在小样本方差，精确数值仅供参考。
- **推理开销**：GradCode 需要额外一次带梯度前向来计算重要性，需在实际部署中权衡；可探索用更浅层梯度或缓存近似。
- **可拓展**：可将梯度目标从 margin 换成其他任务信号（代码已支持 `FC_GRAD_TARGET`）；与 B2 校准、结构保护是否叠加有增益，值得在大规模上复测。

---

## 10. 复现指引

训练基座（与上游一致）：

```bash
python3 codesearch/run_classifier.py --model_type roberta \
  --tokenizer_name microsoft/codebert-base --model_name_or_path microsoft/codebert-base \
  --task_name codesearch --do_train --do_eval --prune_strategy None \
  --output_dir ./models/codesearch/codebert/base \
  --data_dir ./data/codesearch/train_valid/java --train_file train.txt --dev_file valid.txt \
  --max_seq_length 512 --per_gpu_train_batch_size 16 --learning_rate 1e-5 \
  --num_train_epochs 3 --lang java --gradient_accumulation_steps 1 --overwrite_output_dir
```

生成主方法（30% 删除）推理命令：

```bash
python utils/gen_cmd.py --task_type codesearch --model_type codebert --prune_strategy fc_grad --prune_ratio 30
```

---

## 11. 参考文献

1. LeanCode: *Understanding Models Better for Code Simplification of Pre-trained Large Language Models*, ACL 2025.
2. Yiju Guo, Wenkai Yang, Zexu Sun, Ning Ding, Zhiyuan Liu, Yankai Lin. *Learning to Focus: Causal Attention Distillation via Gradient-Guided Token Pruning*. NeurIPS 2025. arXiv:2506.07851.
3. SlimCode: token 属性驱动的代码简化方法（作为背景对照）。
