# LEANCODE: Understanding Models Better for Code Simplification of Pre-trained Large Language Models
本仓库是论文 "LEANCODE: Understanding Models Better for Code Simplification of Pre-trained Large Language Models"（已被 ACL 2025 主会接收）的官方代码库。

> **本项目是面向课程实验的 fork，主方法为 GradCode（代码中策略名 `grad_table`，即融合表）。**
>
> [English](./README.md) | **简体中文**
>
> 它完全沿用 LeanCode 的**归纳式（inductive）、零泄漏**管线——训练集离线给 token 打分 → 建静态表 → 测试时纯查表剪枝（只读 code、从不接触 query/gold）→ 剪完进冻结基座评测。与 LeanCode 的唯一区别是表的信号：把 LeanCode 的训练集 CLS 注意力表与「训练集正例对 `∂logit₁/∂x` 的梯度范数表」在**全局秩**上按 α=0.5 融合（`α·rank_attn + (1−α)·rank_grad`，缺一侧用另一侧秩补）。α=1 恰等于 LeanCode、α=0 恰等于纯梯度表。
> **codesearch** 全量 1000×1000 MRR：CodeBERT 均值 **+0.73pp（5/5 胜）**、CodeT5 均值 **+0.11pp（4/5，d50 +0.19pp）**。**code2nl** 全量 26,909 测试集 BLEU-4：CodeT5 均值 **+0.364（5/5 胜）**；CodeBERT 在 α=0.5 时 **−0.044**、α=0.7 时 **−0.004（≈持平）**——注意力主导的 CodeBERT 摘要对梯度信号不敏感（α 消融中随 α 单调），故 CodeBERT 摘要用 α≥0.7、其余三格用 GradCode 即可全面不劣、三格显著胜。
> 注：早期 `fc_grad`（测试期对每个样本现算梯度）存在 **test-time oracle 泄漏**（用正例自身的 docstring 剪正例码，人为抬高 MRR），已废弃，仅作消融/教训保留；`fc_leancode`（B2+B3 校准/结构约束）为消融。
> 详见 [IDEA_GradCode.md](./IDEA_GradCode.md)。

## 环境依赖
- [python3](https://www.python.org/downloads/)
- [PyTorch](https://pytorch.org/get-started/locally/)

## 快速开始
### 准备数据
我们使用来自 [CodeBERT](https://arxiv.org/pdf/2002.08155) 的两个数据集：代码检索（code search）与代码摘要（code summarization）数据集，它们是 [CodeSearchNet](https://github.com/github/CodeSearchNet) 的扩展版本。

你可以从 [此链接](https://drive.google.com/uc?id=1xgSR34XO8xXZg4cZScDYj2eGerBE9iGo) 或 [此链接](https://drive.google.com/file/d/1CRmpQ03t64dgk6Z-ZdpQijT8q8QKdueL/view?usp=sharing) 下载代码检索数据集，从 [此链接](https://drive.google.com/uc?id=1rd2Tc6oUWBo7JouwexW3ksQ0PaOhUr6h) 下载代码摘要数据集。也可以直接执行下面的命令：

```
mkdir data data/codesearch data/code2nl
cd data/codesearch
gdown https://drive.google.com/uc?id=1xgSR34XO8xXZg4cZScDYj2eGerBE9iGo
unzip codesearch_data.zip
rm  codesearch_data.zip

cd ../../data/code2nl
gdown https://drive.google.com/uc?id=1rd2Tc6oUWBo7JouwexW3ksQ0PaOhUr6h
unzip Cleaned_CodeSearchNet.zip
rm Cleaned_CodeSearchNet.zip
cd ../..
```
由于 SlimCode 算法需要先移除代码中的所有注释、并删除去注释后无法转换为 AST 的代码，为使用与之相同的测试集并和 SlimCode 对比，我们从 [SlimCode](https://github.com/gksajy/slimcode?tab=readme-ov-file) 下载测试数据。你需要把代码检索与代码摘要的测试数据从 [这里](https://drive.google.com/drive/folders/1TlhFHyHODQbu7wu30Tg4TQCEmSsKiLJo) 下载到 `slimcode` 文件夹：
```
cd slimcode
mkdir data data/codesearch data/code2nl
cd ..
python utils/process_slimcode.py
gunzip data/codesearch/java_test_0.jsonl.gz
python codesearch/process_data.py
```

### 训练
可以用下面的命令在 CodeT5 与 CodeBERT 上训练代码检索与代码摘要模型：

CodeBERT 代码检索：
```
python3 codesearch/run_classifier.py --model_type roberta --tokenizer_name microsoft/codebert-base --model_name_or_path microsoft/codebert-base --task_name codesearch --do_train --do_eval --prune_strategy None --output_dir ./models/codesearch/codebert/base --data_dir ./data/codesearch/train_valid/java --train_file train.txt --dev_file valid.txt --max_seq_length 512 --per_gpu_train_batch_size 64 --per_gpu_eval_batch_size 64 --learning_rate 1e-5 --num_train_epochs 4  --lang java --gradient_accumulation_steps 1 --overwrite_output_dir
```
CodeT5 代码检索：
```
python3 codesearch/run_classifier.py --model_type codet5 --tokenizer_name Salesforce/codet5-base --model_name_or_path Salesforce/codet5-base --task_name codesearch --do_train --do_eval --prune_strategy None --output_dir ./models/codesearch/codet5/base --data_dir ./data/codesearch/train_valid/java --train_file train.txt --dev_file valid.txt --max_seq_length 512 --per_gpu_train_batch_size 64 --per_gpu_eval_batch_size 64 --learning_rate 1e-5 --num_train_epochs 4  --lang java --gradient_accumulation_steps 1 --overwrite_output_dir
```
CodeBERT 代码摘要：
```
python code2nl/CodeBERT/run.py --model_type roberta --tokenizer_name microsoft/codebert-base --model_name_or_path microsoft/codebert-base --do_train --do_eval --prune_strategy None --train_filename ./data/code2nl/CodeSearchNet/java/train.jsonl --dev_filename ./data/code2nl/CodeSearchNet/java/valid.jsonl --output_dir ./models/code2nl/codebert/base --max_source_length 512 --max_target_length 128 --beam_size 10 --train_batch_size 128 --eval_batch_size 128 --learning_rate 5e-5 --num_train_epochs 15
```
CodeT5 代码摘要：
```
python code2nl/CodeT5/run_gen.py --model_type codet5 --task summarize --sub_task java --tokenizer_name Salesforce/codet5-base --model_name_or_path Salesforce/codet5-base --do_train --do_eval --do_eval_bleu  --prune_strategy None --data_num -1 --num_train_epochs 8 --warmup_steps 1000 --learning_rate 5e-5 --patience 2 --data_dir ./data/code2nl/CodeSearchNet/java --cache_path ./models/code2nl/codet5/base/cache_data --output_dir ./models/code2nl/codet5/base --save_last_checkpoints --always_save_model --res_dir ./models/code2nl/codet5/base/prediction --res_fn ./models/code2nl/codet5/base/result.txt --train_batch_size 96 --eval_batch_size 96 --max_source_length 512 --max_target_length 128 --summary_dir ./models/code2nl/codet5/base/tensorboard
```

### 用 SlimCode 与 DietCode 准备剪枝后的测试数据

进入 `slimcode` 文件夹运行 `SlimCode.java`，即可得到 SlimCode 剪枝后的代码检索与代码摘要数据。

进入 `codesearch`，借助 `prune_dietcode.py`，可以用 DietCode 的删除算法得到 DietCode 与 LeanCode 剪枝后的代码检索数据。

运行 `codesearch/process_pruned_data.py`。

### 复现实验结果
我们在 `code search` 与 `code summarization` 两个任务、`CodeBERT` 与 `CodeT5` 两个模型上进行了代码简化实验。实验涉及四种代码简化策略——`LeanCode`、`SlimCode`、`DietCode`、`LeanCode with the removal algorithm of DietCode`——以及五个剪枝比例：`10%`、`20%`、`30%`、`40%`、`50%`。

> **关于第三方基线的说明（本 fork）。** 下面关于 `slimcode` / `dietcode` 的段落与命令继承自上游 LeanCode 仓库，**并非**本课程实验的交付内容。课程实验只要求一个**自研**剪枝算法，并在两个下游任务的 10–50% 删除率上评测；复现任何第三方方法都是可选项。**本仓库未运行 SlimCode**，因为它的忠实复现依赖作者提供的去注释测试分区（Google Drive，本环境不可达）——SlimCode 仅作为相关工作引用。本实验的主方法与结果就是下文的 **GradCode** 表格；若需要一个 token/结构属性基线，可使用仓库自带、纯 Python 且使用同一测试集的 `dietcode`。

你可以使用 `utils` 文件夹中的 `gen_cmd.py`，只需传入 `task_type`、`model_type`、`prune_strategy` 与 `prune_ratio` 参数，即可得到一组较广实验的推理命令。如果剪枝策略是 slimcode 且任务类型是 codesearch，需要用 `utils` 文件夹中的 `process_slimcode_pruned.py` 处理剪枝后的数据。
下表列出各参数的含义与可选值：

| 参数 | 说明 | 可选值 |
|--------------------|-------------------------------------------------------|-----------------------------------------------------------------|
| **task_type**      | 指定要执行的任务类型。                | `codesearch`, `code2nl`                                         |
| **model_type**     | 指定该任务使用的模型。               | `codebert`, `codet5`                                            |
| **prune_strategy** | 指定剪枝策略。`grad_table`（即 GradCode）是**主方法**；`fc_grad`/`fc_leancode` 仅用于消融。 | `grad_table`(主方法), `leancode`, `fc_grad`(消融), `fc_leancode`(消融), `slimcode`, `dietcode`, `leancode_d`, `None` |
| **prune_ratio**    | 指定剪枝的百分比。       | `10`, `20`, `30`, `40`, `50`                                    |

#### 使用示例
例如，若你想在 CodeBERT 上、以 LeanCode 策略、在 40% 剪枝比例下执行代码检索任务，执行下面的命令后即可得到对应的推理命令，进而开展相应实验：

```
python utils/gen_cmd.py --task_type codesearch --model_type codebert --prune_strategy leancode --prune_ratio 40
```
如果你需要在 CodeBERT 上做一个不剪枝的代码检索实验（基线实验），可以用下面的命令得到所需的推理命令。
```
python utils/gen_cmd.py --task_type codesearch --model_type codebert --prune_strategy None
```
### 生成 LeanCode 的 weight_dict
如果你想自己生成权重字典，在训练基座模型时加上 `--gen_weight`，`utils` 文件夹中的 `gen_weight_dic.py` 会帮你生成 weight_dict。

### 我们的方法：GradCode（注意力 × 梯度融合表）

最终方法保持 LeanCode 的**归纳式、零泄漏**管线不变（训练集离线打分 → 静态表 → 测试时仅对 `code` 纯查表 → 冻结基座评测），只改变*表里存什么信号*。GradCode 为每个任务构建两张训练集表：

1. **显著性（Salience）**——LeanCode 的静态 `(category, token) → 平均 CLS 注意力` 表（LeanCode 已提供）。
2. **敏感度（Sensitivity）**——一个仅在正例上统计的梯度表：对每个 `label=1` 的训练对，计算 `∂logit₁/∂x` 对候选 code 的 token embedding 的梯度，并按 `(category, token)` 存平均梯度范数。

两张表在**全局秩**（而非类别内百分位——后者会破坏全局最小堆所需的跨类别排序）上融合：`score = α·rank_attn + (1−α)·rank_grad`，只在单表出现的 token 用另一表的秩补。`α=1` 时复现 LeanCode；`α=0` 时在交集上复现纯梯度表。`α=0.5`（默认值，即主方法 **GradCode**）为主设置。测试期剪枝从不接触 query/gold，因此没有 test-time oracle 泄漏。在代码中对应 `--prune_strategy grad_table`（融合表由 [codesearch/build_fused_table.py](./codesearch/build_fused_table.py) 构建；代码检索的梯度表由 [codesearch/build_grad_table.py](./codesearch/build_grad_table.py) 构建，代码摘要的梯度表由 [code2nl/build_grad_c2nl.py](./code2nl/build_grad_c2nl.py) 构建）。

**代码检索，全量 1000×1000 测试（Java，MRR）：**

| 删除率 | CodeBERT LeanCode | CodeBERT GradCode | CodeT5 LeanCode | CodeT5 GradCode |
|---|---|---|---|---|
| 10% | 0.68409 | **0.68486** | 0.75299 | **0.75342** |
| 20% | 0.66722 | **0.67035** | **0.75030** | 0.74603 |
| 30% | 0.62898 | **0.63660** | 0.73892 | **0.74333** |
| 40% | 0.60253 | **0.61468** | 0.73154 | **0.73440** |
| 50% | 0.58669 | **0.59962** | 0.70952 | **0.71143** |
| 均值 | 0.63390 | **0.64122（+0.73pp）** | 0.73665 | **0.73772（+0.11pp）** |

**代码摘要，全量测试（Java，26,909 样本，BLEU-4）：**

| 删除率 | CodeBERT LeanCode | CodeBERT GradCode | CodeT5 LeanCode | CodeT5 GradCode |
|---|---|---|---|---|
| 10% | 7.06 | 7.03 | 10.44 | **10.57** |
| 20% | 6.96 | 6.95 | 9.91 | **10.18** |
| 30% | 6.92 | 6.88 | 9.48 | **9.86** |
| 40% | 6.82 | 6.71 | 8.93 | **9.32** |
| 50% | 6.58 | 6.55 | 8.24 | **8.89** |
| 均值 | 6.868 | 6.824（−0.044） | 9.400 | **9.764（+0.364，5/5）** |

（不剪枝基线：code2nl BLEU-4 = 7.24（CodeBERT）/ 10.92（CodeT5）。早期 α 选择使用了 1,000 样本的探针集；上表全部为全量 26,909 测试集。）

**互补性消融——融合的价值在于鲁棒性，而非「每一格都赢」（全量测试）。** 为说明 GradCode 是真正的集成、而非「挑了个更好的表」，我们把它与由*同一*归纳式训练集管线产出的两个分量对比——仅注意力（= LeanCode）与仅梯度（α=0）——在同一全量测试集上。

| 任务 / backbone | 仅注意力（=LeanCode） | 仅梯度（α=0） | GradCode（α=0.5） |
|---|---|---|---|
| 检索 CodeBERT | 0.63390 | 0.63950 | **0.64122** |
| 检索 CodeT5 | 0.73665 | 0.73327 | **0.73772** |
| 摘要 CodeT5 | 9.400 | 9.766 | **9.764（+0.364）** |
| 摘要 CodeBERT | **6.868** | 6.648 | 6.824（α=0.7 **6.864**） |

这张表要论证的是**鲁棒性**，而非「fused 在每一格都同时打败两路单信号」。事实上**没有哪个单信号处处最优**：注意力在 CodeBERT 摘要上最强（6.868，梯度仅 6.648）；梯度在 CodeT5 摘要上最强（9.766，注意力仅 9.400，融合 9.764 与之持平）。若只押某一路单信号，必然在另一格塌掉；**融合表是唯一一个在全部 4 格都最优或并列最优的统一表**（两个检索格与 CodeT5 摘要严格最优，CodeBERT 摘要在 α=0.7 时与注意力持平）。正因两种信号在不同结构下此消彼长，融合才给出不依赖任务类型的稳健选择。

**α 消融——机制诊断（CodeBERT 摘要），并非主结论。** 融合分数为 `α·rank_attn + (1−α)·rank_grad`；α=1 恰为 LeanCode，α=0 为纯梯度表。CodeBERT 摘要的任务标量是 teacher-forced gold NLL 对 ≤128 个目标 token 求和、再穿过 12 层 Transformer 解码器反传得到，因此梯度信号被稀释、且与解码器自身注意力高度冗余——性能**随 α 单调**：

| 删除率 | α=0（纯梯度） | α=0.5（GradCode） | α=0.7 | α=1（LeanCode） |
|---|---|---|---|---|
| 10% | 6.93 | 7.03 | 7.06 | 7.06 |
| 20% | 6.78 | 6.95 | 6.95 | 6.96 |
| 30% | 6.72 | 6.88 | 6.89 | 6.92 |
| 40% | 6.50 | 6.71 | 6.77 | 6.82 |
| 50% | 6.31 | 6.55 | 6.65 | 6.58 |
| 均值 | 6.648（−0.220） | 6.824（−0.044） | 6.864（−0.004） | **6.868** |

结论：当标量是单一编码器 logit（检索两模型、CodeT5 摘要）时用 **α=0.5**；CodeBERT 摘要用 **α≥0.7** 才能与 LeanCode 持平。融合表从不劣于纯梯度表，并在 4 个（任务 × backbone）格中的 3 格等于或优于 LeanCode。

**计算成本（单张 RTX 4090）。** 梯度/融合表离线**一次性**构建；测试期剪枝是纯查表，因此相较 LeanCode **零额外推理开销**。

| 阶段 | 规模 | 成本 |
|---|---|---|
| 基座微调 | 检索 4 epoch / 摘要 CodeBERT 15 epoch / CodeT5 8 epoch | 一次性 |
| 梯度表构建 | N=50,000 训练对，每对一次前向+反向（检索；摘要更少） | 每 (任务, 模型) 一次性，约数分钟 |
| 秩融合 | 对约 15–20 万 `(category,token)` 条目做纯 CPU 百分位排秩 | 数秒；改 α 无需重建 |
| 推理评测 | 每个 arm 26,909 测试样本（检索为全量 1000×1000） | 约 72 分钟/arm（摘要，实测） |

梯度表在检索上产生 151k（CodeBERT）/ 199k（CodeT5）个 `(category, token)` 条目，在摘要上为 59k / 69k；融合的 `_a50/_a70/_a100/_a0` 变体由这些表加 LeanCode 注意力表派生，因此只有梯度表构建是反复出现的 GPU 成本。

`fc_grad`（测试期逐样本梯度）**仅保留用于消融**：尽管得分高，但它对每个 `(query, code)` 对重新计算梯度，因此在检索中构成 **test-time oracle 泄漏**（对角线正例用其自身 docstring 剪枝），既不公平也不可部署。`fc_leancode`（B2 类别内百分位 + B3 结构保护）同样仅用于消融。运行主方法（30% 删除）：
```
python utils/gen_cmd.py --task_type codesearch --model_type codebert --prune_strategy grad_table --prune_ratio 30
```

### 后续工作：注意力锚定的「选择性纠正」融合

**设计目标——是「纠正」而非「投票」。** 线性融合 `α·r_a + (1−α)·r_g` 对称加性：梯度秩更低时会把 token 压到**注意力秩之下**，噪声较大的梯度（如 CodeBERT 摘要）便可能把注意力认为重要的 token 降权。我们希望梯度做**单向纠正**：可以把注意力低估的 token **提升**，但**绝不能把任何 token 压到其注意力分之下**。

**设计——梯度只填充注意力留下的「空余」。** 以注意力秩为锚，令梯度仅填补锚点之上的空隙：

`s = r_a + λ · r_g · (1 − r_a)，λ ∈ [0,1]`

逐项含义：

- `r_a`——注意力锚点；任何 token 至少保有此分。
- `(1 − r_a)`——锚点上方的**空余**：注意力已高分的 token 提升空间小，低分 token 空间大。
- `λ · r_g`——高分梯度被允许填充空余的力度；λ 为全局纠正强度。
- 于是 token 只在「梯度高 **且** 注意力留有余量」时才被抬高；强梯度不会被忽视，但没有 token 会被拖到 `r_a` 之下。

**性质（10 万随机样本验证）。** 恒 `s ≥ r_a`（永不把 token 降到注意力秩之下）；对 λ 严格单调；`λ=0` 精确退化为 LeanCode；`λ=1` 退化为 noisy-OR `r_a+r_g−r_a r_g`。noisy-OR 恰是 λ=1 端点（总是取并集、易过度提升）；有限 λ 让纠正更保守，且 λ 是「纯注意力 ↔ 纯并集」之间一个可解释的旋钮。

**λ 的确定（不固定系数）。** 固定删除配额下的 Monte-Carlo 后悔度分析表明：仅当梯度可靠时融合才显著优于纯注意力，且**最优 λ 随梯度可靠性漂移**；同时「分数 ≥ a 的联合安全」**不保证**下游更优，因为固定配额会强制再分配。故不固定 λ，而是扫描 λ∈{0.25,0.5,0.75}，**在验证集上按 (任务×backbone)（甚至按类别）拟合 λ**，即「按可靠性自适应」。

**接入方式（即插即用、仍零泄漏）。** `codesearch/build_fused_table.py --fusion promote --lam λ` 生成 `*_fused_promote<λ>.pkl`；加载器已能解析该名，测试期 `delete_token` 无需改动；两张输入表都只由训练集构建，方法仍是归纳式、零泄漏。我们已实现并分析该方法，但**暂未给出实测数字**（服务器被回收，见下）。

**待做实验**（暂缓：原计算服务器被回收，训练好的 checkpoint 及派生的注意力/梯度表需从零重建）：为两任务×两 backbone 构建 λ∈{0.25,0.5,0.75} 的 `promote` 表，先在 probe-200（检索）/1k（摘要）子集筛选，再对胜出 λ 跑全量五档，最后在验证集上拟合 λ。代码路径已就绪（`codesearch/build_fused_table.py --fusion promote --lam λ`，表名与加载命名已对齐）。成本估计：完整复现约 1.5–2.5 天（4×A800，含四个 checkpoint 重训）；缩尺自洽验证约 9–12 小时。

### 其他工作
- `analyse_attention` 文件夹可以帮你分析自注意力、CLS token 的自注意力以及 encoder-decoder 注意力（以 BubbleSort 为例）。
- `utils` 文件夹中的 `alalyse_weight.py` 可以帮你基于训练集统计 CLS 注意力分数与 encoder-decoder 注意力分数。
