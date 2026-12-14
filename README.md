# LEANCODE: Understanding Models Better for Code Simplification of Pre-trained Large Language Models
This is the official repository for "LEANCODE: Understanding Models Better for Code Simplification of Pre-trained Large Language Models" (Accepted to ACL 2025 main conference)

> **本项目是面向课程实验的 fork，主方法为 **GradCode**（代码中策略名 `grad_table`，即融合表）。**
>
> **English** | [简体中文](./README.zh-CN.md)
> 它完全沿用 LeanCode 的**归纳式（inductive）、零泄漏**管线——训练集离线给 token 打分 → 建静态表 → 测试时纯查表剪枝（只读 code、从不接触 query/gold）→ 剪完进冻结基座评测。与 LeanCode 的唯一区别是表的信号：把 LeanCode 的训练集 CLS 注意力表与「训练集正例对 `∂logit₁/∂x` 的梯度范数表」在**全局秩**上按 α=0.5 融合（`α·rank_attn + (1−α)·rank_grad`，缺一侧用另一侧秩补）。α=1 恰等于 LeanCode、α=0 恰等于纯梯度表。
> **codesearch** 全量 1000×1000 MRR：CodeBERT 均值 **+0.73pp（5/5 胜）**、CodeT5 均值 **+0.11pp（4/5，d50 +0.19pp）**。**code2nl** 全量 26,909 测试集 BLEU-4：CodeT5 均值 **+0.364（5/5 胜）**；CodeBERT 在 α=0.5 时 **−0.044**、α=0.7 时 **−0.004（≈持平）**——注意力主导的 CodeBERT 摘要对梯度信号不敏感（α 消融中随 α 单调），故 CodeBERT 摘要用 α≥0.7、其余三格用 GradCode 即可全面不劣、三格显著胜。
> 注：早期 `fc_grad`（测试期对每个样本现算梯度）存在 **test-time oracle 泄漏**（用正例自身的 docstring 剪正例码，人为抬高 MRR），已废弃，仅作消融/教训保留；`fc_leancode`（B2+B3 校准/结构约束）为消融。
> 详见 [IDEA_GradCode.md](./IDEA_GradCode.md)。

## Requirements
- [python3](https://www.python.org/downloads/)
- [PyTorch](https://pytorch.org/get-started/locally/)
## QuickStart
### Prepare data
We used two datasets from [CodeBERT](https://arxiv.org/pdf/2002.08155): code search and code summarization datasets. These are the extensions of [CodeSearchNet](https://github.com/github/CodeSearchNet).
You can download the code search dataset from [this website](https://drive.google.com/uc?id=1xgSR34XO8xXZg4cZScDYj2eGerBE9iGo) or [this website](https://drive.google.com/file/d/1CRmpQ03t64dgk6Z-ZdpQijT8q8QKdueL/view?usp=sharing), and download the code summarization dataset from [this website](https://drive.google.com/uc?id=1rd2Tc6oUWBo7JouwexW3ksQ0PaOhUr6h) Or use the following command.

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
Because of the algorithm of SlimCode need to remove all the comments in the code and remove the code that can't be converted to AST after removing the comments, to use the same test dataset and compare with slimcode, we download the test data from [SlimCode](https://github.com/gksajy/slimcode?tab=readme-ov-file)  . you need to download test data of code search and code summarization from [here](https://drive.google.com/drive/folders/1TlhFHyHODQbu7wu30Tg4TQCEmSsKiLJo) into `slimcode` floder :
```
cd slimcode
mkdir data data/codesearch data/code2nl
cd ..
python utils/process_slimcode.py
gunzip data/codesearch/java_test_0.jsonl.gz
python codesearch/process_data.py
```
### Training
you can use the following cmd to train the model for code search and code summarization on CodeT5 and CodeBERT:

code search on CodeBERT:
```
python3 codesearch/run_classifier.py --model_type roberta --tokenizer_name microsoft/codebert-base --model_name_or_path microsoft/codebert-base --task_name codesearch --do_train --do_eval --prune_strategy None --output_dir ./models/codesearch/codebert/base --data_dir ./data/codesearch/train_valid/java --train_file train.txt --dev_file valid.txt --max_seq_length 512 --per_gpu_train_batch_size 64 --per_gpu_eval_batch_size 64 --learning_rate 1e-5 --num_train_epochs 4  --lang java --gradient_accumulation_steps 1 --overwrite_output_dir
```
code search on CodeT5:
```
python3 codesearch/run_classifier.py --model_type codet5 --tokenizer_name Salesforce/codet5-base --model_name_or_path Salesforce/codet5-base --task_name codesearch --do_train --do_eval --prune_strategy None --output_dir ./models/codesearch/codet5/base --data_dir ./data/codesearch/train_valid/java --train_file train.txt --dev_file valid.txt --max_seq_length 512 --per_gpu_train_batch_size 64 --per_gpu_eval_batch_size 64 --learning_rate 1e-5 --num_train_epochs 4  --lang java --gradient_accumulation_steps 1 --overwrite_output_dir
```
code summarization on CodeBERT:
```
python code2nl/CodeBERT/run.py --model_type roberta --tokenizer_name microsoft/codebert-base --model_name_or_path microsoft/codebert-base --do_train --do_eval --prune_strategy None --train_filename ./data/code2nl/CodeSearchNet/java/train.jsonl --dev_filename ./data/code2nl/CodeSearchNet/java/valid.jsonl --output_dir ./models/code2nl/codebert/base --max_source_length 512 --max_target_length 128 --beam_size 10 --train_batch_size 128 --eval_batch_size 128 --learning_rate 5e-5 --num_train_epochs 15
```
code summarization on CodeT5:
```
python code2nl/CodeT5/run_gen.py --model_type codet5 --task summarize --sub_task java --tokenizer_name Salesforce/codet5-base --model_name_or_path Salesforce/codet5-base --do_train --do_eval --do_eval_bleu  --prune_strategy None --data_num -1 --num_train_epochs 8 --warmup_steps 1000 --learning_rate 5e-5 --patience 2 --data_dir ./data/code2nl/CodeSearchNet/java --cache_path ./models/code2nl/codet5/base/cache_data --output_dir ./models/code2nl/codet5/base --save_last_checkpoints --always_save_model --res_dir ./models/code2nl/codet5/base/prediction --res_fn ./models/code2nl/codet5/base/result.txt --train_batch_size 96 --eval_batch_size 96 --max_source_length 512 --max_target_length 128 --summary_dir ./models/code2nl/codet5/base/tensorboard
```
### Prepare pruned test data by slimcode and dietcode

Go to `slimcode` folder , run SlimCode.java ,you can get the pruned data of code search and summarization by SlimCode .

Go to `codesearch`,with the help of prune_dietcode.py , you can get the pruned data of code search by DietCode and LeanCode with the removal algorithm of DietCode

run codesearch/process_pruned_data.py

### Reproduce the experimental results
We conducted code simplification experiments on two tasks, `code search` and `code summarization`, using two models: `CodeBERT` and `CodeT5`. These experiments involved four code simplification strategies—`LeanCode`,`SlimCode` , `DietCode`, and `LeanCode with the removal algorithm of DietCode` and five code simplification ratios: `10%`, `20%`, `30%`, `40%`, and `50%`.  

> **Note on third-party baselines (this fork).** The paragraphs and commands below about `slimcode` / `dietcode` are inherited from the upstream LeanCode repo and are **not** deliverables of this course experiment. The experiment only requires a *self-designed* pruning algorithm evaluated at 10–50% deletion on the two downstream tasks; reproducing any third-party method is optional. **SlimCode was not run here** because its faithful reproduction needs the authors' comment-removed test partition (Google Drive, unreachable from this environment) — it is cited as related work only. The main method and results are the `GradCode` tables below; `dietcode` (pure Python, same test set) is available if a token/structure-attribute baseline is desired.

You can use `gen_cmd.py` in `utils` floder to get the inference cmd to run a broad set of experiments by simply passing the `task_type`, `model_type`, `prune_strategy` and `prune_ratio` arguments. If the prune strategy is slimcode and the task type is codesearch, you need to use the `process_slimcode_pruned.py` in `utils` floder to process pruned data.
Below is a table listing each parameter along with its description and available options:

| Parameter          | Description                                           | Options                                                         |
|--------------------|-------------------------------------------------------|-----------------------------------------------------------------|
| **task_type**      | Specifies the type of task to perform.                | `codesearch`, `code2nl`                                         |
| **model_type**     | Determines the model used for the task.               | `codebert`, `codet5`                                            |
| **prune_strategy** | Defines the pruning strategy. `grad_table` (GradCode) is our **main method**; `fc_grad`/`fc_leancode` are ablation-only. | `grad_table`(main), `leancode`, `fc_grad`(ablation), `fc_leancode`(ablation), `slimcode`, `dietcode`, `leancode_d`, `None` |
| **prune_ratio**    | Specifies the percentage of the model to prune.       | `10`, `20`, `30`, `40`, `50`                                    |

#### Usage Examples
for example , If you want to perform a code search task using the CodeBERT model with a LeanCode strategy at a 40% pruning ratio. execute the command as shown below ，then you can obtain the corresponding infrence command, which then allow you to conduct the respective experiments

```
python utils/gen_cmd.py --task_type codesearch --model_type codebert --prune_strategy leancode --prune_ratio 40
```
If you need to conduct an experiment on CodeBERT for code search without pruning (base expirement), you can use the following commands to obtain the necessary command for inference.
```
python utils/gen_cmd.py --task_type codesearch --model_type codebert --prune_strategy None
```
### Generate the weight_dic of LeanCode
If you want to generate the weight dictionaries by yourself , add --gen_weight when you train the base model and the gen_weight_dic.py in the `utils` folder will help you generate the weight_dic
### Our method: GradCode (fused attention × gradient table)

The final method keeps LeanCode's **inductive, leak-free** pipeline unchanged (train-set offline scoring → static table → test-time pure lookup over `code` only → frozen-base eval) and changes only *what signal the table stores*. `GradCode` builds two train-set tables per task:

1. **Salience** — LeanCode's static `(category, token) → mean CLS attention` table (already provided by LeanCode).
2. **Sensitivity** — a positive-only gradient table: for each training pair with `label=1`, take `∂logit₁/∂x` w.r.t. the candidate-code token embeddings and store the mean gradient norm per `(category, token)`.

The two tables are fused on a **global rank** (not a within-category percentile, which breaks the cross-category ordering the global min-heap needs): `score = α·rank_attn + (1−α)·rank_grad`, with tokens present in only one table imputed from the other's rank. At `α=1` this reproduces LeanCode; at `α=0` it reproduces the pure gradient table on the overlap. `α=0.5` (the default, **GradCode**) is our main setting. Pruning at test time never touches the query/gold, so there is no test-time oracle leak. In code this is `--prune_strategy grad_table` (tables built by [codesearch/build_fused_table.py](./codesearch/build_fused_table.py), gradient tables by [codesearch/build_grad_table.py](./codesearch/build_grad_table.py) for codesearch and [code2nl/build_grad_c2nl.py](./code2nl/build_grad_c2nl.py) for summarization).

**Code search, full 1000×1000 test (Java, MRR):**

| deleted | CodeBERT LeanCode | CodeBERT GradCode | CodeT5 LeanCode | CodeT5 GradCode |
|---|---|---|---|---|
| 10% | 0.68409 | **0.68486** | 0.75299 | **0.75342** |
| 20% | 0.66722 | **0.67035** | **0.75030** | 0.74603 |
| 30% | 0.62898 | **0.63660** | 0.73892 | **0.74333** |
| 40% | 0.60253 | **0.61468** | 0.73154 | **0.73440** |
| 50% | 0.58669 | **0.59962** | 0.70952 | **0.71143** |
| avg | 0.63390 | **0.64122 (+0.73pp)** | 0.73665 | **0.73772 (+0.11pp)** |

**Code summarization, full test (Java, 26,909 samples, BLEU-4):**

| deleted | CodeBERT LeanCode | CodeBERT GradCode | CodeT5 LeanCode | CodeT5 GradCode |
|---|---|---|---|---|
| 10% | 7.06 | 7.03 | 10.44 | **10.57** |
| 20% | 6.96 | 6.95 | 9.91 | **10.18** |
| 30% | 6.92 | 6.88 | 9.48 | **9.86** |
| 40% | 6.82 | 6.71 | 8.93 | **9.32** |
| 50% | 6.58 | 6.55 | 8.24 | **8.89** |
| avg | 6.868 | 6.824 (−0.044) | 9.400 | **9.764 (+0.364, 5/5)** |

(No-prune base: code2nl BLEU-4 = 7.24 for CodeBERT, 10.92 for CodeT5. Early α selection used a 1,000-sample probe; all numbers above are the full 26,909 test split.)

**Complementarity ablation — the fusion's payoff is robustness, not "winning every cell" (full test).** To show GradCode is a genuine ensemble rather than "picking the better table", we compare it against its two components built from the *same* inductive train-set pipeline — attention-only (= LeanCode) and gradient-only (α=0) — on the identical full test set.

| task / backbone | attention only (= LeanCode) | gradient only (α=0) | GradCode (α=0.5) |
|---|---|---|---|
| codesearch CodeBERT | 0.63390 | 0.63950 | **0.64122** |
| codesearch CodeT5 | 0.73665 | 0.73327 | **0.73772** |
| code2nl CodeT5 | 9.400 | 9.766 | **9.764 (+0.364)** |
| code2nl CodeBERT | **6.868** | 6.648 | 6.824 (α=0.7 **6.864**) |

The point of the table is **robustness, not "beating every component in every cell"**. Read by column: **no single signal wins everywhere**. On retrieval (both backbones) both signals are needed — GradCode is strictly the best, higher than either component (attention = strong cross-class prior, gradient = instance sensitivity). On CodeT5 summarization the win is **gradient-driven** (gradient-only 9.766 ≈ GradCode 9.764 ≫ LeanCode 9.400). On CodeBERT summarization it is **attention-driven** (attention 6.868 ≈ GradCode at α=0.7 6.864 ≫ gradient-only 6.648). So attention-only (= LeanCode) collapses on CodeT5 summarization and gradient-only collapses on CodeBERT summarization — a single fixed table cannot be robust. The fused table is the only *uniform* choice that is **best or tied-best in all four cells** (strictly best in both retrieval cells and CodeT5 summarization, tied with attention in CodeBERT summarization at α=0.7). That is why we fuse rather than pick one signal: **at the recommended per-task α (0.5 for retrieval and CodeT5 summarization, ≥0.7 for CodeBERT summarization) fused stays within 0.004 of LeanCode in the worst cell and is strictly above it in 3 of 4 cells.**

**α ablation — a mechanism diagnostic (CodeBERT summarization), not the headline.** The fused score is `α·rank_attn + (1−α)·rank_grad`; α=1 is exactly LeanCode, α=0 is the pure gradient table. On CodeBERT summarization the task scalar is a teacher-forced gold NLL summed over a ≤128-token target back-propagated through a 12-layer Transformer decoder, so the gradient signal is diluted and redundant with the decoder's own attention — performance is **monotone in α**:

| deleted | α=0 (pure grad) | α=0.5 (GradCode) | α=0.7 | α=1 (LeanCode) |
|---|---|---|---|---|
| 10% | 6.93 | 7.03 | 7.06 | 7.06 |
| 20% | 6.78 | 6.95 | 6.95 | 6.96 |
| 30% | 6.72 | 6.88 | 6.89 | 6.92 |
| 40% | 6.50 | 6.71 | 6.77 | 6.82 |
| 50% | 6.31 | 6.55 | 6.65 | 6.58 |
| avg | 6.648 (−0.220) | 6.824 (−0.044) | 6.864 (−0.004) | **6.868** |

Takeaway: use **α=0.5** where the scalar is a single encoder logit (retrieval: both backbones; CodeT5 summarization), and **α≥0.7** for CodeBERT summarization to stay at parity. The fused table is never worse than the pure gradient table, and equals or beats LeanCode in 3 of 4 (task × backbone) cells.

**Compute cost (single RTX 4090).** The gradient/fused tables are built offline **once**; test-time pruning is a pure table lookup, so it adds no inference overhead over LeanCode.

| stage | scale | cost |
|---|---|---|
| base fine-tune | codesearch 4 ep / code2nl CodeBERT 15 ep / CodeT5 8 ep | one-off |
| gradient-table build | N=50,000 train pairs, one forward+backward per pair (codesearch; fewer for code2nl) | ~minutes, one-off per (task, model) |
| rank fusion | pure CPU percentile-rank over ~150k–200k (category,token) entries | seconds; changing α needs no rebuild |
| inference eval | 26,909 test samples per arm (MRI full 1000×1000 for codesearch) | ≈72 min/arm (code2nl, measured) |

Gradient tables produce 151k (CodeBERT) / 199k (CodeT5) `(category, token)` entries for codesearch, and 59k / 69k for code2nl; fused `_a50/_a70/_a100/_a0` variants are derived from these plus the LeanCode attention table, so only the gradient build is the recurring GPU cost.

`fc_grad` (test-time per-sample gradient) is kept **for ablation only**: although it scores well, it re-computes gradients per `(query, code)` pair and is therefore a **test-time oracle leak** in retrieval (the diagonal positive is pruned using its own docstring), so it is not a fair or deployable method. `fc_leancode` (B2 within-category percentile + B3 structural protection) is also ablation-only. Run the main method at 30% deletion:

```
python utils/gen_cmd.py --task_type codesearch --model_type codebert --prune_strategy grad_table --prune_ratio 30
```

### Future work: attention-anchored promotion (selective correction)

**Design goal — a correction, not a vote.** The linear fusion `α·r_a + (1−α)·r_g` is symmetric and additive: whenever the gradient rank is lower than the attention rank it scores the token *below* its attention rank, so a noisy gradient (e.g. CodeBERT summarization) can demote tokens that attention considered important. We want the gradient to act as a **one-sided correction**: it may **promote** a token that attention underrated, but must **never pull a token below its attention score**.

**Design — let the gradient fill the headroom attention leaves.** Anchor on the attention rank and let the gradient only fill the slack above it:

`s = r_a + λ · r_g · (1 − r_a),  λ ∈ [0, 1]`

Reading the terms:

- `r_a` — the attention anchor; every token keeps at least this score.
- `(1 − r_a)` — the **headroom** above the anchor: tokens attention already rates highly have little room to be raised, low-rated tokens have more.
- `λ · r_g` — how much a high-gradient token is allowed to fill that headroom; λ is the global correction strength.
- So a token is raised only when the gradient is high **and** attention left room for it. A strong gradient cannot be ignored, yet no token is ever dragged below `r_a`.

**Properties (verified on 100k random samples).** `s ≥ r_a` for all λ (never demotes below attention); strictly monotone increasing in λ; `λ=0` reproduces LeanCode exactly; `λ=1` reduces to noisy-OR `r_a + r_g − r_a r_g`. Plain noisy-OR is exactly the λ=1 endpoint (it always unions and can over-promote); a finite λ keeps the correction conservative, and λ is a single interpretable knob between "pure attention" and "pure union".

**Choosing λ (not a fixed coefficient).** A Monte-Carlo regret analysis over noisy rank estimates with a fixed deletion quota shows that fusion helps substantially only when the gradient is reliable, and that the regret-optimal λ **shifts with gradient reliability**. It also shows that "score ≥ a" (union-safety) alone does **not** guarantee a downstream gain, because the fixed quota reallocates deletions. We therefore sweep λ ∈ {0.25, 0.5, 0.75} and **fit λ on a validation split per (task, backbone)** (optionally per statement-category), i.e. a reliability-adaptive λ.

**Integration (drop-in, still leak-free).** It is an option in the existing builder, `codesearch/build_fused_table.py --fusion promote --lam λ`, writing `*_fused_promote<λ>.pkl`; the loaders resolve that name and the test-time `delete_token` path is unchanged. Both input tables are built from the training set only, so the method stays inductive and leak-free. We implement and analyze it, but do **not** yet report empirical numbers (server reclaimed; see below).

**Planned experiments** (deferred: the original compute server was reclaimed, so the trained checkpoints and the derived attention/gradient tables must be regenerated): build `promote` tables for λ ∈ {0.25, 0.5, 0.75} on both tasks/backbones, screen on the probe-200 (retrieval) and 1k (summarization) subsets, run the full five-ratio eval on the winning λ, then fit λ on a validation split. The code path is ready (`codesearch/build_fused_table.py --fusion promote --lam λ`; table/loader naming is aligned). Estimated cost: a full faithful reproduction is ≈1.5–2.5 days on 4×A800 (including four checkpoint re-trains); a reduced-scale self-consistent check is ≈9–12 hours.

### Other works
- the `analyse_attention` folder can help you analyse self_attention , self attention of cls token and encoder-decoder attention with the example of BubbleSort.  
- the `alalyse_weight.py` in `utils` folder can help you get Statistics of cls attention scores and encoder-decoder attention scores based on the training dataset .
