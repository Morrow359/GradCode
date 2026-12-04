#!/bin/bash
# code2nl fused migration pipeline: build grad tables -> fused tables -> eval.
cd "$HOME/信息检索实验/雨辰的实验/LeanCode" || exit 2
export HF_ENDPOINT=https://hf-mirror.com
mkdir -p logs
ST=logs/c2nl_fused_pipeline.status
: > "$ST"
echo "START $(date)" >> "$ST"

# ---- Stage 1: build inductive grad tables (one model per GPU) ----
CUDA_VISIBLE_DEVICES=0 /opt/conda/bin/python code2nl/build_grad_c2nl.py --model codebert \
  --model_path models/code2nl/codebert/probe/checkpoint-best-bleu/pytorch_model.bin \
  --train_file data/code2nl/probe/java/train.jsonl \
  --out leancode_weights/code2nl_codebert_gradscore.pkl \
  --batch_size 16 > logs/c2nl_grad_codebert.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 /opt/conda/bin/python code2nl/build_grad_c2nl.py --model codet5 \
  --model_path models/code2nl/codet5/probe/checkpoint-best-bleu/pytorch_model.bin \
  --train_file data/code2nl/probe/java/train.jsonl \
  --out leancode_weights/code2nl_codet5_gradscore.pkl \
  --batch_size 16 > logs/c2nl_grad_codet5.log 2>&1 &
P2=$!
wait $P1; R1=$?
wait $P2; R2=$?
echo "STAGE1 rc_cb=$R1 rc_c5=$R2 $(date)" >> "$ST"
if [ ! -f leancode_weights/code2nl_codebert_gradscore.pkl ] || [ ! -f leancode_weights/code2nl_codet5_gradscore.pkl ]; then
  echo "STAGE1_FAIL" >> "$ST"; exit 1
fi

# ---- Stage 2: fused tables (alpha 0.5 and 0.7) ----
/opt/conda/bin/python codesearch/build_fused_table.py --model_type roberta --task code2nl --alpha 0.5 >> logs/c2nl_fused_tables.log 2>&1
/opt/conda/bin/python codesearch/build_fused_table.py --model_type codet5   --task code2nl --alpha 0.5 >> logs/c2nl_fused_tables.log 2>&1
/opt/conda/bin/python codesearch/build_fused_table.py --model_type roberta --task code2nl --alpha 0.7 >> logs/c2nl_fused_tables.log 2>&1
/opt/conda/bin/python codesearch/build_fused_table.py --model_type codet5   --task code2nl --alpha 0.7 >> logs/c2nl_fused_tables.log 2>&1
echo "STAGE2_DONE $(date)" >> "$ST"
if [ ! -f leancode_weights/code2nl_codebert_fused_a50.pkl ] || [ ! -f leancode_weights/code2nl_codet5_fused_a50.pkl ]; then
  echo "STAGE2_FAIL" >> "$ST"; exit 1
fi

# ---- Stage 3: eval None / leancode / grad_table across 5 ratios ----
CUDA_VISIBLE_DEVICES=0 /opt/conda/bin/python probe_c2nl_fused.py codebert 0 > logs/c2nl_eval_codebert.log 2>&1 &
E1=$!
CUDA_VISIBLE_DEVICES=1 /opt/conda/bin/python probe_c2nl_fused.py codet5 1 > logs/c2nl_eval_codet5.log 2>&1 &
E2=$!
wait $E1; ER1=$?
wait $E2; ER2=$?
echo "STAGE3 rc_cb=$ER1 rc_c5=$ER2 $(date)" >> "$ST"
echo "PIPELINE_DONE $(date)" >> "$ST"
