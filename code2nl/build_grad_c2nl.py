# -*- coding: utf-8 -*-
"""Build an INDUCTIVE token-importance table for code2nl (summarization) from
TRAIN-SET gradients -- the leak-free counterpart of LeanCode's attention table.

For every train (code, docstring) pair we teacher-force the GOLD docstring and take
the gradient of the supervised loss (NLL of the summary) w.r.t. each source-token
embedding. We then aggregate the per-token gradient norm by (statement-category,
token) exactly mirroring the model's own `delete_token` split/category logic, so the
pkl is a drop-in table for the same inference-time lookup LeanCode uses.

At test time `delete_token` classifies CODE statements, looks the token up, and
deletes the least-important to a target length -- it never touches the docstring, so
this is query-agnostic and has zero test-time oracle leak.

Run from the repo root on the GPU box:
  python code2nl/build_grad_c2nl.py --model codebert \
      --model_path models/code2nl/codebert/probe/checkpoint-best-bleu/pytorch_model.bin \
      --train_file data/code2nl/probe/java/train.jsonl \
      --out leancode_weights/code2nl_codebert_gradscore.pkl
  python code2nl/build_grad_c2nl.py --model codet5 \
      --model_path models/code2nl/codet5/probe/checkpoint-best-bleu/pytorch_model.bin \
      --train_file data/code2nl/probe/java/train.jsonl \
      --out leancode_weights/code2nl_codet5_gradscore.pkl
"""
import argparse
import json
import os
import pickle
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))

MODEL_DIRS = {
    'codebert': os.path.join(_HERE, 'CodeBERT'),
    'codet5': os.path.join(_HERE, 'CodeT5'),
}
BASE_MODELS = {
    'codebert': 'microsoft/codebert-base',
    'codet5': 'Salesforce/codet5-base',
}
TOP_KEYS = {
    'codebert': 'code2nl_codetbert',
    'codet5': 'code2nl_codet5',
}

CATEGORIES = [
    'try', 'catch', 'finally', 'break', 'continue', 'return', 'throw',
    'annotation', 'while', 'for', 'if', 'switch', 'expression', 'synchronized',
    'case', 'method', 'variable', 'logger', 'setter', 'getter', 'function',
    'none',
]


def _load_model(model, model_path, base_model, device):
    mdir = MODEL_DIRS[model]
    if mdir not in sys.path:
        sys.path.insert(0, mdir)
    if model == 'codebert':
        import torch.nn as nn
        from transformers import (RobertaConfig, RobertaModel, RobertaTokenizer)
        from model import Seq2Seq
        ckpt = torch.load(model_path, map_location='cpu')
        cfg = RobertaConfig.from_pretrained(base_model)
        enc = RobertaModel.from_pretrained(base_model, config=cfg)
        decoder_layer = nn.TransformerDecoderLayer(d_model=cfg.hidden_size,
                                                   nhead=cfg.num_attention_heads)
        decoder = nn.TransformerDecoder(decoder_layer, num_layers=12)
        tok = RobertaTokenizer.from_pretrained(base_model, do_lower_case=False)
        net = Seq2Seq(encoder=enc, decoder=decoder, config=cfg,
                      beam_size=5, max_length=128,
                      sos_id=tok.cls_token_id, eos_id=tok.sep_token_id)
        net.load_state_dict(ckpt)
    else:
        from transformers import T5ForConditionalGeneration, RobertaTokenizer
        ckpt = torch.load(model_path, map_location='cpu')
        net = T5ForConditionalGeneration.from_pretrained(base_model)
        net.load_state_dict(ckpt)
        tok = RobertaTokenizer.from_pretrained(base_model)
    net.to(device)
    net.eval()
    return net, tok


def _get_importance_fn(model):
    """Reuse the model's own teacher-forced importance helper (returns (B,L) grad
    norm over source positions, captured at the first embedding call = encoder)."""
    mdir = MODEL_DIRS[model]
    if model == 'codebert':
        import grad_prune as gp
        def fn(net, source_ids, source_mask, target_ids, target_mask):
            return gp._teacher_forced_importance(net, source_ids, source_mask,
                                                 target_ids, target_mask)
    else:
        import grad_prune as gp
        def fn(net, source_ids, source_mask, labels):
            return gp._teacher_forced_importance(net, source_ids, source_mask, labels)
    return fn


def _read_pairs(path):
    pairs = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            js = json.loads(line)
            code = ' '.join(js['code_tokens']).replace('\n', ' ')
            code = ' '.join(code.strip().split())
            nl = ' '.join(js['docstring_tokens']).replace('\n', '')
            nl = ' '.join(nl.strip().split())
            pairs.append((code, nl))
    return pairs


def _accumulate(acc, cnt, code_tokens, code_base, gn_row, merge_fn, get_cat_fn, wrapper):
    """Mirror delete_token's statement split + category lookup for ONE sample.

    wrapper 'null'  -> codebert: merge over ['null'] + code, leftover code[last:]
    wrapper '<s>'   -> codet5:   merge over ['<s>'] + code + ['</s>'], leftover code[last:]
    gn_row[i] is the embedding-gradient norm at model position i; code token c sits at
    position code_base + c (code_base = 1, just after [CLS]/<s>).
    """
    b = len(code_tokens)
    if b == 0:
        return
    if wrapper == 'null':
        padded = ['null'] + list(code_tokens)
    else:
        padded = ['<s>'] + list(code_tokens) + ['</s>']
    stmts, idxs = merge_fn(padded)
    stmt_list = list(stmts)
    range_list = [list(r) for r in idxs]
    if idxs:
        last_index = idxs[-1][1]
        if last_index < b:
            leftover = list(code_tokens[last_index:])
            if leftover:
                stmt_list.append(leftover)
                range_list.append([last_index + 1, last_index + len(leftover)])
    for stmt, rng in zip(stmt_list, range_list):
        if not stmt:
            continue
        cat = get_cat_fn(' '.join(stmt).replace('Ġ', ''))
        if cat not in acc:
            acc[cat] = {}
            cnt[cat] = {}
        for k, tokstr in enumerate(stmt):
            padded_pos = rng[0] + k
            code_idx = padded_pos - 1
            if code_idx < 0 or code_idx >= b:
                continue
            pos = code_base + code_idx
            if pos >= gn_row.shape[0]:
                continue
            gval = float(gn_row[pos].item())
            acc[cat][tokstr] = acc[cat].get(tokstr, 0.0) + gval
            cnt[cat][tokstr] = cnt[cat].get(tokstr, 0) + 1


def _finalize(acc, cnt):
    table = {cat: {} for cat in CATEGORIES}
    for cat, tokmap in acc.items():
        table.setdefault(cat, {})
        for tok, s in tokmap.items():
            n = cnt[cat].get(tok, 1)
            table[cat][tok] = s / max(1, n)
    return table


def _import_merge_and_cat(model):
    mdir = MODEL_DIRS[model]
    if mdir not in sys.path:
        sys.path.insert(0, mdir)
    if model == 'codebert':
        from prune_dietcode import merge_statements_from_tokens
        from utils import get_category
    else:
        from prune_dietcode import merge_statements_from_tokens
        from _utils import get_category
    return merge_statements_from_tokens, get_category


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['codebert', 'codet5'], required=True)
    ap.add_argument('--model_path', required=True)
    ap.add_argument('--base_model', default=None)
    ap.add_argument('--train_file', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max_seq_length', type=int, default=256)
    ap.add_argument('--max_target_length', type=int, default=128)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--n', type=int, default=-1, help='cap #examples (-1 = all)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    base_model = args.base_model or BASE_MODELS[args.model]
    device = torch.device(args.device)
    merge_fn, get_cat_fn = _import_merge_and_cat(args.model)
    wrapper = 'null' if args.model == 'codebert' else '<s>'

    net, tok = _load_model(args.model, args.model_path, base_model, device)
    imp_fn = _get_importance_fn(args.model)
    print('loaded %s  base=%s  device=%s' % (args.model, base_model, device), flush=True)

    pairs = _read_pairs(args.train_file)
    if args.n and args.n > 0:
        pairs = pairs[:args.n]
    print('building from %d train pairs' % len(pairs), flush=True)

    pad_id = tok.pad_token_id
    acc, cnt = {}, {}
    batch = []
    done = 0

    def flush(batch):
        nonlocal done
        if not batch:
            return
        src_ids_list, src_tok_list, src_mask_list = [], [], []
        tgt_ids_list, tgt_mask_list, labels_list = [], [], []
        for code, nl in batch:
            src = tok.tokenize(code)[: args.max_seq_length - 2]
            ids = [tok.cls_token_id] + tok.convert_tokens_to_ids(src) + [tok.sep_token_id]
            src_ids_list.append(ids)
            src_tok_list.append(src)
            src_mask_list.append([1] * len(ids))
            if args.model == 'codebert':
                tt = tok.tokenize(nl)[: args.max_target_length - 2]
                tids = [tok.cls_token_id] + tok.convert_tokens_to_ids(tt) + [tok.sep_token_id]
                tgt_ids_list.append(tids)
                tgt_mask_list.append([1] * len(tids))
            else:
                tids = tok.encode(nl, max_length=args.max_target_length,
                                  padding='max_length', truncation=True)
                tids = list(tids)
                labels_list.append(tids)

        L = max(len(x) for x in src_ids_list)
        B = len(src_ids_list)
        sids = torch.full((B, L), pad_id, dtype=torch.long)
        smask = torch.zeros((B, L), dtype=torch.long)
        for i, row in enumerate(src_ids_list):
            sids[i, :len(row)] = torch.tensor(row, dtype=torch.long)
            smask[i, :len(row)] = 1
        sids = sids.to(device)
        smask = smask.to(device)

        if args.model == 'codebert':
            T = max(len(x) for x in tgt_ids_list)
            tids_t = torch.full((B, T), pad_id, dtype=torch.long)
            tmask_t = torch.zeros((B, T), dtype=torch.long)
            for i, row in enumerate(tgt_ids_list):
                tids_t[i, :len(row)] = torch.tensor(row, dtype=torch.long)
                tmask_t[i, :len(row)] = 1
            gn = imp_fn(net, sids, smask, tids_t.to(device), tmask_t.to(device))
        else:
            labels_t = torch.tensor(labels_list, dtype=torch.long)
            labels_t[labels_t == pad_id] = -100
            gn = imp_fn(net, sids, smask, labels_t.to(device))

        for i, src in enumerate(src_tok_list):
            _accumulate(acc, cnt, src, 1, gn[i], merge_fn, get_cat_fn, wrapper)
        done += B
        if done % 1600 == 0 or done == len(pairs):
            print('  processed %d / %d' % (done, len(pairs)), flush=True)

    for code, nl in pairs:
        batch.append((code, nl))
        if len(batch) >= args.batch_size:
            flush(batch)
            batch = []
    flush(batch)

    table = _finalize(acc, cnt)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'wb') as h:
        pickle.dump({TOP_KEYS[args.model]: table}, h, protocol=pickle.HIGHEST_PROTOCOL)

    print('=== category token coverage ===', flush=True)
    total = 0
    for cat in CATEGORIES:
        n = len(table.get(cat, {}))
        total += n
        print('  %-14s %6d tokens' % (cat, n), flush=True)
    print('total (category,token) entries = %d' % total, flush=True)
    print('wrote %s (key %s)' % (args.out, TOP_KEYS[args.model]), flush=True)


if __name__ == '__main__':
    main()
