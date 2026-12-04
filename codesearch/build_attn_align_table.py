# -*- coding: utf-8 -*-
"""Build a DECISION-ALIGNED attention table from the TRAIN set (inductive, no leak).

LeanCode's code-search importance is the last-layer CLS attention to each token,
w_L[c][t] = E_train[ a_{0,t} ], head-averaged, grouped by (statement-category, token).
By the graph  score = [W2 tanh(W1 h0)]_1,  h0 = h^L_0,  the token's contribution
to the score along the LAST-layer attention path is (first-order, ignoring the
LN/FFN/residual coupling):

    s_t = sum_h  A^h_{0,t} * ( V^h_t . r^h ),    r^h = W_O,h^T w~,
    w~ = dW/dh0 = W1^T ( g .* tanh'(W1 h0 + b1) ),  g = W2[1, :].

LeanCode keeps only sum_h A^h_{0,t}; it drops the value-alignment factor (V^h_t . r^h).
A token that hogs CLS attention but whose value is orthogonal to the decision
direction does NOT move the score, yet LeanCode treats it as important. This table
ranks by the decision-relevant contribution instead. Query-agnostic (we tabulate
CODE tokens only), consumed by the same delete_token lookup, zero test-time leak.

Outputs 4 pkls (same {top_key: {cat: {tok: w}}} shape):
  <prefix>.pkl          signed  s_t, mean            (direction-aware)
  <prefix>pct.pkl       signed  percentile in category
  <prefix>abs.pkl       |s_t|, mean                  (reliance; matches LeanCode's >=0)
  <prefix>abspct.pkl    |s_t| percentile in category
"""
import argparse
import os
import pickle

import torch

from build_grad_table import (
    CATEGORIES, _load_model, _load_tokenizer, _iter_pairs, _build_inputs,
    _pad_batch, _accumulate, _finalize,
)
from prune_dietcode import merge_statements_from_tokens
from utils import get_category


def _last_layer_proj(model, model_type):
    """Return (W_V, b_V, W_O, H, d, D) of the LAST encoder self-attention."""
    if model_type == 'codet5':
        enc = model.encoder
        stack = getattr(enc, 'encoder', enc)   # T5EncoderModel -> .encoder(T5Stack); else stack itself
        att = stack.block[-1].layer[0].SelfAttention
        W_V = att.v.weight.detach()
        b_V = att.v.bias.detach() if att.v.bias is not None else torch.zeros(W_V.shape[0], device=W_V.device)
        W_O = att.o.weight.detach()
        H = enc.config.num_heads
    else:
        att = model.roberta.encoder.layer[-1].attention
        W_V = att.self.value.weight.detach()
        b_V = att.self.value.bias.detach() if att.self.value.bias is not None else torch.zeros(W_V.shape[0], device=W_V.device)
        W_O = att.output.dense.weight.detach()
        H = model.roberta.config.num_attention_heads
    D = W_V.shape[0]
    d = D // H
    return W_V, b_V, W_O, H, d, D


@torch.no_grad()
def _attn_align_scores(model, model_type, ids, mask, proj):
    """Per-position decision-aligned attention contribution s_t, shape (B, L)."""
    enc = model.encoder if model_type == 'codet5' else model.roberta
    out = enc(input_ids=ids, attention_mask=mask,
              output_attentions=True, output_hidden_states=True)
    h_last = out.hidden_states[-1]          # (B,L,D)
    h_in = out.hidden_states[-2]            # (B,L,D) input to the last block
    A = out.attentions[-1][:, :, 0, :]      # (B,H,L) CLS(query 0) -> keys
    h0 = h_last[:, 0, :]                    # (B,D)

    head = model.classifier
    t = torch.tanh(head.dense(h0))          # (B,D)
    g = head.out_proj.weight[1]             # (D,)
    # w~[b] = dense.weight^T @ (g .* (1 - tanh^2))   (transpose! d/dh0 = W1^T)
    w_tilde = torch.einsum('ji,bj->bi', head.dense.weight,
                           g.unsqueeze(0) * (1.0 - t * t))   # (B,D)

    W_V, b_V, W_O, H, d, D = proj
    V = torch.einsum('bld,ed->ble', h_in, W_V) + b_V        # (B,L,D)
    B, L = ids.shape
    V = V.view(B, L, H, d)
    W_O_h = W_O.view(D, H, d)               # W_O[:, h*d:(h+1)*d] == view[:, h, :]
    r = torch.einsum('bi,ihj->bhj', w_tilde, W_O_h)         # (B,H,d)
    align = torch.einsum('blhj,bhj->blh', V, r)             # (B,L,H)
    s = torch.einsum('bhl,blh->bl', A, align)               # (B,L)
    return s.detach()


def _finalize_with_cats(acc, cnt, scale):
    table = _finalize(acc, cnt, scale)
    for cat in CATEGORIES:              # everything present -> no KeyError at prune
        table.setdefault(cat, {})
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_type', choices=['codet5', 'roberta'], required=True)
    ap.add_argument('--model_path', required=True)
    ap.add_argument('--tokenizer_name', default='roberta-base')
    ap.add_argument('--train_file', required=True)
    ap.add_argument('--out_prefix', required=True,
                    help="e.g. ./leancode_weights/codesearch_codebert_attnalign")
    ap.add_argument('--n', type=int, default=50000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--max_seq_length', type=int, default=512)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    device = torch.device(args.device)
    tokenizer = _load_tokenizer(args.tokenizer_name)
    model = _load_model(args.model_type, args.model_path, device)
    model.to(device).eval()
    proj = _last_layer_proj(model, args.model_type)

    rows = _iter_pairs(args.train_file, args.n, args.seed, pos_only=True)
    print('sampled %d positive train rows' % len(rows), flush=True)

    acc_s, cnt_s, acc_a, cnt_a = {}, {}, {}, {}
    batch, seen = [], 0
    for row in rows:
        ta, tb, ids, seg, lab, code_base = _build_inputs(tokenizer, row, args.max_seq_length)
        batch.append((ids, seg, lab, len(ta), tb))
        if len(batch) < args.batch_size:
            continue
        ids_t, mask_t, _seg, _lab, meta = _pad_batch(tokenizer, batch)
        ids_t, mask_t = ids_t.to(device), mask_t.to(device)
        s = _attn_align_scores(model, args.model_type, ids_t, mask_t, proj)  # (B,L) signed
        s_abs = s.abs()
        for i, (_ta, tokens_b, code_base) in enumerate(meta):
            _accumulate(acc_s, cnt_s, tokens_b, code_base, s[i], merge_statements_from_tokens, get_category)
            _accumulate(acc_a, cnt_a, tokens_b, code_base, s_abs[i], merge_statements_from_tokens, get_category)
        seen += len(batch)
        batch = []
        if seen % 3200 == 0:
            print('  processed %d / %d' % (seen, len(rows)), flush=True)
    if batch:
        ids_t, mask_t, _seg, _lab, meta = _pad_batch(tokenizer, batch)
        ids_t, mask_t = ids_t.to(device), mask_t.to(device)
        s = _attn_align_scores(model, args.model_type, ids_t, mask_t, proj)
        s_abs = s.abs()
        for i, (_ta, tokens_b, code_base) in enumerate(meta):
            _accumulate(acc_s, cnt_s, tokens_b, code_base, s[i], merge_statements_from_tokens, get_category)
            _accumulate(acc_a, cnt_a, tokens_b, code_base, s_abs[i], merge_statements_from_tokens, get_category)

    top_key = 'codesearch_codet5' if args.model_type == 'codet5' else 'codesearch_codetbert'
    outputs = {
        args.out_prefix + '.pkl':        _finalize_with_cats(acc_s, cnt_s, 'raw'),
        args.out_prefix + 'pct.pkl':     _finalize_with_cats(acc_s, cnt_s, 'percentile'),
        args.out_prefix + 'abs.pkl':     _finalize_with_cats(acc_a, cnt_a, 'raw'),
        args.out_prefix + 'abspct.pkl':  _finalize_with_cats(acc_a, cnt_a, 'percentile'),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_prefix)), exist_ok=True)
    for path, tbl in outputs.items():
        with open(path, 'wb') as h:
            pickle.dump({top_key: tbl}, h, protocol=pickle.HIGHEST_PROTOCOL)
        n_entries = sum(len(v) for v in tbl.values())
        print('wrote %s  cats=%d entries=%d' % (path, len(tbl), n_entries), flush=True)


if __name__ == '__main__':
    main()
