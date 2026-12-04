# -*- coding: utf-8 -*-
"""Build an INDUCTIVE token-importance table from TRAIN-SET gradients.

This is the leak-free counterpart of LeanCode's attention table. We run a
fine-tuned codesearch classifier once over the TRAINING set, take the gradient
of the supervised loss w.r.t. each code-token embedding, and aggregate the
per-token gradient norm by (statement-category, token) -- exactly the pkl shape
LeanCode consumes. At test time `delete_token` does a pure table lookup keyed by
the CODE statement (never the query), so this is query-agnostic and has no
test-time oracle leak.

Usage (run from the codesearch/ directory on the GPU box):
  python build_grad_table.py --model_type roberta \
      --model_path ../models/codesearch/codebert/base \
      --train_file ../data/codesearch/train_valid/java/train.txt \
      --out ../leancode_weights/codesearch_codebert_grad.pkl --n 50000
"""
import argparse
import os
import pickle
import random
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from grad_prune import _resolve_embedding, _EmbCapture            # noqa: E402
from prune_dietcode import merge_statements_from_tokens          # noqa: E402
from utils import get_category                                    # noqa: E402

# Exactly the categories get_category() can return (hardcoded so the pkl always
# has every key -> delete_token never KeyErrors on weight_dict[category]).
CATEGORIES = [
    'try', 'catch', 'finally', 'break', 'continue', 'return', 'throw',
    'annotation', 'while', 'for', 'if', 'switch', 'expression', 'synchronized',
    'case', 'method', 'variable', 'logger', 'setter', 'getter', 'function',
    'none',
]


def _load_model(model_type, model_path, device):
    if model_type == 'codet5':
        # codet5 checkpoints are full pickled CodeT5ForSequenceClassification
        # objects (torch.save(model)); the class lives in codesearch/model.py.
        try:
            import model as _model_mod  # noqa: F401  (needed for unpickling)
        except Exception:
            pass
        obj = torch.load(os.path.join(model_path, 'pytorch_model.bin'),
                         map_location=device)
        return obj
    from transformers import RobertaForSequenceClassification
    return RobertaForSequenceClassification.from_pretrained(model_path)


def _load_tokenizer(name):
    from transformers import RobertaTokenizer
    return RobertaTokenizer.from_pretrained(name, do_lower_case=False)


def _iter_pairs(path, n, seed, pos_only=False):
    """Reservoir-sample n 5-field rows from a <CODESPLIT> tsv.

    pos_only keeps only label==1 pairs (the query truly matches the code), which
    is what the retrieval score is about.
    """
    rng = random.Random(seed)
    reservoir = []
    seen = 0
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('<CODESPLIT>')
            if len(parts) != 5:
                continue
            if pos_only and parts[0] != '1':
                continue
            seen += 1
            if len(reservoir) < n:
                reservoir.append(parts)
            else:
                j = rng.randrange(seen)
                if j < n:
                    reservoir[j] = parts
    return reservoir  # each: [label, url, func, query, code]


def _iter_pos_neg_pairs(path, n, seed):
    """Reservoir-sample n (pos_row, neg_row) pairs of CONSECUTIVE rows that share
    the same code but carry different (correct vs wrong) queries.

    write_cs_tsv emits, per item, a label==1 line then a label==0 line with the
    SAME code_i and a random other docstring. Such a pair lets the margin
    (score(true query) - score(wrong query)) have a non-zero gradient on BOTH
    forwards, since the code-token embeddings are shared context.
    """
    rng = random.Random(seed)
    reservoir = []
    seen = 0
    prev = None
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('<CODESPLIT>')
            if len(parts) != 5 or parts[0] not in ('0', '1'):
                prev = None
                continue
            if prev is not None and prev[0] == '1' and parts[0] == '0' and prev[4] == parts[4]:
                seen += 1
                if len(reservoir) < n:
                    reservoir.append((prev, parts))
                else:
                    j = rng.randrange(seen)
                    if j < n:
                        reservoir[j] = (prev, parts)
            prev = parts
    return reservoir  # each: (pos_row, neg_row)


def _build_inputs(tokenizer, rows, max_seq_length, max_query=50):
    """Tokenize one sample exactly like convert_examples_to_features_test.

    Returns tokens_a, tokens_b, input_ids, segment_ids, label, code_base where
    code_base = position of tokens_b[0] in the full input row.
    """
    label_s, _url, _func, query, code = rows[0], rows[1], rows[2], rows[3], rows[4]
    tokens_a = tokenizer.tokenize(query)[:max_query]
    max_len = max_seq_length - 3 - len(tokens_a)
    if max_len < 1:
        max_len = 1
    tokens_b = tokenizer.tokenize(code)[:max_len]
    ids = tokenizer.convert_tokens_to_ids(tokens_a)
    ids_b = tokenizer.convert_tokens_to_ids(tokens_b)
    cls = tokenizer.cls_token_id
    sep = tokenizer.sep_token_id
    input_ids = [cls] + ids + [sep] + ids_b + [sep]
    segment_ids = [1] + [0] * (len(tokens_a) + 1) + [1] * (len(tokens_b) + 1)
    label = int(label_s) if label_s in ('0', '1') else 0
    code_base = len(tokens_a) + 2
    return tokens_a, tokens_b, input_ids, segment_ids, label, code_base


def _pad_batch(tokenizer, batch):
    """batch: list of (ids, seg, label, tokens_a_len, tokens_b).  Returns padded
    tensors + metadata list [(tokens_a_len, tokens_b, code_base)]."""
    pad_id = tokenizer.pad_token_id
    maxlen = max(len(b[0]) for b in batch)
    B = len(batch)
    ids = torch.full((B, maxlen), pad_id, dtype=torch.long)
    seg = torch.zeros((B, maxlen), dtype=torch.long)
    mask = torch.zeros((B, maxlen), dtype=torch.long)
    labels = torch.zeros(B, dtype=torch.long)
    meta = []
    for i, (id_row, seg_row, lab, ta_len, tokens_b) in enumerate(batch):
        L = len(id_row)
        ids[i, :L] = torch.tensor(id_row, dtype=torch.long)
        seg[i, :L] = torch.tensor(seg_row, dtype=torch.long)
        mask[i, :L] = 1
        labels[i] = lab
        meta.append((ta_len, tokens_b, ta_len + 2))
    return ids, mask, seg, labels, meta


def _grad_norms(model, emb, ids, mask, seg, labels, target):
    """Return per-position embedding-gradient norms (B, L)."""
    cap = _EmbCapture()
    handle = emb.register_forward_hook(cap)
    try:
        with torch.enable_grad():
            out = model(input_ids=ids, attention_mask=mask,
                        token_type_ids=None, labels=labels)
            if target == 'ce':
                s = out.loss
            elif target == 'score':
                # the actual retrieval score: logit_1 (last column written to file)
                s = out.logits[:, 1].sum()
            else:  # margin
                s = (out.logits[:, 1] - out.logits[:, 0]).sum()
            grad = torch.autograd.grad(s, cap.out, retain_graph=False)[0]
    finally:
        handle.remove()
    return grad.detach().norm(dim=-1)  # (B, L)


def _grad_attr_pair(model, emb, pos_t, neg_t, mode='signed'):
    """Importance of each code token under the contrastive margin
    s = sum( logit1(pos) - logit1(neg) ), where the SAME code appears under a
    correct vs a wrong query. One forward per side so the code embeddings are
    shared in s's graph (both gradients non-zero).

    mode='signed': g * emb summed over d_model (signed). Direction-aware but, as
        we found empirically, conflates reliance with sign: a high-|g*emb|
        token that pushes the margin down gets deleted first although the model
        depends on it. Catastrophic.
    mode='mag':    ||g|| over d_model (non-negative gradient norm, i.e. how much
        the margin is sensitive to this token). A pure reliance measure that
        parallels the working score table; delete the least-sensitive tokens.
    Returns attr_pos, attr_neg, each (B, L).
    """
    captured = []

    def hook(_mod, _inp, out):
        captured.append(out)

    h = emb.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            out_p = model(input_ids=pos_t[0], attention_mask=pos_t[1], token_type_ids=None)
            emb_p = captured[-1]
            out_n = model(input_ids=neg_t[0], attention_mask=neg_t[1], token_type_ids=None)
            emb_n = captured[-1]
            s = (out_p.logits[:, 1] - out_n.logits[:, 1]).sum()
            g_p = torch.autograd.grad(s, emb_p, retain_graph=True)[0]
            g_n = torch.autograd.grad(s, emb_n, retain_graph=False)[0]
            if mode == 'mag':
                attr_p = g_p.detach().pow(2).sum(dim=-1).sqrt()
                attr_n = g_n.detach().pow(2).sum(dim=-1).sqrt()
            else:
                attr_p = (g_p * emb_p).detach().sum(dim=-1)
                attr_n = (g_n * emb_n).detach().sum(dim=-1)
    finally:
        h.remove()
    return attr_p, attr_n


def _accumulate(acc, cnt, tokens_b, code_base, gn_row, merge_fn, get_cat_fn,
                norm_sample=False):
    """Mirror delete_token's statement split + category lookup, but accumulate
    the gradient norm per (category, token). gn_row is a 1-D tensor over the
    full input row; tokens_b[i] sits at position code_base + i.

    norm_sample: divide this sample's code-token norms by its own mean so every
    training pair contributes on a comparable scale (removes length/loss-scale
    domination) before pooling.
    """
    b = len(tokens_b)
    if b == 0:
        return
    if norm_sample:
        span = gn_row[code_base:code_base + b]
        m = float(span.mean().item()) if span.numel() else 0.0
        if m > 0:
            gn_row = gn_row / m
    src = ['<s>'] + list(tokens_b) + ['</s>']
    stmts, idxs = merge_fn(src)
    stmt_list = list(stmts)
    range_list = list(idxs)
    if idxs:
        last_index = idxs[-1][1]
        if last_index < len(src) - 2:  # same leftover rule as delete_token
            leftover = src[last_index + 1:len(src) - 2]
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
            sidx = rng[0] + k          # index in src
            bidx = sidx - 1            # index in tokens_b
            if bidx < 0 or bidx >= b:
                continue
            pos = code_base + bidx
            if pos >= gn_row.shape[0]:
                continue
            gval = float(gn_row[pos].item())
            acc[cat][tokstr] = acc[cat].get(tokstr, 0.0) + gval
            cnt[cat][tokstr] = cnt[cat].get(tokstr, 0) + 1


def _finalize(acc, cnt, scale):
    """Mean (raw) or within-category percentile table."""
    table = {}
    for cat in CATEGORIES:
        table[cat] = {}
    for cat, tokmap in acc.items():
        table.setdefault(cat, {})
        if scale == 'raw':
            for tok, s in tokmap.items():
                n = cnt[cat].get(tok, 1)
                table[cat][tok] = s / max(1, n)
        else:  # percentile within category
            items = [(tok, s / max(1, cnt[cat].get(tok, 1))) for tok, s in tokmap.items()]
            items.sort(key=lambda kv: kv[1])
            N = max(1, len(items))
            for rank, (tok, _v) in enumerate(items):
                table[cat][tok] = rank / float(N)  # (0,1)
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_type', choices=['roberta', 'codet5'], required=True)
    ap.add_argument('--model_path', required=True)
    ap.add_argument('--tokenizer_name', default='roberta-base')
    ap.add_argument('--train_file', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--out_percentile', default=None)
    ap.add_argument('--n', type=int, default=50000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--max_seq_length', type=int, default=512)
    ap.add_argument('--target', choices=['ce', 'margin', 'score', 'cmargin'], default='ce',
                    help="ce=supervised loss; score=d/dx logit1 (retrieval score); "
                         "margin=d/dx(logit1-logit0); cmargin=same-code pos/neg contrastive "
                         "margin, signed g*emb attribution (needs pos/neg pairs)")
    ap.add_argument('--pos_only', action='store_true',
                    help="only build from label==1 pairs (implied when target=score)")
    ap.add_argument('--norm_per_sample', action='store_true',
                    help="divide each sample's code-token norms by its own mean before pooling")
    ap.add_argument('--cmargin_mag', action='store_true',
                    help="for target=cmargin: use non-negative gradient norm ||d s/d emb|| "
                         "(reliance) instead of signed g*emb (direction)")
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    device = torch.device(args.device)
    tokenizer = _load_tokenizer(args.tokenizer_name)
    model = _load_model(args.model_type, args.model_path, device)
    model.to(device)
    model.eval()
    emb = _resolve_embedding(model)

    acc, cnt = {}, {}

    if args.target == 'cmargin':
        pairs = _iter_pos_neg_pairs(args.train_file, args.n, args.seed)
        print('sampled %d same-code contrastive pos/neg pairs' % len(pairs), flush=True)
        cmode = 'mag' if args.cmargin_mag else 'signed'
        print('cmargin attribution mode = %s' % cmode, flush=True)
        pos_batch, neg_batch = [], []
        done = 0

        def flush(pos_batch, neg_batch):
            pids, pmask, pseg, _pl, pmeta = _pad_batch(tokenizer, pos_batch)
            nids, nmask, nseg, _nl, nmeta = _pad_batch(tokenizer, neg_batch)
            pt = (pids.to(device), pmask.to(device), pseg.to(device))
            nt = (nids.to(device), nmask.to(device), nseg.to(device))
            ap, an = _grad_attr_pair(model, emb, pt, nt, mode=cmode)
            for i, (_ta, tokens_b, code_base) in enumerate(pmeta):
                _accumulate(acc, cnt, tokens_b, code_base, ap[i],
                            merge_statements_from_tokens, get_category)
            for i, (_ta, tokens_b, code_base) in enumerate(nmeta):
                _accumulate(acc, cnt, tokens_b, code_base, an[i],
                            merge_statements_from_tokens, get_category)

        for pos_row, neg_row in pairs:
            pa, pb, pids, pseg, _pl, _pcb = _build_inputs(
                tokenizer, pos_row, args.max_seq_length)
            na, nb, nids, nseg, _nl, _ncb = _build_inputs(
                tokenizer, neg_row, args.max_seq_length)
            pos_batch.append((pids, pseg, 1, len(pa), pb))
            neg_batch.append((nids, nseg, 0, len(na), nb))
            if len(pos_batch) < args.batch_size:
                continue
            flush(pos_batch, neg_batch)
            done += len(pos_batch)
            pos_batch, neg_batch = [], []
            if done % 3200 == 0:
                print('  processed %d / %d contrastive pairs' % (done, len(pairs)), flush=True)
        if pos_batch:
            flush(pos_batch, neg_batch)
    else:
        use_pos = args.pos_only or args.target == 'score'
        pairs = _iter_pairs(args.train_file, args.n, args.seed, pos_only=use_pos)
        print('sampled %d train pairs%s' % (len(pairs), ' (positives only)' if use_pos else ''), flush=True)

        batch = []
        seen = 0
        for row in pairs:
            tokens_a, tokens_b, ids, seg, label, code_base = _build_inputs(
                tokenizer, row, args.max_seq_length)
            batch.append((ids, seg, label, len(tokens_a), tokens_b))
            if len(batch) < args.batch_size:
                continue
            ids_t, mask_t, seg_t, lab_t, meta = _pad_batch(tokenizer, batch)
            ids_t, mask_t, seg_t, lab_t = (t.to(device) for t in (ids_t, mask_t, seg_t, lab_t))
            gn = _grad_norms(model, emb, ids_t, mask_t, seg_t, lab_t, args.target)
            for i, (ta_len, tokens_b, code_base) in enumerate(meta):
                _accumulate(acc, cnt, tokens_b, code_base, gn[i],
                            merge_statements_from_tokens, get_category,
                            norm_sample=args.norm_per_sample)
            seen += len(batch)
            batch = []
            if seen % 3200 == 0:
                print('  processed %d / %d' % (seen, len(pairs)), flush=True)

        if batch:
            ids_t, mask_t, seg_t, lab_t, meta = _pad_batch(tokenizer, batch)
            ids_t, mask_t, seg_t, lab_t = (t.to(device) for t in (ids_t, mask_t, seg_t, lab_t))
            gn = _grad_norms(model, emb, ids_t, mask_t, seg_t, lab_t, args.target)
            for i, (ta_len, tokens_b, code_base) in enumerate(meta):
                _accumulate(acc, cnt, tokens_b, code_base, gn[i],
                            merge_statements_from_tokens, get_category,
                            norm_sample=args.norm_per_sample)

    top_key = 'codesearch_codet5' if args.model_type == 'codet5' else 'codesearch_codetbert'
    table_raw = _finalize(acc, cnt, 'raw')
    table_pct = _finalize(acc, cnt, 'percentile')

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'wb') as h:
        pickle.dump({top_key: table_raw}, h, protocol=pickle.HIGHEST_PROTOCOL)
    if args.out_percentile:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_percentile)), exist_ok=True)
        with open(args.out_percentile, 'wb') as h:
            pickle.dump({top_key: table_pct}, h, protocol=pickle.HIGHEST_PROTOCOL)

    # coverage report
    print('=== category token coverage (raw) ===', flush=True)
    total = 0
    for cat in CATEGORIES:
        n = len(table_raw.get(cat, {}))
        total += n
        print('  %-14s %6d tokens' % (cat, n), flush=True)
    print('total (category,token) entries = %d' % total, flush=True)
    print('wrote %s' % args.out, flush=True)


if __name__ == '__main__':
    main()
