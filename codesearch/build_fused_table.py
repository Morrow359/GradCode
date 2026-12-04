# -*- coding: utf-8 -*-
"""Static salience x sensitivity fusion of two inductive train-set tables.

Inputs (both {top_key: {category: {token: weight}}}, all-positive):
  attention table  ./leancode_weights/codesearch_<base>.pkl          (LeanCode salience)
  score-grad table  ./leancode_weights/codesearch_<base>_gradscore.pkl (decision sensitivity)

Each table is mapped to a GLOBAL percentile over all (category, token) entries, so the
cross-category ordering that delete_token's single global min-heap relies on is preserved
(within-category normalization is what made every *_pct table collapse). For a token present
in BOTH tables the fused score is alpha*rank_attn + (1-alpha)*rank_grad; a token present in
only one keeps that table's rank (missing side is imputed with the same rank, i.e. no nudge).
Hence alpha=1 reproduces LeanCode exactly and alpha=0 reproduces the score table for the
overlapping common tokens.

Writes ./leancode_weights/codesearch_<base>_fused_a<alpha%>.pkl with the same key/shape.
"""
import argparse
import os
import pickle


def _global_pct(table):
    """{(cat,tok): percentile in [0,1]} over ALL entries of `table`."""
    items = [(c, t, v) for c in table for t, v in table[c].items()]
    items.sort(key=lambda x: x[2])
    n = len(items)
    denom = (n - 1) if n > 1 else 1
    return {(c, t): (i / denom) for i, (c, t, _v) in enumerate(items)}


def build(attn, grad, alpha):
    cats = sorted(set(attn) | set(grad))
    for c in cats:
        attn.setdefault(c, {})
        grad.setdefault(c, {})
    ra = _global_pct(attn)
    rg = _global_pct(grad)
    out = {}
    for c in cats:
        d = {}
        for t in set(attn[c]) | set(grad[c]):
            a = ra.get((c, t))
            g = rg.get((c, t))
            if a is not None and g is not None:
                d[t] = alpha * a + (1.0 - alpha) * g
            elif a is not None:
                d[t] = a
            else:
                d[t] = g
        out[c] = d
    return out


def _paths(task, base, weights_dir):
    """Return (attn_path, grad_path, out_prefix, key) for a task/base combo."""
    if task == 'codesearch':
        key = 'codesearch_codet5' if base == 'codet5' else 'codesearch_codetbert'
        attn = os.path.join(weights_dir, 'codesearch_%s.pkl' % base)
        grad = os.path.join(weights_dir, 'codesearch_%s_gradscore.pkl' % base)
        out_prefix = 'codesearch_%s' % base
    else:  # code2nl
        if base == 'codet5':
            key = 'code2nl_codet5'
            attn = os.path.join(weights_dir, 'code2nl_codet5_source.pkl')
        else:
            key = 'code2nl_codetbert'
            attn = os.path.join(weights_dir, 'code2nl_codebert_12.pkl')
        grad = os.path.join(weights_dir, 'code2nl_%s_gradscore.pkl' % base)
        out_prefix = 'code2nl_%s' % base
    return attn, grad, out_prefix, key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_type', choices=['codet5', 'roberta'], required=True)
    ap.add_argument('--alpha', type=float, required=True, help='weight on attention rank in [0,1]')
    ap.add_argument('--task', choices=['codesearch', 'code2nl'], default='codesearch')
    ap.add_argument('--weights_dir', default='./leancode_weights')
    args = ap.parse_args()

    base = 'codet5' if args.model_type == 'codet5' else 'codebert'
    attn_path, grad_path, out_prefix, key = _paths(args.task, base, args.weights_dir)
    with open(attn_path, 'rb') as h:
        attn = pickle.load(h)[key]
    with open(grad_path, 'rb') as h:
        grad = pickle.load(h)[key]

    fused = build(attn, grad, args.alpha)
    apct = int(round(args.alpha * 100))
    out_path = os.path.join(args.weights_dir, '%s_fused_a%d.pkl' % (out_prefix, apct))
    with open(out_path, 'wb') as h:
        pickle.dump({key: fused}, h, protocol=pickle.HIGHEST_PROTOCOL)
    n_entries = sum(len(v) for v in fused.values())
    print('task=%s alpha=%.2f wrote %s  cats=%d entries=%d' % (
        args.task, args.alpha, out_path, len(fused), n_entries))


if __name__ == '__main__':
    main()
