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


def _fuse(a, g, alpha, fusion, lam=1.0):
    """Combine two global-percentile importances in [0,1].

    linear   : alpha*a + (1-alpha)*g           (GradCode default)
    product  : a*g                             (consensus of low ranks)
    max      : max(a,g)                        (union / consensus-protect:
                                                 never scores below attention)
    min      : min(a,g)                        (intersection / aggressive)
    noisyor  : a + g - a*g                     (probabilistic union)
    harmonic : 2ag/(a+g)                       (soft consensus)
    gated    : (1-|a-g|)*mean + |a-g|*max      (agree->mean, disagree->protect)
    promote  : a + lam*g*(1-a)                 (attention-anchored promotion:
                                                 gradient only fills the slack
                                                 left by attention; >= a for all
                                                 lam in [0,1]; lam=0 -> LeanCode,
                                                 lam=1 -> noisy-OR)
    """
    if fusion == 'linear':
        return alpha * a + (1.0 - alpha) * g
    if fusion == 'product':
        return a * g
    if fusion == 'max':
        return max(a, g)
    if fusion == 'min':
        return min(a, g)
    if fusion == 'noisyor':
        return a + g - a * g
    if fusion == 'harmonic':
        return 0.0 if (a + g) == 0 else 2.0 * a * g / (a + g)
    if fusion == 'gated':
        w = abs(a - g)
        return (1.0 - w) * ((a + g) / 2.0) + w * max(a, g)
    if fusion == 'promote':
        return a + lam * g * (1.0 - a)
    raise ValueError('unknown fusion: %s' % fusion)


def build(attn, grad, alpha, fusion='linear', lam=1.0):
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
                d[t] = _fuse(a, g, alpha, fusion, lam)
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
    ap.add_argument('--alpha', type=float, default=0.5, help='weight on attention rank in [0,1] (linear fusion only)')
    ap.add_argument('--fusion', choices=['linear', 'product', 'max', 'min', 'noisyor', 'harmonic', 'gated', 'promote'],
                    default='linear', help='how to combine the two global-percentile importances')
    ap.add_argument('--lam', type=float, default=1.0, help='promotion strength in [0,1] (promote fusion only)')
    ap.add_argument('--task', choices=['codesearch', 'code2nl'], default='codesearch')
    ap.add_argument('--weights_dir', default='./leancode_weights')
    args = ap.parse_args()

    base = 'codet5' if args.model_type == 'codet5' else 'codebert'
    attn_path, grad_path, out_prefix, key = _paths(args.task, base, args.weights_dir)
    with open(attn_path, 'rb') as h:
        attn = pickle.load(h)[key]
    with open(grad_path, 'rb') as h:
        grad = pickle.load(h)[key]

    fused = build(attn, grad, args.alpha, args.fusion, args.lam)
    if args.fusion == 'linear':
        tag = 'a%d' % int(round(args.alpha * 100))
    elif args.fusion == 'promote':
        tag = 'promote%d' % int(round(args.lam * 100))
    else:
        tag = args.fusion
    out_path = os.path.join(args.weights_dir, '%s_fused_%s.pkl' % (out_prefix, tag))
    with open(out_path, 'wb') as h:
        pickle.dump({key: fused}, h, protocol=pickle.HIGHEST_PROTOCOL)
    n_entries = sum(len(v) for v in fused.values())
    print('task=%s fusion=%s alpha=%.2f lam=%.2f wrote %s  cats=%d entries=%d' % (
        args.task, args.fusion, args.alpha, args.lam, out_path, len(fused), n_entries))


if __name__ == '__main__':
    main()
