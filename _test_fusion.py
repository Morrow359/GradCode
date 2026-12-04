# -*- coding: utf-8 -*-
"""Local sanity test for build_fused_table.build()."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'codesearch'))
from build_fused_table import build, _global_pct

# synthetic: two categories, overlapping + single-side tokens
attn = {
    'a': {'t1': 0.9, 't2': 0.1, 't3': 0.5, 'onlyA': 0.7},
    'b': {'u1': 0.2, 'u2': 0.8},
}
grad = {
    'a': {'t1': 0.01, 't2': 5.0, 't3': 2.0, 'onlyG': 3.0},   # t1 low-grad, t2 high-grad (opposite of attn!)
    'b': {'u1': 4.0, 'u2': 0.5},
}

# global pct helpers
def order(tbl):
    # tokens sorted by value ascending -> list of (cat,tok)
    items = [(c, t, v) for c in tbl for t, v in tbl[c].items()]
    items.sort(key=lambda x: x[2])
    return [(c, t) for c, t, _ in items]

# alpha=1 : fusion order must equal attention global order
f1 = build(attn, grad, 1.0)
flat1 = {}
for c in f1:
    for t, v in f1[c].items():
        flat1[(c, t)] = v
# only compare tokens present in attn (attn-only keep attn rank; both -> attn rank)
attn_ord = [k for k in order(attn)]
f1_ord = sorted([k for k in flat1 if k in set(attn_ord)], key=lambda k: flat1[k])
assert attn_ord == f1_ord, ('alpha=1 must reproduce attention order', attn_ord, f1_ord)
print('alpha=1 reproduces attention global order OK')

# alpha=0 : for tokens in BOTH, order must equal grad order; attn-only tokens keep attn rank
f0 = build(attn, grad, 0.0)
flat0 = {(c, t): v for c in f0 for t, v in f0[c].items()}
both = set(attn['a']) & set(grad['a']) | set(attn['b']) & set(grad['b'])
grad_both = [(c, t) for (c, t) in order(grad) if (c, t) in both]
f0_both = sorted([k for k in flat0 if k in both], key=lambda k: flat0[k])
assert grad_both == f0_both, ('alpha=0 reproduces grad order on overlap', grad_both, f0_both)
print('alpha=0 reproduces grad global order on overlapping tokens OK')

# t1 has high attn (0.9) but low grad (0.01); t2 low attn (0.1) but high grad (5.0)
# alpha=1 : t1 kept (high), t2 pruned (low)  -> f1[t1]>f1[t2]
# alpha=0 : t2 kept, t1 pruned              -> f0[t1]<f0[t2]
assert flat1[('a','t1')] > flat1[('a','t2')], 'alpha=1 should rank t1 above t2'
assert flat0[('a','t1')] < flat0[('a','t2')], 'alpha=0 should rank t2 above t1'
print('sign-flip behavior across alpha OK (t1:t1>t2 at a=1, t1<t2 at a=0)')

# attn-only token keeps its attention rank at any alpha
for a in (0.0, 0.5, 0.7, 1.0):
    fa = build(attn, grad, a)
    assert abs(fa['a']['onlyA'] - _global_pct(attn)[('a','onlyA')]) < 1e-9
# grad-only token keeps its grad rank at any alpha
for a in (0.0, 0.5, 0.7, 1.0):
    fa = build(attn, grad, a)
    assert abs(fa['a']['onlyG'] - _global_pct(grad)[('a','onlyG')]) < 1e-9
print('missing-side imputation (onlyA keeps attn rank, onlyG keeps grad rank) OK')
print('ALL_FUSION_TESTS_PASSED')
