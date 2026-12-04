# -*- coding: utf-8 -*-
"""Synthetic tests for the contrastive-margin (cmargin) path in build_grad_table.

No data/model needed:
  1. _iter_pos_neg_pairs extracts consecutive pos/neg rows that SHARE code.
  2. _grad_attr_pair's hook-captured embeddings match an independent autograd
     recompute of signed g*emb, and attributions are shape-correct + signed.
  3. _accumulate sums SIGNED values algebraically across a pos row and a neg row
     for the same (category, token), with the tail-leftover rule intact.
  4. _finalize('raw') keeps the sign of the mean.
"""
import os, sys, csv, tempfile, types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'codesearch'))

import torch
# Windows: utils.py calls csv.field_size_limit(sys.maxsize) which overflows C long.
_orig_fsl = csv.field_size_limit
csv.field_size_limit = lambda x=None: (2**31 - 1) if x is None else _orig_fsl(min(x, 2**31 - 1))

from build_grad_table import (_iter_pos_neg_pairs, _grad_attr_pair, _accumulate,
                              _finalize, CATEGORIES)
from prune_dietcode import merge_statements_from_tokens
from utils import get_category

CS = '<CODESPLIT>'


def test_iter_pairs():
    lines = [
        CS.join(['1', 'u', 'f', 'qA', 'CODE1']),
        CS.join(['0', 'u', 'f', 'qB', 'CODE1']),   # pair  (share CODE1)
        CS.join(['1', 'u', 'f', 'qC', 'CODE2']),
        CS.join(['0', 'u', 'f', 'qD', 'CODE3']),   # NOT a pair (code differs)
        CS.join(['1', 'u', 'f', 'qE', 'CODE4']),
        CS.join(['0', 'u', 'f', 'qF', 'CODE4']),   # pair  (share CODE4)
    ]
    fd, path = tempfile.mkstemp(suffix='.txt')
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    try:
        pairs = _iter_pos_neg_pairs(path, n=100, seed=0)
    finally:
        os.remove(path)
    assert len(pairs) == 2, 'expected 2 pairs, got %d' % len(pairs)
    codes = [p[0][4] for p in pairs]
    assert codes == ['CODE1', 'CODE4'], codes
    for pos_row, neg_row in pairs:
        assert pos_row[0] == '1' and neg_row[0] == '0'
        assert pos_row[4] == neg_row[4], 'pair must share code'
    print('test_iter_pairs OK: %d pairs, codes=%s' % (len(pairs), codes))


class FakeEmb(torch.nn.Module):
    def __init__(self, V=64, D=8):
        super().__init__()
        torch.manual_seed(0)
        self.W = torch.nn.Parameter(torch.randn(V, D))

    def forward(self, ids):
        return self.W[ids]


class FakeModel(torch.nn.Module):
    def __init__(self, D=8):
        super().__init__()
        self.emb = FakeEmb(D=D)
        self.out = torch.nn.Parameter(torch.randn(D, 2))

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        x = self.emb(input_ids)          # (B, L, D)
        logits = x[:, 0, :] @ self.out   # (B, 2) -- reads position 0, like the real model
        return types.SimpleNamespace(logits=logits)


def test_grad_attr_pair():
    torch.set_grad_enabled(True)
    model = FakeModel()
    emb = model.emb
    B, L = 2, 6
    pos_ids = torch.randint(0, 64, (B, L))
    neg_ids = torch.randint(0, 64, (B, L))
    mask = torch.ones(B, L, dtype=torch.long)
    pos_t = (pos_ids, mask, None)
    neg_t = (neg_ids, mask, None)

    attr_p, attr_n = _grad_attr_pair(model, emb, pos_t, neg_t)
    assert attr_p.shape == (B, L) and attr_n.shape == (B, L), (attr_p.shape, attr_n.shape)
    assert torch.isfinite(attr_p).all() and torch.isfinite(attr_n).all()
    # signed: at least one negative attribution should appear
    assert (attr_p < 0).any() or (attr_n < 0).any(), 'attribution not signed'

    # independent recompute: replicate the SAME two-forward margin and g*emb
    x_p = model.emb(pos_ids)
    x_n = model.emb(neg_ids)
    lp = (x_p[:, 0, :] @ model.out)[:, 1]
    ln = (x_n[:, 0, :] @ model.out)[:, 1]
    s = (lp - ln).sum()
    gp, = torch.autograd.grad(s, x_p, retain_graph=True)
    gn, = torch.autograd.grad(s, x_n)
    exp_p = (gp * x_p).detach().sum(dim=-1)
    exp_n = (gn * x_n).detach().sum(dim=-1)
    assert torch.allclose(attr_p, exp_p, atol=1e-5), 'pos attribution mismatch'
    assert torch.allclose(attr_n, exp_n, atol=1e-5), 'neg attribution mismatch'
    print('test_grad_attr_pair OK: shapes ok, signed, matches independent autograd')


def test_signed_accumulation():
    # Same code under pos & neg; identical tokens so they accumulate together.
    # One ';'-terminated statement, all-unique tokens -> each (cat,token) is a
    # single position and gets one contribution from the pos row + one from neg.
    tokens_b = ['int', 'x', 'y', ';']
    code_base = 5
    row_len = code_base + len(tokens_b) + 1
    pos_gn = torch.zeros(row_len)
    neg_gn = torch.zeros(row_len)
    for k in range(len(tokens_b)):
        pos_gn[code_base + k] = float(k + 1)        # +1, +2, +3
        neg_gn[code_base + k] = float(-(k + 1))     # -1, -2, -3
    acc, cnt = {}, {}
    _accumulate(acc, cnt, tokens_b, code_base, pos_gn, merge_statements_from_tokens, get_category)
    _accumulate(acc, cnt, tokens_b, code_base, neg_gn, merge_statements_from_tokens, get_category)
    got = {(c, t): v for c, m in acc.items() for t, v in m.items()}
    for tok in tokens_b:
        matching = [v for (c, t), v in got.items() if t == tok]
        assert len(matching) == 1, 'token %s expected once, got %r' % (tok, matching)
        assert abs(matching[0]) < 1e-6, 'signed pos+neg should cancel for %s, got %r' % (tok, matching[0])
    # counts: each token seen twice (once per row)
    for c in cnt:
        for t, n in cnt[c].items():
            assert n == 2, 'token %s count %d != 2' % (t, n)
    print('test_signed_accumulation OK: pos+neg cancel, counts=2 per token')


def test_tail_leftover_signed():
    # content AFTER the last ';' -> tail-leftover path (same rule as delete_token)
    tokens_b = ['int', 'x', ';', 'return', 'y']
    code_base = 5
    row_len = code_base + len(tokens_b) + 1
    gn = torch.zeros(row_len)
    for k in range(len(tokens_b)):
        gn[code_base + k] = float(-(k + 1))
    acc, cnt = {}, {}
    _accumulate(acc, cnt, tokens_b, code_base, gn, merge_statements_from_tokens, get_category)
    total = sum(v for m in acc.values() for v in m.values())

    # independent recompute mirroring delete_token's split + leftover rule
    src = ['<s>'] + tokens_b + ['</s>']
    stmts, idxs = merge_statements_from_tokens(src)
    stmt_list, range_list = list(stmts), list(idxs)
    last = idxs[-1][1]
    leftover_hit = False
    if last < len(src) - 2:
        lo = src[last + 1:len(src) - 2]
        if lo:
            stmt_list.append(lo)
            range_list.append([last + 1, last + len(lo)])
            leftover_hit = True
    exp = 0.0
    for stmt, rng in zip(stmt_list, range_list):
        for k in range(len(stmt)):
            bidx = (rng[0] + k) - 1
            exp += float(gn[code_base + bidx])
    assert leftover_hit, 'test did not exercise the leftover path'
    assert abs(total - exp) < 1e-6, 'leftover signed sum mismatch: %r vs %r' % (total, exp)
    assert total < 0
    print('test_tail_leftover_signed OK: signed sum=%r over %d chunks (leftover hit)'
          % (total, len(stmt_list)))


def test_finalize_keeps_sign():
    acc = {'none': {'keep': 6.0, 'kill': -6.0}}
    cnt = {'none': {'keep': 2, 'kill': 2}}
    tbl = _finalize(acc, cnt, 'raw')
    assert abs(tbl['none']['keep'] - 3.0) < 1e-6
    assert abs(tbl['none']['kill'] + 3.0) < 1e-6
    # every category present -> delete_token never KeyErrors
    for cat in CATEGORIES:
        assert cat in tbl
    print('test_finalize_keeps_sign OK: keep=%.1f kill=%.1f, all cats present'
          % (tbl['none']['keep'], tbl['none']['kill']))


def test_grad_attr_pair_mag():
    torch.set_grad_enabled(True)
    model = FakeModel()
    emb = model.emb
    B, L = 2, 6
    pos_ids = torch.randint(0, 64, (B, L))
    neg_ids = torch.randint(0, 64, (B, L))
    mask = torch.ones(B, L, dtype=torch.long)
    attr_p, attr_n = _grad_attr_pair(model, emb, (pos_ids, mask, None), (neg_ids, mask, None), mode='mag')
    assert attr_p.shape == (B, L) and attr_n.shape == (B, L)
    assert (attr_p >= 0).all() and (attr_n >= 0).all(), 'mag attribution must be non-negative'

    # independent recompute: norm of grad of the margin
    x_p = model.emb(pos_ids); x_n = model.emb(neg_ids)
    s = ((x_p[:, 0, :] @ model.out)[:, 1] - (x_n[:, 0, :] @ model.out)[:, 1]).sum()
    gp, = torch.autograd.grad(s, x_p, retain_graph=True)
    gn, = torch.autograd.grad(s, x_n)
    exp_p = gp.detach().pow(2).sum(-1).sqrt()
    exp_n = gn.detach().pow(2).sum(-1).sqrt()
    assert torch.allclose(attr_p, exp_p, atol=1e-5)
    assert torch.allclose(attr_n, exp_n, atol=1e-5)
    print('test_grad_attr_pair_mag OK: non-negative, matches independent grad-norm')


test_iter_pairs()
test_grad_attr_pair()
test_grad_attr_pair_mag()
test_signed_accumulation()
test_tail_leftover_signed()
test_finalize_keeps_sign()
print('ALL_CMARGIN_TESTS_PASSED')
