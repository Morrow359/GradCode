# -*- coding: utf-8 -*-
"""Synthetic test for build_attn_align_table._attn_align_scores.

Fakes the encoder (returns fixed hidden_states + attentions) and the classifier
head, then checks the vectorized head-split / einsum against an explicit
per-head loop that recomputes the same decision-aligned contribution:
    s_t = sum_h A^h_{0,t} * ( V^h_t . r^h ),  V^h = h_in @ W_V[h]^T + b_V[h],
    r^h = w~ @ W_O[:, h],  w~ = W1^T ( g .* (1 - tanh^2) ).
"""
import os, sys, csv, types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'codesearch'))
import torch
_orig = csv.field_size_limit
csv.field_size_limit = lambda x=None: (2**31 - 1) if x is None else _orig(min(x, 2**31 - 1))

from build_attn_align_table import _attn_align_scores


class FakeEnc(torch.nn.Module):
    def __init__(self, hs, A):
        super().__init__()
        self._hs = hs
        self._A = A

    def forward(self, input_ids=None, attention_mask=None,
                output_attentions=False, output_hidden_states=False):
        return types.SimpleNamespace(hidden_states=self._hs, attentions=(self._A,))


class FakeCls(torch.nn.Module):
    def __init__(self, D):
        super().__init__()
        torch.manual_seed(1)
        self.dense = torch.nn.Linear(D, D)
        self.out_proj = torch.nn.Linear(D, 2)


class FakeModel(torch.nn.Module):
    def __init__(self, enc, cls):
        super().__init__()
        self.encoder = enc
        self.classifier = cls


torch.manual_seed(0)
B, L, H, d = 3, 7, 4, 5
D = H * d
# hidden_states tuple: [-2] is input to last block, [-1] is last block output
h_in = torch.randn(B, L, D)
h_last = torch.randn(B, L, D)
A_full = torch.rand(B, H, L, L)
A_full = A_full / A_full.sum(-1, keepdim=True)   # softmax rows (shape only matters)
enc = FakeEnc(hs=(torch.randn(B, L, D), h_in, h_last), A=A_full)
cls = FakeCls(D)
model = FakeModel(enc, cls)

W_V = torch.randn(D, D)
b_V = torch.randn(D)
W_O = torch.randn(D, D)
proj = (W_V, b_V, W_O, H, d, D)

ids = torch.zeros(B, L, dtype=torch.long)
mask = torch.ones(B, L, dtype=torch.long)
s = _attn_align_scores(model, 'codet5', ids, mask, proj)
assert s.shape == (B, L), s.shape

# independent explicit per-head recompute
h0 = h_last[:, 0, :]
t = torch.tanh(cls.dense(h0))
g = cls.out_proj.weight[1]
w_tilde = (cls.dense.weight.t() @ (g.unsqueeze(0) * (1.0 - t * t)).t()).t()  # (B,D)
A = A_full[:, :, 0, :]                                                        # (B,H,L)
s_exp = torch.zeros(B, L)
for h in range(H):
    Vh = h_in @ W_V[h * d:(h + 1) * d, :].t() + b_V[h * d:(h + 1) * d]        # (B,L,d)
    Wh = W_O[:, h * d:(h + 1) * d]                                            # (D,d)
    rh = w_tilde @ Wh                                                        # (B,d)
    align_h = (Vh * rh.unsqueeze(1)).sum(-1)                                  # (B,L)
    s_exp = s_exp + A[:, h, :] * align_h

assert torch.allclose(s, s_exp, atol=1e-4), 'decision-aligned score mismatch'
print('test_attn_align_scores OK: shape %s, matches explicit per-head loop' % (tuple(s.shape),))
print('signed range [%.3f, %.3f], has_neg=%s' % (s.min().item(), s.max().item(), bool((s < 0).any())))
print('ALL_ATTNALIGN_TESTS_PASSED')
