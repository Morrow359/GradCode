# Synthetic unit test for the pool-mode ("one pruning per unique code") path.
import warnings; warnings.filterwarnings('ignore')
import os, sys, types
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'codesearch'))
import grad_prune as g

PAD, CLS, SEP, SEMI, LBRACE = 0, 1, 2, 15, 16


class FakeTok:
    pad_token_id = PAD

    def convert_ids_to_tokens(self, i):
        return {PAD: '<pad>', CLS: '<s>', SEP: '</s>', SEMI: ';', LBRACE: '{'}.get(i, 'x%d' % i)


class FakeModel(nn.Module):
    def __init__(self, vocab=1024, dim=16):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.fc = nn.Linear(dim, 2)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, attention_mask, labels=None):
        e = self.emb(input_ids)                       # (B,L,dim)
        m = attention_mask.unsqueeze(-1).float()
        pooled = (e * m).sum(1) / m.sum(1).clamp(min=1)
        logits = self.fc(pooled)                      # (B,2)
        return types.SimpleNamespace(logits=logits)


def make_row(q_ids, code_ids, L):
    ids = [CLS] + q_ids + [SEP] + code_ids + [SEP]
    seg = [1] + [0] * (len(q_ids) + 1) + [1] * (len(code_ids) + 1)
    mask = [1] * len(ids)
    pad_n = L - len(ids)
    return ids + [PAD] * pad_n, mask + [0] * pad_n, seg + [0] * pad_n


# code A has 7 tokens (two ';' + one '{'); code B has 4 tokens (one ';').
CODE_A = [100, SEMI, 101, LBRACE, 102, SEMI, 103]
CODE_B = [110, 111, SEMI, 112]
# same code, different query lengths -> code sits at different absolute offsets
rows_spec = [
    ([200, 201, 202], CODE_A),
    ([300, 301, 302, 303, 304], CODE_A),
    ([400, 401, 402, 403, 404, 405, 406], CODE_A),
    ([500, 501, 502, 503], CODE_B),
    ([600, 601, 602, 603, 604, 605], CODE_B),
]
built = [make_row(q, c, 0) for (q, c) in rows_spec]
L = max(len(b[0]) for b in built)
built = [make_row(q, c, L) for (q, c) in rows_spec]

ids = torch.tensor([b[0] for b in built])
mask = torch.tensor([b[1] for b in built])
seg = torch.tensor([b[2] for b in built])
labels = torch.zeros(ids.shape[0], dtype=torch.long)
idx = torch.arange(ids.shape[0])
one_batch = [(ids, mask, seg, labels, idx)]

model = FakeModel()
tok = FakeTok()
ratio = 0.5

# ---- Pass 1: build one keep-set per unique code ----
os.environ['FC_GRAD_POOL'] = '1'
assert g.pool_enabled()
keep_map = g.build_pool_keep_map(model, tok, one_batch, ratio, device=torch.device('cpu'))
print('keep_map keys (code token tuples):')
for k, v in keep_map.items():
    print('  ', k, '-> keep_local', sorted(v))
assert tuple(CODE_A) in keep_map and tuple(CODE_B) in keep_map, 'both codes present'

# expected counts: A keeps max(int(7*0.5), 3 protected)=3; B keeps max(int(4*0.5),1)=2
assert len(keep_map[tuple(CODE_A)]) == 3, keep_map[tuple(CODE_A)]
assert len(keep_map[tuple(CODE_B)]) == 2, keep_map[tuple(CODE_B)]
# structural anchors always kept
for p, tid in enumerate(CODE_A):
    if tid in (SEMI, LBRACE):
        assert p in keep_map[tuple(CODE_A)], ('A structural dropped', p)
for p, tid in enumerate(CODE_B):
    if tid == SEMI:
        assert p in keep_map[tuple(CODE_B)], ('B structural dropped', p)

# ---- Pass 2: apply; the SAME code must get an IDENTICAL kept code sequence ----
new_ids, new_mask = g.prune_codesearch_batch_pooled(model, ids, mask, seg, ratio, tok, keep_map)


def kept_code_seq(row_ids, row_mask, seg_row):
    real = [i for i in range(len(row_ids)) if row_mask[i]]
    # candidate original positions (before prune) is ambiguous here, so just expose
    return [int(row_ids[i]) for i in real]


sequences = [kept_code_seq(new_ids[b], new_mask[b], None) for b in range(ids.shape[0])]
# code A rows: 0,1,2 ; code B rows: 3,4
def code_part(seq):
    # strip leading [CLS], the query, first [SEP], trailing [SEP]: everything
    # between the middle SEPs is the (pruned) code. Recover by locating SEPs.
    seps = [i for i, t in enumerate(seq) if t == SEP]
    assert len(seps) >= 2, seq
    return seq[seps[0] + 1:seps[-1]]

for grp, name in [((0, 1, 2), 'A'), ((3, 4), 'B')]:
    parts = [code_part(sequences[b]) for b in grp]
    print('code %s kept sequences per query:' % name, parts)
    assert all(p == parts[0] for p in parts), ('code %s differs across queries' % name, parts)
    # order preserved (structural markers present)
    assert all(t in parts[0] for t in ([SEMI] if name == 'A' else [SEMI]))

# ratio sanity on code A: kept code has 3 tokens
assert len(code_part(sequences[0])) == 3, code_part(sequences[0])
assert len(code_part(sequences[3])) == 2, code_part(sequences[3])

# CLS at front, final SEP at end
for b in range(ids.shape[0]):
    real = [int(x) for x in new_ids[b][new_mask[b].bool()]]
    assert real[0] == CLS and real[-1] == SEP, (b, real)

# ---- best-query self-selection mode ----
os.environ['FC_GRAD_POOL'] = '1'
os.environ['FC_GRAD_POOL_MODE'] = 'best'
keep_best = g.build_pool_keep_map(model, tok, one_batch, ratio, device=torch.device('cpu'))
assert tuple(CODE_A) in keep_best and tuple(CODE_B) in keep_best
for name, code in [('A', tuple(CODE_A)), ('B', tuple(CODE_B))]:
    ks = keep_best[code]
    for p, tid in enumerate(code):
        if tid in (SEMI, LBRACE):
            assert p in ks, ('best: structural dropped', name, p)
assert len(keep_best[tuple(CODE_A)]) == 3, keep_best[tuple(CODE_A)]
assert len(keep_best[tuple(CODE_B)]) == 2, keep_best[tuple(CODE_B)]
new_ids2, new_mask2 = g.prune_codesearch_batch_pooled(model, ids, mask, seg, ratio, tok, keep_best)
seq2 = [[int(x) for x in new_ids2[b][new_mask2[b].bool()]] for b in range(ids.shape[0])]
partsA = [code_part(seq2[b]) for b in (0, 1, 2)]
assert all(p == partsA[0] for p in partsA), partsA
print('BEST mode code A kept:', partsA[0])

# ---- soft / listwise (global two-pass) mode ----
os.environ['FC_GRAD_POOL'] = '1'
os.environ['FC_GRAD_POOL_MODE'] = 'soft'
os.environ['FC_GRAD_POOL_TEMP'] = '1.0'
keep_soft = g.build_pool_keep_map(model, tok, one_batch, ratio, device=torch.device('cpu'))
assert tuple(CODE_A) in keep_soft and tuple(CODE_B) in keep_soft
for name, code in [('A', tuple(CODE_A)), ('B', tuple(CODE_B))]:
    ks = keep_soft[code]
    for p, tid in enumerate(code):
        if tid in (SEMI, LBRACE):
            assert p in ks, ('soft: structural dropped', name, p)
assert len(keep_soft[tuple(CODE_A)]) == 3, keep_soft[tuple(CODE_A)]
assert len(keep_soft[tuple(CODE_B)]) == 2, keep_soft[tuple(CODE_B)]
new_ids3, new_mask3 = g.prune_codesearch_batch_pooled(model, ids, mask, seg, ratio, tok, keep_soft)
seq3 = [[int(x) for x in new_ids3[b][new_mask3[b].bool()]] for b in range(ids.shape[0])]
partsA3 = [code_part(seq3[b]) for b in (0, 1, 2)]
assert all(p == partsA3[0] for p in partsA3), partsA3
print('SOFT mode code A kept:', partsA3[0])

# order-independence: same rows, different batching -> same pruned sequence
alt_batches = [
    (ids[0:2], mask[0:2], seg[0:2], labels[0:2], idx[0:2]),
    (ids[2:5], mask[2:5], seg[2:5], labels[2:5], idx[2:5]),
]
keep_soft2 = g.build_pool_keep_map(model, tok, alt_batches, ratio, device=torch.device('cpu'))
new_ids4, new_mask4 = g.prune_codesearch_batch_pooled(model, ids, mask, seg, ratio, tok, keep_soft2)
seq4 = [[int(x) for x in new_ids4[b][new_mask4[b].bool()]] for b in range(ids.shape[0])]
assert seq4 == seq3, ('soft order-dependent', seq3, seq4)
print('SOFT order-independence OK')

os.environ['FC_GRAD_POOL_MODE'] = 'avg'
os.environ.pop('FC_GRAD_POOL_TEMP', None)

# ---- default (pool off) path still works and is untouched ----
os.environ['FC_GRAD_POOL'] = '0'
os.environ['FC_GRAD_STEPS'] = '1'
os.environ['FC_GRAD_RANDOM'] = '0'
d_ids, d_mask = g.prune_codesearch_batch(model, ids, mask, seg, ratio, tok)
assert d_ids.shape[0] == ids.shape[0]
os.environ.pop('FC_GRAD_STEPS'); os.environ.pop('FC_GRAD_RANDOM')

print('ALL_POOL_TESTS_PASSED')
