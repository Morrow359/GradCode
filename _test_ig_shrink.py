# Synthetic unit test for the two new mechanism paths: integrated gradients (ig)
# and shrinkage with a corpus token prior (shrink).
import warnings; warnings.filterwarnings('ignore')
import os, sys, types, tempfile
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

    def forward(self, input_ids, attention_mask, labels=None, output_attentions=False):
        e = self.emb(input_ids)
        m = attention_mask.unsqueeze(-1).float()
        pooled = (e * m).sum(1) / m.sum(1).clamp(min=1)
        logits = self.fc(pooled)
        attn = None
        if output_attentions:
            B, L = input_ids.shape
            torch.manual_seed(1234)
            a = torch.softmax(torch.randn(B, 2, L, L), dim=-1)
            attn = (a, a)
        return types.SimpleNamespace(logits=logits, attentions=attn)


def make_row(q_ids, code_ids, L):
    ids = [CLS] + q_ids + [SEP] + code_ids + [SEP]
    seg = [1] + [0] * (len(q_ids) + 1) + [1] * (len(code_ids) + 1)
    mask = [1] * len(ids)
    pad_n = L - len(ids)
    return ids + [PAD] * pad_n, mask + [0] * pad_n, seg + [0] * pad_n


CODE_A = [100, SEMI, 101, LBRACE, 102, SEMI, 103]
CODE_B = [110, 111, SEMI, 112]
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

for name, code in [('A', tuple(CODE_A)), ('B', tuple(CODE_B))]:
    pass


def check_keep(keep_map, mode):
    assert tuple(CODE_A) in keep_map and tuple(CODE_B) in keep_map, (mode, 'missing code')
    for name, code, want in [('A', tuple(CODE_A), 3), ('B', tuple(CODE_B), 2)]:
        ks = keep_map[code]
        for p, tid in enumerate(code):
            if tid in (SEMI, LBRACE):
                assert p in ks, (mode, 'structural dropped', name, p)
        assert len(ks) == want, (mode, name, ks)


def code_part(seq):
    seps = [i for i, t in enumerate(seq) if t == SEP]
    assert len(seps) >= 2, seq
    return seq[seps[0] + 1:seps[-1]]


# ---- IG importance: nonzero, shape correct ----
emb = g._resolve_embedding(model)
imp_ig = g._ig_importance(model, emb, ids, mask, 'margin', 6)
assert imp_ig is not None and imp_ig.shape == ids.shape, (imp_ig is None, imp_ig.shape)
assert float(imp_ig.abs().sum()) > 0, 'IG importance all zero'
print('IG importance OK, nonzero=' + str(float(imp_ig.sum())))

# dispatch through _grad_importance with FC_GRAD_IG=1
os.environ['FC_GRAD_IG'] = '1'
os.environ['FC_GRAD_IG_STEPS'] = '6'
imp_disp = g._grad_importance(model, emb, ids, mask, 'margin')
assert imp_disp is not None and imp_disp.shape == ids.shape
os.environ.pop('FC_GRAD_IG')
os.environ.pop('FC_GRAD_IG_STEPS')

# ---- IG pool mode ----
os.environ['FC_GRAD_POOL'] = '1'
os.environ['FC_GRAD_POOL_MODE'] = 'ig'
os.environ['FC_GRAD_IG_STEPS'] = '6'
keep_ig = g.build_pool_keep_map(model, tok, one_batch, ratio, device=torch.device('cpu'))
check_keep(keep_ig, 'ig')
n_ids, n_mask = g.prune_codesearch_batch_pooled(model, ids, mask, seg, ratio, tok, keep_ig)
seqs = [[int(x) for x in n_ids[b][n_mask[b].bool()]] for b in range(ids.shape[0])]
partsA = [code_part(seqs[b]) for b in (0, 1, 2)]
assert all(p == partsA[0] for p in partsA), ('ig code A differs across queries', partsA)
assert len(partsA[0]) == 3, partsA[0]
print('IG mode code A kept:', partsA[0])

# ---- shrink mode (alpha sweep, with disk cache) ----
cache = os.path.join(tempfile.gettempdir(), 'gradcode_test_shrink_cache.pt')
if os.path.exists(cache):
    os.remove(cache)
os.environ['FC_GRAD_POOL_MODE'] = 'shrink'
os.environ['FC_GRAD_SHRINK_CACHE'] = cache
for alpha in (0.3, 0.5, 0.7):
    os.environ['FC_GRAD_SHRINK_ALPHA'] = str(alpha)
    keep_sh = g.build_pool_keep_map(model, tok, one_batch, ratio, device=torch.device('cpu'))
    check_keep(keep_sh, 'shrink%s' % alpha)
    print('shrink alpha=%.1f code A keep_local=%s' % (alpha, sorted(keep_sh[tuple(CODE_A)])))
assert os.path.exists(cache), 'shrink cache not written'

# cache is reused: payload loads and yields the same keep sets
os.environ['FC_GRAD_SHRINK_ALPHA'] = '0.5'
keep_sh2 = g.build_pool_keep_map(model, tok, one_batch, ratio, device=torch.device('cpu'))
check_keep(keep_sh2, 'shrink cache-reuse')
print('shrink cache reuse OK, cache bytes=%d' % os.path.getsize(cache))

# alpha=1 should match a pure-instance ranking (no prior influence): still valid
os.environ['FC_GRAD_SHRINK_ALPHA'] = '1.0'
keep_a1 = g.build_pool_keep_map(model, tok, one_batch, ratio, device=torch.device('cpu'))
check_keep(keep_a1, 'shrink1.0')

# ---- pure dynamic attention mode (attn) ----
os.environ['FC_GRAD_POOL_MODE'] = 'attn'
keep_at = g.build_pool_keep_map(model, tok, one_batch, ratio, device=torch.device('cpu'))
check_keep(keep_at, 'attn')
print('attn mode code A keep_local=', sorted(keep_at[tuple(CODE_A)]))

# ---- corpus attention prior mode (attnprior) ----
os.environ['FC_GRAD_POOL_MODE'] = 'attnprior'
keep_atp = g.build_pool_keep_map(model, tok, one_batch, ratio, device=torch.device('cpu'))
check_keep(keep_atp, 'attnprior')
print('attnprior mode code A keep_local=', sorted(keep_atp[tuple(CODE_A)]))

# ---- SmoothGrad mode ----
os.environ['FC_GRAD_POOL_MODE'] = 'ig'
os.environ['FC_GRAD_SMOOTH'] = '1'
os.environ['FC_GRAD_SMOOTH_K'] = '4'
keep_sm = g.build_pool_keep_map(model, tok, one_batch, ratio, device=torch.device('cpu'))
check_keep(keep_sm, 'smooth')
print('smooth ok', sorted(keep_sm[tuple(CODE_A)]))
os.environ.pop('FC_GRAD_SMOOTH'); os.environ.pop('FC_GRAD_SMOOTH_K')

# ---- statement-level budget (attn signal) ----
os.environ['FC_GRAD_POOL_MODE'] = 'attn'
os.environ['FC_GRAD_STMT'] = '1'
keep_st = g.build_pool_keep_map(model, tok, one_batch, ratio, device=torch.device('cpu'))
check_keep(keep_st, 'attnstmt')
print('attnstmt ok', sorted(keep_st[tuple(CODE_A)]))
os.environ.pop('FC_GRAD_STMT')

# ---- statement-level budget (IG signal) ----
os.environ['FC_GRAD_POOL_MODE'] = 'ig'
os.environ['FC_GRAD_IG'] = '1'
os.environ['FC_GRAD_IG_STEPS'] = '6'
os.environ['FC_GRAD_STMT'] = '1'
keep_is = g.build_pool_keep_map(model, tok, one_batch, ratio, device=torch.device('cpu'))
check_keep(keep_is, 'igstmt')
print('igstmt ok', sorted(keep_is[tuple(CODE_A)]))
os.environ.pop('FC_GRAD_STMT'); os.environ.pop('FC_GRAD_IG'); os.environ.pop('FC_GRAD_IG_STEPS')

for k in ('FC_GRAD_POOL', 'FC_GRAD_POOL_MODE', 'FC_GRAD_SHRINK_ALPHA', 'FC_GRAD_SHRINK_CACHE'):
    os.environ.pop(k, None)

# ---- default path untouched ----
os.environ['FC_GRAD_POOL'] = '0'
os.environ['FC_GRAD_STEPS'] = '1'
d_ids, d_mask = g.prune_codesearch_batch(model, ids, mask, seg, ratio, tok)
assert d_ids.shape[0] == ids.shape[0]

print('ALL_IG_SHRINK_TESTS_PASSED')
