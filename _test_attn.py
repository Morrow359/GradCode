# Unit test for attention x gradient (mechanism A): routing math + soft+attn e2e.
import warnings; warnings.filterwarnings('ignore')
import os, sys, types
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'codesearch'))
import grad_prune as g

# ---- 1) routing math: mean over layers/heads of attn[0->i] ----
B, L, H = 2, 5, 2
a1 = torch.zeros(B, H, L, L); a1[:, :, 0, 3] = 1.0   # layer1: CLS -> token 3
a2 = torch.zeros(B, H, L, L); a2[:, :, 0, 1] = 1.0   # layer2: CLS -> token 1
out = types.SimpleNamespace(attentions=(a1, a2))
r = g._routing_from_outputs(out, B, L, torch.device('cpu'))
assert r is not None and tuple(r.shape) == (B, L), r.shape
assert torch.allclose(r[0], torch.tensor([0.0, 0.5, 0.0, 0.5, 0.0])), r[0]
assert g._routing_from_outputs(types.SimpleNamespace(attentions=None), B, L, torch.device('cpu')) is None
print('routing math OK:', r[0].tolist())

# ---- 2) end-to-end soft + attention, synthetic model ----
PAD, CLS, SEP, SEMI, LBRACE = 0, 1, 2, 15, 16


class FakeTok:
    pad_token_id = PAD
    def convert_ids_to_tokens(self, i):
        return {PAD: '<pad>', CLS: '<s>', SEP: '</s>', SEMI: ';', LBRACE: '{'}.get(i, 'x%d' % i)


class FakeModel(nn.Module):
    def __init__(self, vocab=1024, dim=16, heads=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.fc = nn.Linear(dim, 2)
        self.heads = heads
    def get_input_embeddings(self):
        return self.emb
    def forward(self, input_ids, attention_mask, labels=None, output_attentions=False):
        e = self.emb(input_ids)
        m = attention_mask.unsqueeze(-1).float()
        pooled = (e * m).sum(1) / m.sum(1).clamp(min=1)
        logits = self.fc(pooled)
        atts = None
        if output_attentions:
            B, L = input_ids.shape
            atts = tuple(torch.full((B, self.heads, L, L), 1.0 / L) for _ in range(3))
        return types.SimpleNamespace(logits=logits, attentions=atts)


def make_row(q_ids, code_ids, L):
    ids = [CLS] + q_ids + [SEP] + code_ids + [SEP]
    seg = [1] + [0] * (len(q_ids) + 1) + [1] * (len(code_ids) + 1)
    mask = [1] * len(ids) + [0] * (L - len(ids))
    return ids + [PAD] * (L - len(ids)), mask, seg + [0] * (L - len(ids))


CODE_A = [100, SEMI, 101, LBRACE, 102, SEMI, 103]
CODE_B = [110, 111, SEMI, 112]
rows_spec = [([200, 201, 202], CODE_A), ([300, 301, 302, 303, 304], CODE_A),
             ([500, 501, 502, 503], CODE_B), ([600, 601, 602, 603, 604, 605], CODE_B)]
built = [make_row(q, c, 0) for (q, c) in rows_spec]
Lm = max(len(b[0]) for b in built)
built = [make_row(q, c, Lm) for (q, c) in rows_spec]
ids = torch.tensor([b[0] for b in built]); mask = torch.tensor([b[1] for b in built]); seg = torch.tensor([b[2] for b in built])
labels = torch.zeros(ids.shape[0], dtype=torch.long); idx = torch.arange(ids.shape[0])
batches = [(ids, mask, seg, labels, idx)]

model, tok, ratio = FakeModel(), FakeTok(), 0.5
os.environ['FC_GRAD_POOL'] = '1'
os.environ['FC_GRAD_POOL_MODE'] = 'soft'
os.environ['FC_GRAD_ATTN'] = '1'
assert g._attn_enabled()
keep = g.build_pool_keep_map(model, tok, batches, ratio, device=torch.device('cpu'))
assert tuple(CODE_A) in keep and tuple(CODE_B) in keep, keep.keys()
for name, code in [('A', tuple(CODE_A)), ('B', tuple(CODE_B))]:
    ks = keep[code]
    for p, tid in enumerate(code):
        if tid in (SEMI, LBRACE):
            assert p in ks, ('attn soft: structural dropped', name, p)
assert len(keep[tuple(CODE_A)]) == 3, keep[tuple(CODE_A)]
assert len(keep[tuple(CODE_B)]) == 2, keep[tuple(CODE_B)]
nid, nmk = g.prune_codesearch_batch_pooled(model, ids, mask, seg, ratio, tok, keep)
assert nid.shape[0] == ids.shape[0]
print('attn soft e2e OK; A keep_local=', sorted(keep[tuple(CODE_A)]), 'B=', sorted(keep[tuple(CODE_B)]))

os.environ.pop('FC_GRAD_ATTN', None)
print('ALL_ATTN_TESTS_PASSED')
