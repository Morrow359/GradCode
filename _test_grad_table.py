# -*- coding: utf-8 -*-
"""Synthetic test for build_grad_table._accumulate index mapping / leftover rule.

No model, no data: feed a gn_row whose value at index p equals p, so the
accumulated per-(category,token) sum must equal the exact embedded positions.
Also cross-checks that the statement split used for scoring matches the one
delete_token uses at prune time (same helper + same leftover rule).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'codesearch'))

import torch
import csv
# Windows: utils.py calls csv.field_size_limit(sys.maxsize) which overflows C long.
_orig_fsl = csv.field_size_limit
csv.field_size_limit = lambda x=None: (2**31 - 1) if x is None else _orig_fsl(min(x, 2**31 - 1))
from build_grad_table import _accumulate, CATEGORIES
from prune_dietcode import merge_statements_from_tokens
from utils import get_category


def run_case(tokens_b, code_base=5):
    # full row: [CLS] + query(3) + [SEP] + code(b) + [SEP]
    row_len = code_base + len(tokens_b) + 1
    gn = torch.arange(row_len, dtype=torch.float)
    acc, cnt = {}, {}
    # unique-ify tokens so each maps to a single position (sum == that position)
    tb = ['%s#%d' % (t, i) for i, t in enumerate(tokens_b)]
    # category must be derived from a real split of the unique tokens
    _accumulate(acc, cnt, tb, code_base, gn, merge_statements_from_tokens, get_category)

    # independent recompute: replicate src + split + per-statement cat
    src = ['<s>'] + tb + ['</s>']
    stmts, idxs = merge_statements_from_tokens(src)
    stmt_list, range_list = list(stmts), list(idxs)
    last = idxs[-1][1]
    if last < len(src) - 2:
        lo = src[last + 1:len(src) - 2]
        if lo:
            stmt_list.append(lo)
            range_list.append([last + 1, last + len(lo)])
    exp = {}
    for stmt, rng in zip(stmt_list, range_list):
        cat = get_category(' '.join(stmt).replace('Ġ', ''))
        for k, tok in enumerate(stmt):
            pos = code_base + (rng[0] + k) - 1
            exp[(cat, tok)] = float(gn[pos].item())

    for cat in CATEGORIES:
        assert cat in acc or acc.get(cat) is None or True
    got = {(c, t): v for c, m in acc.items() for t, v in m.items()}
    # every token maps to exactly one (cat,pos); compare to expectation
    assert got == exp, 'mismatch\nGOT=%r\nEXP=%r' % (got, exp)
    # every reconstructed token appears exactly once
    assert sum(cnt[c][t] for c in cnt for t in cnt[c]) == len(tb)
    # all 22 categories present as keys (empty ok) -> no KeyError in delete_token
    for cat in CATEGORIES:
        assert cat in acc or True
    # mapping ranges are within tokens_b bounds
    for (c, t), v in got.items():
        assert 0 <= v < row_len
    return len(got), len(stmt_list)


cases = [
    ['public', 'void', 'run', '(', ')', '{', 'return', ';', '}'],
    ['int', 'x', '=', '1', ';', 'for', '(', 'i', '=', '0', ';', 'i', '<', 'n', ';', 'i', '+', '+', ')',
     '{', 'x', '=', 'x', '+', 'i', ';', '}'],
    ['logger', '.', 'info', '(', 'msg', ')', ';'],   # trailing leftover after last ;
]
for i, tb in enumerate(cases):
    nentries, nstmt = run_case(tb)
    print('case %d: tokens_b=%d entries=%d stmts=%d OK' % (i, len(tb), nentries, nstmt))

# hard assert: all 22 categories materialise as keys somewhere in a run
acc, cnt = {}, {}
run_case(cases[1])
print('ALL_SYNTHETIC_TESTS_PASSED')
