# -*- coding: utf-8 -*-
"""Local unit test for code2nl gradient-table accumulation.

Verifies the risky part: the mapping from merge_statements ranges to code-token
positions, for BOTH code2nl delete_token wrappers ('null' for codebert, '<s>/</s>'
for codet5). The invariant that must hold: concatenating all statement tokens plus
the leftover `code[last_index:]` reproduces the original code token list exactly
(this is what delete_token's source_tokens_new does), and `_accumulate` maps every
code token exactly once to its gradient position.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CB = os.path.join(HERE, 'code2nl', 'CodeBERT')
if CB not in sys.path:
    sys.path.insert(0, CB)
sys.path.insert(0, os.path.join(HERE, 'code2nl'))

from prune_dietcode import merge_statements_from_tokens   # noqa: E402
from utils import get_category                            # noqa: E402
import build_grad_c2nl as B                               # noqa: E402


def _delete_new_tokens(code_tokens, merge_fn, wrapper):
    """Reproduce delete_token's source_tokens_new = statements + leftover."""
    if wrapper == 'null':
        padded = ['null'] + list(code_tokens)
        stmts, idxs = merge_fn(padded)
        out = []
        for s in stmts:
            out.extend(s)
        if idxs:
            last_index = idxs[-1][1]
            if last_index < len(code_tokens):
                out.extend(code_tokens[last_index:])
        return out
    else:
        padded = ['<s>'] + list(code_tokens) + ['</s>']
        stmts, idxs = merge_fn(padded)
        out = []
        for s in stmts:
            out.extend(s)
        if idxs:
            last_index = idxs[-1][1]
            if last_index < len(code_tokens):
                out.extend(code_tokens[last_index:])
        return out


def _run_wrapper(wrapper, code):
    assert _delete_new_tokens(code, merge_statements_from_tokens, wrapper) == code, \
        '%s: statement+leftover does not reproduce code tokens' % wrapper

    # gn_row[pos] = pos so we can recover exactly which position each token hit.
    L = len(code) + 2
    gn = torch.arange(0.0, float(L))
    acc, cnt = {}, {}
    B._accumulate(acc, cnt, code, 1, gn, merge_statements_from_tokens,
                  get_category, wrapper)

    total = sum(cnt[c][t] for c in cnt for t in cnt[c])
    assert total == len(code), '%s: mapped %d tokens, expected %d' % (
        wrapper, total, len(code))

    # Each code_idx was visited exactly once (gn pos = 1+code_idx). Reconstruct
    # the multiset of positions per token and compare with the brute-force truth.
    truth = {}
    for cidx, tok in enumerate(code):
        truth.setdefault(tok, []).append(1 + cidx)
    # Global per-token sum across all categories must equal sum of positions.
    got = {}
    for cat in acc:
        for tok, s in acc[cat].items():
            got[tok] = got.get(tok, 0.0) + s
    for tok, poss in truth.items():
        assert abs(got[tok] - float(sum(poss))) < 1e-4, \
            '%s: token %r grad-sum %r != %r' % (wrapper, tok, got[tok], sum(poss))
    print('  %-6s OK  tokens=%d cats=%d' % (wrapper, len(code), len(acc)))
    return acc, cnt


def main():
    code = ['Ġpublic', 'Ġint', 'Ġfoo', '(', ')', '{',
            'Ġfor', 'Ġ(', 'Ġi', '=', '0', ';',
            'Ġi', '<', 'Ġn', ';', 'Ġi', '+', '+', ')', '{',
            'Ġsum', '+=', 'Ġi', ';', '}',
            'Ġreturn', 'Ġsum', ';', '}']
    _run_wrapper('null', code)       # codebert wrapper
    _run_wrapper('<s>', code)        # codet5 wrapper

    # one closed statement followed by an unterminated tail -> exercises leftover
    frag = ['Ġint', 'Ġx', '=', 'Ġy', ';', 'Ġz', 'Ġw']
    _run_wrapper('null', frag)
    _run_wrapper('<s>', frag)

    # _finalize must pre-fill all 22 categories so delete_token never KeyErrors
    acc, cnt = {}, {}
    table = B._finalize(acc, cnt)
    assert len(table) == 22, 'expected 22 categories, got %d' % len(table)
    for cat in B.CATEGORIES:
        assert cat in table, 'missing category %s' % cat
    print('  finalize OK  22 categories present')
    print('ALL C2NL GRAD-TABLE TESTS PASSED')


if __name__ == '__main__':
    main()
