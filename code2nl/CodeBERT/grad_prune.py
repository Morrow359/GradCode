# ---------------------------------------------------------------------------
# GradCode core module (strategy: fc_grad; CodeBERT / summarization): LeaF-style instance-level
# gradient pruning.
#
# Transferred from LeaF (Learning to Focus, NeurIPS'25, arXiv:2506.07851):
# token importance = |d s / d x_i| w.r.t. the token embedding, min-max normalized
# per instance; low-sensitivity source tokens are removed.
#
# Inference has no target, so the scalar is self-supervised: generate a pseudo
# reference y_hat with the model's own beam search, then s = NLL(y_hat | source)
# (the model's ordinary teacher-forced loss) and backprop to the source-token
# embeddings. This replaces LeanCode's static attention lookup with instance-level
# real-gradient scores, at the cost of one extra generate + one forward/backward,
# which only runs at test time.
# ---------------------------------------------------------------------------
import os

import torch

FC_STRUCT_CHARS = frozenset('{}()[];,')
_FC_SPECIAL_TOKENS = frozenset(['<s>', '</s>', '<pad>', '<unk>', '<mask>'])


def _is_special(token):
    return token in _FC_SPECIAL_TOKENS


def _is_structural(token):
    if token in _FC_SPECIAL_TOKENS:
        return True
    core = token.replace('Ġ', '')
    return bool(core) and all(ch in FC_STRUCT_CHARS for ch in core)


def _resolve_embedding(model):
    enc = model.encoder
    try:
        return enc.embeddings.word_embeddings
    except AttributeError:
        return enc.shared


class _EmbCapture(object):
    # The decoder reuses the encoder's word embedding for the target tokens. The
    # encoder runs first, so capture only the FIRST invocation = source embeddings.
    def __init__(self):
        self.out = None

    def __call__(self, module, inputs, output):
        if self.out is None:
            self.out = output


def _minmax(t):
    mn = t.min()
    mx = t.max()
    if float(mx - mn) < 1e-12:
        return torch.zeros_like(t)
    return (t - mn) / (mx - mn)


def _teacher_forced_importance(inner, source_ids, source_mask, target_ids, target_mask):
    embed = _resolve_embedding(inner)
    cap = _EmbCapture()
    handle = embed.register_forward_hook(cap)
    try:
        with torch.enable_grad():
            out = inner(source_ids=source_ids, source_mask=source_mask,
                        target_ids=target_ids, target_mask=target_mask)
            loss = out[0]
            if cap.out is None or not cap.out.requires_grad or loss is None:
                return None
            grad = torch.autograd.grad(loss, cap.out, retain_graph=False)[0]
    finally:
        handle.remove()
    return grad.detach().norm(dim=-1)  # (B, L)


def _rebuild_from_importance(source_ids, source_mask, importance, ratio, tokenizer):
    B, L = source_ids.shape
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    keep_rows = []
    for b in range(B):
        real = [i for i in range(L) if bool(source_mask[b, i])]
        if not real:
            keep_rows.append([])
            continue
        last = real[-1]
        cand = [i for i in real if i != 0 and i != last
                and not _is_special(tokenizer.convert_ids_to_tokens(int(source_ids[b, i])))]
        if len(cand) <= 1:
            keep_rows.append([int(source_ids[b, i]) for i in real])
            continue
        target_len = int(len(cand) * ratio)
        if target_len >= len(cand):
            keep_rows.append([int(source_ids[b, i]) for i in real])
            continue
        target_len = max(target_len, 0)
        imp = _minmax(importance[b, cand].float())
        protected = set()
        for pos, i in enumerate(cand):
            if _is_structural(tokenizer.convert_ids_to_tokens(int(source_ids[b, i]))):
                protected.add(pos)
        keep_local = set(protected)
        budget = max(target_len, len(protected))
        for p in sorted(range(len(cand)), key=lambda p: -float(imp[p])):
            if len(keep_local) >= budget:
                break
            keep_local.add(p)
        cand_set = set(cand)
        kept_cand = {cand[p] for p in keep_local}
        kept_positions = [i for i in real if (i not in cand_set) or (i in kept_cand)]
        keep_rows.append([int(source_ids[b, i]) for i in kept_positions])

    new_len = max((len(r) for r in keep_rows), default=0)
    new_ids = torch.full((B, new_len), pad_id, dtype=source_ids.dtype, device=source_ids.device)
    new_mask = torch.zeros((B, new_len), dtype=source_mask.dtype, device=source_mask.device)
    for b, row in enumerate(keep_rows):
        if not row:
            continue
        new_ids[b, :len(row)] = torch.tensor(row, dtype=source_ids.dtype, device=source_ids.device)
        new_mask[b, :len(row)] = 1
    return new_ids, new_mask


def score_and_prune_codebert(inner, source_ids, source_mask, pseudo, ratio, tokenizer):
    # beam search pads hypotheses with 0 (see model.Seq2Seq), so 0 marks padding
    target_mask = (pseudo != 0).long()
    importance = _teacher_forced_importance(inner, source_ids, source_mask, pseudo, target_mask)
    if importance is None:
        return source_ids, source_mask
    return _rebuild_from_importance(source_ids, source_mask, importance, ratio, tokenizer)


def prune_source_batch_codebert(model, source_ids, source_mask, ratio, tokenizer):
    """Return (new_source_ids, new_source_mask) pruned to ~ratio of the source
    code length by LeaF-style gradient importance."""
    inner = model.module if hasattr(model, 'module') else model
    with torch.no_grad():
        preds = inner(source_ids=source_ids, source_mask=source_mask)  # (B, beam, T)
    pseudo = preds[:, 0, :]
    return score_and_prune_codebert(inner, source_ids, source_mask, pseudo, ratio, tokenizer)
