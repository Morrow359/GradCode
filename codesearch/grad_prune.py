# ---------------------------------------------------------------------------
# GradCode core module (strategy: fc_grad): LeaF-style instance-level gradient pruning.
#
# Transferred from LeaF (Learning to Focus, NeurIPS'25, arXiv:2506.07851):
# a token's importance is its gradient sensitivity |d s / d x_i| w.r.t. the token
# embedding x_i, min-max normalized per instance. We drop the lowest-sensitivity
# candidate tokens. Unlike LeaF (which contrasts a teacher and a student), we run
# a single model with no labels at inference, so the scalar s is built from the
# model's own prediction (label-free self-supervision):
#   codesearch : s = logit_1 - logit_0  (the match decision margin)
#
# This replaces LeanCode's static (token, category) attention lookup + global
# heap entirely: scores are computed per instance from the real model gradient,
# so they are instance-adaptive (W1), cross-category comparable (W3) and do not
# pin unseen tokens (W4). Computed in a first forward pass (with grad); the task
# logits come from a second forward pass on the pruned input.
# ---------------------------------------------------------------------------
import os

import torch

FC_STRUCT_CHARS = frozenset('{}()[];,')
_FC_SPECIAL_TOKENS = frozenset(['<s>', '</s>', '<pad>'])
FC_GRAD_TARGET = os.environ.get('FC_GRAD_TARGET', 'margin').lower()


def _is_structural(token):
    # protect tokens made purely of structural delimiters (BPE may merge them,
    # e.g. '){', 'Ġ}'); the [CLS]/[SEP] markers are excluded from candidates.
    if token in _FC_SPECIAL_TOKENS:
        return True
    core = token.replace('Ġ', '')  # strip the roberta space marker 'Ġ'
    return bool(core) and all(ch in FC_STRUCT_CHARS for ch in core)


def _resolve_embedding(model):
    # T5: model.encoder.encoder.embed_tokens (shared with model.encoder.shared)
    try:
        return model.encoder.encoder.embed_tokens
    except AttributeError:
        pass
    try:
        return model.encoder.shared
    except AttributeError:
        pass
    return model.get_input_embeddings()


class _EmbCapture(object):
    def __init__(self):
        self.out = None

    def __call__(self, module, inputs, output):
        self.out = output


def _minmax(t):
    mn = t.min()
    mx = t.max()
    if float(mx - mn) < 1e-12:
        return torch.zeros_like(t)
    return (t - mn) / (mx - mn)


def _candidate_positions(ids_row, mask_row, seg_row, length):
    # candidate = tokens of the second sequence (candidate code), i.e. the real
    # tokens with segment id 1 excluding the leading [CLS] (pos 0, also seg 1)
    # and the trailing [SEP] (the last real token, also seg 1).
    real_idx = [i for i in range(length) if bool(mask_row[i])]
    if not real_idx:
        return real_idx, []
    last_real = real_idx[-1]
    cand = [i for i in real_idx if int(seg_row[i]) == 1 and i != 0 and i != last_real]
    return real_idx, cand


def prune_codesearch_batch(model, input_ids, attention_mask, segment_ids, ratio,
                           tokenizer, target=None):
    """Return (new_input_ids, new_attention_mask) with candidate-code tokens
    pruned to ~ratio of their length by LeaF-style gradient importance.

    model: CodeT5ForSequenceClassification (may be DataParallel-wrapped).
    ratio: keep ratio in (0, 1] (e.g. 0.9 keeps 90%, deletes 10%).
    """
    target = (target or FC_GRAD_TARGET)
    inner = model.module if hasattr(model, 'module') else model
    emb = _resolve_embedding(inner)
    cap = _EmbCapture()
    handle = emb.register_forward_hook(cap)
    try:
        with torch.enable_grad():
            outputs = inner(input_ids=input_ids, attention_mask=attention_mask, labels=None)
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
            if target == 'logit1':
                s = logits[:, 1].sum()
            else:  # 'margin' (default): logit match - logit non-match
                s = (logits[:, 1] - logits[:, 0]).sum()
            if cap.out is None or not cap.out.requires_grad:
                return input_ids, attention_mask
            grad = torch.autograd.grad(s, cap.out, retain_graph=False)[0]
    finally:
        handle.remove()

    importance = grad.detach().norm(dim=-1)  # (B, L)
    B, L = input_ids.shape
    pad_id = tokenizer.pad_token_id if (tokenizer is not None and tokenizer.pad_token_id is not None) else 0

    keep_rows = []
    for b in range(B):
        real_idx, cand = _candidate_positions(input_ids[b], attention_mask[b], segment_ids[b], L)
        if len(cand) <= 1:
            keep_rows.append([int(input_ids[b, i]) for i in real_idx])
            continue
        target_len = int(len(cand) * ratio)
        if target_len >= len(cand):
            keep_rows.append([int(input_ids[b, i]) for i in real_idx])
            continue
        if target_len < 0:
            target_len = 0

        imp = _minmax(importance[b, cand].float())  # scale-free per instance
        protected = set()
        if tokenizer is not None:
            for pos, i in enumerate(cand):
                tok = tokenizer.convert_ids_to_tokens(int(input_ids[b, i]))
                if _is_structural(tok):
                    protected.add(pos)
        keep_local = set(protected)
        budget = max(target_len, len(protected))
        order = sorted(range(len(cand)), key=lambda p: -float(imp[p]))
        for p in order:
            if len(keep_local) >= budget:
                break
            keep_local.add(p)

        cand_set = set(cand)
        kept_cand = {cand[p] for p in keep_local}
        kept_positions = [i for i in real_idx if (i not in cand_set) or (i in kept_cand)]
        keep_rows.append([int(input_ids[b, i]) for i in kept_positions])

    new_len = max((len(r) for r in keep_rows), default=0)
    new_ids = torch.full((B, new_len), pad_id, dtype=input_ids.dtype, device=input_ids.device)
    new_mask = torch.zeros((B, new_len), dtype=attention_mask.dtype, device=attention_mask.device)
    for b, row in enumerate(keep_rows):
        if not row:
            continue
        new_ids[b, :len(row)] = torch.tensor(row, dtype=input_ids.dtype, device=input_ids.device)
        new_mask[b, :len(row)] = 1
    return new_ids, new_mask
