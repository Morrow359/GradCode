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
import math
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


def _attn_enabled():
    # Attention x gradient (mechanism A): weight each token's embedding-gradient
    # saliency by the instance's OWN routing (mean CLS->token attention over
    # layers/heads). Instance-dynamic, label-free, no static table.
    return os.environ.get('FC_GRAD_ATTN', '0') == '1'


def _ensure_attn(inner):
    # force the encoder(s) to emit attention maps (codet5 custom head ignores the
    # output_attentions kwarg and relies on encoder.config; roberta honours both).
    for obj in (getattr(inner, 'config', None),
                getattr(getattr(inner, 'encoder', None), 'config', None)):
        if obj is not None:
            try:
                obj.output_attentions = True
            except Exception:
                pass


def _routing_from_outputs(outputs, B, L, device):
    """Per-token routing weight from the pooled position (index 0) to every token:
    mean over layers & heads of attention[0 -> i]. Returns (B, L) or None."""
    attns = getattr(outputs, 'attentions', None)
    if not attns:
        return None
    acc = None
    for a in attns:
        r = a.detach()[:, :, 0, :].mean(dim=1)  # (B, L)
        acc = r if acc is None else acc + r
    return acc / len(attns)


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


def _env_steps():
    try:
        return max(1, int(os.environ.get('FC_GRAD_STEPS', '1')))
    except Exception:
        return 1


def _env_random():
    return os.environ.get('FC_GRAD_RANDOM', '0') == '1'


def _ig_steps():
    try:
        return max(1, int(os.environ.get('FC_GRAD_IG_STEPS', '12')))
    except Exception:
        return 12


def _ig_importance(inner, emb, ids, mask, target, steps):
    """Integrated-gradients per-token importance w.r.t. the retrieval scalar,
    integrating the embedding gradient along the path from the zero baseline to
    the real token embeddings (Sundararajan et al., 2017).

    Replaces the single-point gradient (linearization valid only for infinitesimal
    perturbation) with a path average, which is less variant and captures the
    nonlinear response. Returns per-token |IG| norm (B, L), or None on failure.
    """
    B, L = ids.shape
    with torch.no_grad():
        real = emb(ids).detach()  # (B, L, H)
    grad_acc = torch.zeros_like(real)
    denom = float(steps)
    for k in range(1, steps + 1):
        alpha = k / denom
        interp = (alpha * real).clone().requires_grad_(True)

        def _hook(module, _inp, _out, _interp=interp):
            return _interp

        handle = emb.register_forward_hook(_hook)
        try:
            with torch.enable_grad():
                outputs = inner(input_ids=ids, attention_mask=mask, labels=None)
                logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
                if target == 'logit1':
                    s = logits[:, 1].sum()
                else:
                    s = (logits[:, 1] - logits[:, 0]).sum()
                g = torch.autograd.grad(s, interp, retain_graph=False)[0]
        finally:
            handle.remove()
        grad_acc += g.detach()
    ig = real * (grad_acc / denom)  # (x - x') with x' = 0
    return ig.norm(dim=-1)


def _smooth_env():
    try:
        k = max(1, int(os.environ.get('FC_GRAD_SMOOTH_K', '8')))
    except Exception:
        k = 8
    try:
        sigma = float(os.environ.get('FC_GRAD_SMOOTH_SIGMA', '0.1'))
    except Exception:
        sigma = 0.1
    return k, sigma


def _smooth_importance(inner, emb, ids, mask, target, k=None, sigma=None):
    """SmoothGrad-style variance reduction: average the per-token embedding-gradient
    norm over K embeddings perturbed with Gaussian noise. Directly attacks the
    estimator VARIANCE (the diagnosed bottleneck of the weak margin scalar), and is
    cheaper than IG (K plain forward+backward vs a path integral)."""
    if k is None:
        k, sigma = _smooth_env()
    B, L = ids.shape
    with torch.no_grad():
        real = emb(ids).detach()
    acc = torch.zeros(B, L, device=real.device)
    for _ in range(k):
        noisy = (real + sigma * torch.randn_like(real)).clone().requires_grad_(True)

        def _hook(module, _inp, _out, _n=noisy):
            return _n

        handle = emb.register_forward_hook(_hook)
        try:
            with torch.enable_grad():
                outputs = inner(input_ids=ids, attention_mask=mask, labels=None)
                logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
                if target == 'logit1':
                    s = logits[:, 1].sum()
                else:
                    s = (logits[:, 1] - logits[:, 0]).sum()
                g = torch.autograd.grad(s, noisy, retain_graph=False)[0]
        finally:
            handle.remove()
        acc += g.detach().norm(dim=-1)
    return acc / float(k)


def _grad_importance(inner, emb, cur_ids, cur_mask, target, use_ig=None):
    """One forward+backward on the (already pruned) sequence; return per-token
    embedding-gradient norm (B, L). Returns None if grad is unavailable.

    When use_ig (or env FC_GRAD_IG=1) the single-point gradient is replaced by
    integrated gradients over a path from the zero baseline (observation-axis fix).
    """
    if use_ig is None:
        if os.environ.get('FC_GRAD_SMOOTH', '0') == '1':
            return _smooth_importance(inner, emb, cur_ids, cur_mask, target)
        use_ig = os.environ.get('FC_GRAD_IG', '0') == '1'
    if use_ig:
        return _ig_importance(inner, emb, cur_ids, cur_mask, target, _ig_steps())
    cap = _EmbCapture()
    handle = emb.register_forward_hook(cap)
    try:
        with torch.enable_grad():
            outputs = inner(input_ids=cur_ids, attention_mask=cur_mask, labels=None)
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
            if target == 'logit1':
                s = logits[:, 1].sum()
            else:  # 'margin'
                s = (logits[:, 1] - logits[:, 0]).sum()
            if cap.out is None or not cap.out.requires_grad:
                return None
            grad = torch.autograd.grad(s, cap.out, retain_graph=False)[0]
    finally:
        handle.remove()
    return grad.detach().norm(dim=-1)


def _prune_loop(model, input_ids, attention_mask, segment_ids, ratio, tokenizer,
                target, steps, random_mode):
    """Progressive (iterative) instance-gradient pruning.

    Deletes the candidate code tokens in `steps` small chunks, re-scoring with a
    fresh gradient on the already-shortened sequence after each chunk. This keeps
    every deletion step small enough for the first-order embedding-gradient proxy
    to stay faithful -- the failure mode of one-shot scoring at high deletion.

    random_mode=True replaces the gradient with a random score (control arm).
    steps=1 reproduces the one-shot ranking (single delete of the full budget).
    """
    inner = model.module if hasattr(model, 'module') else model
    emb = _resolve_embedding(inner)
    B, L = input_ids.shape
    pad_id = tokenizer.pad_token_id if (tokenizer is not None and tokenizer.pad_token_id is not None) else 0
    dev = input_ids.device

    fixed, alive, protected, L0, tgt, step_size = [], [], [], [], [], []
    for b in range(B):
        real_idx, cand = _candidate_positions(input_ids[b], attention_mask[b], segment_ids[b], L)
        cand_set = set(cand)
        fixed.append([i for i in real_idx if i not in cand_set])
        alive.append(list(cand))
        L0.append(len(cand))
        prot = set()
        if tokenizer is not None:
            for i in cand:
                tok = tokenizer.convert_ids_to_tokens(int(input_ids[b, i]))
                if _is_structural(tok):
                    prot.add(i)
        protected.append(prot)
        if len(cand) <= 1:
            tgt.append(len(cand))
            step_size.append(0)
        else:
            keep = int(len(cand) * ratio)
            keep = max(0, min(keep, len(cand)))
            tgt.append(keep)
            total = len(cand) - keep
            step_size.append(max(1, int(math.ceil(total / float(steps)))) if steps > 1 else total)

    deleted = [0] * B
    guard = 0
    while guard <= steps + 3:
        active = False
        for b in range(B):
            if (L0[b] - tgt[b] - deleted[b]) > 0 and any(o not in protected[b] for o in alive[b]):
                active = True
                break
        if not active:
            break
        guard += 1

        cur_pos = [sorted(fixed[b] + alive[b]) for b in range(B)]
        Lc = max((len(p) for p in cur_pos), default=1)
        cur_ids = torch.full((B, Lc), pad_id, dtype=input_ids.dtype, device=dev)
        cur_mask = torch.zeros((B, Lc), dtype=attention_mask.dtype, device=dev)
        for b in range(B):
            if cur_pos[b]:
                cur_ids[b, :len(cur_pos[b])] = input_ids[b, torch.tensor(cur_pos[b], device=dev)]
                cur_mask[b, :len(cur_pos[b])] = 1

        if random_mode:
            imp = torch.rand(B, Lc, device=dev)
        else:
            imp = _grad_importance(inner, emb, cur_ids, cur_mask, target)
            if imp is None:
                break

        for b in range(B):
            rem = (L0[b] - tgt[b]) - deleted[b]
            if rem <= 0:
                continue
            pool = [o for o in alive[b] if o not in protected[b]]
            if not pool:
                continue
            idx = {o: i for i, o in enumerate(cur_pos[b])}
            n_del = min(step_size[b], rem, len(pool))
            order = sorted(pool, key=lambda o: float(imp[b, idx[o]]))  # least important first
            to_del = set(order[:n_del])
            alive[b] = [o for o in alive[b] if o not in to_del]
            deleted[b] += len(to_del)

    keep_rows = []
    for b in range(B):
        pos = sorted(fixed[b] + alive[b])
        keep_rows.append([int(input_ids[b, i]) for i in pos])
    new_len = max((len(r) for r in keep_rows), default=0)
    new_ids = torch.full((B, new_len), pad_id, dtype=input_ids.dtype, device=dev)
    new_mask = torch.zeros((B, new_len), dtype=attention_mask.dtype, device=dev)
    for b, row in enumerate(keep_rows):
        if not row:
            continue
        new_ids[b, :len(row)] = torch.tensor(row, dtype=input_ids.dtype, device=dev)
        new_mask[b, :len(row)] = 1
    return new_ids, new_mask


def prune_codesearch_batch(model, input_ids, attention_mask, segment_ids, ratio,
                           tokenizer, target=None):
    """Return (new_input_ids, new_attention_mask) with candidate-code tokens
    pruned to ~ratio of their length by LeaF-style gradient importance.

    model: CodeT5ForSequenceClassification (may be DataParallel-wrapped).
    ratio: keep ratio in (0, 1] (e.g. 0.9 keeps 90%, deletes 10%).
    """
    target = (target or FC_GRAD_TARGET)
    steps = _env_steps()
    random_mode = _env_random()
    if steps > 1 or random_mode:
        return _prune_loop(model, input_ids, attention_mask, segment_ids, ratio,
                           tokenizer, target, steps, random_mode)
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


# ---------------------------------------------------------------------------
# Pool mode ("one pruning per unique code"): query-averaged, query-independent.
#
# Problem fixed: in the all-pairs retrieval test a code is scored against M
# queries (overwhelmingly negatives). Per-pair margin-gradient pruning gives the
# SAME code M different pruned forms, so scores stop being comparable across the
# candidate pool -- exactly the axis MRR measures -- and the damage scales with
# the deletion ratio (worst at 50%). Pool mode scores each UNIQUE code ONCE
# (importance averaged over up to K sampled queries, i.e. an expectation over
# the query distribution) and reuses that single form for every query. It also
# cuts gradient cost from O(#pairs) to O(K * #codes).
#
# Enabled with env FC_GRAD_POOL=1 (K via FC_GRAD_POOL_K, default 16). When off,
# the per-pair path above is used unchanged.
# ---------------------------------------------------------------------------

def pool_enabled():
    return os.environ.get('FC_GRAD_POOL', '0') == '1'


def _pool_k():
    try:
        return max(1, int(os.environ.get('FC_GRAD_POOL_K', '16')))
    except Exception:
        return 16


def _segments(code_ids, tokenizer):
    """Approximate statement segmentation: split after any token containing ';' or
    '}' (BPE may merge, e.g. '});'). Returns a list of local-position lists."""
    if tokenizer is None:
        return [list(range(len(code_ids)))]
    segs, cur = [], []
    for p, tid in enumerate(code_ids):
        cur.append(p)
        tok = tokenizer.convert_ids_to_tokens(int(tid))
        core = tok.replace('Ġ', '')
        if ';' in core or '}' in core:
            segs.append(cur)
            cur = []
    if cur:
        segs.append(cur)
    return segs


def _keep_local_stmt(imp_vec, code_ids, ratio, tokenizer):
    """Statement-level budget allocation (match LeanCode's whole-statement pruning):
    keep WHOLE high-importance statements until the token budget is spent, so code
    is not fragmented at high deletion; only use leftover budget on individual
    tokens from the next statements. Returns set of local indices to keep."""
    L0 = len(code_ids)
    target_len = int(L0 * ratio)
    target_len = max(0, min(target_len, L0))
    impn = _minmax(imp_vec.float())
    protected = set()
    if tokenizer is not None:
        for p, tid in enumerate(code_ids):
            if _is_structural(tokenizer.convert_ids_to_tokens(int(tid))):
                protected.add(p)
    segs = _segments(code_ids, tokenizer)
    info = []
    for s in segs:
        val = float(sum(float(impn[p]) for p in s))
        info.append((s, len(s), val))
    order = sorted(range(len(info)), key=lambda i: -(info[i][2] / max(1, info[i][1])))
    keep = set()
    used = 0
    chosen = [False] * len(info)
    for i in order:
        s, cost, _val = info[i]
        if used + cost <= target_len:
            keep.update(s)
            used += cost
            chosen[i] = True
    if used < target_len:  # spend leftover on top individual tokens from unchosen stmts
        pool = [p for i, (s, _c, _v) in enumerate(info) if not chosen[i] for p in s]
        pool.sort(key=lambda p: -float(impn[p]))
        for p in pool:
            if used >= target_len:
                break
            if p not in keep:
                keep.add(p)
                used += 1
    keep.update(protected)
    cap = max(target_len, len(protected))
    if len(keep) > cap:
        extra = sorted([p for p in keep if p not in protected], key=lambda p: float(impn[p]))
        for p in extra:
            if len(keep) <= cap:
                break
            keep.discard(p)
    return keep


def _keep_local_from_imp(imp_vec, code_ids, ratio, tokenizer):
    """Per-local-index importance for one code -> set of local indices to KEEP
    (top by min-max score, plus structural anchors under the same budget as the
    one-shot path)."""
    L0 = len(code_ids)
    if L0 <= 1:
        return set(range(L0))
    target_len = int(L0 * ratio)
    target_len = max(0, min(target_len, L0))
    if target_len >= L0:
        return set(range(L0))
    if os.environ.get('FC_GRAD_STMT', '0') == '1':
        return _keep_local_stmt(imp_vec, code_ids, ratio, tokenizer)
    impn = _minmax(imp_vec.float())
    protected = set()
    if tokenizer is not None:
        for p, tid in enumerate(code_ids):
            if _is_structural(tokenizer.convert_ids_to_tokens(int(tid))):
                protected.add(p)
    keep_local = set(protected)
    budget = max(target_len, len(protected))
    order = sorted(range(L0), key=lambda p: -float(impn[p]))
    for p in order:
        if len(keep_local) >= budget:
            break
        keep_local.add(p)
    return keep_local


def _pool_key(ids_row, cand):
    return tuple(int(x) for x in ids_row[cand].tolist()) if cand else ()


def _build_pool_keep_map_avg(model, tokenizer, dataloader, ratio, device=None, target=None):
    """Pass 1 (avg mode): iterate the eval loader, average each unique code's
    per-token embedding-gradient importance over up to K sampled queries, then
    pick one keep-set per code. Returns {code_token_tuple: set(local_keep_idx)}."""
    inner = model.module if hasattr(model, 'module') else model
    emb = _resolve_embedding(inner)
    target = target or FC_GRAD_TARGET
    k = _pool_k()
    if device is None:
        device = next(inner.parameters()).device
    accum = {}
    for batch in dataloader:
        input_ids = batch[0].to(device)
        attention_mask = batch[1].to(device)
        segment_ids = batch[2].to(device)
        B, L = input_ids.shape
        rows = []
        for b in range(B):
            _, cand = _candidate_positions(input_ids[b], attention_mask[b], segment_ids[b], L)
            if not cand:
                continue
            key = _pool_key(input_ids[b], cand)
            e = accum.get(key)
            if e is None or e[1] < k:
                rows.append((b, cand, key))
        if not rows:
            continue
        imp = _grad_importance(inner, emb, input_ids, attention_mask, target)
        if imp is None:
            break
        for (b, cand, key) in rows:
            e = accum.get(key)
            if e is not None and e[1] >= k:
                continue
            v = imp[b, cand].detach().float().cpu()
            if e is None:
                accum[key] = [v.clone(), 1]
            elif e[0].shape[0] == v.shape[0]:
                e[0] += v
                e[1] += 1
    keep_map = {}
    for key, (s, n) in accum.items():
        keep_map[key] = _keep_local_from_imp(s / max(1, n), key, ratio, tokenizer)
    return keep_map


def _pool_mode():
    return os.environ.get('FC_GRAD_POOL_MODE', 'avg').lower()


def _build_pool_keep_map_best(model, tokenizer, dataloader, ratio, device=None, target=None):
    """Pass 1 (best mode): for each unique code, pick the paired query with the
    highest model match margin (label-free self-selection, which is almost always
    the code's true positive), then prune the code ONCE in that positive-context
    pairing. This keeps the diagonal-pair advantage of per-pair scoring while
    still giving every code a single consistent form (so distractors are not
    score-inflated the way negative-context pruning would)."""
    inner = model.module if hasattr(model, 'module') else model
    emb = _resolve_embedding(inner)
    target = target or FC_GRAD_TARGET
    if device is None:
        device = next(inner.parameters()).device

    # Phase 1: forward-only scan for each code's highest-margin query row.
    best = {}  # key -> (margin, ids_list, mask_list, seg_list)
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch[0].to(device)
            attention_mask = batch[1].to(device)
            segment_ids = batch[2].to(device)
            B, L = input_ids.shape
            logits = inner(input_ids=input_ids, attention_mask=attention_mask, labels=None).logits
            if target == 'logit1':
                s = logits[:, 1]
            else:
                s = logits[:, 1] - logits[:, 0]
            s = s.detach().float().cpu()
            for b in range(B):
                _, cand = _candidate_positions(input_ids[b], attention_mask[b], segment_ids[b], L)
                if not cand:
                    continue
                key = _pool_key(input_ids[b], cand)
                m = float(s[b])
                if key not in best or m > best[key][0]:
                    best[key] = (m,
                                 input_ids[b].detach().cpu().tolist(),
                                 attention_mask[b].detach().cpu().tolist(),
                                 segment_ids[b].detach().cpu().tolist())
    if not best:
        return {}

    # Phase 2: gradient on each code's best row (batched), build one keep-set each.
    pad_id = tokenizer.pad_token_id if (tokenizer is not None and tokenizer.pad_token_id is not None) else 0
    keys = list(best.keys())
    keep_map = {}
    chunk = 16
    for start in range(0, len(keys), chunk):
        ks = keys[start:start + chunk]
        rows = [best[k] for k in ks]
        Lmax = max(len(r[1]) for r in rows)
        ids = torch.full((len(rows), Lmax), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((len(rows), Lmax), dtype=torch.long, device=device)
        sg = torch.zeros((len(rows), Lmax), dtype=torch.long, device=device)
        for i, (m, ir, mr, sr) in enumerate(rows):
            ids[i, :len(ir)] = torch.tensor(ir, dtype=torch.long, device=device)
            msk[i, :len(mr)] = torch.tensor(mr, dtype=torch.long, device=device)
            sg[i, :len(sr)] = torch.tensor(sr, dtype=torch.long, device=device)
        imp = _grad_importance(inner, emb, ids, msk, target)
        if imp is None:
            continue
        for i, key in enumerate(ks):
            _, cand = _candidate_positions(ids[i], msk[i], sg[i], Lmax)
            if not cand:
                continue
            keep_map[key] = _keep_local_from_imp(
                imp[i, cand].detach().float().cpu(), key, ratio, tokenizer)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return keep_map


def _build_pool_keep_map_soft(model, tokenizer, dataloader, ratio, device=None, target=None):
    """Pass 1 (soft / listwise mode): global, order-independent contrastive saliency.

    Root-cause fix for the high-deletion retrieval collapse (M1: a single
    negative-pair margin mis-targets which tokens matter). For each code we weight
    each of its query rows by a softmax over that code's query margins (self-
    labelled by the argmax, label-free), then prune the code with the weight-
    scaled embedding gradient averaged over its queries. Since the gradient of
    the listwise cross-entropy decouples per row to  w_row * d(margin)/dx , this
    is exactly a softmax-weighted contrastive saliency -- the principled
    replacement for the argmax-margin heuristic (pool-best), and it also averages
    over many queries (lowers variance, M2). Two passes over the loader make the
    result independent of batch order (the eval loader uses a SequentialSampler):
        pass A: forward only, record every row's margin and code key;
        pass B: forward + backward, accumulate |w_row| * grad-norm per code.
    Temperature FC_GRAD_POOL_TEMP (default 1.0) acts on per-code standardized
    margins (T->0 reduces to pool-best, T->inf to pool-avg)."""
    inner = model.module if hasattr(model, 'module') else model
    emb = _resolve_embedding(inner)
    target = target or FC_GRAD_TARGET
    if device is None:
        device = next(inner.parameters()).device
    try:
        temp = float(os.environ.get('FC_GRAD_POOL_TEMP', '1.0'))
    except Exception:
        temp = 1.0
    attn_on = _attn_enabled()
    if attn_on:
        _ensure_attn(inner)
    agg = os.environ.get('FC_GRAD_POOL_AGG', 'mean').lower()

    # ---- Pass A: forward only -> margins + code key for every row ----
    margins = []     # global row -> float margin
    key_of_row = []  # global row -> key (None if no candidate code tokens)
    by_key = {}      # key -> [global row indices]
    gidx = 0
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch[0].to(device)
            attention_mask = batch[1].to(device)
            segment_ids = batch[2].to(device)
            B, L = input_ids.shape
            out = inner(input_ids=input_ids, attention_mask=attention_mask, labels=None)
            logits = out.logits if hasattr(out, 'logits') else out[0]
            if target == 'logit1':
                s = logits[:, 1]
            else:
                s = logits[:, 1] - logits[:, 0]
            s = s.detach().float().cpu().tolist()
            for b in range(B):
                _, cand = _candidate_positions(input_ids[b], attention_mask[b], segment_ids[b], L)
                k = _pool_key(input_ids[b], cand) if cand else None
                key_of_row.append(k)
                margins.append(s[b])
                if k is not None:
                    by_key.setdefault(k, []).append(gidx)
                gidx += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- per-row contrastive weight = softmax(margin/T) - onehot(argmax), per code ----
    weight = [0.0] * len(margins)
    for k, rows in by_key.items():
        if len(rows) >= 2:
            s = torch.tensor([margins[r] for r in rows], dtype=torch.float32)
            s = (s - s.mean()) / (s.std() + 1e-6)  # scale-free per code
            soft = torch.softmax(s / temp, dim=0)
            onehot = torch.zeros_like(soft)
            onehot[int(soft.argmax())] = 1.0
            for r, wv in zip(rows, (soft - onehot).tolist()):
                weight[r] = wv
        else:  # singleton code: maximize its match margin (as the per-pair path does)
            for r in rows:
                weight[r] = 1.0

    # ---- Pass B: forward + backward, accumulate |w| * grad-norm per code ----
    # FC_GRAD_POOL_AGG: mean (default) | median | max -- how to reduce a code's
    # per-query importance vectors. median is robust to mis-anchored rows (M-d).
    rows_by_key = {}  # key -> list of per-row importance tensors (cpu)
    gidx = 0
    for batch in dataloader:
        input_ids = batch[0].to(device)
        attention_mask = batch[1].to(device)
        segment_ids = batch[2].to(device)
        B, L = input_ids.shape
        cap = _EmbCapture()
        handle = emb.register_forward_hook(cap)
        try:
            with torch.enable_grad():
                fw = dict(input_ids=input_ids, attention_mask=attention_mask, labels=None)
                if attn_on:
                    fw['output_attentions'] = True
                out = inner(**fw)
                logits = out.logits if hasattr(out, 'logits') else out[0]
                if target == 'logit1':
                    s_all = logits[:, 1]
                else:
                    s_all = logits[:, 1] - logits[:, 0]
                wvec = torch.tensor([weight[gidx + b] for b in range(B)],
                                    dtype=s_all.dtype, device=s_all.device)
                loss = (s_all * wvec).sum()
                routing = _routing_from_outputs(out, B, L, device) if attn_on else None
                if cap.out is None or not cap.out.requires_grad:
                    gidx += B
                    continue
                grad = torch.autograd.grad(loss, cap.out, retain_graph=False)[0]
        finally:
            handle.remove()
        imp = grad.detach().norm(dim=-1)  # (B, L); already scaled by |w_row|
        if routing is not None:
            imp = imp * routing.to(imp.dtype)  # attention x gradient (mechanism A)
        for b in range(B):
            k = key_of_row[gidx + b]
            if k is None:
                continue
            _, cand = _candidate_positions(input_ids[b], attention_mask[b], segment_ids[b], L)
            v = imp[b, cand].detach().float().cpu()
            rows_by_key.setdefault(k, []).append(v)
        gidx += B
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    keep_map = {}
    for k, vs in rows_by_key.items():
        vs = [v for v in vs if v.shape[0] == vs[0].shape[0]]
        if not vs:
            continue
        stack = torch.stack(vs, dim=0)  # (n_rows, len_cand)
        if agg == 'median':
            red = stack.median(dim=0).values
        elif agg == 'max':
            red = stack.max(dim=0).values
        else:
            red = stack.mean(dim=0)
        keep_map[k] = _keep_local_from_imp(red, k, ratio, tokenizer)
    return keep_map


def _build_pool_keep_map_ig(model, tokenizer, dataloader, ratio, device=None, target=None):
    """Pass 1 (IG mode): integrated-gradient saliency of each code's tokens, one
    measurement per (code, query) row, reduced per unique code by the mean across
    its queries (single form per code, so candidates stay comparable)."""
    inner = model.module if hasattr(model, 'module') else model
    emb = _resolve_embedding(inner)
    target = target or FC_GRAD_TARGET
    if device is None:
        device = next(inner.parameters()).device
    rows_by_key = {}
    for batch in dataloader:
        input_ids = batch[0].to(device)
        attention_mask = batch[1].to(device)
        segment_ids = batch[2].to(device)
        B, L = input_ids.shape
        imp = _grad_importance(inner, emb, input_ids, attention_mask, target)
        if imp is None:
            break
        for b in range(B):
            _, cand = _candidate_positions(input_ids[b], attention_mask[b], segment_ids[b], L)
            if not cand:
                continue
            key = _pool_key(input_ids[b], cand)
            rows_by_key.setdefault(key, []).append(imp[b, cand].detach().float().cpu())
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    keep_map = {}
    for k, vs in rows_by_key.items():
        vs = [v for v in vs if v.shape[0] == vs[0].shape[0]]
        if not vs:
            continue
        red = torch.stack(vs, dim=0).mean(dim=0)
        keep_map[k] = _keep_local_from_imp(red, k, ratio, tokenizer)
    return keep_map


def _build_pool_keep_map_shrink(model, tokenizer, dataloader, ratio, device=None, target=None):
    """Pass 1 (shrinkage / empirical-Bayes mode): per-code per-instance saliency
    g (single-point gradient, mean over the code's queries) is fused with a
    CORPUS-LEVEL token prior mu (mean gradient-norm per token identity over every
    occurrence in the eval set -- the dynamic analogue of LeanCode's training-set
    attention prior, earned from our own gradient signal, no static table):

        v = alpha * minmax(g) + (1 - alpha) * minmax(mu[token])

    alpha = FC_GRAD_SHRINK_ALPHA (1 -> pure instance observation = soft-like,
    0 -> pure corpus prior). This structurally CONTAINS both endpoints, so the
    token selection covers LeanCode's information class (a global prior) plus the
    instance-specific correction. The {g, mu} pair is ratio- and alpha-independent,
    so it is cached to FC_GRAD_SHRINK_CACHE and reused across alpha arms."""
    inner = model.module if hasattr(model, 'module') else model
    emb = _resolve_embedding(inner)
    target = target or FC_GRAD_TARGET
    if device is None:
        device = next(inner.parameters()).device
    try:
        alpha = float(os.environ.get('FC_GRAD_SHRINK_ALPHA', '0.5'))
    except Exception:
        alpha = 0.5
    cache = os.environ.get('FC_GRAD_SHRINK_CACHE', '')
    payload = None
    if cache and os.path.exists(cache):
        try:
            payload = torch.load(cache, map_location='cpu')
        except Exception:
            payload = None
    if payload is None or 'grads' not in payload or 'mu' not in payload:
        sums = {}      # key -> [sum_importance_vector, n_rows]
        tok_sum = {}   # token id -> sum of gradient norms over all occurrences
        tok_cnt = {}   # token id -> occurrence count
        for batch in dataloader:
            input_ids = batch[0].to(device)
            attention_mask = batch[1].to(device)
            segment_ids = batch[2].to(device)
            B, L = input_ids.shape
            imp = _grad_importance(inner, emb, input_ids, attention_mask, target, use_ig=False)
            if imp is None:
                break
            for b in range(B):
                _, cand = _candidate_positions(input_ids[b], attention_mask[b], segment_ids[b], L)
                if not cand:
                    continue
                key = _pool_key(input_ids[b], cand)
                v = imp[b, cand].detach().float().cpu()
                e = sums.get(key)
                if e is None:
                    sums[key] = [v.clone(), 1]
                elif e[0].shape[0] == v.shape[0]:
                    e[0] += v
                    e[1] += 1
                toks = input_ids[b, cand].detach().cpu().tolist()
                for tid, nv in zip(toks, v.tolist()):
                    tok_sum[tid] = tok_sum.get(tid, 0.0) + nv
                    tok_cnt[tid] = tok_cnt.get(tid, 0) + 1
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        grads = {k: (s / max(1, n)) for k, (s, n) in sums.items()}
        mu = {tid: tok_sum[tid] / tok_cnt[tid] for tid in tok_sum}
        payload = {'grads': grads, 'mu': mu}
        if cache:
            try:
                d = os.path.dirname(cache)
                if d and not os.path.isdir(d):
                    os.makedirs(d, exist_ok=True)
                torch.save(payload, cache)
            except Exception:
                pass
    grads = payload['grads']
    mu = payload['mu']
    mu_mean = (sum(mu.values()) / len(mu)) if mu else 0.0
    keep_map = {}
    for key, gvec in grads.items():
        L0 = len(key)
        if L0 <= 1:
            keep_map[key] = set(range(L0))
            continue
        gm = _minmax(gvec.float())
        mp = torch.tensor([mu.get(int(t), mu_mean) for t in key], dtype=torch.float32)
        mm = _minmax(mp)
        v = alpha * gm + (1.0 - alpha) * mm
        keep_map[key] = _keep_local_from_imp(v, key, ratio, tokenizer)
    return keep_map


def _forward_attn_routing(inner, input_ids, attention_mask, B, L, device):
    """Forward-only CLS->token routing attention (mean over layers/heads) = (B, L)."""
    fw = dict(input_ids=input_ids, attention_mask=attention_mask, labels=None)
    with torch.no_grad():
        try:
            out = inner(output_attentions=True, **fw)
        except TypeError:
            out = inner(**fw)
        routing = _routing_from_outputs(out, B, L, device)
    return None if routing is None else routing.detach().float()


def _build_pool_keep_map_attn(model, tokenizer, dataloader, ratio, device=None, target=None):
    """Dynamic per-instance ATTENTION importance: mean CLS->token attention over
    layers/heads on the (unpruned) forward pass, averaged per unique code over its
    queries. This is the instance-adaptive analogue of LeanCode's static attention
    table -- the SAME signal family, but conditioned on the actual queries instead
    of a training-set average. Forward-only (no backward pass), so it is cheaper
    than any gradient mode."""
    inner = model.module if hasattr(model, 'module') else model
    if device is None:
        device = next(inner.parameters()).device
    _ensure_attn(inner)
    sums = {}
    for batch in dataloader:
        input_ids = batch[0].to(device)
        attention_mask = batch[1].to(device)
        segment_ids = batch[2].to(device)
        B, L = input_ids.shape
        routing = _forward_attn_routing(inner, input_ids, attention_mask, B, L, device)
        if routing is None:
            break
        for b in range(B):
            _, cand = _candidate_positions(input_ids[b], attention_mask[b], segment_ids[b], L)
            if not cand:
                continue
            key = _pool_key(input_ids[b], cand)
            v = routing[b, cand].cpu()
            e = sums.get(key)
            if e is None:
                sums[key] = [v.clone(), 1]
            elif e[0].shape[0] == v.shape[0]:
                e[0] += v
                e[1] += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    keep_map = {}
    for k, (s, n) in sums.items():
        keep_map[k] = _keep_local_from_imp(s / max(1, n), k, ratio, tokenizer)
    return keep_map


def _build_pool_keep_map_attnprior(model, tokenizer, dataloader, ratio, device=None, target=None):
    """Corpus token ATTENTION prior computed on the eval set: mean CLS->token
    attention per token identity over all occurrences, then each code is pruned by
    its tokens' prior. A fresh static-style attention table derived from the test
    distribution (LeanCode's table comes from the train set + category conditioning);
    isolates whether the static-average effect is what wins on the fragile model."""
    inner = model.module if hasattr(model, 'module') else model
    if device is None:
        device = next(inner.parameters()).device
    _ensure_attn(inner)
    tok_sum = {}
    tok_cnt = {}
    code_keys = set()
    for batch in dataloader:
        input_ids = batch[0].to(device)
        attention_mask = batch[1].to(device)
        segment_ids = batch[2].to(device)
        B, L = input_ids.shape
        routing = _forward_attn_routing(inner, input_ids, attention_mask, B, L, device)
        if routing is None:
            break
        for b in range(B):
            _, cand = _candidate_positions(input_ids[b], attention_mask[b], segment_ids[b], L)
            if not cand:
                continue
            key = _pool_key(input_ids[b], cand)
            code_keys.add(key)
            toks = input_ids[b, cand].detach().cpu().tolist()
            vals = routing[b, cand].cpu().tolist()
            for tid, nv in zip(toks, vals):
                tok_sum[tid] = tok_sum.get(tid, 0.0) + nv
                tok_cnt[tid] = tok_cnt.get(tid, 0) + 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    mu = {tid: tok_sum[tid] / tok_cnt[tid] for tid in tok_sum}
    mu_mean = (sum(mu.values()) / len(mu)) if mu else 0.0
    keep_map = {}
    for key in code_keys:
        L0 = len(key)
        if L0 <= 1:
            keep_map[key] = set(range(L0))
            continue
        v = torch.tensor([mu.get(int(t), mu_mean) for t in key], dtype=torch.float32)
        keep_map[key] = _keep_local_from_imp(v, key, ratio, tokenizer)
    return keep_map


def build_pool_keep_map(model, tokenizer, dataloader, ratio, device=None, target=None):
    """Dispatch on FC_GRAD_POOL_MODE: 'best' (self-selected positive query),
    'soft'/'list' (in-batch listwise contrastive), 'ig' (integrated gradients),
    'shrink' (instance saliency fused with corpus token prior), or 'avg'."""
    mode = _pool_mode()
    if mode == 'best':
        return _build_pool_keep_map_best(model, tokenizer, dataloader, ratio, device, target)
    if mode in ('soft', 'list'):
        return _build_pool_keep_map_soft(model, tokenizer, dataloader, ratio, device, target)
    if mode == 'ig':
        return _build_pool_keep_map_ig(model, tokenizer, dataloader, ratio, device, target)
    if mode == 'shrink':
        return _build_pool_keep_map_shrink(model, tokenizer, dataloader, ratio, device, target)
    if mode == 'attn':
        return _build_pool_keep_map_attn(model, tokenizer, dataloader, ratio, device, target)
    if mode == 'attnprior':
        return _build_pool_keep_map_attnprior(model, tokenizer, dataloader, ratio, device, target)
    return _build_pool_keep_map_avg(model, tokenizer, dataloader, ratio, device, target)


def prune_codesearch_batch_pooled(model, input_ids, attention_mask, segment_ids,
                                  ratio, tokenizer, keep_map, target=None):
    """Pass 2: rebuild each row using the per-code keep-set (local indices).
    Any code absent from keep_map is pruned once inline and memoized."""
    inner = model.module if hasattr(model, 'module') else model
    emb = _resolve_embedding(inner)
    target = target or FC_GRAD_TARGET
    B, L = input_ids.shape
    pad_id = tokenizer.pad_token_id if (tokenizer is not None and tokenizer.pad_token_id is not None) else 0
    keep_rows = []
    fb_imp = None
    for b in range(B):
        real_idx, cand = _candidate_positions(input_ids[b], attention_mask[b], segment_ids[b], L)
        if not cand:
            keep_rows.append([int(input_ids[b, i]) for i in real_idx])
            continue
        key = _pool_key(input_ids[b], cand)
        keep_local = keep_map.get(key)
        if keep_local is None:
            if fb_imp is None:
                fb_imp = _grad_importance(inner, emb, input_ids, attention_mask, target)
            if fb_imp is None:
                keep_local = set(range(len(cand)))
            else:
                keep_local = _keep_local_from_imp(
                    fb_imp[b, cand].detach().float().cpu(), key, ratio, tokenizer)
                keep_map[key] = keep_local  # memoize so this code is still pruned once
        cand_set = set(cand)
        kept_cand = {cand[p] for p in keep_local if p < len(cand)}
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
