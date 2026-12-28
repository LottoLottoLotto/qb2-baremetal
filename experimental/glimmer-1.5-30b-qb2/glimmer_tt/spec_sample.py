"""Distribution-exact speculative sampling for a deterministic drafter (Stage 11).

Matches plain autoregressive sampling (temperature, top_k, top_p) with exact marginal and joint
probabilities at every position.
"""
from __future__ import annotations

from typing import List, Tuple

import torch


def target_probs_from_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 64,
) -> torch.Tensor:
    """Compute exact normalized target probability vector p (float64) from raw logits [V].

    Identical filtering order to plain sampling:
      1. If temperature <= 0: one-hot at argmax.
      2. Scale logits / temperature.
      3. top_k filter (keep top_k highest logits).
      4. softmax -> sort descending -> top_p nucleus filter (keep smallest prefix with cumsum >= top_p).
      5. Renormalize to sum = 1.0.
    """
    V = logits.numel()
    if temperature <= 0.0:
        p = torch.zeros(V, dtype=torch.float64)
        p[int(torch.argmax(logits).item())] = 1.0
        return p

    scaled = logits.to(torch.float64) / float(temperature)
    if 0 < top_k < V:
        vals, idxs = torch.topk(scaled, top_k)
        probs_k = torch.softmax(vals, dim=-1)
        if top_p < 1.0:
            # topk returns sorted descending
            cum = torch.cumsum(probs_k, dim=-1)
            mask = (cum - probs_k) > top_p
            probs_k = probs_k.masked_fill(mask, 0.0)
            probs_k = probs_k / probs_k.sum()
        p = torch.zeros(V, dtype=torch.float64)
        p.scatter_(0, idxs, probs_k)
        return p

    probs = torch.softmax(scaled, dim=-1)
    if top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_p, dim=-1)
        mask = (cum - sorted_p) > top_p
        sorted_p = sorted_p.masked_fill(mask, 0.0)
        sorted_p = sorted_p / sorted_p.sum()
        p = torch.zeros(V, dtype=torch.float64)
        p.scatter_(0, sorted_idx, sorted_p)
        return p
    return probs


def target_topk_probs_from_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast sparse representation (idxs [K], probs [K]) when 0 < top_k < V; exact equivalent to target_probs_from_logits."""
    V = logits.numel()
    if temperature <= 0.0:
        idx = torch.argmax(logits).reshape(1)
        return idx, torch.ones(1, dtype=torch.float64)
    scaled = logits.to(torch.float64) / float(temperature)
    if 0 < top_k < V:
        vals, idxs = torch.topk(scaled, top_k)
        probs_k = torch.softmax(vals, dim=-1)
        if top_p < 1.0:
            cum = torch.cumsum(probs_k, dim=-1)
            mask = (cum - probs_k) > top_p
            probs_k = probs_k.masked_fill(mask, 0.0)
            probs_k = probs_k / probs_k.sum()
        return idxs, probs_k
    probs = target_probs_from_logits(logits, temperature=temperature, top_p=top_p, top_k=0)
    nz = torch.nonzero(probs > 0, as_tuple=False).reshape(-1)
    return nz, probs[nz]


def sample_from_sparse(idxs: torch.Tensor, probs: torch.Tensor, rng: torch.Generator) -> int:
    c = int(torch.multinomial(probs, 1, generator=rng).item())
    return int(idxs[c].item())


def speculative_verify_sample_block(
    target_logits_rows: torch.Tensor,
    draft_tokens: List[int],
    rng: torch.Generator,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 64,
) -> Tuple[List[int], int]:
    """Distribution-exact speculative sampling for a deterministic drafter.

    Args:
        target_logits_rows: [B, V] logits where row j is target distribution predicting token after
            position pos0 + j (so row 0 verifies draft_tokens[0], ..., row B-2 verifies draft_tokens[B-2],
            and row B-1 is the bonus distribution if all B-1 drafts are accepted).
        draft_tokens: list of B-1 deterministically drafted token IDs.
        rng: seeded torch.Generator.

    Returns:
        (accepted_tokens, n_draft_accepted) where len(accepted_tokens) == n_draft_accepted + 1 in [1, B].
    """
    B = target_logits_rows.shape[0]
    assert len(draft_tokens) == B - 1

    accepted: List[int] = []
    n_draft_acc = 0

    for j in range(B - 1):
        idxs, probs = target_topk_probs_from_logits(
            target_logits_rows[j], temperature=temperature, top_p=top_p, top_k=top_k
        )
        x = draft_tokens[j]
        # Find p_j(x) in sparse support
        match = (idxs == x).nonzero(as_tuple=False)
        px = float(probs[match[0, 0]].item()) if match.numel() > 0 else 0.0

        u = float(torch.rand((), generator=rng, dtype=torch.float64).item())
        if u < px:
            accepted.append(x)
            n_draft_acc += 1
        else:
            # Rejection: remove x from p_j and renormalize
            if match.numel() > 0:
                probs_res = probs.clone()
                probs_res[match[0, 0]] = 0.0
                rem = float(probs_res.sum().item())
                if rem <= 0.0:
                    # Floating-point edge case where px ~= 1.0
                    accepted.append(x)
                    n_draft_acc += 1
                    continue
                probs_res = probs_res / rem
            else:
                probs_res = probs
            y = sample_from_sparse(idxs, probs_res, rng)
            accepted.append(y)
            return accepted, n_draft_acc

    # All B-1 draft tokens accepted -> sample bonus token from row B-1
    idxs_b, probs_b = target_topk_probs_from_logits(
        target_logits_rows[B - 1], temperature=temperature, top_p=top_p, top_k=top_k
    )
    bonus = sample_from_sparse(idxs_b, probs_b, rng)
    accepted.append(bonus)
    return accepted, n_draft_acc
