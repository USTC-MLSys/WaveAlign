# Copyright 2024 ByteDance and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
# Derived from ByteDance-Seed/FlexPrefill at commit a24b27bf117fd6ad4ba34b0db82c598e7786fd59.
# MODIFIED: This file implements a two-anchor, signed-offset non-causal adaptation.

"""Official-style FlexPrefill block selection adapted for non-causal attention.

Upstream provenance:

* Repository: https://github.com/ByteDance-Seed/FlexPrefill
* Commit: ``a24b27bf117fd6ad4ba34b0db82c598e7786fd59``
* Source: ``flex_prefill/ops/flex_prefill_attention.py::get_active_blocks``

It preserves the upstream representative-attention, vertical/slash coverage
budgets, square-root Jensen-Shannon head gate, and query-aware fallback, while
removing the two upstream causal constraints as follows:

1. Representative QK and fallback block QK are never triangular-masked.
2. Slash scores use signed ``delta = k_position - q_position``.  The last-Q
   anchor covers the upstream context side, while a first-Q anchor supplies
   the direction that a last-only causal selector cannot observe reliably.
   A total of ``S`` signed deltas is selected; offsets are not mirrored, which
   would silently expand an ``S``-offset budget to as many as ``2S`` offsets.

The returned flattened block IDs are compatible with upstream FlexPrefill and
``flexprefill_fa4_bridge.py``.  Any attention backend consuming this selection
must execute with ``causal=False``.
"""

from __future__ import annotations

import math
import operator

import torch
import torch.nn.functional as F


UPSTREAM_REPOSITORY = "https://github.com/ByteDance-Seed/FlexPrefill"
UPSTREAM_COMMIT = "a24b27bf117fd6ad4ba34b0db82c598e7786fd59"
UPSTREAM_SELECTOR = (
    "flex_prefill/ops/flex_prefill_attention.py::get_active_blocks"
)
SELECTOR_VARIANT = "official-style-two-anchor-noncausal"
REQUIRES_CAUSAL_FALSE = True


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got bool")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise TypeError(
            f"{name} must be an integer, got {type(value).__name__}"
        ) from exc
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {result}")
    return result


def _validate_inputs(
    q_blhd: torch.Tensor,
    k_blhd: torch.Tensor,
    *,
    block_size: int,
    gamma: float,
    min_budget: int,
    max_budget: int | None,
    tau: float,
) -> tuple[int, int, int, int, int, int]:
    if not isinstance(q_blhd, torch.Tensor) or not isinstance(
        k_blhd, torch.Tensor
    ):
        raise TypeError("q_blhd and k_blhd must be tensors")
    if q_blhd.ndim != 4 or k_blhd.ndim != 4:
        raise ValueError(
            "q_blhd and k_blhd must have upstream [B, L, H, D] layout, "
            f"got {tuple(q_blhd.shape)} and {tuple(k_blhd.shape)}"
        )
    if not torch.is_floating_point(q_blhd) or not torch.is_floating_point(
        k_blhd
    ):
        raise TypeError("q_blhd and k_blhd must have floating-point dtypes")
    if q_blhd.dtype != k_blhd.dtype:
        raise TypeError(
            f"q_blhd and k_blhd dtypes differ: {q_blhd.dtype} and "
            f"{k_blhd.dtype}"
        )
    if q_blhd.device != k_blhd.device:
        raise ValueError(
            f"q_blhd and k_blhd devices differ: {q_blhd.device} and "
            f"{k_blhd.device}"
        )

    batch_size, q_len, num_q_heads, head_dim = q_blhd.shape
    k_batch, k_len, num_kv_heads, k_head_dim = k_blhd.shape
    if batch_size == 0 or q_len == 0 or num_q_heads == 0 or head_dim == 0:
        raise ValueError("q_blhd dimensions must all be positive")
    if (k_batch, k_len, k_head_dim) != (batch_size, q_len, head_dim):
        raise ValueError(
            "non-causal FlexPrefill selection currently requires self-attention "
            "with matching B, L, and D; got "
            f"q={tuple(q_blhd.shape)}, k={tuple(k_blhd.shape)}"
        )
    if num_kv_heads == 0 or num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"query heads ({num_q_heads}) must be divisible by KV heads "
            f"({num_kv_heads})"
        )

    block_size = _positive_int("block_size", block_size)
    min_budget = _positive_int("min_budget", min_budget)
    if max_budget is not None:
        max_budget = _positive_int("max_budget", max_budget)

    gamma = float(gamma)
    tau = float(tau)
    if not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
        raise ValueError(f"gamma must be finite and in [0, 1], got {gamma}")
    if not math.isfinite(tau) or tau < 0.0:
        raise ValueError(f"tau must be finite and non-negative, got {tau}")

    num_blocks = math.ceil(q_len / block_size)
    effective_max_budget = (
        num_blocks if max_budget is None else min(max_budget, num_blocks)
    )
    if max_budget is not None and min_budget > max_budget:
        raise ValueError(
            f"min_budget={min_budget} exceeds max_budget={max_budget}"
        )
    return (
        batch_size,
        q_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        effective_max_budget,
    )


def _kv_head_map(
    num_q_heads: int,
    num_kv_heads: int,
    *,
    gqa_interleave: bool,
    device: torch.device,
) -> torch.Tensor:
    q_head = torch.arange(num_q_heads, device=device)
    if gqa_interleave:
        return torch.remainder(q_head, num_kv_heads)
    shared_q_heads = num_q_heads // num_kv_heads
    return torch.div(q_head, shared_q_heads, rounding_mode="floor")


def _representative_attention(
    q_anchor_blhd: torch.Tensor,
    k_expanded_blhd: torch.Tensor,
    *,
    head_dim: int,
) -> torch.Tensor:
    scores = torch.einsum(
        "bihd,bjhd->bhij",
        q_anchor_blhd / math.sqrt(head_dim),
        k_expanded_blhd,
    )
    return torch.softmax(scores, dim=-1, dtype=torch.float32)


def _sum_signed_token_diagonals(
    attention: torch.Tensor,
    *,
    q_start: int,
    sequence_length: int,
) -> torch.Tensor:
    """Sum all QK diagonals into global signed token-delta bins."""

    batch_size, num_heads, anchor_len, k_len = attention.shape
    if k_len != sequence_length:
        raise ValueError(
            f"attention K length {k_len} != sequence_length {sequence_length}"
        )

    # Unlike upstream sum_all_diagonal_matrix(), padding both sides retains the
    # positive-delta diagonals as well as the causal/non-positive half.
    padded = F.pad(attention, (anchor_len - 1, anchor_len - 1))
    stride_b, stride_h, stride_q, stride_k = padded.stride()
    local_diagonals = padded.as_strided(
        (batch_size, num_heads, sequence_length + anchor_len - 1, anchor_len),
        (stride_b, stride_h, stride_k, stride_q + stride_k),
    ).sum(dim=-1)

    # local bin t represents k - local_q = t - (anchor_len - 1).
    # Global delta is k - (q_start + local_q).
    destination_start = sequence_length - anchor_len - q_start
    destination_end = destination_start + local_diagonals.shape[-1]
    signed = torch.zeros(
        (batch_size, num_heads, 2 * sequence_length - 1),
        dtype=attention.dtype,
        device=attention.device,
    )
    signed[..., destination_start:destination_end] = local_diagonals
    return signed


def _sum_signed_block_deltas(
    attention: torch.Tensor,
    *,
    q_start: int,
    sequence_length: int,
    block_size: int,
    num_blocks: int,
) -> torch.Tensor:
    """Aggregate representative attention into signed block-delta bins."""

    batch_size, num_heads, anchor_len, _ = attention.shape
    padded_k = num_blocks * block_size - sequence_length
    attention_by_k_block = F.pad(attention, (0, padded_k)).view(
        batch_size,
        num_heads,
        anchor_len,
        num_blocks,
        block_size,
    ).sum(dim=-1)

    signed = torch.zeros(
        (batch_size, num_heads, 2 * num_blocks - 1),
        dtype=attention.dtype,
        device=attention.device,
    )

    # A CUDA scatter_add_ uses atomic floating-point additions when multiple
    # representative query tokens map to the same signed block delta.  The
    # atomics can be accumulated in different orders across otherwise
    # identical calls, which is enough to change a top-k boundary by a few
    # blocks.  Upstream FlexPrefill uses diagonal reduction followed by
    # deterministic pooling rather than an atomic scatter.  Preserve this
    # non-causal block-delta definition while reducing each (at most two)
    # anchor query blocks through fixed contiguous slices.
    q_end = q_start + anchor_len
    first_q_block = q_start // block_size
    last_q_block = (q_end - 1) // block_size
    for q_block in range(first_q_block, last_q_block + 1):
        local_start = max(q_start, q_block * block_size) - q_start
        local_end = min(q_end, (q_block + 1) * block_size) - q_start
        attention_from_q_block = attention_by_k_block[
            ...,
            local_start:local_end,
            :,
        ].sum(dim=-2)
        destination_start = (num_blocks - 1) - q_block
        destination_end = destination_start + num_blocks
        signed[..., destination_start:destination_end] += (
            attention_from_q_block
        )
    return signed


def _sum_pool_tokens(
    scores: torch.Tensor,
    *,
    block_size: int,
    num_blocks: int,
) -> torch.Tensor:
    padded = F.pad(
        scores,
        (0, num_blocks * block_size - scores.shape[-1]),
    )
    return padded.view(*scores.shape[:-1], num_blocks, block_size).sum(dim=-1)


def _block_mean_blhd(
    x_blhd: torch.Tensor,
    *,
    block_size: int,
    num_blocks: int,
) -> torch.Tensor:
    batch_size, sequence_length, num_heads, head_dim = x_blhd.shape
    padded = F.pad(
        x_blhd,
        (0, 0, 0, 0, 0, num_blocks * block_size - sequence_length),
    )
    sums = padded.view(
        batch_size,
        num_blocks,
        block_size,
        num_heads,
        head_dim,
    ).sum(dim=2)
    counts = torch.full(
        (num_blocks,),
        block_size,
        dtype=sums.dtype,
        device=sums.device,
    )
    counts[-1] = sequence_length - (num_blocks - 1) * block_size
    return sums / counts.view(1, num_blocks, 1, 1)


def _score_cover_topk(scores: torch.Tensor, coverage: float) -> torch.Tensor:
    cumulative = torch.cumsum(
        torch.sort(scores, dim=-1, descending=True).values,
        dim=-1,
    )
    counts = torch.sum(cumulative <= coverage, dim=-1) + 1
    return counts.clamp(max=scores.shape[-1])


def _sqrt_js_divergence(
    first: torch.Tensor,
    second: torch.Tensor,
) -> torch.Tensor:
    mixture = (first + second) * 0.5
    first_term = torch.where(
        first > 0,
        first * torch.log(first / mixture.clamp_min(torch.finfo(first.dtype).tiny)),
        torch.zeros_like(first),
    )
    second_term = torch.where(
        second > 0,
        second
        * torch.log(second / mixture.clamp_min(torch.finfo(second.dtype).tiny)),
        torch.zeros_like(second),
    )
    divergence = 0.5 * first_term.sum(dim=-1) + 0.5 * second_term.sum(
        dim=-1
    )
    return torch.sqrt(divergence.clamp_min(0.0))


def _vertical_slash_flat_ids(
    vertical_columns: torch.Tensor,
    signed_deltas: torch.Tensor,
    *,
    vertical_count: int,
    slash_count: int,
    num_blocks: int,
) -> torch.Tensor:
    rows = torch.arange(num_blocks, device=vertical_columns.device)
    selected_columns = vertical_columns[:vertical_count]
    vertical_ids = (
        rows.view(num_blocks, 1) * num_blocks
        + selected_columns.view(1, vertical_count)
    ).reshape(-1)

    selected_deltas = signed_deltas[:slash_count]
    slash_columns = rows.view(num_blocks, 1) + selected_deltas.view(
        1, slash_count
    )
    slash_valid = (slash_columns >= 0) & (slash_columns < num_blocks)
    slash_ids = (
        rows.view(num_blocks, 1) * num_blocks + slash_columns
    )[slash_valid]
    return torch.unique(
        torch.cat((vertical_ids, slash_ids)).to(torch.int64),
        sorted=True,
    )


def _fallback_flat_ids(
    q_blocks_blhd: torch.Tensor,
    k_blocks_blhd: torch.Tensor,
    *,
    batch: int,
    head: int,
    head_dim: int,
    gamma: float,
    num_blocks: int,
) -> torch.Tensor:
    scores = torch.matmul(
        q_blocks_blhd[batch, :, head].float() / math.sqrt(head_dim),
        k_blocks_blhd[batch, :, head].float().transpose(-1, -2),
    )
    probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).reshape(
        -1
    )
    _, indices = torch.sort(probabilities, descending=True)
    cumulative = torch.cumsum(
        probabilities.index_select(0, indices),
        dim=0,
    )
    # This is equivalent to upstream score_cover_idx followed by torch.unique:
    # entries beyond the threshold become flattened ID 0, which is already
    # present through the forced main diagonal.
    return indices[cumulative <= gamma * num_blocks].to(torch.int64)


@torch.no_grad()
def select_noncausal_flexprefill_blocks(
    q_blhd: torch.Tensor,
    k_blhd: torch.Tensor,
    *,
    block_size: int = 128,
    gamma: float = 0.9,
    min_budget: int = 4,
    max_budget: int | None = None,
    tau: float = 0.1,
    gqa_interleave: bool = False,
) -> list[list[torch.Tensor]]:
    """Select non-causal FlexPrefill-style blocks as flattened block IDs.

    Args:
        q_blhd: Query tensor in upstream ``[B, L, Hq, D]`` layout.
        k_blhd: Key tensor in upstream ``[B, L, Hkv, D]`` layout.
        block_size: Q/K block size.  The upstream selector uses 128 in its
            token-coverage-to-block-budget conversion; this implementation
            generalizes that literal to ``block_size`` and is identical at 128.
        gamma: Representative-attention coverage target in ``[0, 1]``.
        min_budget: Minimum vertical columns and signed slash deltas per head,
            measured in blocks, matching ``get_active_blocks``.
        max_budget: Maximum count in blocks, or all sequence blocks if ``None``.
        tau: A head uses the query-aware block fallback when square-root JS
            divergence is strictly less than this value.
        gqa_interleave: Match upstream grouped/interleaved GQA head mapping.

    Returns:
        A nested ``[B][Hq]`` list.  Each item is a same-device int64 tensor of
        unique, ascending flattened IDs ``q_block * NB + k_block``.  ID 0 is
        valid support, not padding.

    Note:
        This selector has no causal option.  The consuming attention kernel
        must run with ``causal=False``.
    """

    (
        batch_size,
        sequence_length,
        num_q_heads,
        num_kv_heads,
        head_dim,
        effective_max_budget,
    ) = _validate_inputs(
        q_blhd,
        k_blhd,
        block_size=block_size,
        gamma=gamma,
        min_budget=min_budget,
        max_budget=max_budget,
        tau=tau,
    )
    block_size = operator.index(block_size)
    requested_min_budget = operator.index(min_budget)
    gamma = float(gamma)
    tau = float(tau)
    num_blocks = math.ceil(sequence_length / block_size)
    # The upstream public wrapper bypasses sparse selection for sequences no
    # longer than two blocks or its requested minimum budget.  Its min_budget
    # is token-valued; this adapter exposes the already converted block count.
    # The non-causal equivalent is the complete square block grid.
    if sequence_length <= max(
        2 * block_size,
        requested_min_budget * block_size,
    ):
        full_grid = torch.arange(
            num_blocks * num_blocks,
            dtype=torch.int64,
            device=q_blhd.device,
        )
        return [
            [full_grid.clone() for _ in range(num_q_heads)]
            for _ in range(batch_size)
        ]

    min_budget = min(requested_min_budget, effective_max_budget)

    kv_head_map = _kv_head_map(
        num_q_heads,
        num_kv_heads,
        gqa_interleave=gqa_interleave,
        device=q_blhd.device,
    )
    # Avoid copying the entire long-sequence K tensor for ordinary MHA.  The
    # mapping is the identity whenever Q and KV have the same head count.
    k_expanded = (
        k_blhd
        if num_q_heads == num_kv_heads
        else k_blhd.index_select(2, kv_head_map)
    )

    last_start = max(0, sequence_length - block_size)
    last_q = q_blhd[:, last_start:, :, :]
    last_attention = _representative_attention(
        last_q,
        k_expanded,
        head_dim=head_dim,
    )
    vertical_token_scores = last_attention.mean(dim=-2)
    signed_token_scores = _sum_signed_token_diagonals(
        last_attention,
        q_start=last_start,
        sequence_length=sequence_length,
    )
    signed_block_scores = _sum_signed_block_deltas(
        last_attention,
        q_start=last_start,
        sequence_length=sequence_length,
        block_size=block_size,
        num_blocks=num_blocks,
    )
    sampled_query_count = last_q.shape[1]
    del last_attention

    # Do not count a query token twice when first and last anchors overlap.
    first_anchor_len = min(block_size, last_start)
    if first_anchor_len > 0:
        first_attention = _representative_attention(
            q_blhd[:, :first_anchor_len, :, :],
            k_expanded,
            head_dim=head_dim,
        )
        signed_token_scores += _sum_signed_token_diagonals(
            first_attention,
            q_start=0,
            sequence_length=sequence_length,
        )
        signed_block_scores += _sum_signed_block_deltas(
            first_attention,
            q_start=0,
            sequence_length=sequence_length,
            block_size=block_size,
            num_blocks=num_blocks,
        )
        sampled_query_count += first_anchor_len
        del first_attention

    signed_token_scores /= sampled_query_count
    signed_block_scores /= sampled_query_count
    vertical_block_scores = _sum_pool_tokens(
        vertical_token_scores,
        block_size=block_size,
        num_blocks=num_blocks,
    )

    vertical_counts = (
        torch.div(
            _score_cover_topk(vertical_token_scores, gamma),
            block_size,
            rounding_mode="floor",
        )
        + 1
    ).clamp(min=min_budget, max=effective_max_budget)
    slash_counts = (
        torch.div(
            _score_cover_topk(signed_token_scores, gamma),
            block_size,
            rounding_mode="floor",
        )
        + 1
    ).clamp(min=min_budget, max=effective_max_budget)

    avg_k_native = _block_mean_blhd(
        k_blhd,
        block_size=block_size,
        num_blocks=num_blocks,
    )
    avg_k = (
        avg_k_native
        if num_q_heads == num_kv_heads
        else avg_k_native.index_select(2, kv_head_map)
    )
    last_q_representative = (
        last_q / math.sqrt(head_dim)
    ).mean(dim=1)
    avg_qk = torch.einsum(
        "bhd,bnhd->bhn",
        last_q_representative,
        avg_k,
    )
    avg_qk = torch.softmax(avg_qk, dim=-1, dtype=torch.float32)
    vertical_distribution = vertical_block_scores / vertical_block_scores.sum(
        dim=-1,
        keepdim=True,
    ).clamp_min(torch.finfo(vertical_block_scores.dtype).tiny)
    sqrt_js = _sqrt_js_divergence(avg_qk, vertical_distribution)
    fallback_heads = sqrt_js < tau
    vertical_counts = torch.where(
        fallback_heads,
        torch.full_like(vertical_counts, min_budget),
        vertical_counts,
    )
    slash_counts = torch.where(
        fallback_heads,
        torch.full_like(slash_counts, min_budget),
        slash_counts,
    )

    vertical_rank_scores = vertical_block_scores.clone()
    vertical_rank_scores[..., 0] = torch.inf
    signed_rank_scores = signed_block_scores.clone()
    signed_rank_scores[..., num_blocks - 1] = torch.inf
    max_vertical_count = int(vertical_counts.max().item())
    max_slash_count = int(slash_counts.max().item())
    vertical_topk = torch.topk(
        vertical_rank_scores,
        max_vertical_count,
        dim=-1,
        largest=True,
        sorted=True,
    ).indices
    signed_delta_topk = (
        torch.topk(
            signed_rank_scores,
            max_slash_count,
            dim=-1,
            largest=True,
            sorted=True,
        ).indices
        - (num_blocks - 1)
    )

    q_blocks = None
    if bool(torch.any(fallback_heads).item()):
        q_blocks = _block_mean_blhd(
            q_blhd,
            block_size=block_size,
            num_blocks=num_blocks,
        )

    result: list[list[torch.Tensor]] = []
    for batch in range(batch_size):
        per_head: list[torch.Tensor] = []
        for head in range(num_q_heads):
            ids = _vertical_slash_flat_ids(
                vertical_topk[batch, head],
                signed_delta_topk[batch, head],
                vertical_count=int(vertical_counts[batch, head].item()),
                slash_count=int(slash_counts[batch, head].item()),
                num_blocks=num_blocks,
            )
            if bool(fallback_heads[batch, head].item()):
                assert q_blocks is not None
                fallback_ids = _fallback_flat_ids(
                    q_blocks,
                    avg_k,
                    batch=batch,
                    head=head,
                    head_dim=head_dim,
                    gamma=gamma,
                    num_blocks=num_blocks,
                )
                ids = torch.unique(
                    torch.cat((ids, fallback_ids)),
                    sorted=True,
                )
            per_head.append(ids.to(torch.int64))
        result.append(per_head)
    return result


__all__ = [
    "REQUIRES_CAUSAL_FALSE",
    "SELECTOR_VARIANT",
    "UPSTREAM_COMMIT",
    "UPSTREAM_REPOSITORY",
    "UPSTREAM_SELECTOR",
    "select_noncausal_flexprefill_blocks",
]
