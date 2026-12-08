# Copyright (c) 2025 Microsoft
# SPDX-License-Identifier: MIT
# Derived from microsoft/MInference at commit a4eb395f949ea39e871f9bc586d683390692c6be.
# MODIFIED: This file implements a two-anchor signed non-causal B128 projection.

"""Official-style MInference Vertical-Slash selection adapted to non-causal FA4.

Upstream provenance:

* Repository: https://github.com/microsoft/MInference
* Commit: ``a4eb395f949ea39e871f9bc586d683390692c6be``
* Source: ``minference/modules/minference_forward.py`` and
  ``minference/ops/pit_sparse_flash_attention_v2.py``

The upstream online selector estimates vertical tokens and causal slash
diagonals from the last 64 query tokens, then passes compact token indices to
its causal sparse kernel.  This adaptation keeps vertical scoring over the
official last-64 anchor and the per-head token budgets, but ranks slash deltas
over a separate total 64-query budget split between the first and last
anchors.  Signed
``delta = k_token - q_token`` values are never mirrored, so selecting ``S``
slash deltas remains an ``S``-delta decision.

FA4 consumes full 128x128 blocks rather than MInference's token columns and
token diagonals.  The final step is therefore a conservative B128 projection:
vertical tokens map to their KV blocks, while each selected token diagonal
maps to every block diagonal it can intersect.  The resulting pattern is an
explicit projection/adaptation, not the official causal MInference kernel.
Any consuming attention backend must execute with ``causal=False``.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from typing import TypeAlias

import torch
import torch.nn.functional as F


UPSTREAM_REPOSITORY = "https://github.com/microsoft/MInference"
UPSTREAM_COMMIT = "a4eb395f949ea39e871f9bc586d683390692c6be"
UPSTREAM_SELECTOR = "minference/modules/minference_forward.py"
UPSTREAM_KERNEL = "minference/ops/pit_sparse_flash_attention_v2.py"
SELECTOR_VARIANT = "official-style-two-anchor-noncausal-b128-projection"
FA4_BLOCK_SIZE = 128
REQUIRES_CAUSAL_FALSE = True

HeadSize: TypeAlias = int | Sequence[int] | torch.Tensor

_INTEGER_DTYPES = {
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
}


def _integer(name: str, value: int) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got bool")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise TypeError(
            f"{name} must be an integer, got {type(value).__name__}"
        ) from exc


def _positive_int(name: str, value: int) -> int:
    result = _integer(name, value)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {result}")
    return result


def _normalize_head_sizes(
    name: str,
    value: HeadSize,
    *,
    batch_size: int,
    num_heads: int,
    max_value: int,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(value, bool):
        raise TypeError(f"{name} must contain integers, got bool")
    if isinstance(value, int):
        sizes = torch.full(
            (batch_size, num_heads),
            value,
            dtype=torch.int64,
            device=device,
        )
    elif isinstance(value, torch.Tensor):
        if value.dtype not in _INTEGER_DTYPES:
            raise TypeError(
                f"{name} must have an integer dtype, got {value.dtype}"
            )
        sizes = value.to(device=device, dtype=torch.int64)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        try:
            sizes = torch.as_tensor(value, device=device)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name} must be a rectangular [H] or [B, H] integer list"
            ) from exc
        if sizes.dtype not in _INTEGER_DTYPES:
            raise TypeError(
                f"{name} must contain integers, got inferred dtype "
                f"{sizes.dtype}"
            )
        sizes = sizes.to(torch.int64)
    else:
        raise TypeError(
            f"{name} must be an integer, [H]/[B,H] integer tensor, "
            "or integer list"
        )

    if sizes.ndim == 0:
        sizes = sizes.reshape(1, 1).expand(batch_size, num_heads)
    elif sizes.ndim == 1:
        if sizes.shape[0] != num_heads:
            raise ValueError(
                f"1-D {name} must have H={num_heads} entries, "
                f"got shape={tuple(sizes.shape)}"
            )
        sizes = sizes.unsqueeze(0).expand(batch_size, -1)
    elif sizes.ndim == 2:
        expected = (batch_size, num_heads)
        if tuple(sizes.shape) != expected:
            raise ValueError(
                f"2-D {name} must have shape [B,H]={expected}, "
                f"got {tuple(sizes.shape)}"
            )
    else:
        raise ValueError(
            f"{name} must be scalar, [H], or [B,H], "
            f"got shape={tuple(sizes.shape)}"
        )

    if bool(torch.any(sizes <= 0).item()):
        raise ValueError(f"{name} entries must all be positive")
    # Upstream clamps requested token budgets to the available sequence.
    return sizes.clamp(max=max_value).contiguous()


def _validate_inputs(
    q_blhd: torch.Tensor,
    k_blhd: torch.Tensor,
) -> tuple[int, int, int, int, int]:
    if not isinstance(q_blhd, torch.Tensor) or not isinstance(
        k_blhd, torch.Tensor
    ):
        raise TypeError("q_blhd and k_blhd must be tensors")
    if q_blhd.ndim != 4 or k_blhd.ndim != 4:
        raise ValueError(
            "q_blhd and k_blhd must have [B,L,H,D] layout, got "
            f"{tuple(q_blhd.shape)} and {tuple(k_blhd.shape)}"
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
    if min(batch_size, q_len, num_q_heads, head_dim) <= 0:
        raise ValueError("q_blhd dimensions must all be positive")
    if (k_batch, k_len, k_head_dim) != (batch_size, q_len, head_dim):
        raise ValueError(
            "non-causal MInference selection currently requires matching "
            f"self-attention B, L, and D; got q={tuple(q_blhd.shape)}, "
            f"k={tuple(k_blhd.shape)}"
        )
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"query heads ({num_q_heads}) must be divisible by KV heads "
            f"({num_kv_heads})"
        )
    return batch_size, q_len, num_q_heads, num_kv_heads, head_dim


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


def _anchor_ranges(
    sequence_length: int,
    *,
    representative_q_budget: int,
    first_q_budget: int | None,
) -> tuple[tuple[int, int], ...]:
    representative_q_budget = _positive_int(
        "representative_q_budget",
        representative_q_budget,
    )
    if first_q_budget is None:
        requested_first = representative_q_budget // 2
    else:
        requested_first = _integer("first_q_budget", first_q_budget)
        if not 0 <= requested_first <= representative_q_budget:
            raise ValueError(
                "first_q_budget must be in "
                f"[0, {representative_q_budget}], got {requested_first}"
            )

    available = min(sequence_length, representative_q_budget)
    if available == representative_q_budget:
        first_count = requested_first
    else:
        first_count = int(
            round(available * requested_first / representative_q_budget)
        )
    # Vertical scoring remains a last-anchor operation, as in upstream.
    # Reserve at least one last query whenever the sequence is non-empty.
    first_count = max(0, min(first_count, max(0, available - 1)))
    last_count = available - first_count

    ranges: list[tuple[int, int]] = []
    if first_count > 0:
        ranges.append((0, first_count))
    if last_count > 0:
        ranges.append((sequence_length - last_count, sequence_length))
    return tuple(ranges)


def _representative_attention(
    q_anchor_blhd: torch.Tensor,
    k_expanded_blhd: torch.Tensor,
    *,
    head_dim: int,
) -> torch.Tensor:
    # Match the pinned MInference selector exactly: form QK in the input dtype
    # first, then apply the softmax scale.  Pre-scaling BF16 Q changes rounding
    # and can materially change the selected top-k support on real workloads.
    scores = torch.einsum(
        "bihd,bjhd->bhij",
        q_anchor_blhd,
        k_expanded_blhd,
    ) / math.sqrt(head_dim)
    return torch.softmax(scores, dim=-1, dtype=torch.float32)


def _sum_signed_token_diagonals(
    attention: torch.Tensor,
    *,
    q_start: int,
    sequence_length: int,
) -> torch.Tensor:
    """Sum all attention entries by signed token delta ``k - q``."""

    batch_size, num_heads, anchor_len, k_len = attention.shape
    if k_len != sequence_length:
        raise ValueError(
            f"attention K length {k_len} != sequence length {sequence_length}"
        )
    padded = F.pad(attention, (anchor_len - 1, anchor_len - 1))
    stride_b, stride_h, stride_q, stride_k = padded.stride()
    local_diagonals = padded.as_strided(
        (batch_size, num_heads, sequence_length + anchor_len - 1, anchor_len),
        (stride_b, stride_h, stride_k, stride_q + stride_k),
    ).sum(dim=-1)

    destination_start = sequence_length - anchor_len - q_start
    destination_end = destination_start + local_diagonals.shape[-1]
    signed = torch.zeros(
        (batch_size, num_heads, 2 * sequence_length - 1),
        dtype=attention.dtype,
        device=attention.device,
    )
    signed[..., destination_start:destination_end] = local_diagonals
    return signed


def _nearest_signed_delta_bins(
    sequence_length: int,
    count: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    deltas: list[int] = []
    radius = 0
    while len(deltas) < count:
        if radius == 0:
            deltas.append(0)
        else:
            deltas.append(-radius)
            if len(deltas) < count:
                deltas.append(radius)
        radius += 1
    delta_tensor = torch.tensor(
        deltas,
        dtype=torch.int64,
        device=device,
    )
    return delta_tensor + (sequence_length - 1)


def _project_head_to_b128(
    vertical_tokens: torch.Tensor,
    signed_token_deltas: torch.Tensor,
    *,
    vertical_count: int,
    slash_count: int,
    sequence_length: int,
) -> torch.Tensor:
    num_blocks = math.ceil(sequence_length / FA4_BLOCK_SIZE)
    rows = torch.arange(num_blocks, device=vertical_tokens.device)

    selected_vertical = vertical_tokens[:vertical_count]
    vertical_blocks = torch.unique(
        torch.div(
            selected_vertical,
            FA4_BLOCK_SIZE,
            rounding_mode="floor",
        ),
        sorted=True,
    )
    vertical_ids = (
        rows.view(num_blocks, 1) * num_blocks
        + vertical_blocks.view(1, -1)
    ).reshape(-1)

    selected_deltas = signed_token_deltas[:slash_count]
    floor_shift = torch.div(
        selected_deltas,
        FA4_BLOCK_SIZE,
        rounding_mode="floor",
    )
    ceil_shift = -torch.div(
        -selected_deltas,
        FA4_BLOCK_SIZE,
        rounding_mode="floor",
    )
    # A non-block-aligned token diagonal crosses both neighboring full-block
    # diagonals.  This dilation preserves its support without mirroring it.
    block_shifts = torch.unique(
        torch.cat((floor_shift, ceil_shift)),
        sorted=True,
    )
    slash_columns = rows.view(num_blocks, 1) + block_shifts.view(1, -1)
    valid = (slash_columns >= 0) & (slash_columns < num_blocks)
    slash_ids = (
        rows.view(num_blocks, 1) * num_blocks + slash_columns
    )[valid]

    return torch.unique(
        torch.cat((vertical_ids, slash_ids)).to(torch.int64),
        sorted=True,
    )


@torch.no_grad()
def select_noncausal_minference_blocks(
    q_blhd: torch.Tensor,
    k_blhd: torch.Tensor,
    *,
    vertical_size: HeadSize,
    slash_size: HeadSize,
    representative_q_budget: int = 64,
    first_q_budget: int | None = None,
    gqa_interleave: bool = False,
    force_sink_tokens: int = 0,
    force_local_deltas: int = 0,
) -> list[list[torch.Tensor]]:
    """Select MInference-style non-causal support projected to FA4 B128.

    Args:
        q_blhd: Query tensor in upstream-compatible ``[B,L,Hq,D]`` layout.
        k_blhd: Key tensor in upstream-compatible ``[B,L,Hkv,D]`` layout.
        vertical_size: Per-head number of vertical token columns.  Accepts a
            positive scalar, ``[Hq]`` tensor/list broadcast across batches, or
            ``[B,Hq]`` tensor/nested list.
        slash_size: Per-head number of signed token deltas, with the same schema
            as ``vertical_size``.  Offsets are selected directionally and are
            never mirrored.
        representative_q_budget: Last-query budget for official-style vertical
            scoring and total first-plus-last budget for signed slash scoring.
            Defaults to 64.
        first_q_budget: First-anchor share of the total budget.  ``None`` gives
            an even split: 32 first and 32 last at the default total.
        gqa_interleave: Match grouped or interleaved Q-to-KV head mapping.
        force_sink_tokens: Force this many leading vertical token columns.
            Defaults to 0; upstream's LLM sink forcing is intentionally off.
        force_local_deltas: Force this many signed deltas nearest zero, while
            still consuming the configured slash budget.  Defaults to 0;
            upstream's LLM local forcing is intentionally off.

    Returns:
        Nested ``[B][Hq]`` same-device int64 tensors containing unique,
        ascending flattened B128 IDs ``q_block * NB + k_block``.

    Note:
        This API has no causal option.  Its output must be executed by FA4 with
        ``causal=False``.
    """

    (
        batch_size,
        sequence_length,
        num_q_heads,
        num_kv_heads,
        head_dim,
    ) = _validate_inputs(q_blhd, k_blhd)
    vertical_sizes = _normalize_head_sizes(
        "vertical_size",
        vertical_size,
        batch_size=batch_size,
        num_heads=num_q_heads,
        max_value=sequence_length,
        device=q_blhd.device,
    )
    slash_sizes = _normalize_head_sizes(
        "slash_size",
        slash_size,
        batch_size=batch_size,
        num_heads=num_q_heads,
        # Upstream caps slash_size at q_len even though the signed domain here
        # has 2*L-1 candidates.
        max_value=sequence_length,
        device=q_blhd.device,
    )

    force_sink_tokens = _integer("force_sink_tokens", force_sink_tokens)
    force_local_deltas = _integer(
        "force_local_deltas",
        force_local_deltas,
    )
    if force_sink_tokens < 0 or force_local_deltas < 0:
        raise ValueError(
            "force_sink_tokens and force_local_deltas must be non-negative"
        )
    if force_sink_tokens > int(vertical_sizes.min().item()):
        raise ValueError(
            "force_sink_tokens cannot exceed any per-head vertical_size"
        )
    if force_local_deltas > int(slash_sizes.min().item()):
        raise ValueError(
            "force_local_deltas cannot exceed any per-head slash_size"
        )

    signed_ranges = _anchor_ranges(
        sequence_length,
        representative_q_budget=representative_q_budget,
        first_q_budget=first_q_budget,
    )
    if num_q_heads == num_kv_heads:
        # Avoid materializing another full K tensor for the common T2V MHA
        # case.  The head map is only needed when grouped-query attention
        # actually expands fewer KV heads across more query heads.
        k_expanded = k_blhd
    else:
        kv_head_map = _kv_head_map(
            num_q_heads,
            num_kv_heads,
            gqa_interleave=gqa_interleave,
            device=q_blhd.device,
        )
        k_expanded = k_blhd.index_select(2, kv_head_map)
    vertical_scores = torch.zeros(
        (batch_size, num_q_heads, sequence_length),
        dtype=torch.float32,
        device=q_blhd.device,
    )
    signed_delta_scores = torch.zeros(
        (batch_size, num_q_heads, 2 * sequence_length - 1),
        dtype=torch.float32,
        device=q_blhd.device,
    )

    # Preserve upstream vertical selection over the last 64 queries (or the
    # configured representative budget).  Signed slash selection separately
    # splits that same total budget across first and last anchors.
    vertical_start = sequence_length - min(
        sequence_length,
        _positive_int("representative_q_budget", representative_q_budget),
    )
    vertical_attention = _representative_attention(
        q_blhd[:, vertical_start:],
        k_expanded,
        head_dim=head_dim,
    )
    vertical_scores += vertical_attention.sum(dim=-2)

    for start, end in signed_ranges:
        if start >= vertical_start:
            attention = vertical_attention[
                ...,
                start - vertical_start : end - vertical_start,
                :,
            ]
            owns_attention = False
        else:
            attention = _representative_attention(
                q_blhd[:, start:end],
                k_expanded,
                head_dim=head_dim,
            )
            owns_attention = True
        signed_delta_scores += _sum_signed_token_diagonals(
            attention,
            q_start=start,
            sequence_length=sequence_length,
        )
        if owns_attention:
            del attention
    del vertical_attention

    if force_sink_tokens > 0:
        vertical_scores[..., :force_sink_tokens] = torch.inf
    if force_local_deltas > 0:
        local_bins = _nearest_signed_delta_bins(
            sequence_length,
            force_local_deltas,
            device=q_blhd.device,
        )
        signed_delta_scores.index_fill_(-1, local_bins, torch.inf)

    max_vertical_size = int(vertical_sizes.max().item())
    max_slash_size = int(slash_sizes.max().item())
    vertical_topk = torch.topk(
        vertical_scores,
        max_vertical_size,
        dim=-1,
        largest=True,
        sorted=True,
    ).indices
    signed_delta_topk = (
        torch.topk(
            signed_delta_scores,
            max_slash_size,
            dim=-1,
            largest=True,
            sorted=True,
        ).indices
        - (sequence_length - 1)
    )

    result: list[list[torch.Tensor]] = []
    for batch in range(batch_size):
        per_head: list[torch.Tensor] = []
        for head in range(num_q_heads):
            ids = _project_head_to_b128(
                vertical_topk[batch, head],
                signed_delta_topk[batch, head],
                vertical_count=int(vertical_sizes[batch, head].item()),
                slash_count=int(slash_sizes[batch, head].item()),
                sequence_length=sequence_length,
            )
            per_head.append(ids.to(torch.int64))
        result.append(per_head)
    return result


__all__ = [
    "FA4_BLOCK_SIZE",
    "HeadSize",
    "REQUIRES_CAUSAL_FALSE",
    "SELECTOR_VARIANT",
    "UPSTREAM_COMMIT",
    "UPSTREAM_KERNEL",
    "UPSTREAM_REPOSITORY",
    "UPSTREAM_SELECTOR",
    "select_noncausal_minference_blocks",
]
