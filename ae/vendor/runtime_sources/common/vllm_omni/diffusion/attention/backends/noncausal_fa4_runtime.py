# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Runtime helpers for isolated official-style non-causal FA4 modes.

The legacy ``minference_vs`` and ``flexprefill`` modes in ``flash_attn.py``
remain separate.  This module adapts the newer selector outputs to the dense
per-head block mask consumed by the existing row-reorder dispatcher.
"""

from __future__ import annotations

import math
import operator
import time
from collections.abc import Sequence
from typing import Any, Callable

import torch

from vllm_omni.diffusion.attention.backends.flexprefill_noncausal_selector import (
    select_noncausal_flexprefill_blocks,
)
from vllm_omni.diffusion.attention.backends.minference_noncausal_selector import (
    FA4_BLOCK_SIZE,
    HeadSize,
    select_noncausal_minference_blocks,
)


MINFERENCE_NC_FA4_MODE = "minference_nc_fa4"
FLEXPREFILL_NC_FA4_MODE = "flexprefill_nc_fa4"
OFFICIAL_STYLE_NONCAUSAL_FA4_MODES = frozenset(
    (MINFERENCE_NC_FA4_MODE, FLEXPREFILL_NC_FA4_MODE)
)


def is_official_style_noncausal_fa4_mode(mode: str) -> bool:
    return mode in OFFICIAL_STYLE_NONCAUSAL_FA4_MODES


def should_profile_official_attention_wrapper_wall(
    mode: str,
    *,
    attention_timing_enabled: bool,
) -> bool:
    """Gate synchronized wall profiling away from legacy sparse modes."""

    return bool(attention_timing_enabled) and is_official_style_noncausal_fa4_mode(
        mode
    )


def start_synchronized_wall_timer(
    *,
    enabled: bool,
    synchronize: Callable[[], None],
    clock: Callable[[], float] = time.perf_counter,
) -> float | None:
    """Start a host wall timer after draining work that predates its scope."""

    if not enabled:
        return None
    synchronize()
    return float(clock())


def finish_synchronized_wall_timer(
    started_at: float | None,
    *,
    synchronize: Callable[[], None],
    clock: Callable[[], float] = time.perf_counter,
) -> float | None:
    """Finish a host wall timer after all work launched in its scope completes."""

    if started_at is None:
        return None
    synchronize()
    elapsed_ms = (float(clock()) - float(started_at)) * 1000.0
    if elapsed_ms < 0:
        raise RuntimeError(
            "synchronized wall clock moved backwards: "
            f"started_at={started_at} elapsed_ms={elapsed_ms}"
        )
    return elapsed_ms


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


def parse_head_size_env(name: str, raw: str) -> int | list[int]:
    """Parse a positive scalar or comma-separated per-head selector budget."""

    parts = [part.strip() for part in raw.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError(
            f"{name} must be a positive integer or comma-separated list, "
            f"got {raw!r}"
        )
    try:
        values = [_positive_int(name, int(part)) for part in parts]
    except ValueError as exc:
        raise ValueError(
            f"{name} must be a positive integer or comma-separated list, "
            f"got {raw!r}"
        ) from exc
    return values[0] if len(values) == 1 else values


def resolve_noncausal_fa4_lengths(
    q_length: int,
    kv_length: int,
    *,
    block_m: int,
    block_n: int,
) -> tuple[int, int, int]:
    """Return ``(q_padded, kv_grid_span, kv_kernel_length)``.

    ``kv_grid_span`` is used only to derive ``NB``.  The kernel length is
    deliberately the original K/V length and must never be replaced by the
    grid span.
    """

    q_length = _positive_int("q_length", q_length)
    kv_length = _positive_int("kv_length", kv_length)
    block_m = _positive_int("block_m", block_m)
    block_n = _positive_int("block_n", block_n)
    if (block_m, block_n) != (FA4_BLOCK_SIZE, FA4_BLOCK_SIZE):
        raise ValueError(
            "official-style non-causal FA4 modes require B128, got "
            f"block=({block_m},{block_n})"
        )
    q_padded = math.ceil(q_length / block_m) * block_m
    kv_grid_span = math.ceil(kv_length / block_n) * block_n
    return q_padded, kv_grid_span, kv_length


def flattened_block_ids_to_single_batch_mask(
    block_ids: Sequence[Sequence[torch.Tensor]],
    *,
    num_q_blocks: int,
    num_k_blocks: int,
) -> torch.Tensor:
    """Convert selector ``[B][H]`` flattened IDs to ``[H, MB, NB]`` bool.

    The surrounding diffusion runtime has one shared per-head mask and
    therefore cannot represent a distinct selector result for each batch item.
    Fail closed instead of silently using batch zero.
    """

    num_q_blocks = _positive_int("num_q_blocks", num_q_blocks)
    num_k_blocks = _positive_int("num_k_blocks", num_k_blocks)
    if not isinstance(block_ids, Sequence) or len(block_ids) != 1:
        batch_count = len(block_ids) if isinstance(block_ids, Sequence) else "?"
        raise ValueError(
            "official-style non-causal runtime currently requires batch size 1; "
            f"selector returned {batch_count} batches"
        )
    per_head = block_ids[0]
    if not isinstance(per_head, Sequence) or len(per_head) == 0:
        raise ValueError("selector must return at least one head")

    device = per_head[0].device
    flat_size = num_q_blocks * num_k_blocks
    ids_per_head: list[torch.Tensor] = []
    for head, ids in enumerate(per_head):
        if not isinstance(ids, torch.Tensor) or ids.ndim != 1:
            raise TypeError(
                f"block_ids[0][{head}] must be a 1-D tensor"
            )
        if ids.device != device:
            raise ValueError("all selector block IDs must use the same device")
        ids_per_head.append(ids.to(torch.int64))

    all_ids = torch.cat(ids_per_head)
    if all_ids.numel() and bool(
        torch.any((all_ids < 0) | (all_ids >= flat_size)).item()
    ):
        raise ValueError(
            f"selector block IDs must all be inside [0,{flat_size})"
        )

    mask_flat = torch.zeros(
        (len(per_head), flat_size),
        dtype=torch.bool,
        device=device,
    )
    if all_ids.numel():
        head_offsets = torch.cat(
            [
                torch.full_like(ids, head * flat_size)
                for head, ids in enumerate(ids_per_head)
            ]
        )
        mask_flat.view(-1).scatter_(0, all_ids + head_offsets, True)
    return mask_flat.view(len(per_head), num_q_blocks, num_k_blocks)


def append_flattened_block_diagonal(
    block_ids: Sequence[Sequence[torch.Tensor]],
    *,
    num_blocks: int,
) -> list[list[torch.Tensor]]:
    """Append the square-grid diagonal without densifying selector support.

    Selector IDs are already unique and sorted.  Normalize the appended
    diagonal here so the direct FA4 bridge can trust that contract and skip a
    much larger global sort/unique over all heads.
    """

    num_blocks = _positive_int("num_blocks", num_blocks)
    if not isinstance(block_ids, Sequence) or len(block_ids) == 0:
        raise ValueError("block_ids must contain at least one batch")
    first_batch = block_ids[0]
    if not isinstance(first_batch, Sequence) or len(first_batch) == 0:
        raise ValueError("block_ids must contain at least one head")
    first_ids = first_batch[0]
    if not isinstance(first_ids, torch.Tensor):
        raise TypeError("block_ids entries must be tensors")
    diagonal = torch.arange(
        num_blocks,
        dtype=torch.int64,
        device=first_ids.device,
    ) * (num_blocks + 1)

    result: list[list[torch.Tensor]] = []
    expected_heads = len(first_batch)
    for batch, per_head in enumerate(block_ids):
        if not isinstance(per_head, Sequence) or len(per_head) != expected_heads:
            raise ValueError(
                "block_ids must be rectangular in batch and head dimensions"
            )
        result_row: list[torch.Tensor] = []
        for head, ids in enumerate(per_head):
            if not isinstance(ids, torch.Tensor) or ids.ndim != 1:
                raise TypeError(
                    f"block_ids[{batch}][{head}] must be a 1-D tensor"
                )
            if ids.device != diagonal.device:
                raise ValueError("all selector block IDs must use one device")
            result_row.append(
                torch.unique(
                    torch.cat((ids.to(torch.int64), diagonal)),
                    sorted=True,
                )
            )
        result.append(result_row)
    return result


def select_official_style_noncausal_blocks(
    mode: str,
    q_blhd: torch.Tensor,
    k_blhd: torch.Tensor,
    *,
    minference_vertical_size: HeadSize | None = None,
    minference_slash_size: HeadSize | None = None,
    minference_representative_q_budget: int = 64,
    minference_first_q_budget: int | None = 32,
    minference_force_sink_tokens: int = 0,
    minference_force_local_deltas: int = 0,
    flexprefill_gamma: float = 0.9,
    flexprefill_tau: float = 0.1,
    flexprefill_min_budget_blocks: int = 4,
    flexprefill_max_budget_blocks: int | None = None,
) -> list[list[torch.Tensor]]:
    """Select compact real-Q/K, non-causal B128 block IDs."""

    if q_blhd.ndim != 4 or k_blhd.ndim != 4:
        raise ValueError("q_blhd and k_blhd must have [B,L,H,D] layout")
    if q_blhd.shape[0] != 1:
        raise ValueError(
            "official-style non-causal runtime currently requires batch size 1"
        )
    if q_blhd.shape[1] != k_blhd.shape[1]:
        raise ValueError(
            "official-style non-causal selectors require self-attention with "
            "matching real Q/K lengths"
        )

    sequence_length = int(q_blhd.shape[1])
    num_blocks = math.ceil(sequence_length / FA4_BLOCK_SIZE)
    if mode == MINFERENCE_NC_FA4_MODE:
        if minference_vertical_size is None or minference_slash_size is None:
            raise ValueError(
                "MInference non-causal runtime requires vertical and slash budgets"
            )
        selected = select_noncausal_minference_blocks(
            q_blhd,
            k_blhd,
            vertical_size=minference_vertical_size,
            slash_size=minference_slash_size,
            representative_q_budget=minference_representative_q_budget,
            first_q_budget=minference_first_q_budget,
            force_sink_tokens=minference_force_sink_tokens,
            force_local_deltas=minference_force_local_deltas,
        )
    elif mode == FLEXPREFILL_NC_FA4_MODE:
        selected = select_noncausal_flexprefill_blocks(
            q_blhd,
            k_blhd,
            block_size=FA4_BLOCK_SIZE,
            gamma=flexprefill_gamma,
            min_budget=flexprefill_min_budget_blocks,
            max_budget=flexprefill_max_budget_blocks,
            tau=flexprefill_tau,
        )
    else:
        raise ValueError(
            f"unsupported official-style non-causal FA4 mode {mode!r}"
        )
    return selected


def select_official_style_noncausal_mask(
    mode: str,
    q_blhd: torch.Tensor,
    k_blhd: torch.Tensor,
    *,
    minference_vertical_size: HeadSize | None = None,
    minference_slash_size: HeadSize | None = None,
    minference_representative_q_budget: int = 64,
    minference_first_q_budget: int | None = 32,
    minference_force_sink_tokens: int = 0,
    minference_force_local_deltas: int = 0,
    flexprefill_gamma: float = 0.9,
    flexprefill_tau: float = 0.1,
    flexprefill_min_budget_blocks: int = 4,
    flexprefill_max_budget_blocks: int | None = None,
) -> torch.Tensor:
    """Select a real-Q/K, non-causal B128 mask for generic consumers."""

    selected = select_official_style_noncausal_blocks(
        mode,
        q_blhd,
        k_blhd,
        minference_vertical_size=minference_vertical_size,
        minference_slash_size=minference_slash_size,
        minference_representative_q_budget=minference_representative_q_budget,
        minference_first_q_budget=minference_first_q_budget,
        minference_force_sink_tokens=minference_force_sink_tokens,
        minference_force_local_deltas=minference_force_local_deltas,
        flexprefill_gamma=flexprefill_gamma,
        flexprefill_tau=flexprefill_tau,
        flexprefill_min_budget_blocks=flexprefill_min_budget_blocks,
        flexprefill_max_budget_blocks=flexprefill_max_budget_blocks,
    )
    num_blocks = math.ceil(q_blhd.shape[1] / FA4_BLOCK_SIZE)
    return flattened_block_ids_to_single_batch_mask(
        selected,
        num_q_blocks=num_blocks,
        num_k_blocks=num_blocks,
    )


def call_noncausal_fa4(
    fa4_fn: Callable[..., Any],
    q_execution: torch.Tensor,
    k_true_length: torch.Tensor,
    v_true_length: torch.Tensor,
    *,
    full_block_cnt: torch.Tensor,
    full_block_idx: torch.Tensor,
    mask_block_cnt: torch.Tensor,
    mask_block_idx: torch.Tensor,
    block_size: tuple[int, int],
    softmax_scale: float | None,
) -> Any:
    """Call the high-level FA4 sparse API with a fail-closed causal contract."""

    if block_size != (FA4_BLOCK_SIZE, FA4_BLOCK_SIZE):
        raise ValueError(
            f"official-style non-causal FA4 requires B128, got {block_size}"
        )
    if q_execution.shape[1] % FA4_BLOCK_SIZE:
        raise ValueError("Q execution length must be B128 padded")
    if k_true_length.shape[1] != v_true_length.shape[1]:
        raise ValueError("K/V true lengths differ")
    return fa4_fn(
        q_execution,
        k_true_length,
        v_true_length,
        full_block_cnt=full_block_cnt,
        full_block_idx=full_block_idx,
        mask_block_cnt=mask_block_cnt,
        mask_block_idx=mask_block_idx,
        block_size=block_size,
        softmax_scale=softmax_scale,
        causal=False,
    )


__all__ = [
    "FLEXPREFILL_NC_FA4_MODE",
    "MINFERENCE_NC_FA4_MODE",
    "OFFICIAL_STYLE_NONCAUSAL_FA4_MODES",
    "append_flattened_block_diagonal",
    "call_noncausal_fa4",
    "flattened_block_ids_to_single_batch_mask",
    "finish_synchronized_wall_timer",
    "is_official_style_noncausal_fa4_mode",
    "parse_head_size_env",
    "resolve_noncausal_fa4_lengths",
    "select_official_style_noncausal_blocks",
    "select_official_style_noncausal_mask",
    "should_profile_official_attention_wrapper_wall",
    "start_synchronized_wall_timer",
]
