# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Convert FlexPrefill block selections to FA4 block-sparse metadata.

FlexPrefill represents an active block at query row ``q`` and KV column ``k``
as the flattened ID ``q * num_k_blocks + k``.  FA4 instead consumes a count
and a fixed-width list of KV columns for every query row.  This module bridges
those representations without materializing a dense block mask.

In FA4 metadata, only ``full_block_idx[..., :full_block_cnt]`` is valid.  The
unused suffix is zero-filled.  Consequently, zero in the valid prefix remains
the legitimate KV block ID 0; it is never interpreted as padding there.
"""

from __future__ import annotations

import operator
from collections.abc import Sequence
from typing import TypeAlias

import torch


FlattenedBlockIds: TypeAlias = (
    torch.Tensor | Sequence[Sequence[torch.Tensor]]
)

_INTEGER_DTYPES = {
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
}


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got bool")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}") from exc
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {result}")
    return result


def _check_integer_tensor(name: str, tensor: torch.Tensor) -> None:
    if tensor.dtype not in _INTEGER_DTYPES:
        raise TypeError(f"{name} must have an integer dtype, got {tensor.dtype}")


def _has_true(value: torch.Tensor) -> bool:
    return bool(torch.any(value).item())


def _as_nested_block_ids(
    block_ids: FlattenedBlockIds,
) -> tuple[list[list[torch.Tensor]], torch.device]:
    if isinstance(block_ids, torch.Tensor):
        if block_ids.ndim != 3:
            raise ValueError(
                "tensor block_ids must have shape [B, H, N], "
                f"got {tuple(block_ids.shape)}"
            )
        if block_ids.shape[0] == 0 or block_ids.shape[1] == 0:
            raise ValueError(
                "tensor block_ids must have non-empty batch and head dimensions"
            )
        _check_integer_tensor("block_ids", block_ids)
        nested = [
            [block_ids[batch, head] for head in range(block_ids.shape[1])]
            for batch in range(block_ids.shape[0])
        ]
        return nested, block_ids.device

    if not isinstance(block_ids, Sequence) or isinstance(block_ids, (str, bytes)):
        raise TypeError(
            "block_ids must be a [B, H, N] tensor or a nested sequence "
            "of 1-D tensors"
        )
    if len(block_ids) == 0:
        raise ValueError("block_ids must contain at least one batch")

    nested: list[list[torch.Tensor]] = []
    num_heads: int | None = None
    device: torch.device | None = None
    for batch, per_head in enumerate(block_ids):
        if not isinstance(per_head, Sequence) or isinstance(
            per_head, (str, bytes, torch.Tensor)
        ):
            raise TypeError(
                f"block_ids[{batch}] must be a sequence of 1-D tensors"
            )
        if num_heads is None:
            num_heads = len(per_head)
            if num_heads == 0:
                raise ValueError("block_ids must contain at least one head")
        elif len(per_head) != num_heads:
            raise ValueError(
                "block_ids must be rectangular in [B, H], "
                f"batch 0 has {num_heads} heads but batch {batch} has "
                f"{len(per_head)}"
            )

        row: list[torch.Tensor] = []
        for head, ids in enumerate(per_head):
            if not isinstance(ids, torch.Tensor):
                raise TypeError(
                    f"block_ids[{batch}][{head}] must be a tensor, "
                    f"got {type(ids).__name__}"
                )
            if ids.ndim != 1:
                raise ValueError(
                    f"block_ids[{batch}][{head}] must be 1-D, "
                    f"got shape={tuple(ids.shape)}"
                )
            _check_integer_tensor(f"block_ids[{batch}][{head}]", ids)
            if device is None:
                device = ids.device
            elif ids.device != device:
                raise ValueError(
                    "all block_ids tensors must be on the same device; "
                    f"expected {device}, got {ids.device} at "
                    f"block_ids[{batch}][{head}]"
                )
            row.append(ids)
        nested.append(row)

    assert device is not None
    return nested, device


def _validate_fa4_metadata(
    full_block_cnt: torch.Tensor,
    full_block_idx: torch.Tensor,
) -> None:
    if full_block_cnt.ndim != 3:
        raise ValueError(
            "full_block_cnt must have shape [B, H, MB], "
            f"got {tuple(full_block_cnt.shape)}"
        )
    if full_block_idx.ndim != 4:
        raise ValueError(
            "full_block_idx must have shape [B, H, MB, NB], "
            f"got {tuple(full_block_idx.shape)}"
        )
    if full_block_idx.shape[:3] != full_block_cnt.shape:
        raise ValueError(
            "full_block_cnt and full_block_idx leading dimensions differ: "
            f"{tuple(full_block_cnt.shape)} versus {tuple(full_block_idx.shape)}"
        )
    if full_block_idx.shape[-1] == 0:
        raise ValueError("full_block_idx must have a positive NB dimension")
    if full_block_cnt.dtype != torch.int32:
        raise TypeError(
            f"full_block_cnt must have dtype torch.int32, got {full_block_cnt.dtype}"
        )
    if full_block_idx.dtype != torch.int32:
        raise TypeError(
            f"full_block_idx must have dtype torch.int32, got {full_block_idx.dtype}"
        )
    if full_block_cnt.device != full_block_idx.device:
        raise ValueError(
            "full_block_cnt and full_block_idx must be on the same device, "
            f"got {full_block_cnt.device} and {full_block_idx.device}"
        )

    num_k_blocks = full_block_idx.shape[-1]
    invalid_count = (full_block_cnt < 0) | (full_block_cnt > num_k_blocks)
    if _has_true(invalid_count):
        raise ValueError(
            f"full_block_cnt values must be in [0, {num_k_blocks}]"
        )

    positions = torch.arange(
        num_k_blocks,
        device=full_block_idx.device,
    ).view(1, 1, 1, num_k_blocks)
    valid = positions < full_block_cnt.unsqueeze(-1)
    invalid_id = valid & (
        (full_block_idx < 0) | (full_block_idx >= num_k_blocks)
    )
    if _has_true(invalid_id):
        raise ValueError(
            f"valid full_block_idx entries must be in [0, {num_k_blocks})"
        )
    if _has_true((~valid) & (full_block_idx != 0)):
        raise ValueError("unused full_block_idx suffix entries must be zero")

    if num_k_blocks > 1:
        pair_positions = torch.arange(
            num_k_blocks - 1,
            device=full_block_idx.device,
        ).view(1, 1, 1, num_k_blocks - 1)
        valid_pair = pair_positions < (full_block_cnt.unsqueeze(-1) - 1)
        not_strictly_increasing = (
            full_block_idx[..., 1:] <= full_block_idx[..., :-1]
        )
        if _has_true(valid_pair & not_strictly_increasing):
            raise ValueError(
                "valid full_block_idx prefixes must be unique and "
                "strictly increasing"
            )


def _normalize_permutation(
    query_row_permutation: torch.Tensor,
    *,
    batch_size: int,
    num_heads: int,
    num_q_blocks: int,
    device: torch.device,
) -> torch.Tensor:
    if not isinstance(query_row_permutation, torch.Tensor):
        raise TypeError("query_row_permutation must be a tensor")
    _check_integer_tensor("query_row_permutation", query_row_permutation)
    if query_row_permutation.device != device:
        raise ValueError(
            "query_row_permutation must be on the metadata device, "
            f"expected {device}, got {query_row_permutation.device}"
        )

    if query_row_permutation.ndim == 2:
        expected_shape = (num_heads, num_q_blocks)
        if tuple(query_row_permutation.shape) != expected_shape:
            raise ValueError(
                "2-D query_row_permutation must have shape [H, MB], "
                f"expected {expected_shape}, got "
                f"{tuple(query_row_permutation.shape)}"
            )
        permutation = query_row_permutation.unsqueeze(0).expand(
            batch_size, -1, -1
        )
    elif query_row_permutation.ndim == 3:
        expected_shape = (batch_size, num_heads, num_q_blocks)
        if tuple(query_row_permutation.shape) != expected_shape:
            raise ValueError(
                "3-D query_row_permutation must have shape [B, H, MB], "
                f"expected {expected_shape}, got "
                f"{tuple(query_row_permutation.shape)}"
            )
        permutation = query_row_permutation
    else:
        raise ValueError(
            "query_row_permutation must have shape [H, MB] or [B, H, MB], "
            f"got {tuple(query_row_permutation.shape)}"
        )

    permutation = permutation.to(torch.int64)
    out_of_range = (permutation < 0) | (permutation >= num_q_blocks)
    expected = torch.arange(
        num_q_blocks,
        dtype=torch.int64,
        device=device,
    ).view(1, 1, num_q_blocks)
    wrong_members = (
        torch.sort(permutation, dim=-1).values
        != expected.expand_as(permutation)
    )
    invalid_range, invalid_members = torch.stack(
        (torch.any(out_of_range), torch.any(wrong_members))
    ).tolist()
    if invalid_range:
        raise ValueError(
            f"query_row_permutation values must be in [0, {num_q_blocks})"
        )
    if invalid_members:
        raise ValueError(
            "each query_row_permutation row must contain every query row "
            "exactly once"
        )
    return permutation


def gather_fa4_metadata_query_rows(
    full_block_cnt: torch.Tensor,
    full_block_idx: torch.Tensor,
    query_row_permutation: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather FA4 count/index metadata by a per-head query-row permutation.

    ``query_row_permutation`` may have shape ``[H, MB]`` and be shared across
    the batch, or shape ``[B, H, MB]`` for batch-specific permutations.  Its
    interpretation matches Q gather: output row ``j`` reads original row
    ``query_row_permutation[..., j]``.  KV column IDs are not permuted.
    """

    _validate_fa4_metadata(full_block_cnt, full_block_idx)
    batch_size, num_heads, num_q_blocks = full_block_cnt.shape
    permutation = _normalize_permutation(
        query_row_permutation,
        batch_size=batch_size,
        num_heads=num_heads,
        num_q_blocks=num_q_blocks,
        device=full_block_cnt.device,
    )

    reordered_cnt = torch.gather(
        full_block_cnt,
        dim=2,
        index=permutation,
    ).contiguous()
    reordered_idx = torch.gather(
        full_block_idx,
        dim=2,
        index=permutation.unsqueeze(-1).expand_as(full_block_idx),
    ).contiguous()
    return reordered_cnt, reordered_idx


def flexprefill_block_ids_to_fa4_metadata(
    block_ids: FlattenedBlockIds,
    *,
    num_q_blocks: int,
    num_k_blocks: int,
    query_row_permutation: torch.Tensor | None = None,
    selector_output: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert FlexPrefill flattened block IDs to FA4 ``cnt`` and ``idx``.

    Args:
        block_ids: Either the upstream variable-length ``list[list[tensor]]``
            representation, or an integer tensor of shape ``[B, H, N]`` whose
            ``N`` entries are all active IDs.  IDs may be unsorted and may
            repeat; this function normalizes them to unique ascending KV IDs
            within each query row.  Padded tensor input is intentionally not
            inferred because flattened ID 0 is a valid active block.
        num_q_blocks: Number of query blocks (``MB``).
        num_k_blocks: Number of KV blocks (``NB``).
        query_row_permutation: Optional ``[H, MB]`` or ``[B, H, MB]``
            permutation to apply to the resulting metadata.
        selector_output: Set only for the same-device, in-range, unique,
            ascending IDs returned by the audited selector modules.  This
            skips redundant GPU validation and global normalization in the
            latency-sensitive production path.  The default accepts and
            normalizes arbitrary public inputs.

    Returns:
        ``(full_block_cnt, full_block_idx)`` as contiguous int32 tensors with
        shapes ``[B, H, MB]`` and ``[B, H, MB, NB]`` on the input device.
        Each valid index prefix is unique and strictly increasing; every
        unused suffix entry is the sentinel zero.
    """

    num_q_blocks = _positive_int("num_q_blocks", num_q_blocks)
    num_k_blocks = _positive_int("num_k_blocks", num_k_blocks)
    int32_max = torch.iinfo(torch.int32).max
    int64_max = torch.iinfo(torch.int64).max
    if num_k_blocks > int32_max:
        raise ValueError(
            "num_k_blocks must fit both FA4 int32 indices and counts, "
            f"got {num_k_blocks}"
        )
    if num_q_blocks > int64_max // num_k_blocks:
        raise ValueError(
            "num_q_blocks * num_k_blocks must fit a signed int64 "
            "flattened block ID"
        )

    nested, device = _as_nested_block_ids(block_ids)
    batch_size = len(nested)
    num_heads = len(nested[0])
    num_rows = batch_size * num_heads * num_q_blocks
    full_block_idx = torch.zeros(
        (batch_size, num_heads, num_q_blocks, num_k_blocks),
        dtype=torch.int32,
        device=device,
    )
    total_blocks = num_q_blocks * num_k_blocks
    ids_i64 = [
        ids.to(torch.int64)
        for per_head in nested
        for ids in per_head
    ]
    all_local_ids = torch.cat(ids_i64)
    if (
        not selector_output
        and all_local_ids.numel()
        and _has_true(
            (all_local_ids < 0) | (all_local_ids >= total_blocks)
        )
    ):
        raise ValueError(
            f"block_ids contain an out-of-range value; expected "
            f"[0, {total_blocks})"
        )

    if all_local_ids.numel():
        global_ids = torch.cat(
            [
                ids + flat_head * total_blocks
                for flat_head, ids in enumerate(ids_i64)
            ]
        )
        # Selector outputs are already sorted and unique within each head, and
        # flat-head offsets make their concatenation globally ordered.  Public
        # inputs retain the normalizing unique operation.
        unique_global_ids = (
            global_ids
            if selector_output
            else torch.unique(global_ids, sorted=True)
        )
        flat_heads = torch.div(
            unique_global_ids,
            total_blocks,
            rounding_mode="floor",
        )
        local_ids = torch.remainder(unique_global_ids, total_blocks)
        query_rows = torch.div(
            local_ids,
            num_k_blocks,
            rounding_mode="floor",
        )
        kv_columns = torch.remainder(local_ids, num_k_blocks)
        flat_rows = flat_heads * num_q_blocks + query_rows
        row_counts = torch.bincount(flat_rows, minlength=num_rows)
        row_starts = torch.cumsum(row_counts, dim=0) - row_counts
        positions = torch.arange(
            unique_global_ids.numel(),
            dtype=torch.int64,
            device=device,
        ) - row_starts.index_select(0, flat_rows)
        full_block_idx.view(num_rows, num_k_blocks)[
            flat_rows,
            positions,
        ] = kv_columns.to(torch.int32)
    else:
        row_counts = torch.zeros(num_rows, dtype=torch.int64, device=device)

    full_block_cnt = row_counts.view(
        batch_size,
        num_heads,
        num_q_blocks,
    ).to(torch.int32)
    if query_row_permutation is not None:
        permutation = _normalize_permutation(
            query_row_permutation,
            batch_size=batch_size,
            num_heads=num_heads,
            num_q_blocks=num_q_blocks,
            device=device,
        )
        full_block_cnt = torch.gather(
            full_block_cnt,
            dim=2,
            index=permutation,
        )
        full_block_idx = torch.gather(
            full_block_idx,
            dim=2,
            index=permutation.unsqueeze(-1).expand_as(full_block_idx),
        )
    return full_block_cnt.contiguous(), full_block_idx.contiguous()


__all__ = [
    "FlattenedBlockIds",
    "flexprefill_block_ids_to_fa4_metadata",
    "gather_fa4_metadata_query_rows",
]
