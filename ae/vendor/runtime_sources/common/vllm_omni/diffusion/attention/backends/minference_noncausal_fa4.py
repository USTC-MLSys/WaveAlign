# Copyright (c) 2025 Microsoft
# SPDX-License-Identifier: MIT
# Derived from microsoft/MInference at commit a4eb395f949ea39e871f9bc586d683390692c6be.
# MODIFIED: This file connects the non-causal B128 projection to FA4.

"""Inference-only non-causal MInference selector-to-FA4 facade.

This is an explicit adapter around the official-style selector in
``minference_noncausal_selector``:

``selector -> flattened B128 IDs -> FA4 count/index metadata -> FA4``

The facade intentionally has no ``causal`` argument and always invokes FA4
with ``causal=False``.  An optional per-head query-block permutation gathers
only Q and the corresponding metadata rows.  K/V and KV block-column IDs stay
in their original order, and the output query rows are restored before return.

Only Q is padded when the final query block is partial.  K/V keep their true
sequence length so FA4 masks the partial final KV block using that length.
This is a forward-only inference integration and has no autograd contract.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import torch
import torch.nn.functional as F

from vllm_omni.diffusion.attention.backends.flexprefill_fa4_bridge import (
    flexprefill_block_ids_to_fa4_metadata,
)
from vllm_omni.diffusion.attention.backends.minference_noncausal_selector import (
    FA4_BLOCK_SIZE,
    HeadSize,
    select_noncausal_minference_blocks,
)


REQUIRES_CAUSAL_FALSE = True

_INTEGER_DTYPES = {
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
}


def _load_fa4_api() -> tuple[Callable[..., Any], type]:
    """Import FA4 only when the facade is executed."""

    try:
        from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
        from flash_attn.cute.interface import _flash_attn_fwd
    except ImportError as exc:
        raise RuntimeError(
            "minference_noncausal_fa4 requires the FA4 CuTe interface "
            "(`flash_attn.cute.interface._flash_attn_fwd`)"
        ) from exc
    return _flash_attn_fwd, BlockSparseTensorsTorch


def _validate_qkv(
    q_blhd: torch.Tensor,
    k_blhd: torch.Tensor,
    v_blhd: torch.Tensor,
) -> tuple[int, int, int, int]:
    for name, tensor in (
        ("q_blhd", q_blhd),
        ("k_blhd", k_blhd),
        ("v_blhd", v_blhd),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")
        if tensor.ndim != 4:
            raise ValueError(
                f"{name} must have [B, L, H, D] layout, "
                f"got {tuple(tensor.shape)}"
            )
        if not torch.is_floating_point(tensor):
            raise TypeError(f"{name} must have a floating-point dtype")

    if q_blhd.device != k_blhd.device or q_blhd.device != v_blhd.device:
        raise ValueError(
            "q_blhd, k_blhd, and v_blhd must be on the same device, got "
            f"{q_blhd.device}, {k_blhd.device}, and {v_blhd.device}"
        )
    if q_blhd.device.type != "cuda":
        raise ValueError("minference_noncausal_fa4 requires CUDA tensors")
    if q_blhd.dtype != k_blhd.dtype or q_blhd.dtype != v_blhd.dtype:
        raise TypeError(
            "q_blhd, k_blhd, and v_blhd must have the same dtype, got "
            f"{q_blhd.dtype}, {k_blhd.dtype}, and {v_blhd.dtype}"
        )
    if q_blhd.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(
            "FA4 requires q_blhd, k_blhd, and v_blhd to use float16 or "
            f"bfloat16, got {q_blhd.dtype}"
        )

    batch_size, sequence_length, num_q_heads, head_dim = q_blhd.shape
    k_batch, k_length, num_kv_heads, k_head_dim = k_blhd.shape
    v_batch, v_length, v_heads, value_dim = v_blhd.shape
    if min(
        batch_size,
        sequence_length,
        num_q_heads,
        head_dim,
        num_kv_heads,
        value_dim,
    ) <= 0:
        raise ValueError("q_blhd, k_blhd, and v_blhd dimensions must be positive")
    if (k_batch, k_length, k_head_dim) != (
        batch_size,
        sequence_length,
        head_dim,
    ):
        raise ValueError(
            "non-causal MInference currently requires Q/K self-attention with "
            "matching B, L, and D, got "
            f"q={tuple(q_blhd.shape)} and k={tuple(k_blhd.shape)}"
        )
    if (v_batch, v_length, v_heads) != (
        batch_size,
        sequence_length,
        num_kv_heads,
    ):
        raise ValueError(
            "K/V must have matching B, L, and Hkv dimensions, got "
            f"k={tuple(k_blhd.shape)} and v={tuple(v_blhd.shape)}"
        )
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"query heads ({num_q_heads}) must be divisible by KV heads "
            f"({num_kv_heads})"
        )
    return batch_size, sequence_length, num_q_heads, value_dim


def _normalize_query_row_permutation(
    query_row_permutation: torch.Tensor,
    *,
    batch_size: int,
    num_heads: int,
    num_q_blocks: int,
    device: torch.device,
) -> torch.Tensor:
    """Return a validated, batch-expanded ``[B, H, MB]`` permutation."""

    if not isinstance(query_row_permutation, torch.Tensor):
        raise TypeError("query_row_permutation must be a tensor")
    if query_row_permutation.dtype not in _INTEGER_DTYPES:
        raise TypeError(
            "query_row_permutation must have an integer dtype, got "
            f"{query_row_permutation.dtype}"
        )
    if query_row_permutation.device != device:
        raise ValueError(
            "query_row_permutation must be on the Q device, expected "
            f"{device}, got {query_row_permutation.device}"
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
            batch_size,
            -1,
            -1,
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
    if bool(torch.any((permutation < 0) | (permutation >= num_q_blocks)).item()):
        raise ValueError(
            f"query_row_permutation values must be in [0, {num_q_blocks})"
        )
    expected = torch.arange(
        num_q_blocks,
        dtype=torch.int64,
        device=device,
    ).view(1, 1, num_q_blocks)
    if not torch.equal(
        torch.sort(permutation, dim=-1).values,
        expected.expand_as(permutation),
    ):
        raise ValueError(
            "each query_row_permutation row must contain every query row "
            "exactly once"
        )
    return permutation.contiguous()


def _gather_query_blocks(
    tensor_blhd: torch.Tensor,
    permutation_bhm: torch.Tensor,
) -> torch.Tensor:
    """Gather B128 query blocks; output row ``j`` reads ``permutation[j]``."""

    batch_size, padded_length, num_heads, width = tensor_blhd.shape
    if padded_length % FA4_BLOCK_SIZE != 0:
        raise ValueError(
            f"query length {padded_length} is not divisible by "
            f"FA4_BLOCK_SIZE={FA4_BLOCK_SIZE}"
        )
    num_q_blocks = padded_length // FA4_BLOCK_SIZE
    expected_shape = (batch_size, num_heads, num_q_blocks)
    if tuple(permutation_bhm.shape) != expected_shape:
        raise ValueError(
            f"permutation must have shape {expected_shape}, got "
            f"{tuple(permutation_bhm.shape)}"
        )

    blocked = tensor_blhd.reshape(
        batch_size,
        num_q_blocks,
        FA4_BLOCK_SIZE,
        num_heads,
        width,
    ).permute(0, 3, 1, 2, 4)
    gather_index = permutation_bhm.unsqueeze(-1).unsqueeze(-1).expand(
        batch_size,
        num_heads,
        num_q_blocks,
        FA4_BLOCK_SIZE,
        width,
    )
    gathered = torch.gather(blocked, dim=2, index=gather_index)
    return (
        gathered.permute(0, 2, 3, 1, 4)
        .reshape(batch_size, padded_length, num_heads, width)
        .contiguous()
    )


@torch.inference_mode()
def minference_noncausal_fa4(
    q_blhd: torch.Tensor,
    k_blhd: torch.Tensor,
    v_blhd: torch.Tensor,
    *,
    vertical_size: HeadSize,
    slash_size: HeadSize,
    representative_q_budget: int = 64,
    first_q_budget: int | None = None,
    gqa_interleave: bool = False,
    force_sink_tokens: int = 0,
    force_local_deltas: int = 0,
    query_row_permutation: torch.Tensor | None = None,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Run the non-causal MInference B128 adaptation with FA4.

    Args:
        q_blhd: Query in ``[B, L, Hq, D]`` layout.
        k_blhd: Key in ``[B, L, Hkv, D]`` layout.  It is never reordered or
            sequence-padded by this facade.
        v_blhd: Value in ``[B, L, Hkv, Dv]`` layout.  It is never reordered or
            sequence-padded by this facade.
        vertical_size: Per-head vertical-token budget accepted by the selector.
        slash_size: Per-head signed token-delta budget accepted by the selector.
        representative_q_budget: Total first-plus-last query-token budget.
        first_q_budget: Optional first-anchor share of that budget.
        gqa_interleave: Use interleaved instead of grouped Q-to-KV head mapping.
        force_sink_tokens: Optional count of forced leading vertical tokens.
        force_local_deltas: Optional count of forced signed deltas nearest zero.
        query_row_permutation: Optional permutation with shape ``[Hq, MB]`` or
            ``[B, Hq, MB]``.  Output row ``j`` reads original query row
            ``query_row_permutation[..., j]``.  The same gather is applied to
            FA4 metadata rows; KV columns are not permuted.
        softmax_scale: Optional FA4 attention scale.  ``None`` uses FA4's
            default ``1 / sqrt(D)``.

    Returns:
        Attention output in the original ``[B, L, Hq, Dv]`` query-row order.

    Note:
        This function is inference-only and always calls FA4 with
        ``causal=False``.  It intentionally exposes no causal switch.
    """

    batch_size, sequence_length, num_q_heads, value_dim = _validate_qkv(
        q_blhd,
        k_blhd,
        v_blhd,
    )
    if gqa_interleave and num_q_heads != k_blhd.shape[2]:
        raise ValueError(
            "interleaved GQA is not supported by the FA4 facade when Hq > Hkv: "
            "the selector's q_head % Hkv mapping would differ from FA4's "
            "contiguous grouped-query mapping"
        )
    num_q_blocks = math.ceil(sequence_length / FA4_BLOCK_SIZE)
    num_k_blocks = math.ceil(k_blhd.shape[1] / FA4_BLOCK_SIZE)

    permutation_bhm = None
    if query_row_permutation is not None:
        permutation_bhm = _normalize_query_row_permutation(
            query_row_permutation,
            batch_size=batch_size,
            num_heads=num_q_heads,
            num_q_blocks=num_q_blocks,
            device=q_blhd.device,
        )

    block_ids = select_noncausal_minference_blocks(
        q_blhd,
        k_blhd,
        vertical_size=vertical_size,
        slash_size=slash_size,
        representative_q_budget=representative_q_budget,
        first_q_budget=first_q_budget,
        gqa_interleave=gqa_interleave,
        force_sink_tokens=force_sink_tokens,
        force_local_deltas=force_local_deltas,
    )
    full_block_cnt, full_block_idx = flexprefill_block_ids_to_fa4_metadata(
        block_ids,
        num_q_blocks=num_q_blocks,
        num_k_blocks=num_k_blocks,
        query_row_permutation=permutation_bhm,
        selector_output=True,
    )
    expected_count_shape = (batch_size, num_q_heads, num_q_blocks)
    expected_index_shape = (
        batch_size,
        num_q_heads,
        num_q_blocks,
        num_k_blocks,
    )
    if tuple(full_block_cnt.shape) != expected_count_shape:
        raise RuntimeError(
            "selector/bridge produced an unexpected FA4 count shape: "
            f"expected {expected_count_shape}, got {tuple(full_block_cnt.shape)}"
        )
    if tuple(full_block_idx.shape) != expected_index_shape:
        raise RuntimeError(
            "selector/bridge produced an unexpected FA4 index shape: "
            f"expected {expected_index_shape}, got {tuple(full_block_idx.shape)}"
        )

    q_padding = num_q_blocks * FA4_BLOCK_SIZE - sequence_length
    q_execution = (
        F.pad(q_blhd, (0, 0, 0, 0, 0, q_padding))
        if q_padding
        else q_blhd
    )
    if permutation_bhm is not None:
        q_execution = _gather_query_blocks(q_execution, permutation_bhm)

    fa4_forward, block_sparse_tensors_type = _load_fa4_api()
    zero_mask_block_cnt = torch.zeros_like(full_block_cnt)
    # mask_block_cnt is identically zero, so FA4 never reads mask_block_idx.
    # Reuse full_block_idx to avoid a second [B,H,MB,NB] allocation.
    block_sparse_tensors = block_sparse_tensors_type(
        mask_block_cnt=zero_mask_block_cnt,
        mask_block_idx=full_block_idx,
        full_block_cnt=full_block_cnt,
        full_block_idx=full_block_idx,
        block_size=(FA4_BLOCK_SIZE, FA4_BLOCK_SIZE),
    )
    fa4_result = fa4_forward(
        q_execution,
        k_blhd,
        v_blhd,
        softmax_scale=softmax_scale,
        causal=False,
        m_block_size=FA4_BLOCK_SIZE,
        n_block_size=FA4_BLOCK_SIZE,
        block_sparse_tensors=block_sparse_tensors,
        return_lse=False,
    )
    output = fa4_result[0] if isinstance(fa4_result, tuple) else fa4_result
    expected_output_shape = (
        batch_size,
        num_q_blocks * FA4_BLOCK_SIZE,
        num_q_heads,
        value_dim,
    )
    if tuple(output.shape) != expected_output_shape:
        raise RuntimeError(
            "FA4 returned an unexpected output shape: "
            f"expected {expected_output_shape}, got {tuple(output.shape)}"
        )

    if permutation_bhm is not None:
        inverse_permutation = torch.argsort(permutation_bhm, dim=-1)
        output = _gather_query_blocks(output, inverse_permutation)
    return output[:, :sequence_length].contiguous()


__all__ = [
    "REQUIRES_CAUSAL_FALSE",
    "minference_noncausal_fa4",
]
