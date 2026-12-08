# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Inference-only non-causal FlexPrefill selector-to-FA4 facade.

This module composes the isolated non-causal FlexPrefill adaptation with the
FA4 metadata bridge and FA4 forward kernel:

``selector -> flattened block IDs -> FA4 count/index metadata -> FA4``

The facade intentionally has no ``causal`` argument.  It always invokes FA4
with ``causal=False``.  An optional per-head query-block permutation reorders
only Q and the corresponding metadata rows.  K/V and KV column IDs remain in
their original order, and the output query rows are restored before return.

Only Q is padded when the final query block is partial.  K/V retain their
original sequence length, so FA4 continues to mask the partial final KV block
using the true K/V length.  This is a forward-only inference integration; it
does not provide an autograd/backward contract.
"""

from __future__ import annotations

import math
import operator
from typing import Any, Callable

import torch
import torch.nn.functional as F

from vllm_omni.diffusion.attention.backends.flexprefill_fa4_bridge import (
    flexprefill_block_ids_to_fa4_metadata,
)
from vllm_omni.diffusion.attention.backends.flexprefill_noncausal_selector import (
    select_noncausal_flexprefill_blocks,
)


REQUIRES_CAUSAL_FALSE = True
FA4_BLOCK_SIZE = 128

_INTEGER_DTYPES = {
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
}


def _load_fa4_api() -> tuple[Callable[..., Any], type]:
    """Import FA4 only when the facade is actually executed."""

    try:
        from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
        from flash_attn.cute.interface import _flash_attn_fwd
    except ImportError as exc:
        raise RuntimeError(
            "flexprefill_noncausal_fa4 requires the FA4 CuTe interface "
            "(`flash_attn.cute.interface._flash_attn_fwd`)"
        ) from exc
    return _flash_attn_fwd, BlockSparseTensorsTorch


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
                f"{name} must have [B, L, H, D] layout, got {tuple(tensor.shape)}"
            )
        if not torch.is_floating_point(tensor):
            raise TypeError(f"{name} must have a floating-point dtype")

    if q_blhd.device != k_blhd.device or q_blhd.device != v_blhd.device:
        raise ValueError(
            "q_blhd, k_blhd, and v_blhd must be on the same device, got "
            f"{q_blhd.device}, {k_blhd.device}, and {v_blhd.device}"
        )
    if q_blhd.device.type != "cuda":
        raise ValueError("flexprefill_noncausal_fa4 requires CUDA tensors")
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
            "non-causal FlexPrefill currently requires Q/K self-attention with "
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
    *,
    block_size: int,
) -> torch.Tensor:
    """Gather per-head query blocks; output row ``j`` reads ``permutation[j]``."""

    batch_size, padded_length, num_heads, width = tensor_blhd.shape
    if padded_length % block_size != 0:
        raise ValueError(
            f"query length {padded_length} is not divisible by block_size={block_size}"
        )
    num_q_blocks = padded_length // block_size
    expected_shape = (batch_size, num_heads, num_q_blocks)
    if tuple(permutation_bhm.shape) != expected_shape:
        raise ValueError(
            f"permutation must have shape {expected_shape}, got "
            f"{tuple(permutation_bhm.shape)}"
        )

    blocked = tensor_blhd.reshape(
        batch_size,
        num_q_blocks,
        block_size,
        num_heads,
        width,
    ).permute(0, 3, 1, 2, 4)
    gather_index = permutation_bhm.unsqueeze(-1).unsqueeze(-1).expand(
        batch_size,
        num_heads,
        num_q_blocks,
        block_size,
        width,
    )
    gathered = torch.gather(blocked, dim=2, index=gather_index)
    return (
        gathered.permute(0, 2, 3, 1, 4)
        .reshape(batch_size, padded_length, num_heads, width)
        .contiguous()
    )


@torch.inference_mode()
def flexprefill_noncausal_fa4(
    q_blhd: torch.Tensor,
    k_blhd: torch.Tensor,
    v_blhd: torch.Tensor,
    *,
    block_size: int = FA4_BLOCK_SIZE,
    gamma: float = 0.9,
    min_budget: int = 4,
    max_budget: int | None = None,
    tau: float = 0.1,
    gqa_interleave: bool = False,
    query_row_permutation: torch.Tensor | None = None,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Run the non-causal FlexPrefill adaptation with FA4.

    Args:
        q_blhd: Query in ``[B, L, Hq, D]`` layout.
        k_blhd: Key in ``[B, L, Hkv, D]`` layout.  It is never reordered or
            sequence-padded by this facade.
        v_blhd: Value in ``[B, L, Hkv, Dv]`` layout.  It is never reordered or
            sequence-padded by this facade.
        block_size: Shared selector and FA4 square block size.  Only the
            upstream/FA4 B128 configuration is supported.
        gamma: FlexPrefill representative-attention coverage target.
        min_budget: Minimum vertical/slash budget in blocks.
        max_budget: Maximum vertical/slash budget in blocks, or ``None``.
        tau: Square-root Jensen-Shannon fallback threshold.
        gqa_interleave: Use the upstream interleaved GQA head mapping.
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

    block_size = _positive_int("block_size", block_size)
    if block_size != FA4_BLOCK_SIZE:
        raise ValueError(
            "official-style FlexPrefill FA4 requires "
            f"block_size={FA4_BLOCK_SIZE}, got {block_size}"
        )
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
    num_q_blocks = math.ceil(sequence_length / block_size)
    num_k_blocks = math.ceil(k_blhd.shape[1] / block_size)

    permutation_bhm = None
    if query_row_permutation is not None:
        permutation_bhm = _normalize_query_row_permutation(
            query_row_permutation,
            batch_size=batch_size,
            num_heads=num_q_heads,
            num_q_blocks=num_q_blocks,
            device=q_blhd.device,
        )

    block_ids = select_noncausal_flexprefill_blocks(
        q_blhd,
        k_blhd,
        block_size=block_size,
        gamma=gamma,
        min_budget=min_budget,
        max_budget=max_budget,
        tau=tau,
        gqa_interleave=gqa_interleave,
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

    q_padding = num_q_blocks * block_size - sequence_length
    q_execution = (
        F.pad(q_blhd, (0, 0, 0, 0, 0, q_padding))
        if q_padding
        else q_blhd
    )
    if permutation_bhm is not None:
        q_execution = _gather_query_blocks(
            q_execution,
            permutation_bhm,
            block_size=block_size,
        )

    fa4_forward, block_sparse_tensors_type = _load_fa4_api()
    zero_mask_block_cnt = torch.zeros_like(full_block_cnt)
    # mask_block_cnt is identically zero, so FA4 never reads mask_block_idx.
    # Alias the full index storage instead of allocating a second [B,H,MB,NB]
    # int32 tensor solely to satisfy the current FA4 metadata contract.
    block_sparse_tensors = block_sparse_tensors_type(
        mask_block_cnt=zero_mask_block_cnt,
        mask_block_idx=full_block_idx,
        full_block_cnt=full_block_cnt,
        full_block_idx=full_block_idx,
        block_size=(block_size, block_size),
    )
    fa4_result = fa4_forward(
        q_execution,
        k_blhd,
        v_blhd,
        softmax_scale=softmax_scale,
        causal=False,
        m_block_size=block_size,
        n_block_size=block_size,
        block_sparse_tensors=block_sparse_tensors,
        return_lse=False,
    )
    output = fa4_result[0] if isinstance(fa4_result, tuple) else fa4_result
    expected_output_shape = (
        batch_size,
        num_q_blocks * block_size,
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
        output = _gather_query_blocks(
            output,
            inverse_permutation,
            block_size=block_size,
        )
    return output[:, :sequence_length].contiguous()


__all__ = [
    "REQUIRES_CAUSAL_FALSE",
    "flexprefill_noncausal_fa4",
]
