"""Small LongCat-BSA helpers used by the Wan sparse-attention runtime.

These mirror the selection and 3D chunk-layout utilities from FastVideo's
``third_party/longcat_video/block_sparse_attention/bsa_interface.py`` without
importing the full Triton backend at runtime. The actual attention kernel in
this checkout is still FA4 block-sparse; these helpers only build the LongCat
block selection.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def mean_pooling_compression(x: torch.Tensor, block_size: int) -> torch.Tensor:
    B, H, S = x.shape[:3]
    num_block = math.ceil(S / block_size)
    if S % block_size != 0:
        x = F.pad(x, (0, 0, 0, num_block * block_size - S))
    return x.view(B, H, num_block, block_size, -1).mean(dim=3)


def get_select_indices_topk_from_score(
    score: torch.Tensor,
    sparsity: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_selected = max(1, min(score.shape[-1], int((1.0 - float(sparsity)) * score.shape[-1])))
    block_indices = torch.topk(score, num_selected, dim=-1).indices.to(torch.int32)
    block_indices_lens = torch.full(
        block_indices.shape[:-1],
        num_selected,
        dtype=torch.int32,
        device=block_indices.device,
    )
    return block_indices, block_indices_lens


def get_select_indices_cdf_from_score(
    score: torch.Tensor,
    cdf_threshold: float,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    weights = torch.softmax(score * sm_scale, dim=-1)
    B, H, Sq, _Sk = weights.shape
    threshold = torch.full(
        (H,),
        float(cdf_threshold),
        device=weights.device,
        dtype=weights.dtype,
    ).view(1, H, 1, 1).expand(B, -1, Sq, -1).contiguous()
    weights_sorted = torch.sort(weights, dim=-1, descending=True)
    cdf = torch.cumsum(weights_sorted.values, dim=-1)
    num_selected = torch.searchsorted(cdf, threshold, right=True)
    return weights_sorted.indices.to(torch.int32), num_selected.squeeze(-1).to(torch.int32)


def get_select_indices_cdf_topk_from_score(
    score: torch.Tensor,
    sparsity: float,
    cdf_threshold: float,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    block_indices, block_indices_lens = get_select_indices_cdf_from_score(
        score,
        cdf_threshold,
        sm_scale,
    )
    num_selected_topk = max(1, min(score.shape[-1], int((1.0 - float(sparsity)) * score.shape[-1])))
    block_indices_lens = torch.maximum(
        block_indices_lens,
        torch.full_like(block_indices_lens, num_selected_topk),
    )
    return block_indices, block_indices_lens


def rearrange_THW_to_3d_block(
    x: torch.Tensor,
    Nt: int,
    Nh: int,
    Nw: int,
    t: int,
    h: int,
    w: int,
    D: int | None = None,
) -> torch.Tensor:
    B, H, _S, dim = x.shape
    D = dim if D is None else D
    x = x.view(B, H, Nt, t, Nh, h, Nw, w, D)
    x = x.permute(0, 1, 2, 4, 6, 3, 5, 7, 8)
    return x.contiguous().view(B, H, Nt * Nh * Nw * t * h * w, D)


def rearrange_3d_block_to_THW(
    x: torch.Tensor,
    Nt: int,
    Nh: int,
    Nw: int,
    t: int,
    h: int,
    w: int,
    D: int | None = None,
) -> torch.Tensor:
    B, H, _S, dim = x.shape
    D = dim if D is None else D
    x = x.view(B, H, Nt, Nh, Nw, t, h, w, D)
    x = x.permute(0, 1, 2, 5, 3, 6, 4, 7, 8)
    return x.contiguous().view(B, H, Nt * t * Nh * h * Nw * w, D)
