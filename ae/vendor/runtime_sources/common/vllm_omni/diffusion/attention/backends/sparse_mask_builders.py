"""Shared block-mask builders for Wan sparse-attention experiments.

The functions here intentionally produce non-causal per-head block masks with
shape ``(H, MB, NB)``.  Runtime sparse modes and offline NCU profile-input
generation both use these helpers so that density/L2 experiments compare the
same sparse structure.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _check_bhld(name: str, x: torch.Tensor) -> None:
    if x.ndim != 4:
        raise ValueError(f"{name} must be BHLD, got shape={tuple(x.shape)}")
    if x.shape[0] != 1:
        raise ValueError(f"{name} builders currently expect batch size 1, got {x.shape[0]}")


def _block_mean(x_bhld: torch.Tensor, block: int) -> torch.Tensor:
    b, h, seq_len, dim = x_bhld.shape
    if seq_len % block != 0:
        raise ValueError(f"sequence length {seq_len} must be divisible by block {block}")
    return x_bhld.view(b, h, seq_len // block, block, dim).float().mean(dim=3)


def _force_diagonal(mask: torch.Tensor) -> torch.Tensor:
    mn = min(mask.shape[-2], mask.shape[-1])
    diag = torch.arange(mn, device=mask.device)
    mask[:, diag, diag] = True
    return mask


def _score_cover_topk(scores: torch.Tensor, coverage: float) -> torch.Tensor:
    """Return per-row top-k count whose cumulative mass reaches coverage."""
    coverage = float(max(0.0, min(1.0, coverage)))
    sorted_scores = torch.sort(scores, dim=-1, descending=True).values
    cumsum = torch.cumsum(sorted_scores, dim=-1)
    counts = torch.sum(cumsum <= coverage, dim=-1) + 1
    return counts.clamp(min=1, max=scores.shape[-1]).to(torch.long)


def _pool_token_scores_to_blocks(scores_hn: torch.Tensor, block_n: int, nb: int) -> torch.Tensor:
    h, seq_len = scores_hn.shape
    padded = torch.zeros((h, nb * block_n), dtype=scores_hn.dtype, device=scores_hn.device)
    padded[:, :seq_len] = scores_hn
    return padded.view(h, nb, block_n).sum(dim=-1)


def _token_cells_for_2d_pool(
    dit_shape: tuple[int, int, int],
    pool_h: int,
    pool_w: int,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    time, height, width = dit_shape
    pooled_h = math.ceil(height / pool_h)
    pooled_w = math.ceil(width / pool_w)
    total = time * height * width
    idx = torch.arange(total, device=device, dtype=torch.long)
    t = torch.div(idx, height * width, rounding_mode="floor")
    rem = idx - t * height * width
    y = torch.div(rem, width, rounding_mode="floor")
    x = rem - y * width
    cells = (
        t * (pooled_h * pooled_w)
        + torch.div(y, pool_h, rounding_mode="floor") * pooled_w
        + torch.div(x, pool_w, rounding_mode="floor")
    )
    return cells, time * pooled_h * pooled_w


def _block_cell_table(
    token_cells: torch.Tensor,
    block_size: int,
    num_blocks: int,
    cell_count: int,
) -> torch.Tensor:
    table: list[torch.Tensor] = []
    max_len = 1
    for block in range(num_blocks):
        start = block * block_size
        end = min((block + 1) * block_size, token_cells.numel())
        if start >= end:
            unique = torch.empty((0,), dtype=torch.long, device=token_cells.device)
        else:
            unique = torch.unique(token_cells[start:end])
        table.append(unique)
        max_len = max(max_len, int(unique.numel()))
    out = torch.full((num_blocks, max_len), -1, dtype=torch.long, device=token_cells.device)
    for block, unique in enumerate(table):
        if unique.numel() > 0:
            out[block, : unique.numel()] = unique.clamp(min=0, max=cell_count - 1)
    return out


def _aggregate_cell_mask_to_blocks(
    cell_mask: torch.Tensor,
    block_cells: torch.Tensor,
    mb: int,
    nb: int,
) -> torch.Tensor:
    heads, _c0, _c1 = cell_mask.shape
    out = torch.zeros((heads, mb, nb), dtype=torch.bool, device=cell_mask.device)
    slots = block_cells.shape[1]
    valid = block_cells >= 0
    ids_all = block_cells.clamp_min(0)
    for h in range(heads):
        cm = cell_mask[h]
        acc = torch.zeros((mb, nb), dtype=torch.bool, device=cell_mask.device)
        for qi in range(slots):
            q_ids = ids_all[:, qi]
            q_ok = valid[:, qi].view(mb, 1)
            rows = cm.index_select(0, q_ids)
            for ki in range(slots):
                k_ids = ids_all[:, ki]
                part = rows.index_select(1, k_ids)
                if not bool(valid[:, ki].all()):
                    part = part & valid[:, ki].view(1, nb)
                acc |= part & q_ok
        out[h] = acc
    return out


def _compute_3d_tile_indices(
    dit_shape: tuple[int, int, int],
    tile_shape: tuple[int, int, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, int, int]]:
    time, height, width = dit_shape
    tile_t, tile_h, tile_w = tile_shape
    volume = tile_t * tile_h * tile_w
    grid = (
        math.ceil(time / tile_t),
        math.ceil(height / tile_h),
        math.ceil(width / tile_w),
    )
    raster = torch.arange(time * height * width, device=device, dtype=torch.long).reshape(
        time,
        height,
        width,
    )
    src_parts: list[torch.Tensor] = []
    dst_parts: list[torch.Tensor] = []
    sizes: list[int] = []
    tile_id = 0
    for t0 in range(0, time, tile_t):
        for h0 in range(0, height, tile_h):
            for w0 in range(0, width, tile_w):
                tile = raster[
                    t0 : min(t0 + tile_t, time),
                    h0 : min(h0 + tile_h, height),
                    w0 : min(w0 + tile_w, width),
                ].flatten()
                size = int(tile.numel())
                src_parts.append(tile)
                dst_parts.append(tile_id * volume + torch.arange(size, device=device, dtype=torch.long))
                sizes.append(size)
                tile_id += 1
    src = torch.cat(src_parts, dim=0)
    dst = torch.cat(dst_parts, dim=0)
    sizes_t = torch.tensor(sizes, dtype=torch.float32, device=device)
    return src, dst, sizes_t, grid


def _last_q_attention(
    q_bhld: torch.Tensor,
    k_bhld: torch.Tensor,
    last_q_len: int,
    *,
    valid_q_len: int | None = None,
    valid_k_len: int | None = None,
    q_token_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    _check_bhld("q", q_bhld)
    _check_bhld("k", k_bhld)
    dim = q_bhld.shape[-1]
    q_token_offset = int(q_token_offset)
    if q_token_offset < 0:
        raise ValueError(f"q_token_offset must be non-negative, got {q_token_offset}")
    local_q_end = q_bhld.shape[2]
    global_q_end = (
        q_token_offset + local_q_end
        if valid_q_len is None
        else max(
            q_token_offset + 1,
            min(int(valid_q_len), q_token_offset + local_q_end),
        )
    )
    available_q_len = min(local_q_end, global_q_end - q_token_offset)
    k_end = k_bhld.shape[2] if valid_k_len is None else max(1, min(int(valid_k_len), k_bhld.shape[2]))
    last_q_len = min(last_q_len, available_q_len)
    local_q_start = available_q_len - last_q_len
    q_last = q_bhld[:, :, local_q_start:available_q_len, :].float() / math.sqrt(dim)
    k = k_bhld[:, :, :k_end, :].float()
    score = torch.einsum("bhmd,bhnd->bhmn", q_last, k)
    attn = torch.softmax(score, dim=-1, dtype=torch.float32)
    q_token_pos = torch.arange(
        global_q_end - last_q_len,
        global_q_end,
        device=q_bhld.device,
    )
    return attn[0], q_token_pos


def _slash_offset_scores(
    attn_hmn: torch.Tensor,
    q_token_pos: torch.Tensor,
    seq_k: int,
    block_m: int,
    block_n: int,
    max_offsets: int,
) -> torch.Tensor:
    h, m_last, _n = attn_hmn.shape
    q_blocks = torch.div(q_token_pos, block_m, rounding_mode="floor")
    k_blocks = torch.div(torch.arange(seq_k, device=attn_hmn.device), block_n, rounding_mode="floor")
    offsets = torch.abs(k_blocks[None, :] - q_blocks[:, None]).to(torch.long)
    offsets = offsets.clamp(max=max_offsets - 1)
    flat_offsets = offsets.reshape(1, m_last * seq_k).expand(h, -1)
    flat_scores = attn_hmn.reshape(h, m_last * seq_k)
    out = torch.zeros((h, max_offsets), dtype=torch.float32, device=attn_hmn.device)
    out.scatter_add_(1, flat_offsets, flat_scores)
    denom = out.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return out / denom


def _slash_token_offset_scores(
    attn_hmn: torch.Tensor,
    q_token_pos: torch.Tensor,
    seq_k: int,
    max_offsets: int,
) -> torch.Tensor:
    h, m_last, _n = attn_hmn.shape
    k_pos = torch.arange(seq_k, device=attn_hmn.device)
    offsets = torch.abs(k_pos[None, :] - q_token_pos[:, None]).to(torch.long)
    offsets = offsets.clamp(max=max_offsets - 1)
    flat_offsets = offsets.reshape(1, m_last * seq_k).expand(h, -1)
    flat_scores = attn_hmn.reshape(h, m_last * seq_k)
    out = torch.zeros((h, max_offsets), dtype=torch.float32, device=attn_hmn.device)
    out.scatter_add_(1, flat_offsets, flat_scores)
    denom = out.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return out / denom


def _apply_vertical_and_slash(
    mask: torch.Tensor,
    vertical_cols: torch.Tensor,
    vertical_counts: torch.Tensor,
    slash_offsets: torch.Tensor,
    slash_counts: torch.Tensor,
) -> torch.Tensor:
    heads, mb, nb = mask.shape
    rows = torch.arange(mb, device=mask.device)
    for h in range(heads):
        v_count = int(vertical_counts[h].item())
        if v_count > 0:
            mask[h, :, vertical_cols[h, :v_count]] = True
        s_count = int(slash_counts[h].item())
        for off in slash_offsets[h, :s_count].tolist():
            off_i = int(off)
            plus = rows + off_i
            valid = plus < nb
            mask[h, rows[valid], plus[valid]] = True
            if off_i != 0:
                minus = rows - off_i
                valid = minus >= 0
                mask[h, rows[valid], minus[valid]] = True
    return mask


def _row_cdf_mask_from_scores(scores_hmn: torch.Tensor, coverage: float, min_blocks: int = 1) -> torch.Tensor:
    weights = torch.softmax(scores_hmn, dim=-1, dtype=torch.float32)
    sorted_weights, sorted_idx = weights.sort(dim=-1, descending=True)
    cdf = sorted_weights.cumsum(dim=-1)
    keep = torch.ones_like(cdf, dtype=torch.bool)
    keep[..., 1:] = cdf[..., :-1] < coverage
    keep[..., : min(min_blocks, scores_hmn.shape[-1])] = True
    mask = torch.zeros_like(keep)
    mask.scatter_(-1, sorted_idx, keep)
    return mask


def _xattn_block_sums(
    q_bhld: torch.Tensor,
    k_bhld: torch.Tensor,
    block_size: int,
    *,
    stride: int | None = None,
    norm: float = 1.0,
    chunk_size: int = 4096,
) -> tuple[torch.Tensor, int, int]:
    """Dependency-free non-causal x-attention prefill estimator.

    This mirrors x-attention's ``select_mode="inverse"`` non-Triton prefill
    path for the mask statistics used in our FlashInfer experiments.
    """
    _check_bhld("q", q_bhld)
    _check_bhld("k", k_bhld)
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    stride = int(stride or max(1, block_size // 4))
    if block_size % stride != 0:
        raise ValueError(f"block_size={block_size} must be divisible by stride={stride}")
    if chunk_size % block_size != 0:
        raise ValueError(f"chunk_size={chunk_size} must be divisible by block_size={block_size}")
    if q_bhld.shape[1] != k_bhld.shape[1]:
        if q_bhld.shape[1] % k_bhld.shape[1] != 0:
            raise ValueError(f"cannot broadcast KV heads {k_bhld.shape[1]} to Q heads {q_bhld.shape[1]}")
        k_bhld = k_bhld.repeat_interleave(q_bhld.shape[1] // k_bhld.shape[1], dim=1)

    _b, _h, q_len, dim = q_bhld.shape
    k_len = k_bhld.shape[2]
    q_pad = math.ceil(q_len / chunk_size) * chunk_size - q_len
    k_pad = math.ceil(k_len / chunk_size) * chunk_size - k_len
    q_padded = torch.nn.functional.pad(q_bhld, (0, 0, 0, q_pad)) if q_pad else q_bhld
    k_padded = torch.nn.functional.pad(k_bhld, (0, 0, 0, k_pad)) if k_pad else k_bhld

    q_block_num = q_padded.shape[2] // block_size
    k_block_num = k_padded.shape[2] // block_size
    q_chunk_num = q_padded.shape[2] // chunk_size
    reshaped_chunk_size = chunk_size // stride
    reshaped_block_size = block_size // stride
    blocks_per_chunk = chunk_size // block_size

    reshaped_key = torch.cat([k_padded[:, :, offset::stride, :] for offset in range(stride)], dim=-1)
    attn_sum_chunks: list[torch.Tensor] = []
    scale = 1.0 / math.sqrt(dim) / stride / float(norm)
    for chunk_idx in range(q_chunk_num):
        q_start = chunk_idx * chunk_size
        q_stop = q_start + chunk_size
        query_chunk = q_padded[:, :, q_start:q_stop, :]
        reshaped_query = torch.cat(
            [query_chunk[:, :, (stride - 1 - offset) :: stride, :] for offset in range(stride)],
            dim=-1,
        )
        attn = torch.matmul(reshaped_query, reshaped_key.transpose(2, 3)) * scale
        attn = torch.softmax(attn, dim=-1, dtype=torch.float32).to(q_bhld.dtype)
        attn_sum = (
            attn.view(
                q_bhld.shape[0],
                q_bhld.shape[1],
                blocks_per_chunk,
                reshaped_block_size,
                -1,
                reshaped_block_size,
            )
            .sum(dim=-1)
            .sum(dim=-2)
        )
        attn_sum_chunks.append(attn_sum)

    return torch.cat(attn_sum_chunks, dim=-2), q_block_num, k_block_num


def build_xattn_threshold_mask(
    q_bhld: torch.Tensor,
    k_bhld: torch.Tensor,
    block_size: int,
    threshold: float,
    *,
    stride: int | None = None,
    norm: float = 1.0,
    chunk_size: int = 4096,
    block_m: int | None = None,
    block_n: int | None = None,
    force_diagonal: bool = False,
) -> torch.Tensor:
    """Build a non-causal x-attention threshold mask without importing xattn."""
    estimator_block = int(block_size)
    block_m = int(block_m or estimator_block)
    block_n = int(block_n or estimator_block)
    if block_m % estimator_block != 0 or block_n % estimator_block != 0:
        raise ValueError(
            f"block_m/block_n must be multiples of estimator block {estimator_block}, got {block_m}x{block_n}"
        )
    attn_sums, q_blocks, k_blocks = _xattn_block_sums(
        q_bhld,
        k_bhld,
        estimator_block,
        stride=stride,
        norm=norm,
        chunk_size=chunk_size,
    )
    required = attn_sums.sum(dim=-1, keepdim=True) * float(threshold)
    sorted_values, sorted_idx = attn_sums.float().sort(dim=-1, descending=True)
    cumulative_before = torch.cat([torch.zeros_like(sorted_values[..., :1]), sorted_values[..., :-1]], dim=-1)
    keep_sorted = cumulative_before.cumsum(dim=-1) < required
    mask = torch.zeros_like(keep_sorted, dtype=torch.bool)
    scatter_idx = torch.where(keep_sorted, sorted_idx, torch.zeros_like(sorted_idx))
    mask.scatter_(-1, scatter_idx, True)

    q_factor = block_m // estimator_block
    k_factor = block_n // estimator_block
    mb = q_bhld.shape[2] // block_m
    nb = k_bhld.shape[2] // block_n
    mask = mask[:, :, : min(q_blocks, mb * q_factor), : min(k_blocks, nb * k_factor)]
    if q_factor != 1:
        mask = mask[:, :, : mb * q_factor, :].reshape(q_bhld.shape[0], q_bhld.shape[1], mb, q_factor, -1).any(dim=3)
    else:
        mask = mask[:, :, :mb, :]
    if k_factor != 1:
        mask = mask[:, :, :, : nb * k_factor].reshape(q_bhld.shape[0], q_bhld.shape[1], mask.shape[-2], nb, k_factor).any(dim=4)
    else:
        mask = mask[:, :, :, :nb]
    mask = mask[0].contiguous()
    if force_diagonal:
        _force_diagonal(mask)
    return mask.to(torch.int32)


def build_xattn_topk_mask(
    q_bhld: torch.Tensor,
    k_bhld: torch.Tensor,
    block_size: int,
    density: float,
    *,
    stride: int | None = None,
    norm: float = 1.0,
    chunk_size: int = 4096,
    block_m: int | None = None,
    block_n: int | None = None,
    force_diagonal: bool = False,
) -> torch.Tensor:
    """Build a global-density x-attention mask from local estimator scores."""
    estimator_block = int(block_size)
    block_m = int(block_m or estimator_block)
    block_n = int(block_n or estimator_block)
    if block_m % estimator_block != 0 or block_n % estimator_block != 0:
        raise ValueError(
            f"block_m/block_n must be multiples of estimator block {estimator_block}, got {block_m}x{block_n}"
        )
    attn_sums, _q_blocks, _k_blocks = _xattn_block_sums(
        q_bhld,
        k_bhld,
        estimator_block,
        stride=stride,
        norm=norm,
        chunk_size=chunk_size,
    )
    heads = q_bhld.shape[1]
    q_factor = block_m // estimator_block
    k_factor = block_n // estimator_block
    mb = q_bhld.shape[2] // block_m
    nb = k_bhld.shape[2] // block_n
    scores = attn_sums[0, :, : mb * q_factor, : nb * k_factor]
    if q_factor != 1 or k_factor != 1:
        scores = scores.reshape(heads, mb, q_factor, nb, k_factor).sum(dim=(2, 4))
    else:
        scores = scores[:, :mb, :nb]
    num_to_keep = max(1, min(mb * nb, int(round(float(density) * mb * nb))))
    mask = torch.zeros((heads, mb, nb), dtype=torch.bool, device=q_bhld.device)
    topk_idx = scores.reshape(heads, -1).topk(num_to_keep, dim=-1, largest=True, sorted=False).indices
    mask.reshape(heads, -1).scatter_(1, topk_idx, True)
    if force_diagonal:
        _force_diagonal(mask)
    return mask.to(torch.int32)


def build_vmoba_thr_mask(
    q_bhld: torch.Tensor,
    k_bhld: torch.Tensor,
    block_m: int,
    block_n: int,
    threshold: float,
    *,
    force_diagonal: bool = True,
) -> torch.Tensor:
    """Deprecated VMoBA-style normalized gate threshold mask.

    This builds a fixed block-level FlashInfer mask. Original VMoBA routes
    over coarse 1D/2D/3D video chunks whose token count depends on latent
    resolution, so this helper is kept only for legacy experiment
    reproduction.
    """
    _check_bhld("q", q_bhld)
    _check_bhld("k", k_bhld)
    q_c = _block_mean(q_bhld, block_m)
    k_c = _block_mean(k_bhld, block_n)
    dim = q_bhld.shape[-1]
    gate = torch.matmul(q_c, k_c.transpose(-1, -2))[0] / math.sqrt(dim)
    eps = 1e-6
    row_min = gate.amin(dim=-1, keepdim=True)
    row_max = gate.amax(dim=-1, keepdim=True)
    gate_norm = (gate - row_min) / (row_max - row_min).clamp(min=eps)
    total_norm = gate_norm.sum(dim=-1, keepdim=True).clamp(min=eps)
    sorted_norm, sorted_idx = gate_norm.sort(dim=-1, descending=True)
    ratio = sorted_norm.cumsum(dim=-1) / total_norm
    cond = ratio >= float(threshold)
    has_cutoff = cond.any(dim=-1)
    cutoff = torch.where(
        has_cutoff,
        cond.float().argmax(dim=-1),
        torch.full_like(has_cutoff, gate_norm.shape[-1] - 1, dtype=torch.long),
    )
    idx_range = torch.arange(gate_norm.shape[-1], device=gate_norm.device).view(1, 1, -1)
    sorted_mask = idx_range <= cutoff.unsqueeze(-1)
    mask = torch.zeros_like(sorted_mask, dtype=torch.bool)
    mask.scatter_(-1, sorted_idx, sorted_mask)
    if force_diagonal:
        _force_diagonal(mask)
    return mask.to(torch.int32)


def build_minference_vs_mask(
    q_bhld: torch.Tensor,
    k_bhld: torch.Tensor,
    block_m: int,
    block_n: int,
    budget_ratio: float,
    *,
    vertical_ratio: float = 0.2,
    last_q_len: int = 64,
    force_diagonal: bool = True,
    valid_q_len: int | None = None,
    valid_k_len: int | None = None,
    q_padded_len: int | None = None,
    q_token_offset: int = 0,
) -> torch.Tensor:
    """Non-causal adapter of MInference vertical/slash selection."""
    _check_bhld("q", q_bhld)
    _check_bhld("k", k_bhld)
    heads = q_bhld.shape[1]
    mask_q_len = q_bhld.shape[2] if q_padded_len is None else int(q_padded_len)
    if mask_q_len <= 0 or mask_q_len % block_m != 0:
        raise ValueError(
            f"q_padded_len must be positive and divisible by block_m={block_m}, "
            f"got {mask_q_len}"
        )
    mb = mask_q_len // block_m
    nb = k_bhld.shape[2] // block_n
    valid_k_len = k_bhld.shape[2] if valid_k_len is None else max(1, min(int(valid_k_len), k_bhld.shape[2]))
    attn_hmn, q_token_pos = _last_q_attention(
        q_bhld,
        k_bhld,
        last_q_len,
        valid_q_len=valid_q_len,
        valid_k_len=valid_k_len,
        q_token_offset=q_token_offset,
    )
    vertical_scores = _pool_token_scores_to_blocks(attn_hmn.mean(dim=1), block_n, nb)
    max_offsets = max(mb, nb)
    slash_scores = _slash_offset_scores(attn_hmn, q_token_pos, valid_k_len, block_m, block_n, max_offsets)

    budget_blocks = max(1, int(round(float(budget_ratio) * nb)))
    vertical_count = max(1, min(nb, int(round(budget_blocks * vertical_ratio))))
    slash_count = max(1, min(max_offsets, budget_blocks - vertical_count))
    vertical_cols = vertical_scores.topk(vertical_count, dim=-1, largest=True, sorted=False).indices
    slash_offsets = slash_scores.topk(slash_count, dim=-1, largest=True, sorted=False).indices
    v_counts = torch.full((heads,), vertical_count, dtype=torch.long, device=q_bhld.device)
    s_counts = torch.full((heads,), slash_count, dtype=torch.long, device=q_bhld.device)
    mask = torch.zeros((heads, mb, nb), dtype=torch.bool, device=q_bhld.device)
    _apply_vertical_and_slash(mask, vertical_cols, v_counts, slash_offsets, s_counts)
    if force_diagonal:
        _force_diagonal(mask)
    return mask.to(torch.int32)


def build_flexprefill_mask(
    q_bhld: torch.Tensor,
    k_bhld: torch.Tensor,
    block_m: int,
    block_n: int,
    gamma: float,
    *,
    tau: float = 0.1,
    min_budget_tokens: int = 1024,
    max_budget_tokens: int | None = None,
    force_diagonal: bool = True,
    valid_q_len: int | None = None,
    valid_k_len: int | None = None,
    q_padded_len: int | None = None,
    q_token_offset: int = 0,
) -> torch.Tensor:
    """Non-causal adapter of FlexPrefill active-block selection."""
    _check_bhld("q", q_bhld)
    _check_bhld("k", k_bhld)
    heads = q_bhld.shape[1]
    mask_q_len = q_bhld.shape[2] if q_padded_len is None else int(q_padded_len)
    if mask_q_len <= 0 or mask_q_len % block_m != 0:
        raise ValueError(
            f"q_padded_len must be positive and divisible by block_m={block_m}, "
            f"got {mask_q_len}"
        )
    mb = mask_q_len // block_m
    nb = k_bhld.shape[2] // block_n
    max_offsets = max(mb, nb)
    max_budget_blocks = nb if max_budget_tokens is None else max(1, min(nb, math.ceil(max_budget_tokens / block_n)))
    min_budget_blocks = max(1, min(max_budget_blocks, math.ceil(min_budget_tokens / block_n)))

    valid_k_len = k_bhld.shape[2] if valid_k_len is None else max(1, min(int(valid_k_len), k_bhld.shape[2]))
    valid_q_len = (
        int(q_token_offset) + q_bhld.shape[2]
        if valid_q_len is None
        else max(
            int(q_token_offset) + 1,
            min(int(valid_q_len), int(q_token_offset) + q_bhld.shape[2]),
        )
    )
    attn_hmn, q_token_pos = _last_q_attention(
        q_bhld,
        k_bhld,
        min(block_m, valid_q_len),
        valid_q_len=valid_q_len,
        valid_k_len=valid_k_len,
        q_token_offset=q_token_offset,
    )
    vertical_token_scores = attn_hmn.mean(dim=1)
    vertical_scores = _pool_token_scores_to_blocks(vertical_token_scores, block_n, nb)
    slash_token_scores = _slash_token_offset_scores(
        attn_hmn,
        q_token_pos,
        valid_k_len,
        max(valid_q_len, valid_k_len),
    )
    slash_scores = _slash_offset_scores(attn_hmn, q_token_pos, valid_k_len, block_m, block_n, max_offsets)

    k_blocks = _block_mean(k_bhld, block_n)[0]
    dim = q_bhld.shape[-1]
    local_valid_q_end = min(
        q_bhld.shape[2],
        valid_q_len - int(q_token_offset),
    )
    local_last_q_len = min(block_m, local_valid_q_end)
    last_q_repr = q_bhld[
        :, :, local_valid_q_end - local_last_q_len:local_valid_q_end, :
    ].float().mean(dim=2)[0]
    avg_scores = torch.einsum("hd,hnd->hn", last_q_repr / math.sqrt(dim), k_blocks)
    valid_k_blocks = math.ceil(valid_k_len / block_n)
    if valid_k_blocks < avg_scores.shape[-1]:
        avg_scores[:, valid_k_blocks:] = float("-inf")
    avg_qk = torch.softmax(avg_scores, dim=-1, dtype=torch.float32)
    vertical_dist = vertical_scores / vertical_scores.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    mix = (avg_qk + vertical_dist).clamp_min(1e-6) * 0.5
    js = torch.sqrt(
        0.5 * (avg_qk.clamp_min(1e-6) * torch.log(avg_qk.clamp_min(1e-6) / mix)).sum(dim=-1)
        + 0.5 * (vertical_dist.clamp_min(1e-6) * torch.log(vertical_dist.clamp_min(1e-6) / mix)).sum(dim=-1)
    )
    fallback_heads = torch.nonzero(js < float(tau), as_tuple=False).flatten()

    vertical_counts = (torch.div(_score_cover_topk(vertical_token_scores, gamma), block_n, rounding_mode="floor") + 1)
    slash_counts = (torch.div(_score_cover_topk(slash_token_scores, gamma), block_n, rounding_mode="floor") + 1)
    vertical_counts = vertical_counts.clamp(min=min_budget_blocks, max=max_budget_blocks)
    slash_counts = slash_counts.clamp(min=min_budget_blocks, max=min(max_offsets, max_budget_blocks))
    if fallback_heads.numel() > 0:
        vertical_counts[fallback_heads] = min_budget_blocks
        slash_counts[fallback_heads] = min_budget_blocks

    vertical_topk_scores = vertical_scores.clone()
    slash_topk_scores = slash_scores.clone()
    if vertical_topk_scores.shape[-1] > 0:
        vertical_topk_scores[..., :1] = float("inf")
    if slash_topk_scores.shape[-1] > 0:
        slash_topk_scores[..., :1] = float("inf")
    # Counts vary by head. Keep each row sorted by score so slicing the first
    # count entries below selects the actual per-head top blocks.
    vertical_cols = vertical_topk_scores.topk(int(vertical_counts.max().item()), dim=-1, largest=True, sorted=True).indices
    slash_offsets = slash_topk_scores.topk(int(slash_counts.max().item()), dim=-1, largest=True, sorted=True).indices
    mask = torch.zeros((heads, mb, nb), dtype=torch.bool, device=q_bhld.device)
    _apply_vertical_and_slash(mask, vertical_cols, vertical_counts, slash_offsets, slash_counts)

    if fallback_heads.numel() > 0:
        if int(q_token_offset) != 0 or q_bhld.shape[2] != mask_q_len:
            raise ValueError(
                "FlexPrefill fallback heads require the full padded Q tensor; "
                "tail-only Q is valid only when tau produces no fallback heads"
            )
        q_blocks = _block_mean(q_bhld, block_m)[0]
        full_scores = torch.matmul(q_blocks[fallback_heads], k_blocks[fallback_heads].transpose(-1, -2)) / math.sqrt(dim)
        fallback = _row_cdf_mask_from_scores(full_scores, gamma, min_blocks=min_budget_blocks)
        mask[fallback_heads] |= fallback

    if force_diagonal:
        _force_diagonal(mask)
    return mask.to(torch.int32)


def build_haste_head_threshold_mask(
    q_bhld: torch.Tensor,
    k_bhld: torch.Tensor,
    block_size: int,
    center_threshold: float,
    *,
    threshold_span: float = 0.2,
    threshold_order: str = "concentration",
    stride: int | None = None,
    chunk_size: int = 4096,
    force_diagonal: bool = True,
) -> torch.Tensor:
    """HASTE-style per-head top-p threshold proxy for FA4 B128.

    HASTE calibrates a different top-p threshold for each attention head under
    a global budget.  This dependency-free proxy keeps the same mechanism by
    applying a deterministic per-head CDF-threshold schedule around
    ``center_threshold`` to the x-attention block-sum estimator.
    """
    _check_bhld("q", q_bhld)
    _check_bhld("k", k_bhld)
    if q_bhld.shape[2] % block_size or k_bhld.shape[2] % block_size:
        raise ValueError(
            f"haste_head_threshold requires block-aligned Q/K lengths, "
            f"got q={q_bhld.shape[2]} k={k_bhld.shape[2]} block={block_size}"
        )

    heads = q_bhld.shape[1]
    center = float(center_threshold)
    span = max(0.0, float(threshold_span))
    lo = max(1e-4, center - span)
    hi = min(0.9999, center + span)
    thresholds = torch.linspace(lo, hi, heads, device=q_bhld.device, dtype=torch.float32)

    attn_sums, q_blocks, k_blocks = _xattn_block_sums(
        q_bhld,
        k_bhld,
        block_size,
        stride=stride,
        norm=1.0,
        chunk_size=chunk_size,
    )
    scores = attn_sums[0, :, :q_blocks, :k_blocks].float()

    if threshold_order == "concentration":
        head_total = scores.sum(dim=-1).clamp_min_(1e-12)
        head_max_frac = (scores.max(dim=-1).values / head_total).mean(dim=-1)
        order = head_max_frac.argsort(descending=True)
        assigned = torch.empty_like(thresholds)
        assigned[order] = thresholds
        thresholds = assigned
    elif threshold_order not in ("linear", "none"):
        raise ValueError(f"Unsupported threshold_order={threshold_order!r}")

    required = scores.sum(dim=-1, keepdim=True) * thresholds.view(heads, 1, 1)
    sorted_values, sorted_idx = scores.sort(dim=-1, descending=True)
    cumulative_before = torch.cat(
        [torch.zeros_like(sorted_values[..., :1]), sorted_values[..., :-1]],
        dim=-1,
    ).cumsum(dim=-1)
    keep_sorted = cumulative_before < required
    mask = torch.zeros_like(keep_sorted, dtype=torch.bool)
    scatter_idx = torch.where(keep_sorted, sorted_idx, torch.zeros_like(sorted_idx))
    mask.scatter_(-1, scatter_idx, True)
    if force_diagonal:
        _force_diagonal(mask)
    return mask.to(torch.int32).contiguous()


def build_draft_density_mask(
    q_bhld: torch.Tensor,
    k_bhld: torch.Tensor,
    block_size: int,
    density: float,
    *,
    dit_shape: tuple[int, int, int],
    pool_h: int = 8,
    pool_w: int = 16,
    force_diagonal: bool = True,
) -> torch.Tensor:
    """DraftAttention low-resolution attention mask projected to FA4 B128."""
    _check_bhld("q", q_bhld)
    _check_bhld("k", k_bhld)
    if block_size != 128:
        raise ValueError(f"draft_density is intended for FA4 block_size=128, got {block_size}")
    heads = q_bhld.shape[1]
    q_len = q_bhld.shape[2]
    k_len = k_bhld.shape[2]
    dim = q_bhld.shape[-1]
    total_tokens = math.prod(dit_shape)
    if q_len < total_tokens or k_len < total_tokens:
        raise ValueError(f"Q/K shorter than dit_shape product: q={q_len} k={k_len} total={total_tokens}")

    pool_h = max(1, int(pool_h))
    pool_w = max(1, int(pool_w))
    mb = q_len // block_size
    nb = k_len // block_size
    keep_density = max(0.0, min(1.0, float(density)))
    time, height, width = dit_shape

    def pool_video(x_bhld: torch.Tensor) -> torch.Tensor:
        x_vid = x_bhld[0, :, :total_tokens, :].view(heads, time, height, width, dim)
        x_vid = x_vid.permute(1, 0, 4, 2, 3).reshape(time, heads * dim, height, width)
        pooled = F.avg_pool2d(
            x_vid.float(),
            kernel_size=(pool_h, pool_w),
            stride=(pool_h, pool_w),
            ceil_mode=True,
        )
        pooled_h, pooled_w = pooled.shape[-2:]
        return pooled.reshape(time, heads, dim, pooled_h, pooled_w).permute(1, 0, 3, 4, 2).reshape(
            heads,
            time * pooled_h * pooled_w,
            dim,
        )

    q_pool = pool_video(q_bhld)
    k_pool = pool_video(k_bhld)
    scores = torch.matmul(q_pool, k_pool.transpose(-1, -2)) / math.sqrt(dim)
    probs = torch.softmax(scores, dim=-1)
    flat = probs.flatten(1)
    keep = max(1, min(flat.shape[1], int(round(flat.shape[1] * keep_density))))
    thresholds = flat.topk(keep, dim=-1, largest=True, sorted=True).values[:, -1].view(heads, 1, 1)
    cell_mask = probs >= thresholds

    token_cells, cell_count = _token_cells_for_2d_pool(dit_shape, pool_h, pool_w, q_bhld.device)
    block_cells = _block_cell_table(token_cells, block_size, mb, cell_count)
    mask = _aggregate_cell_mask_to_blocks(cell_mask, block_cells, mb, nb)

    if force_diagonal:
        _force_diagonal(mask)
    return mask.to(torch.int32).contiguous()


def build_flashvsr_lcsa_mask(
    q_bhld: torch.Tensor,
    k_bhld: torch.Tensor,
    block_size: int,
    topk_ratio: float,
    *,
    dit_shape: tuple[int, int, int],
    tile_shape: tuple[int, int, int] = (2, 8, 8),
    local_range: int = 9,
) -> torch.Tensor:
    """FlashVSR LCSA-style top-k mask on FA4 B128 tile-layout Q/K."""
    _check_bhld("q", q_bhld)
    _check_bhld("k", k_bhld)
    if block_size != 128:
        raise ValueError(f"flashvsr_lcsa is intended for FA4 block_size=128, got {block_size}")
    if math.prod(tile_shape) != block_size:
        raise ValueError(
            f"prod(tile_shape)={math.prod(tile_shape)} must equal block_size={block_size}"
        )
    if q_bhld.shape[2] % block_size or k_bhld.shape[2] % block_size:
        raise ValueError(
            f"flashvsr_lcsa expects block-aligned Q/K, got q={q_bhld.shape[2]} k={k_bhld.shape[2]}"
        )

    batch, heads, seq_len, dim = q_bhld.shape
    mb = seq_len // block_size
    nb = k_bhld.shape[2] // block_size
    if mb != nb:
        raise ValueError(f"flashvsr_lcsa expects square self attention, got MB={mb} NB={nb}")

    _, _, sizes, grid = _compute_3d_tile_indices(dit_shape, tile_shape, q_bhld.device)
    grid_t, grid_h, grid_w = grid
    spatial = grid_h * grid_w
    if sizes.numel() != mb or mb != grid_t * spatial:
        raise ValueError(
            f"flashvsr_lcsa tile count mismatch: sizes={sizes.numel()} MB={mb} grid={grid}"
        )

    denom = sizes.view(1, 1, mb, 1).clamp_min(1.0)
    q_blocked = q_bhld.view(batch, heads, mb, block_size, dim)
    k_blocked = k_bhld.view(batch, heads, nb, block_size, dim)
    q_c = (q_blocked.float().sum(dim=3) / denom).to(q_bhld.dtype)
    k_c = (k_blocked.float().sum(dim=3) / denom).to(k_bhld.dtype)
    scores = torch.matmul(q_c[0], k_c[0].transpose(-1, -2)) / math.sqrt(dim)

    yy, xx = torch.meshgrid(
        torch.arange(grid_h, device=q_bhld.device),
        torch.arange(grid_w, device=q_bhld.device),
        indexing="ij",
    )
    r_all = yy.reshape(-1)
    c_all = xx.reshape(-1)
    local_range = max(1, int(local_range))
    r_half = local_range // 2
    c_half = local_range // 2
    start_r = r_all - r_half
    end_r = start_r + local_range - 1
    start_c = c_all - c_half
    end_c = start_c + local_range - 1
    local = (
        (r_all[None, :] >= start_r[:, None])
        & (r_all[None, :] <= end_r[:, None])
        & (c_all[None, :] >= start_c[:, None])
        & (c_all[None, :] <= end_c[:, None])
    )
    local_2d = (
        local.unsqueeze(1)
        .unsqueeze(0)
        .repeat(grid_t, 1, grid_t, 1)
        .reshape(mb, nb)
    )
    scores = scores.masked_fill(~local_2d.unsqueeze(0), -float("inf"))
    probs = torch.softmax(scores, dim=-1)

    ratio = max(0.0, float(topk_ratio))
    topk = int((spatial * spatial) * ratio) - 1
    flat = probs.view(heads, grid_t, spatial, nb).reshape(heads * grid_t, spatial * nb)
    apply_topk = max(1, min(flat.shape[1] - 1, topk))
    thresholds = flat.topk(apply_topk + 1, dim=1, largest=True, sorted=True).values[:, -1]
    thresholds = thresholds.view(heads, grid_t, 1, 1)
    mask = (probs.view(heads, grid_t, spatial, nb) > thresholds).reshape(heads, mb, nb)
    return mask.to(torch.int32).contiguous()


def build_blade_asa_mask(
    q_bhld: torch.Tensor,
    k_bhld: torch.Tensor,
    block_size: int,
    *,
    min_retain_ratio: float = 0.05,
    max_retain_ratio: float = 0.1,
    energy_threshold: float = 0.95,
    sample_tokens: int = 16,
    score_chunk_rows: int = 256,
    force_diagonal: bool = True,
) -> torch.Tensor:
    """BLADE adaptive sparse-attention mask projected to FA4 B128."""
    _check_bhld("q", q_bhld)
    _check_bhld("k", k_bhld)
    if block_size != 128:
        raise ValueError(f"blade_asa is intended for FA4 block_size=128, got {block_size}")
    if q_bhld.shape[2] % block_size or k_bhld.shape[2] % block_size:
        raise ValueError(
            f"blade_asa expects block-aligned Q/K, got q={q_bhld.shape[2]} k={k_bhld.shape[2]}"
        )

    batch, heads, q_len, dim = q_bhld.shape
    mb = q_len // block_size
    nb = k_bhld.shape[2] // block_size
    sample_tokens = max(1, min(block_size, int(sample_tokens)))
    sample_idx = torch.linspace(
        0,
        block_size - 1,
        steps=sample_tokens,
        device=q_bhld.device,
        dtype=torch.float32,
    ).round().long().unique()

    q_pool = (
        q_bhld.view(batch, heads, mb, block_size, dim)
        .index_select(3, sample_idx)
        .float()
        .mean(dim=3)[0]
    )
    k_pool = (
        k_bhld.view(batch, heads, nb, block_size, dim)
        .index_select(3, sample_idx)
        .float()
        .mean(dim=3)[0]
    )

    min_keep = max(1, min(nb, int(nb * float(min_retain_ratio))))
    max_keep = max(1, min(nb, int(nb * float(max_retain_ratio))))
    if max_keep < min_keep:
        max_keep = min_keep
    threshold = max(0.0, min(1.0, float(energy_threshold)))
    chunk_rows = max(1, int(score_chunk_rows))
    scale = 1.0 / math.sqrt(float(dim))
    pos = torch.arange(nb, device=q_bhld.device).view(1, 1, nb)
    mask = torch.zeros((heads, mb, nb), dtype=torch.bool, device=q_bhld.device)

    for start in range(0, mb, chunk_rows):
        end = min(start + chunk_rows, mb)
        scores = torch.matmul(q_pool[:, start:end], k_pool.transpose(-1, -2)) * scale
        attn = torch.softmax(scores, dim=-1)
        sorted_attn, indices = torch.sort(attn, dim=-1, descending=True)
        cum_energy = torch.cumsum(sorted_attn, dim=-1)
        keep_n = torch.argmax((cum_energy >= threshold).int(), dim=-1)
        keep_n = keep_n.clamp(min=min_keep, max=max_keep)
        keep_sorted = pos < keep_n.unsqueeze(-1)
        chunk_mask = torch.zeros((heads, end - start, nb), dtype=torch.bool, device=q_bhld.device)
        chunk_mask.scatter_(-1, indices, keep_sorted)
        mask[:, start:end] = chunk_mask

    mask[:, :, -2:] = True
    mask[:, -2:, :] = True
    if force_diagonal:
        _force_diagonal(mask)
    return mask.to(torch.int32).contiguous()
