"""Exact per-head, per-wave mask census; transfer only small reductions to CPU."""
import numpy as np
import torch


def dimensions(length, block, wave_rows, dim, element_bytes):
    columns = (length + block - 1) // block
    waves = (length // block) // wave_rows
    valid_tokens = np.minimum(block, length - block * np.arange(columns))
    kv_bytes = valid_tokens.astype(np.int64) * dim * element_bytes * 2
    return columns, waves, kv_bytes


def from_reductions(row_nnz, union_blocks, footprint, length, block, wave_rows,
                    dim, element_bytes, l2_bytes, tail_union_blocks, tail_footprint):
    columns, waves, kv_bytes = dimensions(length, block, wave_rows, dim, element_bytes)
    heads = row_nnz.shape[0]
    assert row_nnz.shape == (heads, columns) and np.all(row_nnz > 0)
    nnz = row_nnz[:, :waves * wave_rows].reshape(heads, waves, wave_rows)
    mean = nnz.mean(axis=2)
    results = dict(union_blocks=union_blocks, footprint_bytes=footprint,
                   kv_ratio=footprint / l2_bytes,
                   KV_coverage_pct=footprint / kv_bytes.sum() * 100,
                   nnz_mean=mean, nnz_max=nnz.max(axis=2),
                   nnz_max_over_mean=nnz.max(axis=2) / mean,
                   nnz_cv=nnz.std(axis=2) / mean)
    tail_nnz = row_nnz[:, waves * wave_rows:]
    tail_mean = tail_nnz.mean(axis=1)
    tail = dict(union_blocks=tail_union_blocks, footprint_bytes=tail_footprint,
                kv_ratio=tail_footprint / l2_bytes,
                KV_coverage_pct=tail_footprint / kv_bytes.sum() * 100,
                nnz_mean=tail_mean, nnz_max=tail_nnz.max(axis=1),
                nnz_max_over_mean=tail_nnz.max(axis=1) / tail_mean,
                nnz_cv=tail_nnz.std(axis=1) / tail_mean)
    return results, tail, row_nnz.sum(axis=1), kv_bytes


@torch.inference_mode()
def gpu_metrics(mask, length, block=128, wave_rows=132, dim=128,
                element_bytes=2, l2_bytes=52428800):
    columns, waves, kv_bytes = dimensions(length, block, wave_rows, dim, element_bytes)
    assert mask.dtype == torch.bool and tuple(mask.shape[1:]) == (columns, columns)
    heads = mask.shape[0]
    row_nnz = mask.sum(dim=2).cpu().numpy()
    grouped = mask[:, :waves * wave_rows].reshape(heads, waves, wave_rows, columns)
    union = grouped.any(dim=2)
    weights = torch.as_tensor(kv_bytes, device=mask.device)
    counts = union.sum(dim=2).cpu().numpy()
    footprint = (union.to(torch.int64) * weights).sum(dim=2).cpu().numpy()
    tail_union = mask[:, waves * wave_rows:].any(dim=1)
    tail_counts = tail_union.sum(dim=1).cpu().numpy()
    tail_footprint = (tail_union.to(torch.int64) * weights).sum(dim=1).cpu().numpy()
    return from_reductions(row_nnz, counts, footprint, length, block, wave_rows, dim,
                           element_bytes, l2_bytes, tail_counts, tail_footprint)


def cpu_metrics(mask, length, block=128, wave_rows=132, dim=128,
                element_bytes=2, l2_bytes=52428800):
    columns, waves, kv_bytes = dimensions(length, block, wave_rows, dim, element_bytes)
    heads = mask.shape[0]
    assert mask.dtype == np.bool_ and mask.shape == (heads, columns, columns)
    row_nnz = mask.sum(axis=2, dtype=np.int64)
    union = mask[:, :waves * wave_rows].reshape(heads, waves, wave_rows, columns).any(axis=2)
    tail_union = mask[:, waves * wave_rows:].any(axis=1)
    return from_reductions(row_nnz, union.sum(axis=2), union @ kv_bytes,
                           length, block, wave_rows, dim, element_bytes, l2_bytes,
                           tail_union.sum(axis=1), tail_union @ kv_bytes)
