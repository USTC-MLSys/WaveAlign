"""Pooled 64-token top-k to 128-token FA4 block-mask projection across all heads."""
import math
import torch
import torch.nn.functional as F


@torch.inference_mode()
def build_mask(q, k, top_k=650):
    assert q.shape == k.shape and q.ndim == 4 and q.shape[0] == 1
    _, heads, length, dim = q.shape
    fine_blocks = math.ceil(length / 64)
    blocks = math.ceil(length / 128)
    mask = torch.zeros((heads, blocks, blocks), dtype=torch.bool, device=q.device)
    for head in range(heads):
        qh = F.pad(q[0, head], (0, 0, 0, fine_blocks * 64 - length))
        kh = F.pad(k[0, head], (0, 0, 0, fine_blocks * 64 - length))
        qp = qh.reshape(fine_blocks, 64, dim).float().mean(1)
        kp = kh.reshape(fine_blocks, 64, dim).float().mean(1)
        flat = mask[head].view(-1)
        for start in range(0, fine_blocks, 256):
            stop = min(start + 256, fine_blocks)
            cols = (qp[start:stop] @ kp.T).topk(min(top_k, fine_blocks), dim=1, sorted=False).indices
            rows = torch.arange(start, stop, device=q.device, dtype=torch.int64) // 2
            flat.index_fill_(0, (rows[:, None] * blocks + cols // 2).flatten(), True)
    d = torch.arange(blocks, device=q.device)
    mask[:, d, d] = True
    return mask.contiguous(), dict(
        selector_block=64,
        kernel_block=128,
        top_k_fine=top_k,
        fine_query_blocks=fine_blocks,
        fine_KV_blocks=fine_blocks,
        causal=False,
        force_diagonal=True,
        pooling_and_score_dtype="float32",
        score_query_chunk=256,
        mapping="q64_row//2, k64_col//2, Boolean union",
        all_heads_block_sparse=True,
        vertical_slash_used=False,
        budget_ratio=None,
    )
