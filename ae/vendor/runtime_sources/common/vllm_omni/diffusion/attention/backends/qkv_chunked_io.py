"""Low-host-memory helpers for capturing large real-QKV tensors.

The runtime writer streams a BHLD tensor one sequence chunk at a time.  The
result is a raw, row-major file that can later be memory-mapped and serialized
as a regular PyTorch tensor without first materializing a second full CPU copy.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch


_DTYPE_BYTES = {
    torch.bfloat16: 2,
    torch.float16: 2,
    torch.float32: 4,
}


def dtype_name(dtype: torch.dtype) -> str:
    if dtype not in _DTYPE_BYTES:
        raise TypeError(f"unsupported chunked QKV dtype: {dtype}")
    return str(dtype).removeprefix("torch.")


def write_bhld_raw(
    tensor: torch.Tensor,
    output: str | Path,
    *,
    chunk_tokens: int = 4096,
) -> None:
    """Stream a 4D BHLD tensor to a raw row-major file atomically."""
    if tensor.ndim != 4:
        raise ValueError(f"expected BHLD tensor, got shape={tuple(tensor.shape)}")
    if tensor.dtype not in _DTYPE_BYTES:
        raise TypeError(f"unsupported chunked QKV dtype: {tensor.dtype}")
    if chunk_tokens <= 0:
        raise ValueError(f"chunk_tokens must be positive, got {chunk_tokens}")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".part")
    batch, heads, seq_len, _ = tensor.shape
    with partial.open("wb", buffering=16 * 1024 * 1024) as handle:
        for batch_idx in range(batch):
            for head_idx in range(heads):
                for start in range(0, seq_len, chunk_tokens):
                    stop = min(start + chunk_tokens, seq_len)
                    chunk = (
                        tensor[batch_idx, head_idx, start:stop]
                        .detach()
                        .to(device="cpu", non_blocking=False)
                        .contiguous()
                    )
                    # NumPy cannot expose BF16 directly.  Reinterpret the same
                    # bytes as uint16 while preserving the original bit pattern.
                    if chunk.dtype == torch.bfloat16:
                        chunk = chunk.view(torch.uint16)
                    chunk.numpy().tofile(handle)
        handle.flush()
        os.fsync(handle.fileno())

    expected_bytes = tensor.numel() * _DTYPE_BYTES[tensor.dtype]
    actual_bytes = partial.stat().st_size
    if actual_bytes != expected_bytes:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"chunked QKV size mismatch for {output}: "
            f"expected={expected_bytes}, actual={actual_bytes}"
        )
    os.replace(partial, output)

