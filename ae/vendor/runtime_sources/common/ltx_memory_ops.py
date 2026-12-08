"""Token-independent memory tiling for LTX inference; attention remains full length."""
import torch


def split_rope_chunked(reference, x, freqs, chunk_tokens=8192):
    token_dim = 2 if x.ndim == 4 else 1
    if x.ndim not in (3, 4) or x.shape[token_dim] <= chunk_tokens:
        return reference(x, freqs)
    cos, sin = freqs
    length = x.shape[token_dim]
    assert cos.shape[-2] in (1, length) and sin.shape[-2] in (1, length)
    result = torch.empty_like(x)
    for first in range(0, length, chunk_tokens):
        count = min(chunk_tokens, length-first)
        cosine = cos if cos.shape[-2] == 1 else cos.narrow(-2, first, count)
        sine = sin if sin.shape[-2] == 1 else sin.narrow(-2, first, count)
        result.narrow(token_dim, first, count).copy_(reference(x.narrow(token_dim, first, count), (cosine, sine)))
    return result


def gelu_inplace(projected, approximate='tanh'):
    """Reuse the fresh FFN projection buffer; preserve full GEMM shapes."""
    if torch.is_grad_enabled() and projected.requires_grad:
        return torch.nn.functional.gelu(projected, approximate=approximate)
    return torch.ops.aten.gelu.out(projected, approximate=approximate, out=projected)
