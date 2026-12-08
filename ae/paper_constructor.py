"""WaveAlign Two-Stage Row-Reordering Constructor (HPCA 2027 #3861).

Implements:
- Stage 1 (§IV-C, Algorithm 1): Bit-packed matrix-free centered subspace iteration
  (MFCSI) with register 1D prefix/suffix integrals, rank-1 column-mean centering
  corrections, register 2-column thin QR, closed-form 2x2 Rayleigh-Ritz singular
  coordinate extraction, and capacity-balanced 2D principal-axis bisection (closed-form
  2x2 covariance eigen-axis, zero cuSOLVER host-device synchronization).
- Stage 2 (§IV-D, Algorithm 2): Intra-wave descending row-NNZ temporal alignment.
"""
from __future__ import annotations

import functools
import time

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

WAVE = 132
DEFAULT_ITERATIONS = 15


def _thin_qr_2col_torch(value: torch.Tensor) -> torch.Tensor:
    """Two-pass Modified Gram-Schmidt thin QR for [H, R, 2] tensors (CPU/fallback)."""
    v0 = value[:, :, 0].double()
    v1 = value[:, :, 1].double()
    q0 = v0 / v0.norm(dim=1, keepdim=True).clamp(min=1e-15)
    v1 = v1 - (q0 * v1).sum(dim=1, keepdim=True) * q0
    v1 = v1 - (q0 * v1).sum(dim=1, keepdim=True) * q0
    q1 = v1 / v1.norm(dim=1, keepdim=True).clamp(min=1e-15)
    return torch.stack((q0, q1), dim=2).to(dtype=value.dtype)


def _closed_form_2x2_eigh_torch(b00: torch.Tensor, b01: torch.Tensor, b11: torch.Tensor):
    """Closed-form eigendecomposition of symmetric 2x2 matrices [[b00, b01], [b01, b11]].

    Returns (lam1, lam2, cos_theta, sin_theta) with lam1 >= lam2.
    """
    mu = 0.5 * (b00 + b11)
    delta = 0.5 * (b00 - b11)
    rho = torch.hypot(delta, b01)
    lam1 = (mu + rho).clamp(min=0.0)
    lam2 = (mu - rho).clamp(min=0.0)
    theta = 0.5 * torch.atan2(2.0 * b01, b00 - b11)
    return lam1, lam2, torch.cos(theta), torch.sin(theta)


def _within_wave_nnz_desc(order: torch.Tensor, nnz: torch.Tensor, wave_size: int = WAVE, stable: bool = True) -> torch.Tensor:
    """Sort rows within each wave bucket of size `wave_size` by descending row NNZ (Algorithm 2 Lines 8-12)."""
    h, rows = order.shape
    device = order.device
    n_waves = (rows + wave_size - 1) // wave_size
    pad = n_waves * wave_size - rows
    if pad > 0:
        pad_idx = torch.arange(rows, rows + pad, device=device, dtype=order.dtype).unsqueeze(0).expand(h, -1)
        order_pad = torch.cat([order, pad_idx], dim=1)
        nnz_pad = torch.cat([nnz, torch.full((h, pad), -1, dtype=nnz.dtype, device=device)], dim=1)
    else:
        order_pad = order
        nnz_pad = nnz

    nnz_ordered = torch.gather(nnz_pad, 1, order_pad)
    nnz_waves = nnz_ordered.view(h, n_waves, wave_size)
    within_wave_order = nnz_waves.argsort(dim=2, descending=True, stable=stable)
    order_waves = order_pad.view(h, n_waves, wave_size)
    result_padded = torch.gather(order_waves, 2, within_wave_order)
    if pad > 0:
        valid_mask = result_padded < rows
        return result_padded[valid_mask].view(h, rows).contiguous()
    return result_padded.view(h, rows).contiguous()


# ---------------------------------------------------------------------------
# Bit-packed Sparse Representation & Matrix-Free MFCSI Triton Kernels
# ---------------------------------------------------------------------------
@triton.jit
def _pack_mask_32_kernel(
    Mask,
    Packed,
    R: tl.constexpr,
    C: tl.constexpr,
    W_WORDS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Pack boolean [H, R, C] into coalesced [H, W_WORDS, R] 32-col bitmaps (40.4 MB at 364K)."""
    r_blk = tl.program_id(0)
    w = tl.program_id(1)
    h = tl.program_id(2)

    r = r_blk * BLOCK_R + tl.arange(0, BLOCK_R)
    b = tl.arange(0, 32).to(tl.uint32)
    col = w * 32 + tl.arange(0, 32)
    valid = (r[:, None] < R) & (col[None, :] < C)

    m = tl.load(
        Mask + h * R * C + r[:, None] * C + col[None, :],
        mask=valid,
        other=0,
    ).to(tl.uint32)
    m = (m != 0).to(tl.uint32)
    words = tl.sum(m << b[None, :], axis=1).to(tl.int32)
    tl.store(
        Packed + (h * W_WORDS + w) * R + r,
        words,
        mask=(r < R),
    )


@triton.jit
def _col_counts_from_packed_kernel(
    Packed,
    ColCounts,
    R: tl.constexpr,
    C: tl.constexpr,
    W_WORDS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    w = tl.program_id(0)
    h = tl.program_id(1)

    b = tl.arange(0, 32).to(tl.uint32)
    col = w * 32 + tl.arange(0, 32)
    acc = tl.zeros([32], dtype=tl.int32)
    base_p = Packed + (h * W_WORDS + w) * R

    for r0 in range(0, R, BLOCK_R):
        r = r0 + tl.arange(0, BLOCK_R)
        words = tl.load(base_p + r, mask=(r < R), other=0).to(tl.uint32)
        if tl.max(words, axis=0) != 0:
            bits = ((words[:, None] >> b[None, :]) & 1).to(tl.int32)
            acc += tl.sum(bits, axis=0)

    tl.store(ColCounts + h * C + col, acc.to(tl.float32), mask=(col < C))


@triton.jit
def _suffix_sum_1d_kernel(
    InVec,
    OutVec,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    h = tl.program_id(0)
    j = tl.arange(0, BLOCK_C)
    jmask = j < C
    vals = tl.load(InVec + h * C + j, mask=jmask, other=0.0).to(tl.float64)
    total = tl.sum(vals, axis=0)
    excl_prefix = tl.cumsum(vals, axis=0) - vals
    suffix = total - excl_prefix
    tl.store(OutVec + h * C + j, suffix.to(tl.float32), mask=jmask)


@triton.jit
def _sparse_mt_x_kernel(
    Packed,
    X,
    Yt,
    R: tl.constexpr,
    C: tl.constexpr,
    W_WORDS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Bit-packed sparse transpose product Y_tilde = M^T X via 64-col 2xBF16 exact Tensor-Core tile."""
    w2 = tl.program_id(0)
    h = tl.program_id(1)

    w0 = w2 * 2
    b64 = tl.arange(0, 64)
    word_off = b64 // 32
    bit_shift = (b64 % 32).to(tl.uint32)
    col = w0 * 32 + b64
    k16 = tl.arange(0, 16)
    acc = tl.zeros([64, 16], dtype=tl.float32)

    base_p0 = Packed + (h * W_WORDS + w0) * R
    base_x = X + h * R * 2
    has_w1 = (w0 + 1) < W_WORDS

    for r0 in range(0, R, BLOCK_R):
        r = r0 + tl.arange(0, BLOCK_R)
        rmask = r < R
        wd0 = tl.load(base_p0 + r, mask=rmask, other=0).to(tl.uint32)
        wd1 = tl.load(base_p0 + R + r, mask=rmask & has_w1, other=0).to(tl.uint32)
        w_pair = tl.where(word_off[:, None] == 0, wd0[None, :], wd1[None, :])
        bits_t = ((w_pair >> bit_shift[:, None]) & 1).to(tl.bfloat16)

        x0 = tl.load(base_x + r * 2 + 0, mask=rmask, other=0.0)
        x1 = tl.load(base_x + r * 2 + 1, mask=rmask, other=0.0)
        x0_hi = x0.to(tl.bfloat16)
        x0_lo = (x0 - x0_hi.to(tl.float32)).to(tl.bfloat16)
        x1_hi = x1.to(tl.bfloat16)
        x1_lo = (x1 - x1_hi.to(tl.float32)).to(tl.bfloat16)
        rhs = tl.where(
            k16[None, :] == 0,
            x0_hi[:, None],
            tl.where(
                k16[None, :] == 1,
                x0_lo[:, None],
                tl.where(
                    k16[None, :] == 2,
                    x1_hi[:, None],
                    tl.where(k16[None, :] == 3, x1_lo[:, None], 0.0),
                ),
            ),
        ).to(tl.bfloat16)
        acc = tl.dot(bits_t, rhs, acc)

    c0 = tl.sum(tl.where((k16[None, :] == 0) | (k16[None, :] == 1), acc, 0.0), axis=1)
    c1 = tl.sum(tl.where((k16[None, :] == 2) | (k16[None, :] == 3), acc, 0.0), axis=1)
    cmask = col < C
    base_y = Yt + h * C * 2
    tl.store(base_y + col * 2 + 0, c0, mask=cmask)
    tl.store(base_y + col * 2 + 1, c1, mask=cmask)


@triton.jit
def _suffix_center_prefix_kernel(
    Yt,
    C_vec,
    SumX,
    Yhat,
    CtY,
    R: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Register 1D suffix integral + rank-1 centering correction + 1D prefix integral."""
    h = tl.program_id(0)
    j = tl.arange(0, BLOCK_C)
    jmask = j < C

    yt0 = tl.load(Yt + h * C * 2 + j * 2 + 0, mask=jmask, other=0.0).to(tl.float64)
    yt1 = tl.load(Yt + h * C * 2 + j * 2 + 1, mask=jmask, other=0.0).to(tl.float64)
    cj = tl.load(C_vec + h * C + j, mask=jmask, other=0.0).to(tl.float64)
    sx0 = tl.load(SumX + h * 2 + 0).to(tl.float64)
    sx1 = tl.load(SumX + h * 2 + 1).to(tl.float64)

    inv_m = 1.0 / float(R)
    tot0 = tl.sum(yt0, axis=0)
    tot1 = tl.sum(yt1, axis=0)
    ftx0 = tot0 - (tl.cumsum(yt0, axis=0) - yt0)
    ftx1 = tot1 - (tl.cumsum(yt1, axis=0) - yt1)

    y0 = tl.where(jmask, ftx0 - inv_m * cj * sx0, 0.0)
    y1 = tl.where(jmask, ftx1 - inv_m * cj * sx1, 0.0)

    cty0 = tl.sum(cj * y0, axis=0)
    cty1 = tl.sum(cj * y1, axis=0)
    tl.store(CtY + h * 2 + 0, cty0)
    tl.store(CtY + h * 2 + 1, cty1)

    yh0 = tl.cumsum(y0, axis=0)
    yh1 = tl.cumsum(y1, axis=0)
    tl.store(Yhat + h * C * 2 + j * 2 + 0, yh0.to(tl.float32), mask=jmask)
    tl.store(Yhat + h * C * 2 + j * 2 + 1, yh1.to(tl.float32), mask=jmask)


@triton.jit
def _sparse_m_yhat_kernel(
    Packed,
    Yhat,
    CtY,
    Z,
    R: tl.constexpr,
    C: tl.constexpr,
    W_WORDS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Bit-packed sparse forward product Z = M Y_hat - (1/L_B) 1 (c^T Y) via 64-col 2xBF16 tile."""
    r_blk = tl.program_id(0)
    h = tl.program_id(1)

    r = r_blk * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = r < R
    b64 = tl.arange(0, 64)
    word_off = b64 // 32
    bit_shift = (b64 % 32).to(tl.uint32)
    k16 = tl.arange(0, 16)
    acc = tl.zeros([BLOCK_R, 16], dtype=tl.float32)

    base_p = Packed + h * W_WORDS * R + r
    base_y = Yhat + h * C * 2

    for w0 in range(0, W_WORDS, 2):
        has_w1 = (w0 + 1) < W_WORDS
        wd0 = tl.load(base_p + w0 * R, mask=rmask, other=0).to(tl.uint32)
        wd1 = tl.load(base_p + (w0 + 1) * R, mask=rmask & has_w1, other=0).to(tl.uint32)
        w_pair = tl.where(word_off[None, :] == 0, wd0[:, None], wd1[:, None])
        bits = ((w_pair >> bit_shift[None, :]) & 1).to(tl.bfloat16)

        col = w0 * 32 + b64
        cmask = col < C
        y0 = tl.load(base_y + col * 2 + 0, mask=cmask, other=0.0)
        y1 = tl.load(base_y + col * 2 + 1, mask=cmask, other=0.0)
        y0_hi = y0.to(tl.bfloat16)
        y0_lo = (y0 - y0_hi.to(tl.float32)).to(tl.bfloat16)
        y1_hi = y1.to(tl.bfloat16)
        y1_lo = (y1 - y1_hi.to(tl.float32)).to(tl.bfloat16)
        rhs = tl.where(
            k16[None, :] == 0,
            y0_hi[:, None],
            tl.where(
                k16[None, :] == 1,
                y0_lo[:, None],
                tl.where(
                    k16[None, :] == 2,
                    y1_hi[:, None],
                    tl.where(k16[None, :] == 3, y1_lo[:, None], 0.0),
                ),
            ),
        ).to(tl.bfloat16)
        acc = tl.dot(bits, rhs, acc)

    inv_m = 1.0 / float(R)
    cty0 = tl.load(CtY + h * 2 + 0).to(tl.float32)
    cty1 = tl.load(CtY + h * 2 + 1).to(tl.float32)
    z0 = tl.sum(tl.where((k16[None, :] == 0) | (k16[None, :] == 1), acc, 0.0), axis=1) - inv_m * cty0
    z1 = tl.sum(tl.where((k16[None, :] == 2) | (k16[None, :] == 3), acc, 0.0), axis=1) - inv_m * cty1

    base_z = Z + h * R * 2
    tl.store(base_z + r * 2 + 0, z0, mask=rmask)
    tl.store(base_z + r * 2 + 1, z1, mask=rmask)


@triton.jit
def _thin_qr_2col_kernel(
    Z,
    X,
    SumX,
    R: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Single-CTA register thin QR factorization Z = Q R (Alg. 1 Line 8) + 1^T X."""
    h = tl.program_id(0)
    r = tl.arange(0, BLOCK_R)
    rmask = r < R

    z0 = tl.load(Z + h * R * 2 + r * 2 + 0, mask=rmask, other=0.0).to(tl.float64)
    z1 = tl.load(Z + h * R * 2 + r * 2 + 1, mask=rmask, other=0.0).to(tl.float64)

    n0 = libdevice.sqrt_rn(tl.maximum(tl.sum(z0 * z0, axis=0), 1e-30))
    q0 = tl.where(rmask, z0 / n0, 0.0)

    r01 = tl.sum(q0 * z1, axis=0)
    v1 = tl.where(rmask, z1 - r01 * q0, 0.0)
    r01_b = tl.sum(q0 * v1, axis=0)
    v1 = tl.where(rmask, v1 - r01_b * q0, 0.0)

    n1 = libdevice.sqrt_rn(tl.maximum(tl.sum(v1 * v1, axis=0), 1e-30))
    q1 = tl.where(rmask, v1 / n1, 0.0)

    tl.store(X + h * R * 2 + r * 2 + 0, q0.to(tl.float32), mask=rmask)
    tl.store(X + h * R * 2 + r * 2 + 1, q1.to(tl.float32), mask=rmask)
    tl.store(SumX + h * 2 + 0, tl.sum(q0, axis=0))
    tl.store(SumX + h * 2 + 1, tl.sum(q1, axis=0))


@triton.jit
def _rayleigh_ritz_2x2_kernel(
    X,
    Z,
    Anchor,
    OutCoords,
    R: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Closed-form 2x2 Rayleigh-Ritz step (Alg. 1 Lines 12-15) producing (sigma1*u1, sigma2*u2)."""
    h = tl.program_id(0)
    r = tl.arange(0, BLOCK_R)
    rmask = r < R

    x0 = tl.load(X + h * R * 2 + r * 2 + 0, mask=rmask, other=0.0).to(tl.float64)
    x1 = tl.load(X + h * R * 2 + r * 2 + 1, mask=rmask, other=0.0).to(tl.float64)
    z0 = tl.load(Z + h * R * 2 + r * 2 + 0, mask=rmask, other=0.0).to(tl.float64)
    z1 = tl.load(Z + h * R * 2 + r * 2 + 1, mask=rmask, other=0.0).to(tl.float64)
    a0 = tl.load(Anchor + h * R * 2 + r * 2 + 0, mask=rmask, other=0.0).to(tl.float64)
    a1 = tl.load(Anchor + h * R * 2 + r * 2 + 1, mask=rmask, other=0.0).to(tl.float64)

    b00 = tl.sum(x0 * z0, axis=0)
    b01 = 0.5 * (tl.sum(x0 * z1, axis=0) + tl.sum(x1 * z0, axis=0))
    b11 = tl.sum(x1 * z1, axis=0)

    mu = 0.5 * (b00 + b11)
    delta = 0.5 * (b00 - b11)
    rho = libdevice.sqrt_rn(delta * delta + b01 * b01)
    lam1 = tl.maximum(mu + rho, 0.0)
    lam2 = tl.maximum(mu - rho, 0.0)
    sig1 = libdevice.sqrt_rn(lam1)
    sig2 = libdevice.sqrt_rn(lam2)

    theta = 0.5 * libdevice.atan2(2.0 * b01, b00 - b11)
    c_th = libdevice.cos(theta)
    s_th = libdevice.sin(theta)

    u1 = c_th * x0 + s_th * x1
    u2 = -s_th * x0 + c_th * x1

    s1 = tl.where(tl.sum(u1 * a0, axis=0) >= 0.0, 1.0, -1.0)
    s2 = tl.where(tl.sum(u2 * a1, axis=0) >= 0.0, 1.0, -1.0)

    p1 = (s1 * sig1) * u1
    p2 = (s2 * sig2) * u2
    m1 = tl.sum(p1, axis=0) / float(R)
    m2 = tl.sum(p2, axis=0) / float(R)

    tl.store(OutCoords + h * R * 2 + r * 2 + 0, (p1 - m1).to(tl.float32), mask=rmask)
    tl.store(OutCoords + h * R * 2 + r * 2 + 1, (p2 - m2).to(tl.float32), mask=rmask)


@torch.inference_mode()
def pack_mask_bits(mask: torch.Tensor) -> torch.Tensor:
    """Pack boolean mask [H, R, C] into coalesced 32-col bitmaps [H, ceil(C/32), R] (int32)."""
    h, r, c = mask.shape
    w_words = triton.cdiv(c, 32)
    if mask.is_cuda:
        mask_c = mask.contiguous()
        packed = torch.empty((h, w_words, r), device=mask.device, dtype=torch.int32)
        block_r = 32
        _pack_mask_32_kernel[(triton.cdiv(r, block_r), w_words, h)](
            mask_c, packed, r, c, w_words, block_r, num_warps=4
        )
        return packed
    arr = np.packbits(mask.detach().cpu().numpy().astype(np.uint8), axis=2, bitorder="little")
    pad_bytes = (-arr.shape[2]) % 4
    if pad_bytes:
        arr = np.pad(arr, ((0, 0), (0, 0), (0, pad_bytes)))
    words_hrw = arr.view(np.int32)
    return torch.from_numpy(np.ascontiguousarray(words_hrw.transpose(0, 2, 1)))


def _mfcsi_cpu(mask: torch.Tensor, iterations: int = DEFAULT_ITERATIONS) -> torch.Tensor:
    """Bit-packed matrix-free centered subspace iteration on CPU (for numerical verification)."""
    h, r, c = mask.shape
    gen = torch.Generator(device="cpu").manual_seed(42)
    init_raw = torch.randn((h, r, 2), dtype=torch.float32, generator=gen)
    anchor = _thin_qr_2col_torch(init_raw)
    x = anchor.double()

    packed = pack_mask_bits(mask).numpy().view(np.uint32)  # [H, W_WORDS, R]
    w_words = packed.shape[1]
    inv_m = 1.0 / float(r)

    # Compute raw column counts M^T 1 via bit unpacking in 32-col chunks (never materializing F)
    col_counts = torch.zeros((h, c), dtype=torch.float64)
    shifts = np.arange(32, dtype=np.uint32)[None, None, :]
    for w in range(w_words):
        width = min(32, c - 32 * w)
        bits = ((packed[:, w, :, None] >> shifts[:, :, :width]) & 1).astype(np.float64)
        col_counts[:, 32 * w : 32 * w + width] = torch.from_numpy(bits.sum(axis=1))
    c_vec = col_counts.flip(1).cumsum(1).flip(1)

    def apply_operator(vec: torch.Tensor) -> torch.Tensor:
        vec_np = vec.numpy()
        yt = np.zeros((h, c, 2), dtype=np.float64)
        for w in range(w_words):
            words = packed[:, w, :]
            if not np.any(words):
                continue
            width = min(32, c - 32 * w)
            bits = ((words[:, :, None] >> shifts[:, :, :width]) & 1).astype(np.float64)
            yt[:, 32 * w : 32 * w + width, :] = np.einsum("hri,hrk->hik", bits, vec_np)
        yt_t = torch.from_numpy(yt)
        ftx = yt_t.flip(1).cumsum(1).flip(1)
        y = ftx - inv_m * c_vec[:, :, None] * vec.sum(dim=1, keepdim=True)
        yhat = y.cumsum(1).numpy()
        fy = np.zeros((h, r, 2), dtype=np.float64)
        for w in range(w_words):
            words = packed[:, w, :]
            if not np.any(words):
                continue
            width = min(32, c - 32 * w)
            bits = ((words[:, :, None] >> shifts[:, :, :width]) & 1).astype(np.float64)
            fy += np.einsum("hri,hik->hrk", bits, yhat[:, 32 * w : 32 * w + width, :])
        cty = (c_vec[:, :, None] * y).sum(dim=1, keepdim=True)
        return torch.from_numpy(fy) - inv_m * cty

    for _ in range(iterations):
        z = apply_operator(x)
        x = _thin_qr_2col_torch(z)

    z = apply_operator(x)
    b00 = (x[:, :, 0] * z[:, :, 0]).sum(dim=1)
    b01 = 0.5 * ((x[:, :, 0] * z[:, :, 1]).sum(dim=1) + (x[:, :, 1] * z[:, :, 0]).sum(dim=1))
    b11 = (x[:, :, 1] * z[:, :, 1]).sum(dim=1)
    lam1, lam2, c_th, s_th = _closed_form_2x2_eigh_torch(b00, b01, b11)
    u1 = c_th[:, None] * x[:, :, 0] + s_th[:, None] * x[:, :, 1]
    u2 = -s_th[:, None] * x[:, :, 0] + c_th[:, None] * x[:, :, 1]

    anc = anchor.double()
    s1 = torch.where((u1 * anc[:, :, 0]).sum(dim=1, keepdim=True) >= 0.0, 1.0, -1.0)
    s2 = torch.where((u2 * anc[:, :, 1]).sum(dim=1, keepdim=True) >= 0.0, 1.0, -1.0)
    p1 = u1 * (s1 * lam1.sqrt()[:, None])
    p2 = u2 * (s2 * lam2.sqrt()[:, None])
    coords = torch.stack((p1 - p1.mean(dim=1, keepdim=True), p2 - p2.mean(dim=1, keepdim=True)), dim=2)
    return coords.float()


@torch.inference_mode()
def mfcsi_scores(mask: torch.Tensor, iterations: int = DEFAULT_ITERATIONS) -> torch.Tensor:
    """Compute rank-2 centered singular coordinates (sigma_1 u_1, sigma_2 u_2) via Algorithm 1."""
    h, r, c = mask.shape
    if not mask.is_cuda or max(r, c) > 16384:
        return _mfcsi_cpu(mask.cpu(), iterations=iterations).to(mask.device)

    packed = pack_mask_bits(mask)
    w_words = packed.shape[1]
    w_pairs = triton.cdiv(w_words, 2)
    block_r_tile = 128 if r >= 128 else 64
    block_r_full = max(32, triton.next_power_of_2(r))
    block_c_full = max(32, triton.next_power_of_2(c))
    warps_r = 8 if block_r_full >= 1024 else 4
    warps_c = 8 if block_c_full >= 1024 else 4

    col_counts = torch.empty((h, c), device=mask.device, dtype=torch.float32)
    c_vec = torch.empty((h, c), device=mask.device, dtype=torch.float32)
    _col_counts_from_packed_kernel[(w_words, h)](
        packed, col_counts, r, c, w_words, 64, num_warps=4
    )
    _suffix_sum_1d_kernel[(h,)](col_counts, c_vec, c, block_c_full, num_warps=warps_c)

    gen = torch.Generator(device=mask.device).manual_seed(42)
    init_raw = torch.randn((h, r, 2), device=mask.device, dtype=torch.float32, generator=gen)
    anchor = torch.empty((h, r, 2), device=mask.device, dtype=torch.float32)
    sum_x = torch.empty((h, 2), device=mask.device, dtype=torch.float64)
    _thin_qr_2col_kernel[(h,)](init_raw, anchor, sum_x, r, block_r_full, num_warps=warps_r)

    x = anchor.clone()
    yt = torch.empty((h, c, 2), device=mask.device, dtype=torch.float32)
    yhat = torch.empty((h, c, 2), device=mask.device, dtype=torch.float32)
    cty = torch.empty((h, 2), device=mask.device, dtype=torch.float64)
    z = torch.empty((h, r, 2), device=mask.device, dtype=torch.float32)

    for _ in range(iterations):
        _sparse_mt_x_kernel[(w_pairs, h)](packed, x, yt, r, c, w_words, block_r_tile, num_warps=4)
        _suffix_center_prefix_kernel[(h,)](yt, c_vec, sum_x, yhat, cty, r, c, block_c_full, num_warps=warps_c)
        _sparse_m_yhat_kernel[(triton.cdiv(r, block_r_tile), h)](
            packed, yhat, cty, z, r, c, w_words, block_r_tile, num_warps=4
        )
        _thin_qr_2col_kernel[(h,)](z, x, sum_x, r, block_r_full, num_warps=warps_r)

    # Final operator application + closed-form 2x2 Rayleigh-Ritz (Alg. 1 Lines 11-15)
    _sparse_mt_x_kernel[(w_pairs, h)](packed, x, yt, r, c, w_words, block_r_tile, num_warps=4)
    _suffix_center_prefix_kernel[(h,)](yt, c_vec, sum_x, yhat, cty, r, c, block_c_full, num_warps=warps_c)
    _sparse_m_yhat_kernel[(triton.cdiv(r, block_r_tile), h)](
        packed, yhat, cty, z, r, c, w_words, block_r_tile, num_warps=4
    )
    coords = torch.empty((h, r, 2), device=mask.device, dtype=torch.float32)
    _rayleigh_ritz_2x2_kernel[(h,)](x, z, anchor, coords, r, block_r_full, num_warps=warps_r)
    return coords


# ---------------------------------------------------------------------------
# 2D Polar Angle & Capacity-Balanced Closed-Form Principal-Axis Bucketing
# ---------------------------------------------------------------------------
@torch.inference_mode()
def polar_angle_order(points: torch.Tensor) -> torch.Tensor:
    """Polar angular order atan2(u2, u1) (Eq. 4)."""
    x = points[:, :, 0] - points[:, :, 0].mean(dim=1, keepdim=True)
    y = points[:, :, 1] - points[:, :, 1].mean(dim=1, keepdim=True)
    return torch.atan2(y, x).argsort(dim=1, stable=True)


@functools.lru_cache(maxsize=16)
def tree_layout(rows: int, device: str):
    """Shape-only wave bisection tree constants (no mask or embedding data is cached)."""
    caps = [min(WAVE, rows - j) for j in range(0, rows, WAVE)]
    nodes = [(0, caps)]
    levels = []
    while any(len(c) > 1 for _, c in nodes):
        active = [(s, c) for s, c in nodes if len(c) > 1]
        length = [sum(c) for _, c in active]
        width = max(length)
        index = np.array([s + np.arange(width) for s, _ in active])
        valid = np.arange(width)[None] < np.array(length)[:, None]
        selected = np.flatnonzero(valid.ravel())
        target = index.ravel()[selected]
        levels.append(
            dict(
                index=torch.as_tensor(index.clip(0, rows - 1), device=device),
                valid=torch.as_tensor(valid, device=device),
                selected=torch.as_tensor(selected, device=device),
                target=torch.as_tensor(target, device=device),
                length=torch.as_tensor(length, device=device, dtype=torch.float32),
                width=width,
                segments=len(active),
            )
        )
        next_nodes = []
        for start, c in nodes:
            if len(c) == 1:
                continue
            middle = len(c) // 2
            cut = sum(c[:middle])
            next_nodes.extend([(start, c[:middle]), (start + cut, c[middle:])])
        nodes = next_nodes
    return levels


def _closed_form_2d_principal_axis(centered: torch.Tensor) -> torch.Tensor:
    """Closed-form principal eigenvector of batched 2x2 covariance C^T C (zero cuSOLVER sync)."""
    cx = centered[..., 0]
    cy = centered[..., 1]
    cxx = (cx * cx).sum(dim=2)
    cxy = (cx * cy).sum(dim=2)
    cyy = (cy * cy).sum(dim=2)
    theta = 0.5 * torch.atan2(2.0 * cxy, cxx - cyy)
    axis = torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1)
    dom = torch.where(axis[..., 0].abs() >= axis[..., 1].abs(), axis[..., 0], axis[..., 1])
    sign = torch.where(dom < 0.0, -torch.ones_like(dom), torch.ones_like(dom))
    return axis * sign.unsqueeze(-1)


@torch.inference_mode()
def rib(points: torch.Tensor, initial: torch.Tensor | None = None) -> torch.Tensor:
    """Capacity-balanced recursive inertial bisection using closed-form 2x2 covariance axes."""
    h, r, d = points.shape
    if d != 2:
        raise ValueError(f"Expected 2D spectral coordinates, got d={d}")
    pts = points.float()
    order = (
        torch.arange(r, device=points.device, dtype=torch.int64)[None].expand(h, -1).contiguous()
        if initial is None
        else initial.contiguous().clone()
    )
    for layout in tree_layout(r, str(points.device)):
        local = order[:, layout["index"]]
        x = pts.gather(1, local.flatten(1)[:, :, None].expand(-1, -1, 2)).reshape(
            h, layout["segments"], layout["width"], 2
        )
        valid = layout["valid"][None, :, :, None]
        mean = (x * valid).sum(dim=2) / layout["length"][None, :, None]
        centered = (x - mean[:, :, None, :]) * valid
        axis = _closed_form_2d_principal_axis(centered)
        key = (centered * axis[:, :, None, :]).sum(dim=3).masked_fill(~layout["valid"][None], torch.inf)
        local = local.gather(2, key.argsort(dim=2, stable=True))
        chosen = local.flatten(1).index_select(1, layout["selected"])
        order = order.scatter(1, layout["target"][None].expand(h, -1), chosen)
    return order


@torch.inference_mode()
def tree_order(points: torch.Tensor) -> torch.Tensor:
    """Capacity-balanced 2D wave bucketing with polar angular intra-wave tie ordering."""
    angular = polar_angle_order(points)
    order = rib(points, angular)
    angle_rank = angular.argsort(dim=1, stable=True)
    h, r = order.shape
    end = (r // WAVE) * WAVE
    if end > 0:
        groups = order[:, :end].reshape(h, -1, WAVE)
        within = angle_rank.gather(1, groups.flatten(1)).reshape_as(groups).argsort(dim=2, stable=True)
        prefix = groups.gather(2, within).flatten(1)
    else:
        prefix = order[:, :0]
    tail = order[:, end:]
    if tail.shape[1] > 0:
        tail = tail.gather(1, angle_rank.gather(1, tail).argsort(dim=1, stable=True))
    return torch.cat([prefix, tail], dim=1).contiguous()


@torch.inference_mode()
def stage1(mask: torch.Tensor, iterations: int = DEFAULT_ITERATIONS) -> torch.Tensor:
    """WaveAlign Stage 1: Matrix-Free Centered Subspace Iteration + 2D wave bucketing."""
    return tree_order(mfcsi_scores(mask, iterations=iterations))


@triton.jit
def _row_nnz_bool_kernel(
    Mask,
    OutNnz,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row_id = tl.program_id(0)
    acc = tl.zeros([BLOCK_C], dtype=tl.int32)
    base = Mask + row_id * C
    for c0 in range(0, C, BLOCK_C):
        col = c0 + tl.arange(0, BLOCK_C)
        m = tl.load(base + col, mask=(col < C), other=0).to(tl.int32)
        acc += (m != 0).to(tl.int32)
    tl.store(OutNnz + row_id, tl.sum(acc, axis=0))


@torch.inference_mode()
def stage2(first: torch.Tensor, mask: torch.Tensor, wave_size: int = WAVE) -> torch.Tensor:
    """WaveAlign Stage 2: Intra-wave descending row-NNZ alignment."""
    if mask.is_cuda and mask.is_contiguous():
        h, r, c = mask.shape
        nnz = torch.empty((h, r), device=mask.device, dtype=torch.int32)
        _row_nnz_bool_kernel[(h * r,)](mask, nnz, c, 1024, num_warps=4)
    else:
        nnz = mask.sum(dim=2)
    return _within_wave_nnz_desc(first, nnz, wave_size, stable=True)


def _self_test():
    """Numerical precision verification against FP64 centered SVD & FP64 eigh + bijection check."""
    rng = np.random.default_rng(20261207)
    # Synthesize structured low-rank + block-diagonal mask so top-2 singular gap is well-separated
    h, r, c = 3, 280, 280
    u_true = rng.standard_normal((h, r, 2))
    v_true = rng.standard_normal((h, 2, c))
    logits = u_true @ v_true
    mask_np = logits > np.quantile(logits, 0.72, axis=(1, 2), keepdims=True)
    idx = np.arange(min(r, c))
    mask_np[:, idx, idx] = True
    mask_cpu = torch.from_numpy(mask_np)

    # 1. Compare matrix-free MFCSI coordinates against exact FP64 centered SVD
    coords_cpu = mfcsi_scores(mask_cpu, iterations=15).double()
    f_mat = mask_cpu.double().flip(2).cumsum(2).flip(2)
    f_centered = f_mat - f_mat.mean(dim=1, keepdim=True)
    u_svd, s_svd, _ = torch.linalg.svd(f_centered, full_matrices=False)
    ref_coords = u_svd[:, :, :2] * s_svd[:, None, :2]
    # Align column signs to coords_cpu for direct comparison
    signs = torch.where((ref_coords * coords_cpu).sum(dim=1, keepdim=True) >= 0.0, 1.0, -1.0)
    ref_coords = ref_coords * signs
    rel_svd_err = float((coords_cpu - ref_coords).norm() / ref_coords.norm())
    assert rel_svd_err < 1e-3, f"MFCSI vs FP64 centered SVD relative error too high: {rel_svd_err:.3e}"

    # 2. Compare closed-form 2x2 covariance principal axis against FP64 torch.linalg.eigh
    pts32 = torch.from_numpy(rng.standard_normal((8, 21, 132, 2)).astype(np.float32))
    pts32 = pts32 - pts32.mean(dim=2, keepdim=True)
    axis_fast = _closed_form_2d_principal_axis(pts32).double()
    val64 = pts32.double().reshape(-1, 132, 2)
    _, vecs64 = torch.linalg.eigh(torch.bmm(val64.transpose(1, 2), val64))
    axis64 = vecs64[:, :, -1].reshape(8, 21, 2)
    dom64 = torch.where(axis64[..., 0].abs() >= axis64[..., 1].abs(), axis64[..., 0], axis64[..., 1])
    axis64 = axis64 * torch.where(dom64 < 0.0, -torch.ones_like(dom64), torch.ones_like(dom64)).unsqueeze(-1)
    max_axis_err = float((axis_fast - axis64).abs().max().item())
    assert max_axis_err < 1e-5, f"Closed-form 2x2 axis error too high: {max_axis_err:.3e}"

    # 3. Bijection checks on CPU (and GPU if available)
    ident = torch.arange(r, dtype=torch.int64)[None].expand(h, -1)
    for name, fn in (
        ("stage1_only", lambda m: stage1(m)),
        ("stage2_only", lambda m: stage2(torch.arange(r, device=m.device)[None].expand(h, -1).contiguous(), m)),
        ("wavealign", lambda m: stage2(stage1(m), m)),
    ):
        t0 = time.perf_counter()
        order = fn(mask_cpu)
        dt = (time.perf_counter() - t0) * 1000.0
        assert order.shape == (h, r) and order.dtype == torch.int64
        assert torch.equal(order.sort(dim=1).values, ident), f"CPU bijection failed for {name}"
        print(f"CPU self-test OK: {name:<12} ({dt:.2f} ms)")

    print(f"Precision check OK: MFCSI vs FP64 SVD rel_err={rel_svd_err:.3e}, 2x2 axis max_err={max_axis_err:.3e}")

    if torch.cuda.is_available():
        mask_gpu = mask_cpu.cuda()
        coords_gpu = mfcsi_scores(mask_gpu, iterations=15).cpu().double()
        signs_g = torch.where((ref_coords * coords_gpu).sum(dim=1, keepdim=True) >= 0.0, 1.0, -1.0)
        gpu_svd_err = float((coords_gpu - ref_coords * signs_g).norm() / ref_coords.norm())
        assert gpu_svd_err < 1e-3, f"GPU MFCSI vs FP64 SVD error too high: {gpu_svd_err:.3e}"
        order_gpu = stage2(stage1(mask_gpu), mask_gpu).cpu()
        assert torch.equal(order_gpu.sort(dim=1).values, ident), "GPU bijection failed"
        print(f"GPU self-test OK: MFCSI vs FP64 SVD rel_err={gpu_svd_err:.3e}")


if __name__ == "__main__":
    _self_test()
