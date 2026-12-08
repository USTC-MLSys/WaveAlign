# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bit-packed matrix-free centered rank-2 subspace iteration (MFCSI) and 2D RIB.

Implements WaveAlign Stage 1 (bit-packed matrix-free centered subspace iteration
with register 1D prefix/suffix integrals, rank-1 column-mean centering
corrections, register 2-column thin QR, closed-form 2x2 Rayleigh-Ritz singular
coordinates, and closed-form 2x2 covariance principal-axis recursive inertial
bisection) and Stage 2 (intra-wave descending row-NNZ alignment).

Only shape-only wave-tree constants are cached across calls; mask bitmaps, row
counts, singular coordinates, and permutations are computed fresh per call.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

WAVE_SIZE = 132
SVD_ITERATIONS = 15
SVD_SEED = 42


def _check_mask(mask: torch.Tensor) -> None:
    if mask.ndim != 3 or mask.dtype != torch.bool:
        raise ValueError("mask must be bool [heads, Q blocks, KV blocks]")
    if min(mask.shape) <= 0 or not mask.is_contiguous():
        raise ValueError("mask dimensions must be nonzero and storage contiguous")


@triton.jit
def _row_nnz_kernel(
    mask_ptr, nnz_ptr, columns: tl.constexpr, block: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    hit = tl.load(mask_ptr + row * columns + col, col < columns, other=0).to(tl.int32)
    count = tl.sum(hit, 0)
    tl.store(nnz_ptr + row, count.to(tl.int64))


@triton.jit
def _pack_mask_32_kernel(
    Mask,
    Packed,
    R: tl.constexpr,
    C: tl.constexpr,
    W_WORDS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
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


def _thin_qr_2col_torch(value: torch.Tensor) -> torch.Tensor:
    v0 = value[:, :, 0].double()
    v1 = value[:, :, 1].double()
    q0 = v0 / v0.norm(dim=1, keepdim=True).clamp(min=1e-15)
    v1 = v1 - (q0 * v1).sum(dim=1, keepdim=True) * q0
    v1 = v1 - (q0 * v1).sum(dim=1, keepdim=True) * q0
    q1 = v1 / v1.norm(dim=1, keepdim=True).clamp(min=1e-15)
    return torch.stack((q0, q1), dim=2).to(dtype=value.dtype)


def _row_nnz(mask: torch.Tensor) -> torch.Tensor:
    _check_mask(mask)
    if not mask.is_cuda:
        return mask.sum(2)
    heads, rows, columns = mask.shape
    nnz = torch.empty((heads, rows), device=mask.device, dtype=torch.int64)
    _row_nnz_kernel[(heads * rows,)](
        mask, nnz, columns, triton.next_power_of_2(columns), num_warps=4
    )
    return nnz


def _pack_mask_bits(mask: torch.Tensor) -> torch.Tensor:
    h, r, c = mask.shape
    w_words = triton.cdiv(c, 32)
    if mask.is_cuda:
        packed = torch.empty((h, w_words, r), device=mask.device, dtype=torch.int32)
        block_r = 32
        _pack_mask_32_kernel[(triton.cdiv(r, block_r), w_words, h)](
            mask, packed, r, c, w_words, block_r, num_warps=4
        )
        return packed
    arr = np.packbits(mask.detach().cpu().numpy().astype(np.uint8), axis=2, bitorder="little")
    pad_bytes = (-arr.shape[2]) % 4
    if pad_bytes:
        arr = np.pad(arr, ((0, 0), (0, 0), (0, pad_bytes)))
    words_hrw = arr.view(np.int32)
    return torch.from_numpy(np.ascontiguousarray(words_hrw.transpose(0, 2, 1)))


def _mfcsi_cpu(mask: torch.Tensor, iterations: int = SVD_ITERATIONS) -> torch.Tensor:
    h, r, c = mask.shape
    gen = torch.Generator(device="cpu").manual_seed(SVD_SEED)
    init_raw = torch.randn((h, r, 2), dtype=torch.float32, generator=gen)
    anchor = _thin_qr_2col_torch(init_raw)
    x = anchor.double()

    packed = _pack_mask_bits(mask).numpy().view(np.uint32)
    w_words = packed.shape[1]
    inv_m = 1.0 / float(r)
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
    mu = 0.5 * (b00 + b11)
    delta = 0.5 * (b00 - b11)
    rho = torch.hypot(delta, b01)
    lam1 = (mu + rho).clamp(min=0.0)
    lam2 = (mu - rho).clamp(min=0.0)
    theta = 0.5 * torch.atan2(2.0 * b01, b00 - b11)
    c_th, s_th = torch.cos(theta), torch.sin(theta)
    u1 = c_th[:, None] * x[:, :, 0] + s_th[:, None] * x[:, :, 1]
    u2 = -s_th[:, None] * x[:, :, 0] + c_th[:, None] * x[:, :, 1]
    anc = anchor.double()
    s1 = torch.where((u1 * anc[:, :, 0]).sum(dim=1, keepdim=True) >= 0.0, 1.0, -1.0)
    s2 = torch.where((u2 * anc[:, :, 1]).sum(dim=1, keepdim=True) >= 0.0, 1.0, -1.0)
    p1 = u1 * (s1 * lam1.sqrt()[:, None])
    p2 = u2 * (s2 * lam2.sqrt()[:, None])
    return torch.stack((p1 - p1.mean(dim=1, keepdim=True), p2 - p2.mean(dim=1, keepdim=True)), dim=2).float()


def _mfcsi_scores(mask: torch.Tensor, iterations: int = SVD_ITERATIONS) -> torch.Tensor:
    _check_mask(mask)
    h, r, c = mask.shape
    if not mask.is_cuda or max(r, c) > 16384:
        return _mfcsi_cpu(mask.cpu(), iterations=iterations).to(mask.device)

    packed = _pack_mask_bits(mask)
    w_words = packed.shape[1]
    w_pairs = triton.cdiv(w_words, 2)
    block_r_tile = 128 if r >= 128 else 64
    block_r_full = max(32, triton.next_power_of_2(r))
    block_c_full = max(32, triton.next_power_of_2(c))
    warps_r = 8 if block_r_full >= 1024 else 4
    warps_c = 8 if block_c_full >= 1024 else 4

    col_counts = torch.empty((h, c), device=mask.device, dtype=torch.float32)
    c_vec = torch.empty((h, c), device=mask.device, dtype=torch.float32)
    _col_counts_from_packed_kernel[(w_words, h)](packed, col_counts, r, c, w_words, 64, num_warps=4)
    _suffix_sum_1d_kernel[(h,)](col_counts, c_vec, c, block_c_full, num_warps=warps_c)

    gen = torch.Generator(device=mask.device).manual_seed(SVD_SEED)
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

    _sparse_mt_x_kernel[(w_pairs, h)](packed, x, yt, r, c, w_words, block_r_tile, num_warps=4)
    _suffix_center_prefix_kernel[(h,)](yt, c_vec, sum_x, yhat, cty, r, c, block_c_full, num_warps=warps_c)
    _sparse_m_yhat_kernel[(triton.cdiv(r, block_r_tile), h)](
        packed, yhat, cty, z, r, c, w_words, block_r_tile, num_warps=4
    )
    coords = torch.empty((h, r, 2), device=mask.device, dtype=torch.float32)
    _rayleigh_ritz_2x2_kernel[(h,)](x, z, anchor, coords, r, block_r_full, num_warps=warps_r)
    return coords


def head_capacities(rows: int, head: int, wave_size: int = WAVE_SIZE) -> tuple[int, ...]:
    """Intersect one head with the nominal flattened launch buckets."""
    if rows <= 0 or head < 0 or wave_size <= 0:
        raise ValueError("rows/wave_size must be positive and head nonnegative")
    offset = head * rows % wave_size
    first = min(rows, wave_size - offset)
    left = rows - first
    return (first,) + (wave_size,) * (left // wave_size) + ((left % wave_size,) if left % wave_size else ())


class _Level(NamedTuple):
    head: torch.Tensor
    index: torch.Tensor
    valid: torch.Tensor
    selected: torch.Tensor
    target: torch.Tensor
    length: torch.Tensor


@lru_cache(maxsize=16)
def _layouts(heads: int, rows: int, device: str, wave_size: int) -> tuple[_Level, ...]:
    nodes = [(head, 0, head_capacities(rows, head, wave_size)) for head in range(heads)]
    levels = []
    while any(len(capacities) > 1 for _, _, capacities in nodes):
        active = [(head, start, capacities) for head, start, capacities in nodes if len(capacities) > 1]
        lengths = np.array([sum(capacities) for _, _, capacities in active])
        width = int(lengths.max())
        head = np.array([head for head, _, _ in active], dtype=np.int64)
        index = np.array([start + np.arange(width) for _, start, _ in active])
        valid = np.arange(width)[None] < lengths[:, None]
        selected = np.flatnonzero(valid.ravel())
        target = (head[:, None] * rows + index).ravel()[selected]
        levels.append(
            _Level(
                torch.as_tensor(head, device=device),
                torch.as_tensor(index.clip(0, rows - 1), device=device),
                torch.as_tensor(valid, device=device),
                torch.as_tensor(selected, device=device),
                torch.as_tensor(target, device=device),
                torch.as_tensor(lengths, device=device),
            )
        )
        next_nodes = []
        for head, start, capacities in nodes:
            if len(capacities) == 1:
                continue
            middle = len(capacities) // 2
            cut = sum(capacities[:middle])
            next_nodes.extend([(head, start, capacities[:middle]), (head, start + cut, capacities[middle:])])
        nodes = next_nodes
    return tuple(levels)


def _closed_form_2d_axis(centered: torch.Tensor) -> torch.Tensor:
    cx = centered[:, :, 0]
    cy = centered[:, :, 1]
    cxx = (cx * cx).sum(dim=1)
    cxy = (cx * cy).sum(dim=1)
    cyy = (cy * cy).sum(dim=1)
    theta = 0.5 * torch.atan2(2.0 * cxy, cxx - cyy)
    axis = torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1)
    dom = torch.where(axis[:, 0].abs() >= axis[:, 1].abs(), axis[:, 0], axis[:, 1])
    sign = torch.where(dom < 0.0, -torch.ones_like(dom), torch.ones_like(dom))
    return axis * sign.unsqueeze(-1)


def _rib_order(points: torch.Tensor, wave_size: int = WAVE_SIZE) -> torch.Tensor:
    heads, rows, _ = points.shape
    order = torch.arange(rows, device=points.device)[None].expand(heads, -1).contiguous().clone()
    for layout in _layouts(heads, rows, str(points.device), wave_size):
        local = order[layout.head[:, None], layout.index]
        x = points[layout.head[:, None], local].float()
        valid = layout.valid[:, :, None]
        mean = (x * valid).sum(1) / layout.length[:, None].float()
        centered = (x - mean[:, None, :]) * valid
        axis = _closed_form_2d_axis(centered)
        key = (centered * axis[:, None, :]).sum(2).masked_fill(~layout.valid, torch.inf)
        local = local.gather(1, key.argsort(dim=1, stable=True))
        chosen = local.flatten().index_select(0, layout.selected)
        order = order.flatten().scatter(0, layout.target, chosen).reshape(heads, rows)
    return order


@torch.inference_mode()
def stage2_head_aligned(order: torch.Tensor, nnz: torch.Tensor, wave_size: int = WAVE_SIZE) -> torch.Tensor:
    """Stable descending-NNZ order within the head intersections used by RIB."""
    if order.ndim != 2 or order.shape != nnz.shape or order.device != nnz.device:
        raise ValueError("order and nnz must have matching [heads, rows] shape/device")
    heads, rows = order.shape
    if min(heads, rows, wave_size) <= 0 or order.dtype != torch.int64:
        raise ValueError("positive dimensions/wave_size and int64 order are required")
    offsets = torch.arange(heads, device=order.device) * rows % wave_size
    width = ((rows + 2 * wave_size - 2) // wave_size) * wave_size
    slots = offsets[:, None] + torch.arange(rows, device=order.device)[None]
    padded_order = torch.full((heads, width), -1, dtype=order.dtype, device=order.device)
    scores = torch.full((heads, width), -1, dtype=nnz.dtype, device=nnz.device)
    padded_order.scatter_(1, slots, order)
    scores.scatter_(1, slots, nnz.gather(1, order))
    ranking = scores.reshape(heads, -1, wave_size).argsort(dim=2, descending=True, stable=True)
    emitted = padded_order.reshape(heads, -1, wave_size).gather(2, ranking)
    return emitted[emitted >= 0].reshape(heads, rows).contiguous()


@torch.inference_mode()
def stage1(mask: torch.Tensor, wave_size: int = WAVE_SIZE) -> tuple[torch.Tensor, torch.Tensor]:
    """Return MFCSI + closed-form 2D RIB order and row NNZ counts before Stage 2."""
    nnz = _row_nnz(mask)
    if min(mask.shape[1:]) < 2:
        order = torch.arange(mask.shape[1], device=mask.device)[None].expand(mask.shape[0], -1).contiguous()
        return order, nnz
    return _rib_order(_mfcsi_scores(mask), wave_size=wave_size), nnz


@torch.inference_mode()
def reorder(mask: torch.Tensor, *, stage2_only: bool = False, wave_size: int = WAVE_SIZE) -> torch.Tensor:
    """Return one fresh [heads, rows] permutation for the block-sparse attention path."""
    if stage2_only:
        nnz = _row_nnz(mask)
        order = torch.arange(mask.shape[1], device=mask.device)[None].expand(mask.shape[0], -1).contiguous()
    else:
        order, nnz = stage1(mask, wave_size=wave_size)
    return stage2_head_aligned(order, nnz, wave_size=wave_size)
