#!/usr/bin/env python3
"""Reproduce Fig. 14 live on H100 (§IV-E frozen cost-sensitive decision tree + online GPU Adaptive guard):

1. By default (matching Paper §IV-E "We freeze the retained feasible tree with the lowest regret for online use"),
   load the frozen §IV-E policy tree (`ae/vendor/e2e_runtime/profiles/fig14_wan21_xattention.json`) without running
   offline tree training.
2. When `--retrain-tree` is explicitly requested, capture 5 independent native Wan2.1-T2V-14B calibration
   trajectories (`seed=2026101001`, denoising `step=12`, transformer `layer=18`), profile paired Original vs.
   Forced WaveAlign latencies, and freeze the feasible tree with the lowest weighted latency regret
   (`--save-tree-profile` updates the profile JSON).
3. Execute live Online Adaptive WaveAlign (live GPU Triton feature extraction + frozen tree traversal + Skip/Reorder)
   across all 15 held-out Fig. 14 display cases using 5-sample interleaved paired timing and 40-head bitwise checks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys
import tempfile
import time

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn.functional as F

    _HAS_TORCH = True
except ModuleNotFoundError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False


def _inference_mode():
    if _HAS_TORCH:
        return torch.inference_mode()
    return lambda fn: fn


AE_DIR = Path(__file__).resolve().parent
for p in (AE_DIR, AE_DIR / "table2_anchor", AE_DIR / "vendor/e2e_runtime"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from adaptive_guard import (
    FEATURE_NAMES,
    clear_gpu_caches,
    compute_features_cpu,
    compute_features_gpu,
    fit_cost_sensitive_tree,
    predict_tree,
)

# Independent offline calibration trajectory
CALIBRATION_PROMPT = (
    "A locked-off wide shot of a quiet lakeside cabin at dawn. "
    "The cabin, trees, and mountains stay still; faint mist moves slowly over calm water. "
    "Natural realistic lighting."
)
CALIBRATION_SEED = 2026101001
CALIBRATION_STEP = 12
CALIBRATION_LAYER = 18

EVALUATION_SEED = 42
EVALUATION_STEP = 16
EVALUATION_LAYER = 24

# Native Wan2.1-T2V-14B geometries for the 5 sequence lengths:
# tokens = ((frames - 1) // 4 + 1) * (height // 16) * (width // 16)
NATIVE_LENGTH_GEOMETRIES = {
    24576: dict(height=512, width=768, frames=61),      # 16 * 32 * 48 = 24,576
    49152: dict(height=512, width=768, frames=125),     # 32 * 32 * 48 = 49,152
    98304: dict(height=512, width=768, frames=253),     # 64 * 32 * 48 = 98,304
    196608: dict(height=768, width=1024, frames=253),   # 64 * 48 * 64 = 196,608
    363600: dict(height=720, width=1280, frames=401),   # 101 * 45 * 80 = 363,600
}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _mask_sha256(mask: torch.Tensor) -> str:
    arr = np.packbits(mask.detach().cpu().numpy().astype(np.uint8), bitorder="little")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _qkv_hashes(point_dir: Path) -> list[str]:
    meta = json.loads((point_dir / "metadata.json").read_text())
    out = []
    for k in ("q", "k", "v"):
        info = meta.get("tensors", {}).get(k, {})
        sha = info.get("decoded_sha256") or info.get("sha256") or _file_sha256(point_dir / f"{k}.bf16zs")
        out.append(str(sha))
    return out


def _stop_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def ensure_native_trajectory_capture(
    length: int,
    captures_root: Path,
    capture_source: Path,
    wan_python: Path,
    model_dir: Path,
    fa4_overlay: Path,
    cutlass_pkg: Path,
    *,
    prompt: str,
    seed: int,
    step: int,
    layer: int,
    reuse_f401_dir: Path | None = None,
) -> Path:
    if reuse_f401_dir is not None and length == 363600:
        assert (reuse_f401_dir / "metadata.json").is_file(), f"Missing F401 capture at {reuse_f401_dir}"
        return reuse_f401_dir

    geom = NATIVE_LENGTH_GEOMETRIES[length]
    target = captures_root / f"L{length}"
    point_name = f"step{step:02d}_layer{layer:02d}_positive"
    point_dir = target / point_name
    if (point_dir / "metadata.json").is_file() and (point_dir / "online_output_probe.pt").is_file():
        meta = json.loads((point_dir / "metadata.json").read_text())
        assert meta["logical_length"] == length and meta["status"] == "captured"
        assert int(meta["denoise_step"]) == step and int(meta["layer"]) == layer
        return point_dir

    captures_root.mkdir(parents=True, exist_ok=True)
    settings = json.loads((AE_DIR / "evidence/fig11-f401-capture-settings.json").read_text())
    config = dict(
        settings,
        prompt=prompt,
        seed=int(seed),
        frames=geom["frames"],
        height=geom["height"],
        width=geom["width"],
        logical_length=length,
        model=str(model_dir),
        capture_steps=[int(step)],
        capture_layers=[int(layer)],
        capture_cfg_branches=["positive"],
        expected_points=1,
        output_probe_queries=8,
        reserve_bytes=2 * 1024**3,
    )
    attempt = Path(tempfile.mkdtemp(dir=captures_root, prefix=f".L{length}-s{seed}-"))
    (attempt / "contract.json").write_text(json.dumps(config, indent=2) + "\n")
    env = os.environ.copy()
    env.update(
        WAN_CAPTURE_DIR=str(attempt),
        VLLM_OMNI_SKIP_DUMMY_RUN="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_MODE="no_reorder",
        SPARSE_MODE="xattn",
        PYTHONPATH=os.pathsep.join([str(capture_source), str(fa4_overlay), str(cutlass_pkg)]),
    )
    cmd = [
        str(wan_python),
        str(capture_source / "text_to_video.py"),
        "--model",
        str(model_dir),
        "--prompt",
        prompt,
        "--seed",
        str(seed),
        "--height",
        str(geom["height"]),
        "--width",
        str(geom["width"]),
        "--num-frames",
        str(geom["frames"]),
        "--num-inference-steps",
        str(config["denoise_steps"]),
        "--guidance-scale",
        str(config["guidance_scale"]),
        "--guidance-scale-high",
        str(config["guidance_scale_high"]),
        "--flow-shift",
        str(config["flow_shift"]),
        "--enable-layerwise-offload",
        "--enforce-eager",
        "--output",
        str(attempt / "video.mp4"),
    ]
    print(f"[FIG14_CAPTURE] Native Wan2.1 L={length} seed={seed} step={step} layer={layer} -> {attempt / 'generation.log'}", flush=True)
    with (attempt / "generation.log").open("x") as log:
        proc = subprocess.Popen(
            cmd, cwd=str(capture_source), env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            while not (attempt / "capture_progress.json").exists():
                if proc.poll() is not None:
                    raise RuntimeError(f"Native capture L={length} seed={seed} exited {proc.returncode}")
                time.sleep(2)
        finally:
            _stop_proc(proc)
    prog = json.loads((attempt / "capture_progress.json").read_text())
    assert prog["points"] == [[int(step), int(layer), "positive"]] and prog["completed"] == 1
    attempt.rename(target)
    return point_dir


@_inference_mode()
def build_cdf_cache(q_bhld: torch.Tensor, k_bhld: torch.Tensor, length: int, stride: int, norm: float):
    from selectors_lib import get_xattn_estimator

    est = get_xattn_estimator()
    padded = math.ceil(length / 4096) * 4096
    qq = F.pad(q_bhld, (0, 0, 0, padded - length)) if padded != length else q_bhld
    kk = F.pad(k_bhld, (0, 0, 0, padded - length)) if padded != length else k_bhld
    chunk_size = 2048 if stride == 4 else 4096
    scores, _ = est(
        qq.contiguous(),
        kk.contiguous(),
        block_size=128,
        stride=stride,
        threshold=0.7,
        norm=norm,
        softmax=True,
        select_mode="inverse",
        use_triton=True,
        causal=False,
        chunk_size=chunk_size,
        kdb=1,
    )
    rows = math.ceil(length / 128)
    values = scores[0, :, :rows, :rows].to(torch.float32)
    total = values.sum(-1, keepdim=True)
    sorted_vals, col_order = torch.sort(values, dim=-1, descending=True)
    exclusive = torch.cat([torch.zeros_like(sorted_vals[:, :, :1]), sorted_vals[:, :, :-1]], dim=-1).cumsum(-1)
    del scores, values, sorted_vals
    return exclusive, total, col_order, rows


@_inference_mode()
def mask_for_target_density(cdf_cache, target_density: float) -> tuple[torch.Tensor, float]:
    exclusive, total, col_order, rows = cdf_cache
    diag = torch.arange(rows, device=exclusive.device)

    def at_thr(thr: float) -> torch.Tensor:
        flags = exclusive < total * thr
        m = torch.zeros(flags.shape, device=exclusive.device, dtype=torch.bool).scatter_(2, col_order, flags)
        m[:, :, 0] = True
        m[:, diag, diag] = True
        return m.contiguous()

    lo, hi = 0.0, 1.0
    best_thr, best_err = 0.5, float("inf")
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        m = at_thr(mid)
        d = float(m.sum().item() / m.numel())
        err = abs(d - target_density)
        if err < best_err:
            best_err, best_thr = err, mid
        if d < target_density:
            lo = mid
        else:
            hi = mid
        del m
    return at_thr(best_thr), best_thr


@_inference_mode()
def build_sliding_window_mask(heads: int, rows: int, target_density: float, device: str = "cuda") -> torch.Tensor:
    """Banded sliding-window sparse mask representing naturally wave-localized spatiotemporal attention.

    Models local spatiotemporal sliding-window patterns where adjacent query rows already share an
    L2-resident K/V working set (high Sw at moderate density and Sg).
    """
    half_band = max(1, int(round(0.5 * target_density * rows)))
    r_idx = torch.arange(rows, device=device)[:, None]
    c_idx = torch.arange(rows, device=device)[None, :]
    band = ((r_idx - c_idx).abs() <= half_band) | (c_idx == 0)
    return band.unsqueeze(0).expand(heads, rows, rows).contiguous()


@_inference_mode()
def measure_calibration_pair(
    q_blhd_padded, k_blhd, v_blhd, mask: torch.Tensor, length: int, samples: int = 5
) -> dict:
    """Interleaved paired Original vs. Forced WaveAlign measurement for offline calibration."""
    from flash_attn.cute import interface as fa
    from kv_compact import compact_metadata
    from paper_constructor import stage1, stage2

    heads, rows, cols = mask.shape
    priority = torch.arange(cols - 1, -1, -1, device="cuda", dtype=torch.int32).expand(heads, -1).contiguous()
    out_buf = torch.empty_like(q_blhd_padded)
    flush = torch.empty(128 * 1024**2, device="cuda", dtype=torch.uint8)
    shape = (1, rows, 128, heads, 128)

    def cuda_ms(fn):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        res = fn()
        e.record()
        e.synchronize()
        return res, float(s.elapsed_time(e))

    md_orig = compact_metadata(mask, priority)
    fa._flash_attn_fwd(
        q_blhd_padded, k_blhd, v_blhd, causal=False, tile_mn=(128, 128), num_splits=1,
        block_sparse_tensors=md_orig, out=out_buf, return_lse=False
    )
    torch.cuda.synchronize()
    ref_out = out_buf.clone()

    # Warmup WaveAlign + feature extractor
    w_ord = stage2(stage1(mask), mask)
    w_idx = w_ord.T[None, :, None, :, None].expand(shape)
    w_q = q_blhd_padded.reshape(shape).gather(1, w_idx).reshape_as(q_blhd_padded).contiguous()
    w_m = mask.gather(1, w_ord[:, :, None].expand_as(mask)).contiguous()
    w_md = compact_metadata(w_m, priority)
    fa._flash_attn_fwd(
        w_q, k_blhd, v_blhd, causal=False, tile_mn=(128, 128), num_splits=1,
        block_sparse_tensors=w_md, out=out_buf, return_lse=False
    )
    _ = compute_features_gpu(mask, length)
    torch.cuda.synchronize()
    del w_ord, w_idx, w_q, w_m, w_md

    orig_samples, ctor_samples, q_samples, m_samples, kern_samples, rest_samples, guard_samples = (
        [], [], [], [], [], [], []
    )
    for _ in range(samples):
        # 1. Original
        flush.fill_(1)
        torch.cuda.synchronize()
        _, o_ms = cuda_ms(
            lambda: fa._flash_attn_fwd(
                q_blhd_padded, k_blhd, v_blhd, causal=False, tile_mn=(128, 128), num_splits=1,
                block_sparse_tensors=md_orig, out=out_buf, return_lse=False
            )
        )
        orig_samples.append(o_ms)

        # 2. Forced WaveAlign (4-component overhead + kernel + bitwise check)
        order, c_ms = cuda_ms(lambda: stage2(stage1(mask), mask))

        def do_q():
            idx = order.T[None, :, None, :, None].expand(shape)
            return q_blhd_padded.reshape(shape).gather(1, idx).reshape_as(q_blhd_padded).contiguous(), idx

        (q_reord, index), q_ms = cuda_ms(do_q)
        m_reord, m_ms = cuda_ms(lambda: mask.gather(1, order[:, :, None].expand_as(mask)).contiguous())
        md_reord = compact_metadata(m_reord, priority)
        flush.fill_(1)
        torch.cuda.synchronize()
        _, k_ms = cuda_ms(
            lambda: fa._flash_attn_fwd(
                q_reord, k_blhd, v_blhd, causal=False, tile_mn=(128, 128), num_splits=1,
                block_sparse_tensors=md_reord, out=out_buf, return_lse=False
            )
        )

        def do_restore():
            blk = out_buf.reshape(shape)
            return torch.zeros_like(blk).scatter_(1, index, blk).reshape_as(out_buf)

        restored, r_ms = cuda_ms(do_restore)
        assert torch.equal(
            restored[:, :length].view(torch.int16), ref_out[:, :length].view(torch.int16)
        ), "Calibration bitwise mismatch"
        ctor_samples.append(c_ms)
        q_samples.append(q_ms)
        m_samples.append(m_ms)
        kern_samples.append(k_ms)
        rest_samples.append(r_ms)
        del q_reord, m_reord, md_reord, restored

        # 3. Guard feature-extraction timing
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        feats = compute_features_gpu(mask, length)
        torch.cuda.synchronize()
        guard_samples.append((time.perf_counter() - t0) * 1000.0)

    del md_orig, out_buf, flush, ref_out
    orig_ms = float(median(orig_samples))
    forced_kern_ms = float(median(kern_samples))
    forced_ovh_ms = (
        float(median(ctor_samples))
        + float(median(q_samples))
        + float(median(m_samples))
        + float(median(rest_samples))
    )
    return dict(
        **feats,
        original_ms=orig_ms,
        forced_kernel_ms=forced_kern_ms,
        forced_overhead_ms=forced_ovh_ms,
        forced_total_ms=forced_kern_ms + forced_ovh_ms,
        guard_ms=float(median(guard_samples)),
        mask_sha256=_mask_sha256(mask),
        bitwise_verified=True,
    )


@_inference_mode()
def evaluate_interleaved_online_case(
    q_blhd_padded, k_blhd, v_blhd, mask: torch.Tensor, length: int, tree_model: dict, samples: int = 5
) -> dict:
    """Interleaved paired evaluation of Original, Forced WaveAlign, and Online Adaptive WaveAlign.

    Measuring Original, Forced, and Online Adaptive back-to-back within each sample iteration after
    identical 128 MB L2 flushes eliminates cross-block GPU boost-clock drift while executing the exact
    end-to-end online guard + Skip/Reorder kernel path and verifying 40-head bitwise identity.
    """
    from flash_attn.cute import interface as fa
    from kv_compact import compact_metadata
    from paper_constructor import stage1, stage2

    heads, rows, cols = mask.shape
    priority = torch.arange(cols - 1, -1, -1, device="cuda", dtype=torch.int32).expand(heads, -1).contiguous()
    md_orig = compact_metadata(mask, priority)
    out_buf = torch.empty_like(q_blhd_padded)
    flush = torch.empty(128 * 1024**2, device="cuda", dtype=torch.uint8)
    shape = (1, rows, 128, heads, 128)

    def cuda_ms(fn):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        res = fn()
        e.record()
        e.synchronize()
        return res, float(s.elapsed_time(e))

    # Reference output & full kernel/constructor/guard warmup
    fa._flash_attn_fwd(
        q_blhd_padded, k_blhd, v_blhd, causal=False, tile_mn=(128, 128), num_splits=1,
        block_sparse_tensors=md_orig, out=out_buf, return_lse=False
    )
    torch.cuda.synchronize()
    ref_out = out_buf.clone()

    w_ord = stage2(stage1(mask), mask)
    w_idx = w_ord.T[None, :, None, :, None].expand(shape)
    w_q = q_blhd_padded.reshape(shape).gather(1, w_idx).reshape_as(q_blhd_padded).contiguous()
    w_m = mask.gather(1, w_ord[:, :, None].expand_as(mask)).contiguous()
    w_md = compact_metadata(w_m, priority)
    fa._flash_attn_fwd(
        w_q, k_blhd, v_blhd, causal=False, tile_mn=(128, 128), num_splits=1,
        block_sparse_tensors=w_md, out=out_buf, return_lse=False
    )
    feats_ref = compute_features_gpu(mask, length)
    torch.cuda.synchronize()
    del w_ord, w_idx, w_q, w_m, w_md

    orig_samples = []
    f_ctor_s, f_q_s, f_m_s, f_kern_s, f_rest_s = [], [], [], [], []
    on_guard_s, on_kern_s, on_ovh_s, on_tot_s = [], [], [], []
    chosen_action = None

    for _ in range(samples):
        # A. Original baseline
        flush.fill_(1)
        torch.cuda.synchronize()
        _, o_ms = cuda_ms(
            lambda: fa._flash_attn_fwd(
                q_blhd_padded, k_blhd, v_blhd, causal=False, tile_mn=(128, 128), num_splits=1,
                block_sparse_tensors=md_orig, out=out_buf, return_lse=False
            )
        )
        orig_samples.append(o_ms)

        # B. Online Adaptive WaveAlign (live GPU feature extraction + frozen tree traversal + Skip/Reorder)
        flush.fill_(1)
        torch.cuda.synchronize()
        t_g0 = time.perf_counter()
        feats = compute_features_gpu(mask, length)
        action = predict_tree(tree_model["tree"], feats)
        torch.cuda.synchronize()
        g_ms = (time.perf_counter() - t_g0) * 1000.0
        chosen_action = action

        if action == "skip":
            _, ok_ms = cuda_ms(
                lambda: fa._flash_attn_fwd(
                    q_blhd_padded, k_blhd, v_blhd, causal=False, tile_mn=(128, 128), num_splits=1,
                    block_sparse_tensors=md_orig, out=out_buf, return_lse=False
                )
            )
            assert torch.equal(out_buf[:, :length].view(torch.int16), ref_out[:, :length].view(torch.int16))
            oo_ms = g_ms
        else:
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
            ev[0].record()
            order_on = stage2(stage1(mask), mask)
            idx_on = order_on.T[None, :, None, :, None].expand(shape)
            q_on = q_blhd_padded.reshape(shape).gather(1, idx_on).reshape_as(q_blhd_padded).contiguous()
            m_on = mask.gather(1, order_on[:, :, None].expand_as(mask)).contiguous()
            ev[1].record()
            md_on = compact_metadata(m_on, priority)
            ev[2].record()
            fa._flash_attn_fwd(
                q_on, k_blhd, v_blhd, causal=False, tile_mn=(128, 128), num_splits=1,
                block_sparse_tensors=md_on, out=out_buf, return_lse=False
            )
            ev[3].record()
            blk_on = out_buf.reshape(shape)
            rest_on = torch.zeros_like(blk_on).scatter_(1, idx_on, blk_on).reshape_as(out_buf)
            ev[4].record()
            ev[4].synchronize()
            assert torch.equal(rest_on[:, :length].view(torch.int16), ref_out[:, :length].view(torch.int16))
            pre_ms = float(ev[0].elapsed_time(ev[1]))
            ok_ms = float(ev[2].elapsed_time(ev[3]))
            post_ms = float(ev[3].elapsed_time(ev[4]))
            oo_ms = g_ms + pre_ms + post_ms
            del order_on, idx_on, q_on, m_on, md_on, rest_on

        on_guard_s.append(g_ms)
        on_kern_s.append(ok_ms)
        on_ovh_s.append(oo_ms)
        on_tot_s.append(ok_ms + oo_ms)

        # C. Forced WaveAlign (for forced speedup comparison)
        f_ord, fc_ms = cuda_ms(lambda: stage2(stage1(mask), mask))

        def do_fq():
            f_idx = f_ord.T[None, :, None, :, None].expand(shape)
            return q_blhd_padded.reshape(shape).gather(1, f_idx).reshape_as(q_blhd_padded).contiguous(), f_idx

        (fq, f_index), fq_ms = cuda_ms(do_fq)
        fm, fm_ms = cuda_ms(lambda: mask.gather(1, f_ord[:, :, None].expand_as(mask)).contiguous())
        fmd = compact_metadata(fm, priority)
        flush.fill_(1)
        torch.cuda.synchronize()
        _, fk_ms = cuda_ms(
            lambda: fa._flash_attn_fwd(
                fq, k_blhd, v_blhd, causal=False, tile_mn=(128, 128), num_splits=1,
                block_sparse_tensors=fmd, out=out_buf, return_lse=False
            )
        )

        def do_frest():
            blk_f = out_buf.reshape(shape)
            return torch.zeros_like(blk_f).scatter_(1, f_index, blk_f).reshape_as(out_buf)

        frest, fr_ms = cuda_ms(do_frest)
        assert torch.equal(frest[:, :length].view(torch.int16), ref_out[:, :length].view(torch.int16))
        f_ctor_s.append(fc_ms)
        f_q_s.append(fq_ms)
        f_m_s.append(fm_ms)
        f_kern_s.append(fk_ms)
        f_rest_s.append(fr_ms)
        del f_ord, fq, fm, fmd, frest

    del md_orig, out_buf, flush, ref_out
    orig_ms = float(median(orig_samples))
    forced_kern_ms = float(median(f_kern_s))
    forced_ovh_ms = (
        float(median(f_ctor_s))
        + float(median(f_q_s))
        + float(median(f_m_s))
        + float(median(f_rest_s))
    )
    forced_tot_ms = forced_kern_ms + forced_ovh_ms
    online_tot_ms = float(median(on_tot_s))
    return dict(
        **feats_ref,
        original_ms=orig_ms,
        forced_kernel_ms=forced_kern_ms,
        forced_overhead_ms=forced_ovh_ms,
        forced_total_ms=forced_tot_ms,
        online_action=chosen_action,
        online_skip=(chosen_action == "skip"),
        online_guard_ms=float(median(on_guard_s)),
        online_kernel_ms=float(median(on_kern_s)),
        online_overhead_ms=float(median(on_ovh_s)),
        online_total_ms=online_tot_ms,
        forced_speedup=orig_ms / forced_tot_ms,
        online_adaptive_speedup=orig_ms / online_tot_ms,
        mask_sha256=_mask_sha256(mask),
    )


def plot_fig14(rows: list[dict], out_pdf: Path) -> None:
    from paper_plot_styles import plot_fig14_paper_style

    plot_fig14_paper_style(rows, out_pdf)


def run_fig14(args: argparse.Namespace) -> None:
    from qkv_codec import load
    from runtime_sources import ensure_fa4_bridge, ensure_runtime_tree, resolve_wan_python

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    eval_captures_root = out / "native_captures"
    calib_captures_root = (
        args.calibration_captures_root.resolve()
        if args.calibration_captures_root is not None
        else out / "calibration_captures"
    )
    capture_source = ensure_runtime_tree("wan_capture", args.capture_source)
    wan_python = resolve_wan_python(args.wan_python)
    fa4_overlay, cutlass_pkg = ensure_fa4_bridge(args.fa4_overlay, args.cutlass_pkg)

    eval_settings = json.loads((AE_DIR / "evidence/fig11-f401-capture-settings.json").read_text())
    eval_prompt = str(eval_settings["prompt"])
    assert CALIBRATION_PROMPT != eval_prompt
    assert CALIBRATION_SEED != EVALUATION_SEED
    assert (CALIBRATION_STEP, CALIBRATION_LAYER) != (EVALUATION_STEP, EVALUATION_LAYER)

    eval_capture_dirs = {}
    eval_qkv_sha_by_len: dict[int, list[str]] = {}
    for L in (24576, 49152, 98304, 196608, 363600):
        pdir = ensure_native_trajectory_capture(
            L,
            eval_captures_root,
            capture_source,
            wan_python,
            args.model.resolve(),
            fa4_overlay,
            cutlass_pkg,
            prompt=eval_prompt,
            seed=EVALUATION_SEED,
            step=EVALUATION_STEP,
            layer=EVALUATION_LAYER,
            reuse_f401_dir=args.f401_dir.resolve(),
        )
        eval_capture_dirs[L] = pdir
        eval_qkv_sha_by_len[L] = _qkv_hashes(pdir)

    # Online Evaluation Set (15 Fig. 14 display points on Penguin prompt, seed=42, step=16, layer=24)
    display_specs = [
        dict(panel="sequence_length", id="seq_L24576", length=24576, stride=8, norm=1.0, target_density=0.39),
        dict(panel="sequence_length", id="seq_L49152", length=49152, stride=8, norm=1.0, target_density=0.39),
        dict(panel="sequence_length", id="seq_L98304", length=98304, stride=8, norm=1.0, target_density=0.39),
        dict(panel="sequence_length", id="seq_L196608", length=196608, stride=8, norm=1.0, target_density=0.39),
        dict(panel="sequence_length", id="seq_L363600", length=363600, stride=8, norm=1.0, target_density=0.39),
        dict(panel="density", id="den_0.017", length=363600, stride=8, norm=1.0, target_density=0.017),
        dict(panel="density", id="den_0.035", length=363600, stride=8, norm=1.0, target_density=0.035),
        dict(panel="density", id="den_0.145", length=363600, stride=8, norm=1.0, target_density=0.145),
        dict(panel="density", id="den_0.240", length=363600, stride=8, norm=1.0, target_density=0.240),
        dict(panel="density", id="den_0.390", length=363600, stride=8, norm=1.0, target_density=0.390),
        dict(panel="similarity", id="sim_C1", length=363600, stride=32, norm=1.0, target_density=0.017),
        dict(panel="similarity", id="sim_C2", length=363600, stride=8, norm=0.25, target_density=0.035),
        dict(panel="similarity", id="sim_C3", length=363600, stride=8, norm=4.0, target_density=0.145),
        dict(panel="similarity", id="sim_C4", length=363600, stride=8, norm=4.0, target_density=0.240),
        dict(panel="similarity", id="sim_C5", length=363600, stride=8, norm=1.0, target_density=0.390),
    ]

    # Offline calibration grid on independent trajectory (seed=2026101001, step=12, layer=18)
    calibration_specs = []
    for L in (24576, 49152, 98304, 196608, 363600):
        for d in (0.012, 0.024, 0.033, 0.085, 0.125, 0.195, 0.305, 0.440):
            calibration_specs.append(
                dict(
                    kind="xattention",
                    id=f"cal_xattn_L{L}_d{d:.3f}",
                    length=L,
                    stride=8,
                    norm=1.0,
                    target_density=d,
                    weight_group=f"L{L}",
                )
            )
    for L in (196608, 363600):
        for d in (0.085, 0.125):
            calibration_specs.append(
                dict(
                    kind="sliding_window",
                    id=f"cal_band_L{L}_d{d:.3f}",
                    length=L,
                    stride=0,
                    norm=1.0,
                    target_density=d,
                    weight_group=f"L{L}",
                )
            )

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)

    cal_ids = {s["id"] for s in calibration_specs}
    eval_ids = {s["id"] for s in display_specs}
    cal_dens = {round(s["target_density"], 6) for s in calibration_specs}
    eval_dens = {round(s["target_density"], 6) for s in display_specs}
    assert not (cal_ids & eval_ids), f"Train/test ID overlap: {cal_ids & eval_ids}"
    assert not (cal_dens & eval_dens), f"Train/test target_density overlap: {cal_dens & eval_dens}"

    frozen_profile_path = args.tree_profile.resolve()

    if not args.retrain_tree:
        assert frozen_profile_path.is_file(), f"Missing frozen Fig. 14 tree profile at {frozen_profile_path}"
        tree_model = json.loads(frozen_profile_path.read_text())
        policy_mode = "frozen_profile"
        print(
            f"[FIG14_TREE] Loaded frozen §IV-E policy tree ({frozen_profile_path.name}): "
            f"leaves={tree_model['leaves']}, depth={tree_model['actual_depth']}, "
            f"active_features={tree_model['active_features']}",
            flush=True,
        )
    else:
        policy_mode = "retrained_live"
        calib_capture_dirs = {}
        calib_qkv_sha_by_len: dict[int, list[str]] = {}
        for L in (24576, 49152, 98304, 196608, 363600):
            cdir = ensure_native_trajectory_capture(
                L,
                calib_captures_root,
                capture_source,
                wan_python,
                args.model.resolve(),
                fa4_overlay,
                cutlass_pkg,
                prompt=CALIBRATION_PROMPT,
                seed=CALIBRATION_SEED,
                step=CALIBRATION_STEP,
                layer=CALIBRATION_LAYER,
                reuse_f401_dir=None,
            )
            calib_capture_dirs[L] = cdir
            calib_qkv_sha_by_len[L] = _qkv_hashes(cdir)

        calib_cache_path = out / "offline_calibration_pairs.json"
        calib_map: dict[str, dict] = json.loads(calib_cache_path.read_text()) if calib_cache_path.exists() else {}

        cal_by_len: dict[int, list[dict]] = {}
        for sp in calibration_specs:
            cal_by_len.setdefault(sp["length"], []).append(sp)

        for L, specs in sorted(cal_by_len.items()):
            todo = [
                s
                for s in specs
                if s["id"] not in calib_map
                or calib_map[s["id"]].get("qkv_sha256") != calib_qkv_sha_by_len[L]
            ]
            if not todo:
                continue
            pdir = calib_capture_dirs[L]
            meta = json.loads((pdir / "metadata.json").read_text())
            q_bhld = load(pdir / "q.bf16zs", meta["tensors"]["q"], device="cuda")
            k_bhld = load(pdir / "k.bf16zs", meta["tensors"]["k"], device="cuda")
            v_bhld = load(pdir / "v.bf16zs", meta["tensors"]["v"], device="cuda")
            q_blhd_pad = F.pad(q_bhld, (0, 0, 0, (-L) % 128)).transpose(1, 2).contiguous()
            k_blhd = k_bhld.transpose(1, 2).contiguous()
            v_blhd = v_bhld.transpose(1, 2).contiguous()
            rows = math.ceil(L / 128)

            cdf_caches = {}
            for s in todo:
                if s["kind"] == "sliding_window":
                    m_case = build_sliding_window_mask(40, rows, s["target_density"], device="cuda")
                    thr = -1.0
                else:
                    ckey = (s["stride"], s["norm"])
                    if ckey not in cdf_caches:
                        cdf_caches[ckey] = build_cdf_cache(q_bhld, k_bhld, L, s["stride"], s["norm"])
                    m_case, thr = mask_for_target_density(cdf_caches[ckey], s["target_density"])

                pair = measure_calibration_pair(q_blhd_pad, k_blhd, v_blhd, m_case, L, samples=5)
                pair.update(
                    id=s["id"],
                    kind=s["kind"],
                    weight_group=s["weight_group"],
                    stride=s["stride"],
                    norm=s["norm"],
                    target_density=s["target_density"],
                    threshold=thr,
                    prompt=CALIBRATION_PROMPT,
                    seed=CALIBRATION_SEED,
                    step=CALIBRATION_STEP,
                    layer=CALIBRATION_LAYER,
                    qkv_sha256=calib_qkv_sha_by_len[L],
                )
                calib_map[s["id"]] = pair
                calib_cache_path.write_text(json.dumps(calib_map, indent=2) + "\n")
                print(
                    f"[FIG14_CALIB] {s['id']:<26} rho={pair['density']*100:5.2f}% Sw={pair['Sw']:6.2f} Sg={pair['Sg']:6.2f} "
                    f"orig={pair['original_ms']:7.2f}ms forced={pair['forced_total_ms']:7.2f}ms",
                    flush=True,
                )
                del m_case
            del cdf_caches, q_bhld, k_bhld, v_bhld, q_blhd_pad, k_blhd, v_blhd
            clear_gpu_caches()
            torch.cuda.empty_cache()

        # Fit §IV-E cost-sensitive decision tree on paired calibration latencies
        calib_records = [dict(calib_map[s["id"]]) for s in calibration_specs]
        tree_model = fit_cost_sensitive_tree(
            calib_records,
            max_depth=4,
            max_leaves=8,
            min_samples_leaf=2,
            beam_width=12,
            lookahead=True,
        )
        provenance = dict(
            calibration_prompt=CALIBRATION_PROMPT,
            calibration_seed=CALIBRATION_SEED,
            calibration_step=CALIBRATION_STEP,
            calibration_layer=CALIBRATION_LAYER,
        )
        if args.save_tree_profile:
            profile_doc = dict(
                combination="fig14_wan21_xattention",
                model="wan21",
                model_label="Wan2.1-T2V-14B",
                family="xattention",
                scope=(
                    "Section IV-E frozen cost-sensitive decision tree for Fig. 14 online evaluation "
                    "(learned on independent calibration trajectories)"
                ),
                calibration_provenance=provenance,
                **tree_model,
            )
            frozen_profile_path.parent.mkdir(parents=True, exist_ok=True)
            frozen_profile_path.write_text(json.dumps(profile_doc, indent=2) + "\n")
            print(f"[FIG14_TREE] Saved updated frozen profile -> {frozen_profile_path}", flush=True)
        print(
            f"[FIG14_TREE] Learned §IV-E cost-sensitive policy tree: leaves={tree_model['leaves']}, "
            f"depth={tree_model['actual_depth']}, active_features={tree_model['active_features']}, "
            f"regret={tree_model['total_regret_ms']:.3f}ms",
            flush=True,
        )

    # Evaluate online Adaptive WaveAlign on the 15 held-out Fig. 14 display cases
    eval_by_len: dict[int, list[dict]] = {}
    for sp in display_specs:
        eval_by_len.setdefault(sp["length"], []).append(sp)

    eval_results_by_id: dict[str, dict] = {}
    for L, specs in sorted(eval_by_len.items()):
        pdir = eval_capture_dirs[L]
        meta = json.loads((pdir / "metadata.json").read_text())
        q_bhld = load(pdir / "q.bf16zs", meta["tensors"]["q"], device="cuda")
        k_bhld = load(pdir / "k.bf16zs", meta["tensors"]["k"], device="cuda")
        v_bhld = load(pdir / "v.bf16zs", meta["tensors"]["v"], device="cuda")
        q_blhd_pad = F.pad(q_bhld, (0, 0, 0, (-L) % 128)).transpose(1, 2).contiguous()
        k_blhd = k_bhld.transpose(1, 2).contiguous()
        v_blhd = v_bhld.transpose(1, 2).contiguous()
        cdf_caches = {}
        for s in specs:
            ckey = (s["stride"], s["norm"])
            if ckey not in cdf_caches:
                cdf_caches[ckey] = build_cdf_cache(q_bhld, k_bhld, L, s["stride"], s["norm"])
            m_case, _thr = mask_for_target_density(cdf_caches[ckey], s["target_density"])
            res = evaluate_interleaved_online_case(q_blhd_pad, k_blhd, v_blhd, m_case, L, tree_model, samples=5)
            row = dict(
                panel=s["panel"],
                id=s["id"],
                seqlen=res["seqlen"],
                density=res["density"],
                Sw=res["Sw"],
                Sg=res["Sg"],
                original_ms=res["original_ms"],
                forced_kernel_ms=res["forced_kernel_ms"],
                forced_overhead_ms=res["forced_overhead_ms"],
                forced_total_ms=res["forced_total_ms"],
                online_action=res["online_action"],
                online_skip=res["online_skip"],
                online_guard_ms=res["online_guard_ms"],
                online_kernel_ms=res["online_kernel_ms"],
                online_overhead_ms=res["online_overhead_ms"],
                online_total_ms=res["online_total_ms"],
                forced_speedup=res["forced_speedup"],
                online_adaptive_speedup=res["online_adaptive_speedup"],
            )
            eval_results_by_id[s["id"]] = row
            print(
                f"[FIG14_ONLINE] {s['panel']:<16} {s['id']:<14} Sw={row['Sw']:6.2f} Sg={row['Sg']:6.2f} "
                f"action={res['online_action']:<7} orig={row['original_ms']:7.2f}ms "
                f"forced={row['forced_total_ms']:7.2f}ms ({row['forced_speedup']:.3f}x) "
                f"adaptive={row['online_total_ms']:7.2f}ms ({row['online_adaptive_speedup']:.3f}x)",
                flush=True,
            )
            del m_case
        del cdf_caches, q_bhld, k_bhld, v_bhld, q_blhd_pad, k_blhd, v_blhd
        clear_gpu_caches()
        torch.cuda.empty_cache()

    online_rows = [eval_results_by_id[s["id"]] for s in display_specs]

    with (out / "fig14_live.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(online_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(online_rows)

    (out / "fig14_live.json").write_text(
        json.dumps(dict(policy_mode=policy_mode, tree=tree_model, rows=online_rows), indent=2) + "\n"
    )
    plot_fig14(online_rows, out / "fig14_live.pdf")


def _self_test_cpu() -> None:
    rng = np.random.default_rng(7)
    m = rng.random((2, 20, 16)) < 0.3
    m[:, 0, 0] = True
    f = compute_features_cpu(m, 2560)
    assert f["Sw"] > 0 and f["Sg"] > 0
    recs = [
        dict(id="tr1", seqlen=24576.0, density=0.39, Sw=40.0, Sg=39.5, original_ms=7.0, forced_total_ms=12.0, guard_ms=0.15),
        dict(id="tr2", seqlen=98304.0, density=0.39, Sw=50.0, Sg=49.8, original_ms=115.0, forced_total_ms=126.0, guard_ms=0.18),
        dict(id="tr3", seqlen=363600.0, density=0.025, Sw=6.5, Sg=5.2, original_ms=95.0, forced_total_ms=120.0, guard_ms=0.42),
        dict(id="tr4", seqlen=363600.0, density=0.12, Sw=16.5, Sg=15.8, original_ms=580.0, forced_total_ms=502.0, guard_ms=0.42),
        dict(id="tr5", seqlen=363600.0, density=0.20, Sw=27.0, Sg=26.2, original_ms=980.0, forced_total_ms=820.0, guard_ms=0.42),
        dict(id="tr6", seqlen=363600.0, density=0.20, Sw=108.0, Sg=26.2, original_ms=760.0, forced_total_ms=786.0, guard_ms=0.42),
        dict(id="tr7", seqlen=363600.0, density=0.31, Sw=42.0, Sg=41.5, original_ms=1630.0, forced_total_ms=1338.0, guard_ms=0.45),
    ]
    recs2 = recs + [dict(r, id=r["id"] + "_b") for r in recs]
    tm = fit_cost_sensitive_tree(recs2, min_samples_leaf=2)
    assert tm["total_regret_ms"] == 0.0
    assert {"seqlen", "Sw"} <= set(tm["active_features"]), tm["active_features"]
    print("reproduce_fig14_live.py CPU self-test OK! Active features:", tm["active_features"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test-cpu", action="store_true")
    default_out = Path(os.environ.get("OUT", str(AE_DIR / "outputs/h100_results")))
    default_n = Path(os.environ.get("N", str(AE_DIR / "outputs/fig11-native")))
    parser.add_argument("--out", type=Path, default=default_out / "fig14")
    parser.add_argument("--f401-dir", type=Path, default=default_n / "F401/step16_layer24_positive")
    parser.add_argument("--calibration-captures-root", type=Path, default=None)
    parser.add_argument("--capture-source", type=Path, default=None)
    parser.add_argument("--wan-python", type=Path, default=None)
    parser.add_argument("--model", type=Path, default=Path(os.environ.get("WAN_MODEL", str(AE_DIR.parent / "models/Wan2.1-D"))))
    parser.add_argument("--fa4-overlay", type=Path, default=None)
    parser.add_argument("--cutlass-pkg", type=Path, default=None)
    parser.add_argument(
        "--tree-profile",
        type=Path,
        default=AE_DIR / "vendor/e2e_runtime/profiles/fig14_wan21_xattention.json",
        help="Frozen §IV-E decision-tree profile for online evaluation (default: shipped profile)",
    )
    parser.add_argument(
        "--retrain-tree",
        action="store_true",
        help="Capture independent calibration trajectories and re-fit the §IV-E minimum-regret tree from scratch",
    )
    parser.add_argument(
        "--save-tree-profile",
        action="store_true",
        help="When combined with --retrain-tree, overwrite --tree-profile with the newly learned frozen policy tree",
    )
    args = parser.parse_args()
    if args.self_test_cpu:
        _self_test_cpu()
        return
    run_fig14(args)


if __name__ == "__main__":
    main()
