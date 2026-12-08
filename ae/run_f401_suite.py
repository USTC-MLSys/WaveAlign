"""Unified 100%-from-scratch F401 reproduction suite for Table I, Fig. 3, Table II, Fig. 12, and Fig. 13.

All inputs come from a native Wan2.1-T2V-14B F401 (363,600 tokens, step 16, layer 24)
capture directory. All selector masks and all row-reordering permutations (including all 8 Table II methods
and all 6 Fig. 13 ablation modes) are computed live on GPU/CPU.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(AE_DIR))
sys.path.insert(0, str(AE_DIR / "table2_anchor"))

FAMILIES = ("xattention", "sparge", "minference", "flexprefill")
FAMILY_LABELS = {
    "xattention": "XAttention",
    "sparge": "SpargeAttn",
    "minference": "MInference",
    "flexprefill": "FlexPrefill",
}
TABLE2_METHODS = (
    ("original", "Original"),
    ("wavealign", "WaveAlign"),
    ("hypergraph", "Hypergraph"),
    ("minhash", "MinHash"),
    ("lsh", "LSH"),
    ("graph", "Graph"),
    ("hash", "Hash"),
    ("centroid", "Centroid"),
)
FIG13_MODES = (
    ("original", "Original"),
    ("stage1_only", "O + S1"),
    ("clustering", "O + C"),
    ("kmeans", "O + K"),
    ("stage2_only", "O + S2"),
    ("wavealign", "O + S1 + S2"),
)
NCU_METRICS = {
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "hbm_sol_pct",
    "lts__t_request_hit_rate.pct": "l2_hit_pct",
    "dram__bytes_read.sum": "hbm_read_bytes",
    "dram__bytes_write.sum": "hbm_write_bytes",
    "gpu__time_duration.sum": "duration_ns",
}


def save_json(path: Path, obj: dict | list):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def parse_ncu_csv(raw_csv: str, nvtx_tag: str | None = None) -> dict[str, float]:
    rows = list(csv.DictReader(io.StringIO(raw_csv)))
    selected = []
    for r in rows:
        mname = r.get("Metric Name")
        if mname not in NCU_METRICS:
            continue
        if nvtx_tag is not None:
            if not any(f":{nvtx_tag}:" in str(v) for k, v in r.items() if "Range" in k):
                continue
        selected.append(r)
    if len(selected) != len(NCU_METRICS) or len({(r["ID"], r["Kernel Name"]) for r in selected}) != 1:
        raise RuntimeError(f"Expected exactly 1 kernel for tag={nvtx_tag}, got {len(selected)} metric rows")
    return {NCU_METRICS[r["Metric Name"]]: float(r["Metric Value"].replace(",", "")) for r in selected}


def load_native_mask(native_dir: Path, family: str, meta: dict) -> np.ndarray:
    from prepare_fig11 import native_provenance
    native_provenance(native_dir, meta)
    length = meta["logical_length"]
    rows = math.ceil(length / 128)
    case = native_dir if family == "xattention" else native_dir / "selectors" / family
    if family != "xattention":
        sel_meta = json.loads((case / "selector.json").read_text())
        assert sel_meta.get("family") == family, f"Selector family mismatch at {case}"
    with np.load(case / "mask.npz", allow_pickle=False) as f:
        shape = tuple(f["shape"])
        assert shape == (40, rows, rows), f"Unexpected mask shape {shape}"
        mask = np.unpackbits(f["bits"], count=math.prod(shape), bitorder="little").reshape(shape).view(np.bool_)
    assert bool(mask.any(axis=-1).all()), f"Empty mask row in {family}"
    return mask


# ---------------------------------------------------------------------------
# Worker entrypoints (invoked under NCU or directly)
# ---------------------------------------------------------------------------
def worker_dense(native_dir: Path, mode: str, overlay_dir: Path, out_json: Path):
    """Run dense_circular_KV or dense_materialized under NCU with NVTX range."""
    if mode == "dense_circular_KV":
        os.environ["UPPER_BOUND_REFERENCE_POOL_BLOCKS"] = "16"
    else:
        os.environ["UPPER_BOUND_REFERENCE_POOL_BLOCKS"] = "0"
    sys.path.insert(0, str(overlay_dir))
    import torch
    from flash_attn.cute import interface as fa
    assert Path(fa.__file__).resolve().is_relative_to(overlay_dir.resolve()), f"Wrong flash_attn loaded: {fa.__file__}"
    from qkv_codec import load
    from selectors_lib import build_circular_kv_tensors

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    meta = json.loads((native_dir / "metadata.json").read_text())
    n = meta["logical_length"]
    with torch.inference_mode():
        q_bhld = load(native_dir / "q.bf16zs", meta["tensors"]["q"], device="cuda")
        k_bhld = load(native_dir / "k.bf16zs", meta["tensors"]["k"], device="cuda")
        v_bhld = load(native_dir / "v.bf16zs", meta["tensors"]["v"], device="cuda")
        q = q_bhld.transpose(1, 2).contiguous()
        del q_bhld
        k, v, columns = build_circular_kv_tensors(k_bhld, v_bhld, n, pool_blocks=16, seed=42)
        del k_bhld, v_bhld
        out = torch.empty_like(q)
        flush = torch.empty(128 * 1024**2, device="cuda", dtype=torch.uint8)

        # Numerical check on 3 sampled queries against FP32 exact softmax
        ids = torch.tensor([0, n // 2, n - 1], device="cuda")
        pq = q[:, ids].contiguous()
        po = fa._flash_attn_fwd(pq, k, v, causal=False, tile_mn=(128, 128), num_splits=1, block_sparse_tensors=None, return_lse=False)[0]
        max_rel_l1 = 0.0
        for h in (0, 20, 39):
            scores = pq[0, :, h].float() @ k[0, :, h].float().T / math.sqrt(128)
            ref = scores.softmax(-1) @ v[0, :, h].float()
            rel = float(((po[0, :, h].float() - ref).abs().sum(-1) / ref.abs().sum(-1).clamp_min(1e-10)).max().item())
            assert rel < 0.03, f"Dense FP32 check failed: rel={rel}"
            max_rel_l1 = max(max_rel_l1, rel)
        del pq, po

        # Warmup full pass
        fa._flash_attn_fwd(q, k, v, causal=False, tile_mn=(128, 128), num_splits=1, block_sparse_tensors=None, out=out, return_lse=False)
        torch.cuda.synchronize()
        assert bool(torch.isfinite(out).all())
        flush.fill_(1)
        torch.cuda.synchronize()
        with torch.cuda.nvtx.range(f"wavealign_{mode}"):
            fa._flash_attn_fwd(q, k, v, causal=False, tile_mn=(128, 128), num_splits=1, block_sparse_tensors=None, out=out, return_lse=False)
            torch.cuda.synchronize()
    save_json(out_json, dict(mode=mode, logical_length=n, max_rel_l1_vs_fp32=max_rel_l1, sampled_columns_head0=columns[0]))


def worker_sparse_ncu(native_dir: Path, family: str, methods: list[str], out_json: Path):
    """Profile one or more live row orders on a fresh mask under NCU NVTX ranges."""
    import torch
    import torch.nn.functional as F
    from flash_attn.cute import interface as fa
    from kv_compact import compact_metadata
    from qkv_codec import load
    from selectors_lib import build_random_rowcv1_mask
    from table2_constructors import build_order

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    meta = json.loads((native_dir / "metadata.json").read_text())
    length = meta["logical_length"]
    rows = math.ceil(length / 128)
    with torch.inference_mode():
        if family == "random20":
            mask = build_random_rowcv1_mask(40, rows, rows, density=0.20, device="cuda", seed=42, target_cv=1.0)
        else:
            raw_mask = load_native_mask(native_dir, family, meta)
            mask = torch.from_numpy(raw_mask).cuda()
        q = F.pad(load(native_dir / "q.bf16zs", meta["tensors"]["q"], device="cuda"), (0, 0, 0, (-length) % 128)).transpose(1, 2).contiguous()
        k = load(native_dir / "k.bf16zs", meta["tensors"]["k"], device="cuda").transpose(1, 2).contiguous()
        v = load(native_dir / "v.bf16zs", meta["tensors"]["v"], device="cuda").transpose(1, 2).contiguous()
        heads, _, cols = mask.shape
        priority = torch.arange(cols - 1, -1, -1, device="cuda", dtype=torch.int32).expand(heads, -1).contiguous()
        md = compact_metadata(mask, priority)
        workq, worko = torch.empty_like(q), torch.empty_like(q)
        flush = torch.empty(128 * 1024**2, device="cuda", dtype=torch.uint8)

        def run_attn():
            fa._flash_attn_fwd(workq, k, v, causal=False, tile_mn=(128, 128), num_splits=1, block_sparse_tensors=md, out=worko, return_lse=False)

        workq.copy_(q)
        run_attn()
        torch.cuda.synchronize()
        original_out = worko.clone()

        if family == "xattention":
            probe_rec = torch.load(native_dir / "online_output_probe.pt", map_location="cpu", weights_only=True)
            ids = probe_rec["query_indices"].to(q.device)
            assert torch.equal(original_out.index_select(1, ids).cpu().view(torch.int16), probe_rec["output_blhd"].contiguous().view(torch.int16)), "Online probe mismatch"

        shape = (1, rows, 128, heads, 128)
        for m in methods:
            order = build_order(mask, m)
            index = order.T[None, :, None, :, None].expand(shape)
            workq.copy_(q.reshape(shape).gather(1, index).reshape_as(q))
            fresh_md = compact_metadata(mask.gather(1, order[:, :, None].expand_as(mask)), priority)
            for field in ("full_block_cnt", "full_block_idx", "mask_block_cnt", "mask_block_idx"):
                getattr(md, field).copy_(getattr(fresh_md, field))
            del fresh_md
            # Warmup + full 40-head bitwise check on logical tokens [:length]
            run_attn()
            torch.cuda.synchronize()
            restored = torch.empty_like(worko).reshape(shape).scatter_(1, index, worko.reshape(shape)).reshape_as(original_out)
            assert torch.equal(restored[:, :length].view(torch.int16), original_out[:, :length].view(torch.int16)), f"Bitwise mismatch for {m}"
            del restored
            flush.fill_(1)
            torch.cuda.synchronize()
            with torch.cuda.nvtx.range(f"wavealign_{m}"):
                run_attn()
                torch.cuda.synchronize()

        nnz = int(mask.sum().item())
        density = float(nnz / mask.numel())
    save_json(out_json, dict(
        family=family,
        logical_length=length,
        nnz_blocks=nnz,
        density=density,
        all_40_heads_bitwise=True,
    ))


def worker_events_and_costs(native_dir: Path, family: str, methods: list[str], samples: int, out_json: Path):
    """Measure live CUDA Event kernel latency + live 4-component reordering overhead for each method."""
    import torch
    import torch.nn.functional as F
    from flash_attn.cute import interface as fa
    from kv_compact import compact_metadata
    from qkv_codec import load
    from table2_constructors import build_order

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    meta = json.loads((native_dir / "metadata.json").read_text())
    length = meta["logical_length"]
    rows = math.ceil(length / 128)
    raw_mask = load_native_mask(native_dir, family, meta)

    def cuda_timed(fn):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        val = fn()
        e.record()
        e.synchronize()
        return val, float(s.elapsed_time(e))

    with torch.inference_mode():
        mask = torch.from_numpy(raw_mask).cuda()
        q = F.pad(load(native_dir / "q.bf16zs", meta["tensors"]["q"], device="cuda"), (0, 0, 0, (-length) % 128)).transpose(1, 2).contiguous()
        k = load(native_dir / "k.bf16zs", meta["tensors"]["k"], device="cuda").transpose(1, 2).contiguous()
        v = load(native_dir / "v.bf16zs", meta["tensors"]["v"], device="cuda").transpose(1, 2).contiguous()
        heads, _, cols = mask.shape
        priority = torch.arange(cols - 1, -1, -1, device="cuda", dtype=torch.int32).expand(heads, -1).contiguous()
        md = compact_metadata(mask, priority)
        workq, worko = torch.empty_like(q), torch.empty_like(q)
        flush = torch.empty(128 * 1024**2, device="cuda", dtype=torch.uint8)

        def run_attn():
            fa._flash_attn_fwd(workq, k, v, causal=False, tile_mn=(128, 128), num_splits=1, block_sparse_tensors=md, out=worko, return_lse=False)

        workq.copy_(q)
        run_attn()
        torch.cuda.synchronize()
        original_out = worko.clone()

        shape = (1, rows, 128, heads, 128)
        identity = torch.arange(rows, device="cuda", dtype=torch.int64)[None].expand(heads, -1)
        per_method = {}
        for m in methods:
            # 1. Constructor timing (live! CPU wall time for hypergraph, 1 warmup + N Event samples for GPU)
            if m == "original":
                order = identity.clone()
                ctor_samples = [0.0]
            elif m == "hypergraph":
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                order = build_order(mask, m)
                torch.cuda.synchronize()
                ctor_samples = [(time.perf_counter() - t0) * 1000.0]
            else:
                warm_order = build_order(mask, m)
                torch.cuda.synchronize()
                ctor_samples = []
                for _ in range(samples):
                    order, ms = cuda_timed(lambda: build_order(mask, m))
                    assert torch.equal(order, warm_order), f"Non-deterministic constructor for {m}"
                    ctor_samples.append(ms)
                del warm_order

            assert torch.equal(order.sort(dim=1).values, identity), f"Bijection check failed for {m}"

            # 2. Setup kernel inputs & verify bitwise correctness
            index = order.T[None, :, None, :, None].expand(shape)
            workq.copy_(q.reshape(shape).gather(1, index).reshape_as(q))
            fresh_md = compact_metadata(mask.gather(1, order[:, :, None].expand_as(mask)), priority)
            for field in ("full_block_cnt", "full_block_idx", "mask_block_cnt", "mask_block_idx"):
                getattr(md, field).copy_(getattr(fresh_md, field))
            del fresh_md
            run_attn()
            torch.cuda.synchronize()
            restored = torch.empty_like(worko).reshape(shape).scatter_(1, index, worko.reshape(shape)).reshape_as(original_out)
            assert torch.equal(restored[:, :length].view(torch.int16), original_out[:, :length].view(torch.int16)), f"Bitwise output mismatch for {m}"
            del restored

            # 3. Kernel CUDA Event samples (with 128 MiB L2 flush)
            kern_samples = []
            for _ in range(samples):
                flush.fill_(1)
                torch.cuda.synchronize()
                _, kms = cuda_timed(run_attn)
                kern_samples.append(kms)

            # 4. Movement overheads (Q gather, mask gather, output restore): 1 warmup + samples
            if m == "original":
                move_samples = [dict(Q_gather_ms=0.0, mask_gather_ms=0.0, restore_ms=0.0)]
            else:
                move_samples = []
                for rep in range(samples + 1):
                    def do_q():
                        idx = order.T[None, :, None, :, None].expand(shape)
                        return q.reshape(shape).gather(1, idx).reshape_as(q).contiguous(), idx
                    (q_tmp, idx_tmp), q_ms = cuda_timed(do_q)
                    m_tmp, m_ms = cuda_timed(lambda: mask.gather(1, order[:, :, None].expand_as(mask)).contiguous())
                    def do_restore():
                        blk = worko.reshape(shape)
                        return torch.zeros_like(blk).scatter_(1, idx_tmp, blk).reshape_as(worko)
                    r_tmp, r_ms = cuda_timed(do_restore)
                    assert torch.equal(r_tmp[:, :length].view(torch.int16), original_out[:, :length].view(torch.int16))
                    del q_tmp, m_tmp, r_tmp
                    if rep > 0:
                        move_samples.append(dict(Q_gather_ms=q_ms, mask_gather_ms=m_ms, restore_ms=r_ms))

            ctor_med = float(median(ctor_samples))
            q_med = float(median(s["Q_gather_ms"] for s in move_samples))
            m_med = float(median(s["mask_gather_ms"] for s in move_samples))
            r_med = float(median(s["restore_ms"] for s in move_samples))
            overhead_med = ctor_med + q_med + m_med + r_med
            kern_med = float(median(kern_samples))
            per_method[m] = dict(
                kernel_ms=kern_med,
                kernel_samples_ms=kern_samples,
                constructor_ms=ctor_med,
                constructor_samples_ms=ctor_samples,
                Q_gather_ms=q_med,
                mask_gather_ms=m_med,
                restore_ms=r_med,
                movement_samples_ms=move_samples,
                overhead_ms=overhead_med,
                total_ms=kern_med + overhead_med,
                bitwise_verified=True,
            )
            print(f"[EVENTS] {family} {m:<12} kernel={kern_med:.2f}ms overhead={overhead_med:.2f}ms (ctor={ctor_med:.2f}ms)", flush=True)

    orig_k = per_method["original"]["kernel_ms"]
    for m, d in per_method.items():
        d["speedup_wo_overhead"] = orig_k / d["kernel_ms"]
        d["speedup_w_overhead"] = orig_k / d["total_ms"]

    save_json(out_json, dict(
        family=family,
        logical_length=length,
        methods=per_method,
    ))


# ---------------------------------------------------------------------------
# Suite Orchestration & Plotting
# ---------------------------------------------------------------------------
def run_ncu(ncu_bin: str, report_prefix: Path, nvtx_tags: list[str], worker_args: list[str]) -> dict[str, dict[str, float]]:
    rep = report_prefix.with_suffix(".ncu-rep")
    csv_path = report_prefix.with_suffix(".csv")
    log_path = report_prefix.with_suffix(".ncu.log")
    if not (rep.exists() and csv_path.exists()):
        flags = [arg for t in nvtx_tags for arg in ("--nvtx-include", f"{t}/")]
        cmd = [
            ncu_bin, "--nvtx", *flags, "--target-processes", "all",
            "--clock-control", "none", "--cache-control", "all",
            "--kernel-name-base", "function", "--kernel-name", "regex:.*FlashAttentionForwardSm90.*",
            "--metrics", ",".join(NCU_METRICS), "--export", str(rep),
            sys.executable, "-u", str(Path(__file__)), *worker_args,
        ]
        with log_path.open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        raw = subprocess.check_output([ncu_bin, "--import", str(rep), "--page", "details", "--csv", "--print-units", "base"], text=True)
        csv_path.write_text(raw)
    else:
        raw = csv_path.read_text()
    return {t: parse_ncu_csv(raw, t if len(nvtx_tags) > 1 else None) for t in nvtx_tags}


def orchestrate(native_dir: Path, out_dir: Path):
    from selectors_lib import prepare_circular_dense_backend
    ncu_bin = shutil.which("ncu")
    if not ncu_bin:
        raise RuntimeError("ncu not found in PATH")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((native_dir / "metadata.json").read_text())
    assert meta["frame"] == 401 and meta["logical_length"] == 363600

    # 0. Ensure fresh selectors exist on F401
    print("=== [F401 Suite 0/5] Preparing fresh selector masks on F401 ===", flush=True)
    subprocess.run([sys.executable, "-u", str(AE_DIR / "prepare_fig11_selectors.py"), str(native_dir)], check=True)

    # 1. Table I + Fig. 3 Roofline (Dense circular-KV, Dense materialized, Random 20%, and 4 sparse Originals)
    print("=== [F401 Suite 1/5] Running Table I & Fig. 3 Roofline NCU profiling ===", flush=True)
    t1_dir = out_dir / "table1_fig3"
    t1_dir.mkdir(exist_ok=True)
    overlay_dir = prepare_circular_dense_backend(t1_dir / "circular_backend_overlay")

    dense_circ_metrics = run_ncu(
        ncu_bin, t1_dir / "dense_circular_KV", ["wavealign_dense_circular_KV"],
        ["--worker-dense", str(native_dir), "dense_circular_KV", str(overlay_dir), str(t1_dir / "dense_circular_KV.worker.json")],
    )["wavealign_dense_circular_KV"]
    dense_mat_metrics = run_ncu(
        ncu_bin, t1_dir / "dense_materialized", ["wavealign_dense_materialized"],
        ["--worker-dense", str(native_dir), "dense_materialized", str(overlay_dir), str(t1_dir / "dense_materialized.worker.json")],
    )["wavealign_dense_materialized"]
    rand_metrics = run_ncu(
        ncu_bin, t1_dir / "random20", ["wavealign_original"],
        ["--worker-sparse-ncu", str(native_dir), "random20", "original", "--worker-out", str(t1_dir / "random20.worker.json")],
    )["wavealign_original"]
    rand_info = json.loads((t1_dir / "random20.worker.json").read_text())

    # 2. Fig. 12: 4 families x {original, wavealign} x 3 independent NCU runs
    print("=== [F401 Suite 2/5] Running Fig. 12 (4 families x 2 orders x 3 NCU runs = 24 runs) ===", flush=True)
    f12_dir = out_dir / "fig12"
    f12_dir.mkdir(exist_ok=True)
    fig12_summary = {}
    sparse_orig_first_ncu = {}
    sparse_wa_median_ncu = {}
    sparse_info = {}
    for fam in FAMILIES:
        fam_runs = {"original": [], "wavealign": []}
        for run_idx in range(1, 4):
            for mode in ("original", "wavealign"):
                prefix = f12_dir / f"{fam}_{mode}_run{run_idx}"
                w_json = f12_dir / f"{fam}_{mode}_run{run_idx}.worker.json"
                m_dict = run_ncu(
                    ncu_bin, prefix, [f"wavealign_{mode}"],
                    ["--worker-sparse-ncu", str(native_dir), fam, mode, "--worker-out", str(w_json)],
                )[f"wavealign_{mode}"]
                fam_runs[mode].append(m_dict)
                if mode == "original" and run_idx == 1:
                    sparse_orig_first_ncu[fam] = m_dict
                    sparse_info[fam] = json.loads(w_json.read_text())
        orig_med = {k: float(median(r[k] for r in fam_runs["original"])) for k in NCU_METRICS.values()}
        wa_med = {k: float(median(r[k] for r in fam_runs["wavealign"])) for k in NCU_METRICS.values()}
        sparse_wa_median_ncu[fam] = wa_med
        fig12_summary[fam] = dict(
            label=FAMILY_LABELS[fam],
            original_l2_hit_pct=orig_med["l2_hit_pct"],
            wavealign_l2_hit_pct=wa_med["l2_hit_pct"],
            original_hbm_read_gb=orig_med["hbm_read_bytes"] / 1e9,
            wavealign_hbm_read_gb=wa_med["hbm_read_bytes"] / 1e9,
            norm_hbm_read=wa_med["hbm_read_bytes"] / orig_med["hbm_read_bytes"],
            hbm_read_reduction_pct=100.0 * (1.0 - wa_med["hbm_read_bytes"] / orig_med["hbm_read_bytes"]),
            original_runs=fam_runs["original"],
            wavealign_runs=fam_runs["wavealign"],
            original_median=orig_med,
            wavealign_median=wa_med,
        )
        print(f"[FIG12] {fam:<12} L2: {orig_med['l2_hit_pct']:.2f}% -> {wa_med['l2_hit_pct']:.2f}%, HBM read ratio: {fig12_summary[fam]['norm_hbm_read']:.4f}", flush=True)
    save_json(f12_dir / "fig12_summary.json", fig12_summary)

    # Emit Table I & Fig. 3 Roofline (using median of 3 NCU runs for the 4 sparse methods for maximum stability!)
    L = 363600
    f_dense = 4.0 * 40 * (L ** 2) * 128
    yref_tflops = f_dense / (dense_circ_metrics["duration_ns"] * 1e3)
    table1_rows = [
        dict(Method="Dense", Density_pct=100.0, HBM_SOL_pct=dense_circ_metrics["hbm_sol_pct"], L2_Hit_pct=dense_circ_metrics["l2_hit_pct"]),
    ]
    roofline_points = [
        dict(
            name="Dense (circular KV upper bound)",
            flops=f_dense,
            hbm_bytes=dense_circ_metrics["hbm_read_bytes"] + dense_circ_metrics["hbm_write_bytes"],
            duration_ms=dense_circ_metrics["duration_ns"] / 1e6,
            oi=f_dense / (dense_circ_metrics["hbm_read_bytes"] + dense_circ_metrics["hbm_write_bytes"]),
            tflops=yref_tflops,
            attainment_pct=100.0,
        ),
        dict(
            name="Dense (materialized)",
            flops=f_dense,
            hbm_bytes=dense_mat_metrics["hbm_read_bytes"] + dense_mat_metrics["hbm_write_bytes"],
            duration_ms=dense_mat_metrics["duration_ns"] / 1e6,
            oi=f_dense / (dense_mat_metrics["hbm_read_bytes"] + dense_mat_metrics["hbm_write_bytes"]),
            tflops=f_dense / (dense_mat_metrics["duration_ns"] * 1e3),
            attainment_pct=100.0 * (f_dense / (dense_mat_metrics["duration_ns"] * 1e3)) / yref_tflops,
        ),
    ]
    for fam in ("minference", "flexprefill", "xattention", "sparge"):
        med_orig = fig12_summary[fam]["original_median"]
        med_wa = fig12_summary[fam]["wavealign_median"]
        f_sp = 4.0 * sparse_info[fam]["nnz_blocks"] * (128 ** 3)
        table1_rows.append(dict(
            Method=FAMILY_LABELS[fam],
            Density_pct=100.0 * sparse_info[fam]["density"],
            HBM_SOL_pct=med_orig["hbm_sol_pct"],
            L2_Hit_pct=med_orig["l2_hit_pct"],
        ))
        orig_tflops = f_sp / (med_orig["duration_ns"] * 1e3)
        wa_tflops = f_sp / (med_wa["duration_ns"] * 1e3)
        roofline_points.append(dict(
            name=f"{FAMILY_LABELS[fam]} (Original)",
            flops=f_sp,
            hbm_bytes=med_orig["hbm_read_bytes"] + med_orig["hbm_write_bytes"],
            duration_ms=med_orig["duration_ns"] / 1e6,
            oi=f_sp / (med_orig["hbm_read_bytes"] + med_orig["hbm_write_bytes"]),
            tflops=orig_tflops,
            attainment_pct=100.0 * orig_tflops / yref_tflops,
        ))
        roofline_points.append(dict(
            name=f"{FAMILY_LABELS[fam]} (WaveAlign)",
            flops=f_sp,
            hbm_bytes=med_wa["hbm_read_bytes"] + med_wa["hbm_write_bytes"],
            duration_ms=med_wa["duration_ns"] / 1e6,
            oi=f_sp / (med_wa["hbm_read_bytes"] + med_wa["hbm_write_bytes"]),
            tflops=wa_tflops,
            attainment_pct=100.0 * wa_tflops / yref_tflops,
        ))
    f_rand = 4.0 * rand_info["nnz_blocks"] * (128 ** 3)
    table1_rows.append(dict(
        Method="Random",
        Density_pct=100.0 * rand_info["density"],
        HBM_SOL_pct=rand_metrics["hbm_sol_pct"],
        L2_Hit_pct=rand_metrics["l2_hit_pct"],
    ))
    roofline_points.append(dict(
        name="Random (20%)",
        flops=f_rand,
        hbm_bytes=rand_metrics["hbm_read_bytes"] + rand_metrics["hbm_write_bytes"],
        duration_ms=rand_metrics["duration_ns"] / 1e6,
        oi=f_rand / (rand_metrics["hbm_read_bytes"] + rand_metrics["hbm_write_bytes"]),
        tflops=f_rand / (rand_metrics["duration_ns"] * 1e3),
        attainment_pct=100.0 * (f_rand / (rand_metrics["duration_ns"] * 1e3)) / yref_tflops,
    ))
    with (t1_dir / "table1.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table1_rows[0]))
        w.writeheader()
        w.writerows(table1_rows)
    save_json(t1_dir / "fig3_roofline.json", dict(yref_circular_dense_tflops=yref_tflops, table1=table1_rows, roofline_points=roofline_points))
    _plot_fig3(roofline_points, t1_dir / "fig3.pdf")
    _plot_fig12(fig12_summary, f12_dir / "fig12.pdf")

    # 3. Table II: All 8 methods live on fresh F401 XAttention (Events + 4-component costs + NCU SOL/L2)
    print("=== [F401 Suite 3/5] Running Table II (all 8 methods live: Events, Overheads, and NCU) ===", flush=True)
    t2_dir = out_dir / "table2"
    t2_dir.mkdir(exist_ok=True)
    t2_keys = [k for k, _ in TABLE2_METHODS]
    t2_events_json = t2_dir / "table2_events_and_costs.json"
    if not t2_events_json.exists():
        subprocess.run([
            sys.executable, "-u", str(Path(__file__)),
            "--worker-events", str(native_dir), "xattention", *t2_keys,
            "--samples", "3", "--worker-out", str(t2_events_json),
        ], check=True)
    t2_events = json.loads(t2_events_json.read_text())["methods"]
    t2_ncu = run_ncu(
        ncu_bin, t2_dir / "table2_all8",
        [f"wavealign_{k}" for k in t2_keys],
        ["--worker-sparse-ncu", str(native_dir), "xattention", *t2_keys, "--worker-out", str(t2_dir / "table2_ncu.worker.json")],
    )
    table2_rows = []
    for k, label in TABLE2_METHODS:
        ev = t2_events[k]
        nc = t2_ncu[f"wavealign_{k}"]
        table2_rows.append(dict(
            Method=label,
            Time_ms=ev["kernel_ms"],
            Speedup_wo_overhead=ev["speedup_wo_overhead"],
            Speedup_w_overhead=ev["speedup_w_overhead"],
            Overhead_ms=ev["overhead_ms"],
            Constructor_ms=ev["constructor_ms"],
            Q_gather_ms=ev["Q_gather_ms"],
            Mask_gather_ms=ev["mask_gather_ms"],
            Restore_ms=ev["restore_ms"],
            HBM_SOL_pct=nc["hbm_sol_pct"],
            L2_Hit_pct=nc["l2_hit_pct"],
            NCU_kernel_ms=nc["duration_ns"] / 1e6,
        ))
    with (t2_dir / "table2.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table2_rows[0]))
        w.writeheader()
        w.writerows(table2_rows)
    save_json(t2_dir / "table2_summary.json", table2_rows)

    # 4. Fig. 13: 4 families x 6 live ablation modes (Events + Overheads + NCU)
    print("=== [F401 Suite 4/5] Running Fig. 13 (4 families x 6 live ablation modes) ===", flush=True)
    f13_dir = out_dir / "fig13"
    f13_dir.mkdir(exist_ok=True)
    f13_keys = [k for k, _ in FIG13_MODES]
    fig13_rows = []
    for fam in FAMILIES:
        ev_json = f13_dir / f"{fam}_events.json"
        if not ev_json.exists():
            subprocess.run([
                sys.executable, "-u", str(Path(__file__)),
                "--worker-events", str(native_dir), fam, *f13_keys,
                "--samples", "3", "--worker-out", str(ev_json),
            ], check=True)
        ev_map = json.loads(ev_json.read_text())["methods"]
        nc_map = run_ncu(
            ncu_bin, f13_dir / f"{fam}_ncu6",
            [f"wavealign_{k}" for k in f13_keys],
            ["--worker-sparse-ncu", str(native_dir), fam, *f13_keys, "--worker-out", str(f13_dir / f"{fam}_ncu.worker.json")],
        )
        orig_ev_ms = ev_map["original"]["kernel_ms"]
        orig_hbm_read = nc_map["wavealign_original"]["hbm_read_bytes"]
        for k, label in FIG13_MODES:
            ev = ev_map[k]
            nc = nc_map[f"wavealign_{k}"]
            fig13_rows.append(dict(
                family=fam,
                family_label=FAMILY_LABELS[fam],
                mode=k,
                mode_label=label,
                event_kernel_ms=ev["kernel_ms"],
                overhead_ms=ev["overhead_ms"],
                norm_kernel_event=ev["kernel_ms"] / orig_ev_ms,
                norm_overhead_event=ev["overhead_ms"] / orig_ev_ms,
                norm_total_event=(ev["kernel_ms"] + ev["overhead_ms"]) / orig_ev_ms,
                l2_hit_pct=nc["l2_hit_pct"],
                hbm_read_gb=nc["hbm_read_bytes"] / 1e9,
                norm_hbm_read=nc["hbm_read_bytes"] / orig_hbm_read,
                ncu_kernel_ms=nc["duration_ns"] / 1e6,
            ))
    with (f13_dir / "fig13.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fig13_rows[0]))
        w.writeheader()
        w.writerows(fig13_rows)
    save_json(f13_dir / "fig13_summary.json", fig13_rows)
    _plot_fig13(fig13_rows, f13_dir / "fig13.pdf")
    print("=== [F401 Suite 5/5] ALL F401 SUITE EXPERIMENTS COMPLETED SUCCESSFULLY! ===", flush=True)


def _plot_fig3(points: list[dict], out_pdf: Path):
    from paper_plot_styles import plot_fig3_paper_style
    plot_fig3_paper_style(points, out_pdf)


def _plot_fig12(summary: dict, out_pdf: Path):
    from paper_plot_styles import plot_fig12_paper_style
    plot_fig12_paper_style(summary, out_pdf)


def _plot_fig13(rows: list[dict], out_pdf: Path):
    from paper_plot_styles import plot_fig13_paper_style
    plot_fig13_paper_style(rows, out_pdf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker-dense", nargs=4, metavar=("NATIVE_DIR", "MODE", "OVERLAY_DIR", "OUT_JSON"))
    parser.add_argument("--worker-sparse-ncu", nargs="+", metavar="ARG")
    parser.add_argument("--worker-events", nargs="+", metavar="ARG")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--worker-out", type=Path)
    args = parser.parse_args()

    if args.worker_dense:
        nd, mode, ov, oj = args.worker_dense
        worker_dense(Path(nd), mode, Path(ov), Path(oj))
        return
    if args.worker_sparse_ncu:
        nd, fam, *methods = args.worker_sparse_ncu
        worker_sparse_ncu(Path(nd), fam, methods, args.worker_out)
        return
    if args.worker_events:
        nd, fam, *methods = args.worker_events
        worker_events_and_costs(Path(nd), fam, methods, args.samples, args.worker_out)
        return
    if not (args.native_dir and args.out):
        parser.error("Provide --native-dir and --out for suite orchestration")
    orchestrate(args.native_dir.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
