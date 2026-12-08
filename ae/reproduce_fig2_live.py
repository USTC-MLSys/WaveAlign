"""Run Fig. 2 (Upper bound vs. actual attention kernel speedup gap G) 100% live from scratch on H100:

- Panel (a) LTX-2.3-22B (1920x1216, 32 heads, frames 601/801/1001/1201/1401 -> 173K..401K tokens):
  Fresh native step-0 captures (motion & static prompts, layers 0/24/47) + fresh circular-KV dense
  reference & 4 sparse selectors profiled under Nsight Compute (NCU).
- Panel (b) Wan2.1-T2V-14B (720x1280, 40 heads, frames 161/241/321/401 -> 148K..364K tokens):
  Combines native step-16/layer-24 captures with native step-0 (layers 0/20/39) captures
  at every evaluation length + circular-KV dense reference at every evaluation length, profiled under NCU.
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
import signal
import subprocess
import sys
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(AE_DIR))
sys.path.insert(0, str(AE_DIR / "table2_anchor"))

FAMILIES = ("minference", "flexprefill", "xattention", "sparge")
FAMILY_LABELS = {
    "minference": "MInference",
    "flexprefill": "FlexPrefill",
    "xattention": "XAttention",
    "sparge": "SpargeAttn",
}
LTX_LENGTHS = {601: 173280, 801: 230280, 1001: 287280, 1201: 344280, 1401: 401280}
WAN_LENGTHS = {161: 147600, 241: 219600, 321: 291600, 401: 363600}

LTX_PROMPTS = {
    "motion": dict(
        seed=123,
        prompt="A continuous cinematic tracking shot through a busy outdoor market. Pedestrians carrying colorful umbrellas cross in the foreground while cyclists weave through the crowd. The camera turns past rows of stalls and follows a red delivery bicycle moving into the distance. Natural daylight, realistic motion, coherent people and surroundings.",
    ),
    "static": dict(
        seed=42,
        prompt="A locked-off cinematic shot of a quiet garden courtyard. A stone fountain stands in the center, surrounded by potted plants and wooden chairs. Gentle water flows continuously and leaves sway slightly in a light breeze. Soft daylight, realistic details, stable camera and coherent surroundings.",
    ),
}

NCU_METRICS = {
    "dram__bytes_read.sum": "hbm_read_bytes",
    "dram__bytes_write.sum": "hbm_write_bytes",
    "gpu__time_duration.sum": "duration_ns",
    "lts__t_request_hit_rate.pct": "l2_hit_pct",
}


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def parse_ncu_multi(raw_csv: str, tags: list[str]) -> dict[str, dict[str, float]]:
    rows = list(csv.DictReader(io.StringIO(raw_csv)))
    out = {}
    for t in tags:
        sel = [
            r for r in rows
            if r.get("Metric Name") in NCU_METRICS
            and (len(tags) == 1 or any(f":{t}:" in str(v) for k, v in r.items() if "Range" in k))
        ]
        if len(sel) != len(NCU_METRICS) or len({(r["ID"], r["Kernel Name"]) for r in sel}) != 1:
            raise RuntimeError(f"NCU parse mismatch for {t}: got {len(sel)} rows")
        out[t] = {NCU_METRICS[r["Metric Name"]]: float(r["Metric Value"].replace(",", "")) for r in sel}
    return out


def run_ncu_worker(ncu_bin: str, prefix: Path, tags: list[str], worker_args: list[str], extra_env: dict | None = None) -> dict[str, dict[str, float]]:
    rep = prefix.with_suffix(".ncu-rep")
    csv_path = prefix.with_suffix(".csv")
    log_path = prefix.with_suffix(".ncu.log")
    if not (rep.exists() and csv_path.exists()):
        flags = [a for t in tags for a in ("--nvtx-include", f"{t}/")]
        cmd = [
            ncu_bin, "--nvtx", *flags, "--target-processes", "all",
            "--clock-control", "none", "--cache-control", "all",
            "--kernel-name-base", "function", "--kernel-name", "regex:.*FlashAttentionForwardSm90.*",
            "--metrics", ",".join(NCU_METRICS), "--export", str(rep),
            sys.executable, "-u", str(Path(__file__)), *worker_args,
        ]
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w") as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        raw = subprocess.check_output([ncu_bin, "--import", str(rep), "--page", "details", "--csv", "--print-units", "base"], text=True)
        csv_path.write_text(raw)
    else:
        raw = csv_path.read_text()
    return parse_ncu_multi(raw, tags)


# ---------------------------------------------------------------------------
# GPU Workers (invoked under NCU)
# ---------------------------------------------------------------------------
def _load_point_qkv(point_dir: Path, heads: int, length: int):
    import torch
    from qkv_codec import load
    meta = json.loads((point_dir / "metadata.json").read_text())
    tensors = []
    for name in ("q", "k", "v"):
        raw_file = point_dir / f"{name}.raw"
        zs_file = point_dir / f"{name}.bf16zs"
        if raw_file.is_file():
            x = torch.from_file(str(raw_file), shared=False, size=heads * length * 128, dtype=torch.bfloat16).reshape(1, heads, length, 128).cuda()
        elif zs_file.is_file():
            x = load(zs_file, meta["tensors"][name], device="cuda")
        else:
            raise FileNotFoundError(f"Missing {name} tensor in {point_dir}")
        tensors.append(x)
    return tensors[0], tensors[1], tensors[2], meta


def worker_reference(point_dir: Path, model_kind: str, overlay_dir: Path, out_json: Path):
    os.environ["UPPER_BOUND_REFERENCE_POOL_BLOCKS"] = "16"
    sys.path.insert(0, str(overlay_dir))
    import torch
    from flash_attn.cute import interface as fa
    assert Path(fa.__file__).resolve().is_relative_to(overlay_dir.resolve())
    from selectors_lib import build_circular_kv_tensors

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    heads = 32 if model_kind == "ltx" else 40
    meta = json.loads((point_dir / "metadata.json").read_text())
    n = meta["logical_length"]
    with torch.inference_mode():
        q_bhld, k_bhld, v_bhld, _ = _load_point_qkv(point_dir, heads, n)
        q = q_bhld.transpose(1, 2).contiguous()
        del q_bhld
        k, v, cols = build_circular_kv_tensors(k_bhld, v_bhld, n, pool_blocks=16, seed=42)
        del k_bhld, v_bhld
        out = torch.empty_like(q)
        flush = torch.empty(128 * 1024**2, device="cuda", dtype=torch.uint8)

        # Numerical check against FP32
        ids = torch.tensor([0, n // 2, n - 1], device="cuda")
        pq = q[:, ids].contiguous()
        po = fa._flash_attn_fwd(pq, k, v, causal=False, tile_mn=(128, 128), num_splits=1, block_sparse_tensors=None, return_lse=False)[0]
        for h in (0, heads // 2, heads - 1):
            scores = pq[0, :, h].float() @ k[0, :, h].float().T / math.sqrt(128)
            ref = scores.softmax(-1) @ v[0, :, h].float()
            rel = float(((po[0, :, h].float() - ref).abs().sum(-1) / ref.abs().sum(-1).clamp_min(1e-10)).max().item())
            assert rel < 0.03, f"Circular dense FP32 mismatch: {rel}"
        del pq, po

        fa._flash_attn_fwd(q, k, v, causal=False, tile_mn=(128, 128), num_splits=1, block_sparse_tensors=None, out=out, return_lse=False)
        torch.cuda.synchronize()
        flush.fill_(1)
        torch.cuda.synchronize()
        with torch.cuda.nvtx.range("fig2_dense_circular"):
            fa._flash_attn_fwd(q, k, v, causal=False, tile_mn=(128, 128), num_splits=1, block_sparse_tensors=None, out=out, return_lse=False)
            torch.cuda.synchronize()
    save_json(out_json, dict(status="passed", model_kind=model_kind, logical_length=n, heads=heads, sampled_head0=cols[0]))


def worker_sparse_position(point_dir: Path, model_kind: str, layer: int, masks_out_dir: Path, out_json: Path):
    import torch
    import torch.nn.functional as F
    from flash_attn.cute import interface as fa
    from kv_compact import compact_metadata
    from selectors_lib import build_selector_mask

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    heads = 32 if model_kind == "ltx" else 40
    meta = json.loads((point_dir / "metadata.json").read_text())
    n = meta["logical_length"]
    rows = math.ceil(n / 128)
    masks_out_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        q_bhld, k_bhld, v_bhld, _ = _load_point_qkv(point_dir, heads, n)
        # Verify online output probe if present
        probe_path = point_dir / "online_output_probe.pt"
        if probe_path.is_file() and model_kind == "ltx":
            rec = torch.load(probe_path, map_location="cpu", weights_only=True)
            ids = rec["query_indices"].cuda()
            pq = q_bhld.index_select(2, ids).transpose(1, 2).contiguous()
            replay = fa._flash_attn_fwd(pq, k_bhld.transpose(1, 2).contiguous(), v_bhld.transpose(1, 2).contiguous(), causal=False, tile_mn=(128, 128), num_splits=1, block_sparse_tensors=None, return_lse=False)[0]
            torch.testing.assert_close(replay, rec["output_blhd"].cuda(), atol=0.025, rtol=0.025)
            del pq, replay

        q = F.pad(q_bhld, (0, 0, 0, (-n) % 128)).transpose(1, 2).contiguous()
        k = k_bhld.transpose(1, 2).contiguous()
        v = v_bhld.transpose(1, 2).contiguous()
        out = torch.empty_like(q)
        flush = torch.empty(128 * 1024**2, device="cuda", dtype=torch.uint8)
        priority = torch.arange(rows - 1, -1, -1, device="cuda", dtype=torch.int32).expand(heads, -1).contiguous()

        fam_stats = {}
        for fam in FAMILIES:
            mask, params = build_selector_mask(fam, q_bhld, k_bhld, model_kind=model_kind, layer=layer, fig11_minference_budgets=False)
            assert mask.shape == (heads, rows, rows) and bool(mask.any(-1).all())
            raw = mask.cpu().numpy()
            np.savez_compressed(masks_out_dir / f"{fam}_mask.npz", shape=raw.shape, bits=np.packbits(raw, bitorder="little"))
            nnz = int(raw.sum())
            cells = int(raw.size)
            del raw

            md = compact_metadata(mask, priority)
            # Warmup + numerical spot check on 3 queries against FP32 masked softmax
            fa._flash_attn_fwd(q, k, v, causal=False, tile_mn=(128, 128), num_splits=1, block_sparse_tensors=md, out=out, return_lse=False)
            torch.cuda.synchronize()
            assert bool(torch.isfinite(out[:, :n]).all())
            qi = torch.tensor([0, n // 2, n - 1], device="cuda")
            tok_blk = torch.arange(n, device="cuda") // 128
            for h_chk in (0, heads // 2, heads - 1):
                sc = q_bhld[0, h_chk, qi].float() @ k_bhld[0, h_chk].float().T / math.sqrt(128)
                sup = mask[h_chk, qi // 128][:, tok_blk]
                exp = sc.masked_fill(~sup, -torch.inf).softmax(-1) @ v_bhld[0, h_chk].float()
                err = float(((out[0, qi, h_chk].float() - exp).abs().sum(-1) / exp.abs().sum(-1).clamp_min(1e-10)).max().item())
                assert err < 0.05, f"Sparse FP32 check failed for {fam}: {err}"

            flush.fill_(1)
            torch.cuda.synchronize()
            with torch.cuda.nvtx.range(f"fig2_{fam}"):
                fa._flash_attn_fwd(q, k, v, causal=False, tile_mn=(128, 128), num_splits=1, block_sparse_tensors=md, out=out, return_lse=False)
                torch.cuda.synchronize()

            fam_stats[fam] = dict(nnz=nnz, cells=cells, density=nnz / cells, parameters=params)
            del md, mask

    save_json(out_json, dict(status="passed", model_kind=model_kind, layer=layer, logical_length=n, heads=heads, families=fam_stats))


# ---------------------------------------------------------------------------
# Capture Helpers (LTX step-0 & Wan step-0)
# ---------------------------------------------------------------------------
def capture_ltx_step0(
    prompt_key: str,
    frames: int,
    length: int,
    captures_dir: Path,
    ltx_source: Path,
    wan_python: Path,
    ltx_model: Path,
    fa4_overlay: Path,
    cutlass_pkg: Path,
) -> Path:
    job_id = f"{prompt_key}_f{frames}"
    folder = captures_dir / job_id
    done = folder / "capture_progress.json"
    if done.is_file() and json.loads(done.read_text()).get("status") == "complete":
        return folder
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    pinfo = LTX_PROMPTS[prompt_key]
    contract = dict(
        model=str(ltx_model),
        frames=frames,
        height=1920,
        width=1216,
        logical_length=length,
        heads=32,
        head_dim=128,
        layers=48,
        denoise_steps=40,
        capture_steps=[0],
        capture_layers=[0, 24, 47],
        guidance_scale=3.0,
        seed=pinfo["seed"],
        fps=24,
        prompt=pinfo["prompt"],
        trajectory="LTX-2.3 dense FA4, CFG3.0, step0 of original40-step schedule; positive video self-attention",
        capture_position="post QK norm and RoPE; pre video self-attention",
        expected_points=3,
        output_probe_queries=16,
        name=job_id,
        memory_policy=dict(RoPE_token_chunk=8192, attention_length=f"fullnative{length}"),
    )
    save_json(folder / "contract.json", contract)
    env = os.environ.copy()
    for k in list(env):
        if k.startswith(("VLLM_", "SPARSE_", "SPARGE_", "XATTN_", "WAN_CAPTURE_", "LTX_CAPTURE_")):
            del env[k]
    env.update(
        PYTHONPATH=os.pathsep.join([str(ltx_source), str(fa4_overlay), str(cutlass_pkg)]),
        LTX_CAPTURE_DIR=str(folder),
        CUDA_VISIBLE_DEVICES="0",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        DIFFUSION_ATTENTION_BACKEND="FLASH_ATTN",
        SPARSE_MODE="dense",
        VLLM_DENSE_ATTENTION_BACKEND="fa4",
        TUNE_MODE="0",
        TORCH_COMPILE_DISABLE="1",
        VLLM_OMNI_SKIP_DUMMY_RUN="1",
        VLLM_RPC_BASE_PATH="/tmp",
        VLLM_BASE_NUM_LAYERS="48",
        VLLM_NUM_LAYERS="48",
        VLLM_BLOCK_M="128",
        VLLM_BLOCK_N="128",
        VLLM_BENCH_SKIP_SAVE="1",
        VLLM_BENCH_TINY_OUTPUT="1",
        VLLM_OMNI_DEFER_PIN_CPU_MEMORY="1",
        VLLM_OMNI_DEFER_PIN_TRIM="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    cmd = [
        str(wan_python), str(ltx_source / "text_to_video.py"),
        "--model", str(ltx_model),
        "--model-class-name", "LTX23Pipeline",
        "--prompt", pinfo["prompt"],
        "--seed", str(pinfo["seed"]),
        "--height", "1920", "--width", "1216",
        "--num-frames", str(frames),
        "--num-inference-steps", "40",
        "--guidance-scale", "3.0",
        "--fps", "24",
        "--enable-layerwise-offload", "--enforce-eager",
        "--output-type", "latent", "--skip-save", "--force-exit-after-save",
        "--output", str(folder / "unused.mp4"),
    ]
    print(f"[FIG2_LTX_CAPTURE] {job_id} (L={length}, step 0, layers 0/24/47) -> {folder / 'generation.log'}", flush=True)
    with (folder / "generation.log").open("w") as log:
        subprocess.run(cmd, cwd=str(ltx_source), env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    assert json.loads(done.read_text())["completed"] == 3
    return folder


def capture_wan_step0(
    frames: int,
    length: int,
    captures_dir: Path,
    wan_source: Path,
    wan_python: Path,
    wan_model: Path,
    fa4_overlay: Path,
    cutlass_pkg: Path,
) -> Path:
    folder = captures_dir / f"wan_s0_F{frames}"
    done = folder / "capture_progress.json"
    if done.is_file() and json.loads(done.read_text()).get("completed") == 3:
        return folder
    captures_dir.mkdir(parents=True, exist_ok=True)
    settings = json.loads((AE_DIR / "evidence/fig11-f401-capture-settings.json").read_text())
    config = dict(
        settings,
        frames=frames,
        logical_length=length,
        model=str(wan_model),
        capture_steps=[0],
        capture_layers=[0, 20, 39],
        capture_cfg_branches=["positive"],
        expected_points=3,
        output_probe_queries=8,
        reserve_bytes=2 * 1024**3,
    )
    attempt = Path(tempfile.mkdtemp(dir=captures_dir, prefix=f".wan_s0_F{frames}-"))
    save_json(attempt / "contract.json", config)
    env = os.environ.copy()
    env.update(
        WAN_CAPTURE_DIR=str(attempt),
        VLLM_OMNI_SKIP_DUMMY_RUN="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_MODE="no_reorder",
        SPARSE_MODE="xattn",
        PYTHONPATH=os.pathsep.join([str(wan_source), str(fa4_overlay), str(cutlass_pkg)]),
    )
    cmd = [
        str(wan_python), str(wan_source / "text_to_video.py"),
        "--model", str(wan_model),
        "--prompt", config["prompt"],
        "--seed", str(config["seed"]),
        "--height", "720", "--width", "1280",
        "--num-frames", str(frames),
        "--num-inference-steps", "40",
        "--guidance-scale", str(config["guidance_scale"]),
        "--guidance-scale-high", str(config["guidance_scale_high"]),
        "--flow-shift", str(config["flow_shift"]),
        "--enable-layerwise-offload", "--enforce-eager",
        "--output", str(attempt / "video.mp4"),
    ]
    print(f"[FIG2_WAN_STEP0] F{frames} (L={length}, step 0, layers 0/20/39) -> {attempt / 'generation.log'}", flush=True)
    with (attempt / "generation.log").open("x") as log:
        proc = subprocess.Popen(cmd, cwd=str(wan_source), env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while not (attempt / "capture_progress.json").exists() or json.loads((attempt / "capture_progress.json").read_text()).get("completed", 0) < 3:
                if proc.poll() is not None:
                    raise RuntimeError(f"Wan step-0 capture F{frames} exited {proc.returncode}")
                time.sleep(2)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
    if folder.exists():
        shutil.rmtree(folder)
    attempt.rename(folder)
    return folder


# ---------------------------------------------------------------------------
# Main Fig. 2 Orchestrator & Plotter
# ---------------------------------------------------------------------------
def plot_fig2(selected_rows: list[dict], out_pdf: Path):
    from paper_plot_styles import plot_fig2_paper_style
    plot_fig2_paper_style(selected_rows, out_pdf)


def orchestrate(args):
    from runtime_sources import ensure_fa4_bridge, ensure_runtime_tree, resolve_wan_python
    from selectors_lib import prepare_circular_dense_backend

    ncu_bin = shutil.which("ncu")
    if not ncu_bin:
        raise RuntimeError("ncu not found in PATH")

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    overlay_dir = prepare_circular_dense_backend(out / "circular_backend_overlay")
    ltx_source = ensure_runtime_tree("ltx_step0", args.ltx_source)
    wan_source = ensure_runtime_tree("wan_capture", args.wan_source)
    wan_python = resolve_wan_python(args.wan_python)
    fa4_overlay, cutlass_pkg = ensure_fa4_bridge(args.fa4_overlay, args.cutlass_pkg)
    all_cells = []

    # --- PART A: LTX-2.3 (5 native evaluation lengths x 2 prompts x 3 layers x 4 methods = 120 cells + 5 references) ---
    ltx_cap_root = out / "ltx_captures"
    ltx_prof_root = out / "ltx_profiles"
    for frames, length in sorted(LTX_LENGTHS.items()):
        ref_prefix = ltx_prof_root / f"ref_n{length}"
        ref_ms = None
        for pkey in ("motion", "static"):
            marker = ltx_prof_root / f"done_{pkey}_f{frames}.json"
            if marker.is_file():
                saved = json.loads(marker.read_text())
                if pkey == "motion":
                    ref_ms = saved["ref_ms"]
                all_cells.extend(saved["cells"])
                continue

            cap_folder = capture_ltx_step0(
                pkey, frames, length, ltx_cap_root,
                ltx_source, wan_python,
                args.ltx_model.resolve(), fa4_overlay, cutlass_pkg,
            )
            if pkey == "motion":
                p24 = cap_folder / "step00_layer24_positive"
                ref_ncu = run_ncu_worker(
                    ncu_bin, ref_prefix, ["fig2_dense_circular"],
                    ["--worker-ref", str(p24), "ltx", str(overlay_dir), str(ref_prefix.with_suffix(".worker.json"))],
                )["fig2_dense_circular"]
                ref_ms = ref_ncu["duration_ns"] / 1e6

            assert ref_ms is not None
            job_cells = []
            for layer in (0, 24, 47):
                pdir = cap_folder / f"step00_layer{layer:02d}_positive"
                pos_id = f"ltx_{pkey}_f{frames}_s00_l{layer:02d}"
                pos_prefix = ltx_prof_root / pos_id
                w_json = pos_prefix.with_suffix(".worker.json")
                tags = [f"fig2_{f}" for f in FAMILIES]
                ncu_map = run_ncu_worker(
                    ncu_bin, pos_prefix, tags,
                    ["--worker-sparse", str(pdir), "ltx", str(layer), str(out / "masks" / pos_id), str(w_json)],
                )
                winfo = json.loads(w_json.read_text())["families"]
                for fam in FAMILIES:
                    st = winfo[fam]
                    nc = ncu_map[f"fig2_{fam}"]
                    kms = nc["duration_ns"] / 1e6
                    rho = st["density"]
                    s_act = ref_ms / kms
                    gap = (1.0 / rho) / s_act
                    job_cells.append(dict(
                        id=f"{pos_id}_{fam}", model="LTX-2.3", prompt=pkey, frames=frames,
                        step=0, layer=layer, family=fam, method=FAMILY_LABELS[fam],
                        logical_length=length, scope="native_evaluation_length", heads=32,
                        density=rho, density_pct=100.0 * rho, kernel_ms=kms, reference_kernel_ms=ref_ms,
                        compute_proportional_speedup=1.0 / rho, actual_speedup=s_act, gap=gap,
                        l2_hit_pct=nc["l2_hit_pct"], hbm_read_bytes=nc["hbm_read_bytes"],
                    ))
                    print(f"[FIG2_LTX] {pos_id}_{fam:<12} rho={100*rho:.2f}% kernel={kms:.2f}ms ref={ref_ms:.2f}ms gap={gap:.4f}", flush=True)

            # Release temporary uncompressed .raw scratch after permanent metadata/probes/masks/NCU are saved
            for layer in (0, 24, 47):
                pdir = cap_folder / f"step00_layer{layer:02d}_positive"
                for tname in ("q", "k", "v"):
                    rf = pdir / f"{tname}.raw"
                    if rf.exists():
                        rf.unlink()
            save_json(marker, dict(ref_ms=ref_ms, cells=job_cells))
            all_cells.extend(job_cells)

    # --- PART B: Wan2.1-T2V-14B (4 native lengths: step 16/layer 24 + step 0/layers 0,20,39) ---
    wan_cap_root = out / "wan_step0_captures"
    wan_prof_root = out / "wan_profiles"
    for frames, length in sorted(WAN_LENGTHS.items()):
        marker = wan_prof_root / f"done_wan_F{frames}.json"
        if marker.is_file():
            all_cells.extend(json.loads(marker.read_text())["cells"])
            continue

        s16_pdir = args.wan_fig11_root.resolve() / f"F{frames}" / "step16_layer24_positive"
        assert (s16_pdir / "metadata.json").is_file(), f"Missing native Wan F{frames} at {s16_pdir}"
        s0_folder = capture_wan_step0(
            frames, length, wan_cap_root,
            wan_source, wan_python,
            args.wan_model.resolve(), fa4_overlay, cutlass_pkg,
        )

        ref_prefix = wan_prof_root / f"ref_wan_n{length}"
        ref_ncu = run_ncu_worker(
            ncu_bin, ref_prefix, ["fig2_dense_circular"],
            ["--worker-ref", str(s16_pdir), "wan", str(overlay_dir), str(ref_prefix.with_suffix(".worker.json"))],
        )["fig2_dense_circular"]
        ref_ms = ref_ncu["duration_ns"] / 1e6

        positions = [
            (0, 0, s0_folder / "step00_layer00_positive"),
            (0, 20, s0_folder / "step00_layer20_positive"),
            (0, 39, s0_folder / "step00_layer39_positive"),
            (16, 24, s16_pdir),
        ]
        wan_cells = []
        for step, layer, pdir in positions:
            pos_id = f"wan_native_f{frames}_s{step:02d}_l{layer:02d}"
            pos_prefix = wan_prof_root / pos_id
            w_json = pos_prefix.with_suffix(".worker.json")
            tags = [f"fig2_{f}" for f in FAMILIES]
            ncu_map = run_ncu_worker(
                ncu_bin, pos_prefix, tags,
                ["--worker-sparse", str(pdir), "wan", str(layer), str(out / "masks" / pos_id), str(w_json)],
            )
            winfo = json.loads(w_json.read_text())["families"]
            for fam in FAMILIES:
                st = winfo[fam]
                nc = ncu_map[f"fig2_{fam}"]
                kms = nc["duration_ns"] / 1e6
                rho = st["density"]
                s_act = ref_ms / kms
                gap = (1.0 / rho) / s_act
                wan_cells.append(dict(
                    id=f"{pos_id}_{fam}", model="Wan2.1-14B", prompt="boxing_cats", frames=frames,
                    step=step, layer=layer, family=fam, method=FAMILY_LABELS[fam],
                    logical_length=length, scope="native_evaluation_length", heads=40,
                    density=rho, density_pct=100.0 * rho, kernel_ms=kms, reference_kernel_ms=ref_ms,
                    compute_proportional_speedup=1.0 / rho, actual_speedup=s_act, gap=gap,
                    l2_hit_pct=nc["l2_hit_pct"], hbm_read_bytes=nc["hbm_read_bytes"],
                ))
                print(f"[FIG2_WAN] {pos_id}_{fam:<12} rho={100*rho:.2f}% kernel={kms:.2f}ms ref={ref_ms:.2f}ms gap={gap:.4f}", flush=True)

        save_json(marker, dict(ref_ms=ref_ms, cells=wan_cells))
        all_cells.extend(wan_cells)

    # Select maximum gap G per (model, logical_length, family)
    grouped = {}
    for cell in all_cells:
        key = (cell["model"], cell["logical_length"], cell["family"])
        if key not in grouped or cell["gap"] > grouped[key]["gap"]:
            grouped[key] = cell
    selected = [
        dict(
            model=r["model"],
            logical_length=r["logical_length"],
            family=r["family"],
            method=r["method"],
            actual_speedup=r["actual_speedup"],
            theoretical_speedup=r["compute_proportional_speedup"],
            gap=r["gap"],
        )
        for r in sorted(grouped.values(), key=lambda x: (x["model"], x["family"], x["logical_length"]))
    ]
    assert len(selected) == 36, f"Expected 36 selected points (5*4 LTX + 4*4 Wan), got {len(selected)}"

    with (out / "fig2_live.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(selected[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(selected)
    plot_fig2(selected, out / "fig2_live.pdf")
    print("=== [FIG2] ALL 36 NATIVE MAX-GAP POINTS COMPLETED SUCCESSFULLY! ===", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-ref", nargs=4, metavar=("POINT_DIR", "MODEL_KIND", "OVERLAY_DIR", "OUT_JSON"))
    parser.add_argument("--worker-sparse", nargs=5, metavar=("POINT_DIR", "MODEL_KIND", "LAYER", "MASKS_DIR", "OUT_JSON"))
    default_out = Path(os.environ.get("OUT", str(AE_DIR / "outputs/h100_results")))
    default_n = Path(os.environ.get("N", str(AE_DIR / "outputs/fig11-native")))
    parser.add_argument("--out", type=Path, default=default_out / "fig2")
    parser.add_argument("--ltx-source", type=Path, default=None)
    parser.add_argument("--ltx-model", type=Path, default=Path(os.environ.get("LTX_MODEL", str(AE_DIR.parent / "models/LTX-2.3-D"))))
    parser.add_argument("--wan-source", type=Path, default=None)
    parser.add_argument("--wan-model", type=Path, default=Path(os.environ.get("WAN_MODEL", str(AE_DIR.parent / "models/Wan2.1-D"))))
    parser.add_argument("--wan-fig11-root", type=Path, default=default_n)
    parser.add_argument("--wan-python", type=Path, default=None)
    parser.add_argument("--fa4-overlay", type=Path, default=None)
    parser.add_argument("--cutlass-pkg", type=Path, default=None)
    args = parser.parse_args()

    if args.worker_ref:
        pd, mk, ov, oj = args.worker_ref
        worker_reference(Path(pd), mk, Path(ov), Path(oj))
        return
    if args.worker_sparse:
        pd, mk, lyr, md, oj = args.worker_sparse
        worker_sparse_position(Path(pd), mk, int(lyr), Path(md), Path(oj))
        return
    orchestrate(args)


if __name__ == "__main__":
    main()
