"""Run Fig. 5 live from scratch: fresh Wan2.1-T2V-14B (F401, 720x1280) generation through Step 22,
computing all 4 selectors' per-wave K/V footprint and NNZ imbalance online at Steps 3, 13, and 22.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AE_DIR = Path(__file__).resolve().parent
VENDOR_DIR = AE_DIR / "vendor"
STEPS = (3, 13, 22)  # 1-based paper step labels -> 0-based step_index (2, 12, 21)
METHODS = ("xattention", "minference", "flexprefill", "sparge")
NAMES = ("XAttention", "MInference", "FlexPrefill", "SpargeAttn")

CAPTURE_HOOK_CODE = '''"""Live streaming wave census hook for Fig. 5 (Steps 3, 13, 22 across all 40 layers x 40 heads)."""
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from kv_compact import compact_metadata
from flash_attn.cute import interface as fa

AE_DIR = Path(os.environ["WAVEALIGN_AE_DIR"])
sys.path.insert(0, str(AE_DIR))
from selectors_lib import get_xattn_estimator, VENDOR_DIR

DIRECTORY = Path(os.environ["WAN_CAPTURE_DIR"])
CONTRACT = json.loads((DIRECTORY / "contract.json").read_text())
TARGET_STEP_INDICES = set(CONTRACT["statistics_steps"])
CONTEXT, COMPLETED, SEEN, WRITERS, MODS = {}, set(), set(), {}, {}
STARTED = time.monotonic()


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=2) + "\\n")
    tmp.replace(path)


def _load(name, p):
    if name not in MODS:
        spec = importlib.util.spec_from_file_location(name, p)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        MODS[name] = m
    return MODS[name]


@torch.inference_mode()
def build_census_mask(q, k, family, layer):
    # q, k are [1, L, 40, 128] BLHD bfloat16
    heads, length = q.shape[2], q.shape[1]
    columns = math.ceil(length / 128)
    diagonal = torch.arange(columns, device=q.device)
    if family == "xattention":
        est = get_xattn_estimator()
        mask = torch.zeros((heads, columns, columns), dtype=torch.bool, device=q.device)
        qb, kb = q.transpose(1, 2), k.transpose(1, 2)
        for first in range(0, heads, 4):
            qq, kk = qb[:, first:first + 4].contiguous(), kb[:, first:first + 4].contiguous()
            scores, selected = est(
                qq, kk, block_size=128, stride=8, threshold=0.7, norm=1,
                chunk_size=4096, use_triton=True, causal=False, kdb=1,
                keep_sink=False, keep_recent=False,
            )
            mask[first:first + 4].copy_(selected[0, :, :columns, :columns].bool())
            del scores, selected, qq, kk
    elif family == "sparge":
        sp = _load("fig5_sparge", VENDOR_DIR / "sparge_helper.py")
        if "sparge_params" not in MODS:
            MODS["sparge_params"] = json.loads((VENDOR_DIR / "SPARGE_PARAMETERS.json").read_text())["parameters"]
        prof = MODS["sparge_params"][str(layer)]
        sim = torch.as_tensor(prof["simthreshd1"], device=q.device)
        cdf = torch.as_tensor(prof["cdfthreshd"], device=q.device)
        mask = torch.zeros((heads, columns, columns), dtype=torch.bool, device=q.device)
        qb, kb = q.transpose(1, 2), k.transpose(1, 2)
        for first in range(0, heads, 4):
            qq, kk = qb[:, first:first + 4].contiguous(), kb[:, first:first + 4].contiguous()
            part = sp.get_block_map_meansim(
                qq, kk, is_causal=False, BLKQ=128, BLKK=128,
                simthreshd1=sim[first:first + 4], cdfthreshd=cdf[first:first + 4],
                topk=None, return_lut=False, attention_sink=True,
            )[0]
            mask[first:first + 4].copy_(part.bool())
            del part, qq, kk
    elif family == "minference":
        mi = _load("fig5_mi_census", VENDOR_DIR / "minference_census_selector.py")
        mask, _ = mi.build_mask(q.transpose(1, 2), k.transpose(1, 2), top_k=2400)
    elif family == "flexprefill":
        flex = _load("fig5_flex", VENDOR_DIR / "flexprefill_noncausal_selector.py")
        mask = torch.zeros((heads, columns, columns), dtype=torch.bool, device=q.device)
        ids = flex.select_noncausal_flexprefill_blocks(q, k, gamma=0.7, tau=0.2, min_budget=16, max_budget=None)[0]
        for h, selected in enumerate(ids):
            mask[h].view(-1)[selected] = True
        del ids
    else:
        raise ValueError(family)
    mask[:, diagonal, diagonal] = True
    return mask.contiguous()


def compute_wave_metrics_gpu(mask, length, block=128, wave_rows=132, dim=128, element_bytes=2, l2_bytes=52428800):
    columns = (length + block - 1) // block
    waves = (length // block) // wave_rows
    valid_tokens = np.minimum(block, length - block * np.arange(columns))
    kv_bytes = valid_tokens.astype(np.int64) * dim * element_bytes * 2
    heads = mask.shape[0]
    row_nnz = mask.sum(dim=2).cpu().numpy()
    grouped = mask[:, :waves * wave_rows].reshape(heads, waves, wave_rows, columns)
    union = grouped.any(dim=2)
    weights = torch.as_tensor(kv_bytes, device=mask.device)
    counts = union.sum(dim=2).cpu().numpy()
    footprint = (union.to(torch.int64) * weights).sum(dim=2).cpu().numpy()
    nnz = row_nnz[:, :waves * wave_rows].reshape(heads, waves, wave_rows)
    mean = nnz.mean(axis=2)
    return dict(
        union_blocks=counts,
        footprint_bytes=footprint,
        kv_ratio=footprint / l2_bytes,
        KV_coverage_pct=footprint / kv_bytes.sum() * 100.0,
        nnz_mean=mean,
        nnz_max=nnz.max(axis=2),
        nnz_max_over_mean=nnz.max(axis=2) / mean,
        nnz_cv=nnz.std(axis=2) / mean,
    ), waves


def write_wave_rows(rows):
    if "wave" not in WRITERS:
        p = DIRECTORY / "WAVE_METRICS.csv"
        fh = p.open("w", newline="")
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        WRITERS["wave"] = (fh, w)
    fh, w = WRITERS["wave"]
    w.writerows(rows)
    fh.flush()


def set_step(step, timestep, scheduler):
    assert len(scheduler.timesteps) == 40
    CONTEXT.clear()
    CONTEXT.update(step_index=int(step), step_label=int(step) + 1, timestep=float(timestep.item()), cfg_branch=None)
    print(f"[FIG5_STEP] step_label={step + 1}/{CONTRACT['run_steps']} (step_index={step})", flush=True)


def start_forward(model, branch):
    CONTEXT["cfg_branch"] = branch
    for layer, item in enumerate(model.blocks):
        item.attn1._qkv_capture_layer = layer


@torch.inference_mode()
def sparse_attention(q, k, v, mask):
    qlen = q.shape[1]
    if qlen % 128:
        q = F.pad(q, (0, 0, 0, 0, 0, (-qlen) % 128))
    heads, _, columns = mask.shape
    priority = torch.arange(columns - 1, -1, -1, device=mask.device, dtype=torch.int32)[None].expand(heads, -1).contiguous()
    md = compact_metadata(mask, priority)
    out = fa._flash_attn_fwd(q.contiguous(), k.contiguous(), v.contiguous(), causal=False, tile_mn=(128, 128), num_splits=1, block_sparse_tensors=md, return_lse=False)[0]
    return out[:, :qlen]


@torch.inference_mode()
def attention(module, q, k, v, attn_metadata=None):
    layer = getattr(module, "_qkv_capture_layer", None)
    step, branch = CONTEXT["step_index"], CONTEXT["cfg_branch"]
    key = (step, layer, branch)
    assert key not in SEEN
    mask = build_census_mask(q, k, "xattention", layer)
    if branch == "positive" and step in TARGET_STEP_INDICES:
        for fam in ("xattention", "sparge", "minference", "flexprefill"):
            m = mask if fam == "xattention" else build_census_mask(q, k, fam, layer)
            metric, waves = compute_wave_metrics_gpu(m, CONTRACT["logical_length"])
            if step == min(TARGET_STEP_INDICES) and layer == 0:
                # Cross-verify GPU reduction against independent NumPy reduction
                raw = m.cpu().numpy()
                u_cpu = raw[:, :waves * 132].reshape(40, waves, 132, raw.shape[2]).any(axis=2)
                np.testing.assert_array_equal(metric["union_blocks"], u_cpu.sum(axis=2))
            rows = []
            for h in range(40):
                for w_idx in range(waves):
                    r = dict(step_index=step, step_label=step + 1, layer=layer, method=fam, cfg_branch="positive", head=h, wave=w_idx, rows=132, full_wave=True)
                    r.update({k_name: metric[k_name][h, w_idx].item() for k_name in metric})
                    rows.append(r)
            write_wave_rows(rows)
            if fam != "xattention":
                del m
        COMPLETED.add((step, layer))
        if (layer + 1) % 10 == 0:
            print(f"[FIG5_CENSUS] step_label={step + 1} layer={layer + 1}/40 completed_positions={len(COMPLETED)}/{CONTRACT['expected_statistical_positions']}", flush=True)
    out = sparse_attention(q, k, v, mask)
    SEEN.add(key)
    return out


def step_done(step):
    atomic_json(DIRECTORY / "PROGRESS.json", dict(completed_step_index=step, completed_positions=len(COMPLETED), utc=now()))


def finish():
    for fh, _ in WRITERS.values():
        fh.close()
    assert len(COMPLETED) == CONTRACT["expected_statistical_positions"], (len(COMPLETED), CONTRACT["expected_statistical_positions"])
    atomic_json(DIRECTORY / "RUNTIME_COMPLETE.json", dict(
        status="PASS",
        utc=now(),
        completed_steps=CONTRACT["run_steps"],
        statistical_positions=len(COMPLETED),
        fresh_masks=4 * len(COMPLETED),
        wall_seconds=time.monotonic() - STARTED,
    ))
'''


def summarize_and_plot(csv_path: Path, out_dir: Path):
    count = 40 * 40 * 21
    values = {(m, s): np.full((count, 2), np.nan) for m in METHODS for s in STEPS}
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            step = int(row["step_label"])
            if step not in STEPS:
                continue
            layer, head, wave = int(row["layer"]), int(row["head"]), int(row["wave"])
            dst = values[row["method"], step]
            idx = (layer * 40 + head) * 21 + wave
            kv = int(row["footprint_bytes"]) / (50 * 1024**2)
            nnz = int(row["nnz_max"]) / float(row["nnz_mean"])
            dst[idx] = (kv, nnz)
    results = []
    for (method, step), data in values.items():
        if not np.isfinite(data).all():
            raise RuntimeError(f"Missing waves for {method} step {step}")
        results.append(dict(
            method=method,
            step=step,
            waves=count,
            kv_median=float(np.median(data[:, 0])),
            exceeds_l2_pct=float(100.0 * np.mean(data[:, 0] > 1.0)),
            nnz_median=float(np.median(data[:, 1])),
        ))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fig5_live.json").write_text(json.dumps(dict(groups=results), indent=2) + "\n")
    from paper_plot_styles import plot_fig5_paper_style
    plot_fig5_paper_style(csv_path, out_dir / "fig5_live.pdf")
    for k in ("kv_median", "exceeds_l2_pct", "nnz_median"):
        print(f"[FIG5_SUMMARY] {k}: min={min(r[k] for r in results):.4f}, max={max(r[k] for r in results):.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_out = Path(os.environ.get("OUT", str(AE_DIR / "outputs/h100_results")))
    parser.add_argument("--out", type=Path, default=default_out / "fig5")
    parser.add_argument("--census-source", type=Path, default=None,
                        help="Optional instrumented Wan source dir supporting WAVE_CENSUS_RUN_STEPS (auto-materialized if omitted)")
    parser.add_argument("--wan-python", type=Path, default=None)
    parser.add_argument("--model", type=Path, default=Path(os.environ.get("WAN_MODEL", str(AE_DIR.parent / "models/Wan2.1-D"))))
    parser.add_argument("--fa4-overlay", type=Path, default=None)
    parser.add_argument("--cutlass-pkg", type=Path, default=None)
    args = parser.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    complete_file = out / "RUNTIME_COMPLETE.json"
    if not complete_file.exists():
        import shutil
        from runtime_sources import ensure_fa4_bridge, ensure_runtime_tree, resolve_wan_python

        src_root = ensure_runtime_tree("wan_census", args.census_source)
        wan_python = resolve_wan_python(args.wan_python)
        fa4_overlay, cutlass_pkg = ensure_fa4_bridge(args.fa4_overlay, args.cutlass_pkg)

        hook_dir = out / "hook"
        hook_dir.mkdir(exist_ok=True)
        (hook_dir / "capture_runtime.py").write_text(CAPTURE_HOOK_CODE)
        for fname in ("text_to_video.py", "kv_compact.py", "qkv_codec.py", "wave_metrics.py"):
            if (src_root / fname).is_file():
                shutil.copy2(src_root / fname, hook_dir / fname)
        for dname in ("vllm_omni", "official_xattention"):
            dst = hook_dir / dname
            if dst.exists() or dst.is_symlink():
                if dst.is_symlink() or dst.is_file():
                    dst.unlink()
                else:
                    shutil.rmtree(dst)
            dst.symlink_to(src_root / dname)
        settings = json.loads((AE_DIR / "evidence/fig11-f401-capture-settings.json").read_text())
        stat_steps = [s - 1 for s in STEPS]  # [2, 12, 21]
        contract = dict(
            frames=401,
            height=720,
            width=1280,
            logical_length=363600,
            heads=40,
            head_dim=128,
            layers=40,
            denoise_steps=40,
            run_steps=max(STEPS),  # 22 steps (indices 0..21)
            statistics_steps=stat_steps,
            expected_statistical_positions=len(stat_steps) * 40,
            guidance_scale=settings["guidance_scale"],
            guidance_scale_high=settings["guidance_scale_high"],
            seed=settings["seed"],
            flow_shift=settings["flow_shift"],
            prompt=settings["prompt"],
            model=str(args.model.resolve()),
        )
        (out / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
        env = os.environ.copy()
        py_paths = [
            str(hook_dir),
            str(fa4_overlay),
            str(cutlass_pkg),
        ]
        env.update(
            PYTHONPATH=os.pathsep.join(py_paths),
            WAVEALIGN_AE_DIR=str(AE_DIR),
            WAN_CAPTURE_DIR=str(out),
            WAVE_CENSUS_RUN_STEPS=str(contract["run_steps"]),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            VLLM_OMNI_SKIP_DUMMY_RUN="1",
            VLLM_MODE="no_reorder",
            SPARSE_MODE="xattn",
            TORCH_COMPILE_DISABLE="1",
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        )
        cmd = [
            str(wan_python), "-u", str(hook_dir / "text_to_video.py"),
            "--model", contract["model"],
            "--prompt", contract["prompt"],
            "--seed", str(contract["seed"]),
            "--height", "720", "--width", "1280", "--num-frames", "401",
            "--num-inference-steps", "40",
            "--guidance-scale", str(contract["guidance_scale"]),
            "--guidance-scale-high", str(contract["guidance_scale_high"]),
            "--flow-shift", str(contract["flow_shift"]),
            "--enable-layerwise-offload", "--enforce-eager",
            "--output-type", "latent", "--skip-save", "--force-exit-after-save",
            "--output", str(out / "unused.mp4"),
        ]
        print(f"Launching live Fig. 5 Wan2.1-14B F401 22-step wave census -> {out / 'generation.log'}", flush=True)
        with (out / "generation.log").open("w") as log:
            subprocess.run(cmd, cwd=str(hook_dir), env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    summarize_and_plot(out / "WAVE_METRICS.csv", out)


if __name__ == "__main__":
    main()
