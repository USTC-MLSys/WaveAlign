#!/usr/bin/env python3
"""Reproduce Table III E2E video generation quality & consistency metrics on H100.

Supports configurable execution modes:
  --mode full               Run all 20 Penguin Video Benchmark prompts across both models
                            (Wan2.1-T2V-14B & LTX2.3-22B) x 5 rows = 200 full 40-step videos.
  --mode subset             Run a configurable prompt subset (default: --num-prompts 2,
                            Penguin #1 and #8 -> 20 full 40-step decoded 480px81f videos)
                            and verify exact output/metric preservation + all 5 quality metrics.
"""
from __future__ import annotations

import argparse
import ast
import csv
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

AE_DIR = Path(__file__).resolve().parent
if str(AE_DIR) not in sys.path:
    sys.path.insert(0, str(AE_DIR))
VENDOR_T3 = AE_DIR / "vendor/table3_eval"

MODES = ["dense", "xattention_original", "xattention_svd", "sparge_original", "sparge_svd"]
MODE_TO_PAPER_LABEL = {
    "dense": "Dense",
    "xattention_original": "XAttn",
    "xattention_svd": "XAttn+WaveAlign",
    "sparge_original": "Sparge",
    "sparge_svd": "Sparge+WaveAlign",
}
MODEL_TO_PAPER_LABEL = {
    "wan21": "Wan2.1-T2V-14B",
    "ltx": "LTX2.3-22B",
}

CHECKPOINT_URLS = {
    "dino_vitbase16_pretrain.pth": "https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth",
    "musiq_spaq_ckpt-358bb6af.pth": "https://github.com/chaofengc/IQA-PyTorch/releases/download/v0.1-weights/musiq_spaq_ckpt-358bb6af.pth",
    "alexnet-owt-7be5be79.pth": "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
}


def save_json(path: Path, data: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sync_unified_runtime(e2e_source_dir: Path) -> None:
    for model, rt_src, rt_dst in [
        ("wan21", AE_DIR / "vendor/e2e_runtime/wan_capture_runtime.py", "capture_runtime.py"),
        ("ltx", AE_DIR / "vendor/e2e_runtime/ltx_prefix_runtime.py", "ltx_prefix_runtime.py"),
    ]:
        src_root = e2e_source_dir / model / "source"
        if not src_root.exists():
            raise FileNotFoundError(f"Missing unified E2E source directory: {src_root}")
        shutil.copyfile(rt_src, src_root / rt_dst)
        cons_dir = e2e_source_dir / model / "constructors"
        cons_dir.mkdir(parents=True, exist_ok=True)
        for helper in ("algorithms.py", "adaptive_guard.py"):
            shutil.copyfile(AE_DIR / "vendor/e2e_runtime" / helper, cons_dir / helper)
        prof_src = AE_DIR / "vendor/e2e_runtime/profiles"
        if prof_src.is_dir():
            prof_dst = cons_dir / "profiles"
            prof_dst.mkdir(parents=True, exist_ok=True)
            for pf in prof_src.glob("*.json"):
                shutil.copyfile(pf, prof_dst / pf.name)
        shutil.copyfile(VENDOR_T3 / "quality_export.py", src_root / "quality_export.py")
    wan_pipe_src = AE_DIR / "vendor/runtime_sources/common/vllm_omni/diffusion/models/wan2_2/pipeline_wan2_2.py"
    wan_pipe_dst = e2e_source_dir / "wan21/source/vllm_omni/diffusion/models/wan2_2/pipeline_wan2_2.py"
    if wan_pipe_src.is_file() and wan_pipe_dst.parent.is_dir():
        shutil.copyfile(wan_pipe_src, wan_pipe_dst)


def build_group_plan(model: str, prompt_item: dict, args: argparse.Namespace) -> dict:
    is_ltx = model == "ltx"
    return dict(
        model=model,
        family="xattention",
        prompt_index=int(prompt_item["index"]),
        prompt=str(prompt_item["prompt"]),
        seed=int(args.seed),
        height=480,
        width=832,
        frames=81,
        fps=24 if is_ltx else 16,
        logical_length=4290 if is_ltx else 32760,
        layers=48 if is_ltx else 40,
        heads=32 if is_ltx else 40,
        steps=int(args.steps),
        schedule_steps=40,
        sparse_warmup_steps=int(args.sparse_warmup_steps),
        sparse_warmup_layers=int(args.sparse_warmup_layers),
        output_type="np" if is_ltx else "pil",
        modes=list(MODES),
        threshold=0.9,
        stride=32,
        chunk_size=4096,
    )


def validate_group(group_dir: Path) -> dict:
    import numpy as np

    job = json.loads((group_dir / "group_plan.json").read_text())
    log_txt = (group_dir / "generation.log").read_text(errors="replace")
    steps = int(job["steps"])
    warmup_steps = int(job.get("sparse_warmup_steps", 0))
    warmup_layers = int(job.get("sparse_warmup_layers", 0))
    results = {}
    calls = {}
    rgb_by_mode = {}
    audio_by_mode = {}

    for idx, mode in enumerate(job["modes"], 1):
        dest = group_dir / mode
        rows = [json.loads(s) for s in (dest / "calls.jsonl").read_text().splitlines() if s.strip()]
        expected = {(s, l, b) for s in range(steps) for l in range(job["layers"]) for b in ("negative", "positive")}
        assert len(rows) == len(expected) and {(r["step"], r["layer"], r["branch"]) for r in rows} == expected
        assert all(r["heads"] == job["heads"] and r["logical_length"] == job["logical_length"] for r in rows)
        for r in rows:
            is_warm = (mode != "dense") and (r["step"] < warmup_steps or r["layer"] < warmup_layers)
            if mode.endswith("_svd") and not is_warm:
                assert r["permutation_executed"] is True
            else:
                assert r["permutation_executed"] is False
        schedule = json.loads((dest / "SCHEDULE.json").read_text())
        assert len(schedule["timesteps"]) == 40 and schedule["executed_prefix_steps"] == steps
        output = json.loads((dest / "output.json").read_text())
        export = json.loads((dest / "EXPORT.json").read_text())
        assert output["VAE_decoded"] and output["attention_KV_logical_length_preserved"]
        with np.load(dest / "frames_float.npz") as bank:
            rgb = bank["rgb"]
        assert rgb.shape == (job["frames"], job["height"], job["width"], 3) and rgb.dtype == np.float32
        assert list(rgb.shape) == export["shape"]
        rgb_by_mode[mode] = rgb
        if (dest / "audio_float.npz").is_file():
            with np.load(dest / "audio_float.npz") as abank:
                audio_by_mode[mode] = abank["audio"]
        end_m = re.findall(rf"\[SAME_PROCESS_REPLAY\] end run={idx}/{len(job['modes'])} generation_ms=([0-9.]+)", log_txt)
        gen_ms = float(end_m[-1]) if end_m else None
        dens_vals = [float(r.get("aggregate_density", r.get("density"))) for r in rows]
        results[mode] = dict(
            mode=mode,
            calls=len(rows),
            frames=job["frames"],
            height=job["height"],
            width=job["width"],
            density_mean=float(np.mean(dens_vals)),
            generation_ms=gen_ms,
        )
        calls[mode] = {(r["step"], r["layer"], r["branch"]): r for r in rows}

    pairs = []
    for family in ("xattention", "sparge"):
        ca = calls[f"{family}_original"]
        cb = calls[f"{family}_svd"]
        nnz_eq = set(ca) == set(cb) and all(ca[k]["per_head_nnz"] == cb[k]["per_head_nnz"] for k in ca)
        outputs_eq = bool(np.array_equal(rgb_by_mode[f"{family}_original"], rgb_by_mode[f"{family}_svd"]))
        if f"{family}_original" in audio_by_mode or f"{family}_svd" in audio_by_mode:
            outputs_eq = outputs_eq and (
                f"{family}_original" in audio_by_mode
                and f"{family}_svd" in audio_by_mode
                and bool(np.array_equal(audio_by_mode[f"{family}_original"], audio_by_mode[f"{family}_svd"]))
            )
        pairs.append(
            dict(
                family=family,
                all_call_NNZ_equal=nnz_eq,
                full_outputs_equal=outputs_eq,
                valid=nnz_eq and outputs_eq,
            )
        )

    summary = dict(
        status="complete",
        id=group_dir.name,
        model=job["model"],
        prompt_index=job["prompt_index"],
        seed=job["seed"],
        steps=steps,
        sparse_warmup_steps=warmup_steps,
        sparse_warmup_layers=warmup_layers,
        rows=list(results.values()),
        paired=pairs,
        all_pairs_valid=all(p["valid"] for p in pairs),
    )
    save_json(group_dir / "SUMMARY.json", summary)
    return summary


def _table3_group_matches_contract(group_dir: Path, existing: dict, job: dict) -> bool:
    plan_file = group_dir / "group_plan.json"
    if not plan_file.is_file():
        return False
    if json.loads(plan_file.read_text()) != job:
        return False
    if existing.get("status") != "complete" or not existing.get("all_pairs_valid"):
        return False
    if int(existing.get("steps", -1)) != int(job["steps"]):
        return False
    if int(existing.get("sparse_warmup_steps", -1)) != int(job["sparse_warmup_steps"]):
        return False
    if int(existing.get("sparse_warmup_layers", -1)) != int(job["sparse_warmup_layers"]):
        return False
    expected_calls = int(job["steps"]) * int(job["layers"]) * 2
    rows_by_mode = {r.get("mode"): r for r in existing.get("rows", [])}
    if set(rows_by_mode.keys()) != set(job["modes"]):
        return False
    for mode in job["modes"]:
        r = rows_by_mode[mode]
        if int(r.get("calls", -1)) != expected_calls:
            return False
        dest = group_dir / mode
        if not ((dest / "output.json").is_file() and (dest / "EXPORT.json").is_file() and (dest / "frames_float.npz").is_file()):
            return False
        if not json.loads((dest / "output.json").read_text()).get("VAE_decoded"):
            return False
    return True


def run_generation_group(group_dir: Path, job: dict, args: argparse.Namespace) -> dict:
    summary_file = group_dir / "SUMMARY.json"
    if args.resume and summary_file.exists():
        existing = json.loads(summary_file.read_text())
        if _table3_group_matches_contract(group_dir, existing, job):
            print(f"[RESUME] Skipping already-validated group (steps={job['steps']}): {group_dir.name}", flush=True)
            return existing
        print(f"[RESUME_INVALIDATED] Existing {group_dir.name} does not match requested contract; re-running.", flush=True)

    if group_dir.exists():
        shutil.rmtree(group_dir)
    group_dir.mkdir(parents=True, exist_ok=True)
    save_json(group_dir / "group_plan.json", job)

    is_ltx = job["model"] == "ltx"
    src_dir = Path(args._resolved_e2e_source_dir) / job["model"] / "source"
    wan_python = str(args._resolved_wan_python)

    env = dict(os.environ)
    for key in list(env):
        if key.startswith(("VLLM_", "SPARSE_", "SPARGE_", "XATTN_", "FIG10_", "WAN_CAPTURE_", "LTX_CAPTURE_", "UNIFIED_")) and key != "VLLM_CACHE_ROOT":
            del env[key]

    py_paths = [
        str(src_dir),
        str(args._resolved_fa4_overlay),
        str(args._resolved_cutlass_pkg),
        str(AE_DIR),
    ]
    env.update(
        PYTHONPATH=os.pathsep.join(py_paths),
        WAVEALIGN_AE_DIR=str(AE_DIR),
        FIG10_GROUP_DIR=str(group_dir),
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        DIFFUSION_ATTENTION_BACKEND="FLASH_ATTN",
        SPARSE_MODE="dense",
        VLLM_MODE="fig8_ltx_prefix3" if is_ltx else "fig8_aligned_prefix",
        VLLM_DENSE_ATTENTION_BACKEND="fa4",
        VLLM_SPARSE_KERNEL="fa4",
        TUNE_MODE="0",
        TORCH_COMPILE_DISABLE="1",
        VLLM_OMNI_SKIP_DUMMY_RUN="1" if is_ltx else "0",
        VLLM_RPC_BASE_PATH="/tmp",
        VLLM_BASE_NUM_LAYERS=str(job["layers"]),
        VLLM_NUM_LAYERS=str(job["layers"]),
        VLLM_BLOCK_M="128",
        VLLM_BLOCK_N="128",
        VLLM_DENOISE_STEP_TIMING="1",
        VLLM_ATTENTION_LOG="0",
        VLLM_ATTENTION_TIMING="0",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="4",
        TOKENIZERS_PARALLELISM="false",
        FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED="1",
        SPARSE_WARMUP_STEPS="0",
        SPARSE_WARMUP_LAYERS="0",
    )
    if is_ltx:
        env.update(VLLM_OMNI_DEFER_PIN_CPU_MEMORY="1", VLLM_OMNI_DEFER_PIN_TRIM="1")

    model_path = args.ltx_model_dir if is_ltx else args.wan_model_dir
    argv = [
        wan_python,
        str(src_dir / "text_to_video.py"),
        "--model",
        os.path.abspath(model_path),
        "--prompt",
        job["prompt"],
        "--seed",
        str(job["seed"]),
        "--height",
        str(job["height"]),
        "--width",
        str(job["width"]),
        "--num-frames",
        str(job["frames"]),
        "--num-inference-steps",
        "40",
        "--guidance-scale",
        "4.0",
        "--enforce-eager",
        "--same-process-repeat",
        str(len(job["modes"])),
        "--output-type",
        job["output_type"],
        "--vae-use-tiling",
        "--fps",
        str(job["fps"]),
        "--force-exit-after-save",
        "--output",
        str(group_dir / "last_video.mp4"),
    ]
    if is_ltx:
        argv += ["--model-class-name", "LTX23Pipeline", "--enable-layerwise-offload", "--audio-sample-rate", "48000"]
    else:
        argv += ["--guidance-scale-high", "3.0", "--flow-shift", "12.0"]

    t0 = time.perf_counter()
    print(f"[TABLE3_GEN_START] {group_dir.name} (5 full {job['steps']}-step videos)...", flush=True)
    with (group_dir / "generation.log").open("w") as log_f:
        rc = subprocess.call(argv, env=env, cwd=str(src_dir), stdout=log_f, stderr=subprocess.STDOUT)
    elapsed_s = time.perf_counter() - t0
    save_json(group_dir / "EXIT.json", dict(returncode=rc, elapsed_s=round(elapsed_s, 2)))
    if rc != 0:
        raise RuntimeError(f"Generation failed for {group_dir.name} (rc={rc}); check {group_dir / 'generation.log'}")

    summary = validate_group(group_dir)
    if not summary["all_pairs_valid"]:
        raise RuntimeError(f"Bitwise output preservation check failed for {group_dir.name}!")
    print(
        f"[TABLE3_GEN_DONE] {group_dir.name} in {elapsed_s:.1f}s | all_pairs_valid={summary['all_pairs_valid']}",
        flush=True,
    )
    return summary


# ---------------- Metric Evaluation (runs inside quality-eval python) ----------------

def _load_source_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_musiq_class():
    from importlib import metadata

    location = Path(metadata.distribution("pyiqa").locate_file("pyiqa"))
    for name, folder in [
        ("pyiqa", location),
        ("pyiqa.archs", location / "archs"),
        ("pyiqa.utils", location / "utils"),
        ("pyiqa.data", location / "data"),
    ]:
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = [str(folder)]
            sys.modules[name] = pkg
    from pyiqa.archs.musiq_arch import MUSIQ

    return MUSIQ


def _load_frames(npz_path: Path):
    import numpy as np

    with np.load(npz_path) as bank:
        rgb = bank["rgb"]
    assert rgb.dtype == np.float32 and rgb.ndim == 4 and rgb.shape[-1] == 3
    export = json.loads((npz_path.parent / "EXPORT.json").read_text())
    assert list(rgb.shape) == export["shape"]
    return rgb


def _load_vbench_modules():
    import torch
    import torchvision.transforms as tr

    _load_musiq_class()
    vb_dir = VENDOR_T3 / "vbench"
    pkg = types.ModuleType("vbench")
    pkg.__path__ = [str(vb_dir)]
    sys.modules["vbench"] = pkg

    shim = types.ModuleType("vbench.utils")

    def load_video(path: str):
        val = _load_frames(Path(path))
        return torch.from_numpy(val).permute(0, 3, 1, 2).contiguous() * 255.0

    def unavailable(*_a, **_kw):
        raise AssertionError("Direct preserved-video list is explicit")

    shim.load_video = load_video
    shim.load_dimension_info = unavailable

    tree = ast.parse((vb_dir / "utils.py").read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("dino_transform", "dino_transform_Image")]
    ns = dict(Compose=tr.Compose, Resize=tr.Resize, Normalize=tr.Normalize, ToTensor=tr.ToTensor, transforms=tr)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(vb_dir / "utils.py"), "exec"), ns)
    for fn_name in ("dino_transform", "dino_transform_Image"):
        setattr(shim, fn_name, ns[fn_name])
    sys.modules["vbench.utils"] = shim

    _load_source_module("vbench.distributed", vb_dir / "distributed.py")
    imaging = _load_source_module("vbench.imaging_quality", vb_dir / "imaging_quality.py")
    subject = _load_source_module("vbench.subject_consistency", vb_dir / "subject_consistency.py")
    return imaging, subject


def _load_metric_models(checkpoints_dir: Path, device: str = "cuda"):
    import urllib.request
    import lpips
    import torch

    checkpoints_dir = Path(checkpoints_dir).resolve()
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    MUSIQ = _load_musiq_class()
    for ckpt_name, url in CHECKPOINT_URLS.items():
        ckpt_path = checkpoints_dir / ckpt_name
        if not ckpt_path.exists():
            tmp_path = ckpt_path.with_suffix(".part")
            print(f"[TABLE3_CKPT] Downloading {ckpt_name} from {url}...", flush=True)
            urllib.request.urlretrieve(url, tmp_path)
            tmp_path.replace(ckpt_path)
        assert ckpt_path.is_file() and ckpt_path.stat().st_size > 1_000_000, f"Invalid checkpoint at {ckpt_path}"

    torch_home = checkpoints_dir.parent / "torch-home"
    alex_link = torch_home / "hub/checkpoints/alexnet-owt-7be5be79.pth"
    alex_link.parent.mkdir(parents=True, exist_ok=True)
    if not alex_link.exists():
        alex_link.symlink_to(checkpoints_dir / "alexnet-owt-7be5be79.pth")
    os.environ["TORCH_HOME"] = str(torch_home)

    perceptual = lpips.LPIPS(net="alex", version="0.1", pnet_rand=False, eval_mode=True).eval().to(device)
    musiq = MUSIQ(pretrained_model_path=str(checkpoints_dir / "musiq_spaq_ckpt-358bb6af.pth")).eval().to(device)

    dino_dir = VENDOR_T3 / "dino_source"
    old_utils = sys.modules.get("utils")
    _load_source_module("utils", dino_dir / "utils.py")
    arch = _load_source_module("quality_dino_architecture", dino_dir / "vision_transformer.py")
    if old_utils is not None:
        sys.modules["utils"] = old_utils
    else:
        sys.modules.pop("utils", None)
    dino = arch.vit_base(patch_size=16, num_classes=0)
    weights = torch.load(checkpoints_dir / "dino_vitbase16_pretrain.pth", map_location="cpu", weights_only=True)
    strict = dino.load_state_dict(weights, strict=True)
    assert not strict.missing_keys and not strict.unexpected_keys
    return perceptual, musiq, dino.eval().to(device)


def _paired_metrics(candidate, reference, perceptual, device: str = "cuda") -> dict:
    import numpy as np
    import torch
    from skimage.metrics import structural_similarity

    assert candidate.shape == reference.shape
    mse_list, ssim_list, lpips_list = [], [], []
    for a, b in zip(candidate, reference):
        mse_list.append(float(np.square(a.astype(np.float64) - b.astype(np.float64)).mean()))
        ssim_list.append(
            float(
                structural_similarity(
                    a,
                    b,
                    data_range=1.0,
                    channel_axis=-1,
                    gaussian_weights=True,
                    sigma=1.5,
                    use_sample_covariance=False,
                )
            )
        )
        x = torch.from_numpy(a).permute(2, 0, 1)[None].to(device) * 2.0 - 1.0
        y = torch.from_numpy(b).permute(2, 0, 1)[None].to(device) * 2.0 - 1.0
        lpips_list.append(float(perceptual(x, y).item()))
    err = sum(mse_list) / len(mse_list)
    return dict(
        PSNR_dB=None if err == 0.0 else -10.0 * math.log10(err),
        video_MSE=err,
        SSIM=float(np.mean(ssim_list)),
        LPIPS=float(np.mean(lpips_list)),
    )


def score_check_gpu(checkpoints_dir: Path) -> None:
    import torch

    with torch.inference_mode():
        torch.backends.cuda.matmul.allow_tf32 = False
        imaging, subject = _load_vbench_modules()
        perceptual, musiq, dino = _load_metric_models(checkpoints_dir, "cuda")
        x = torch.linspace(0, 1, 64 * 64 * 3, device="cuda").reshape(1, 3, 64, 64)
        zero = float(perceptual(x * 2 - 1, x * 2 - 1).item())
        iq = float(musiq(x).item())
        feat = dino(torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False))
        assert zero == 0.0 and 0.0 < iq < 100.0 and torch.isfinite(feat).all()
        print(json.dumps(dict(status="GPU_METRIC_MODELS_OK", lpips_zero=zero, musiq_sample=round(iq, 4), dino_shape=list(feat.shape))))


def score_generated_groups(work_dir: Path, checkpoints_dir: Path, out_csv: Path, out_json: Path) -> dict:
    import numpy as np
    import torch

    manifest = json.loads((work_dir / "RUN_MANIFEST.json").read_text())
    group_dirs = [Path(g) for g in manifest["group_dirs"]]

    with torch.inference_mode():
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        imaging, subject = _load_vbench_modules()
        perceptual, musiq, dino = _load_metric_models(checkpoints_dir, "cuda")

        per_video_records = []
        for gdir in group_dirs:
            summary = json.loads((gdir / "SUMMARY.json").read_text())
            assert summary["all_pairs_valid"]
            dense_npz = gdir / "dense/frames_float.npz"
            dense_rgb = _load_frames(dense_npz)
            group_rgb: dict[str, object] = {"dense": dense_rgb}
            group_scores: dict[str, dict] = {}

            for row in summary["rows"]:
                mode = row["mode"]
                npz_path = gdir / mode / "frames_float.npz"
                cand_rgb = dense_rgb if mode == "dense" else _load_frames(npz_path)
                group_rgb[mode] = cand_rgb
                base_mode = mode.replace("_svd", "_original") if mode.endswith("_svd") else None
                reused = bool(
                    base_mode
                    and base_mode in group_scores
                    and np.array_equal(cand_rgb, group_rgb[base_mode])
                )
                if reused:
                    scores = group_scores[base_mode]
                else:
                    pair = (
                        dict(PSNR_dB=None, video_MSE=0.0, SSIM=None, LPIPS=None)
                        if mode == "dense"
                        else _paired_metrics(cand_rgb, dense_rgb, perceptual, "cuda")
                    )
                    iq, _ = imaging.technical_quality(musiq, [str(npz_path)], "cuda", imaging_quality_preprocessing_mode="longer")
                    sc, _ = subject.subject_consistency(dino, [str(npz_path)], "cuda", read_frame=False)
                    scores = dict(**pair, ImgQual=float(iq), SubCons=float(sc))
                group_scores[mode] = scores
                rec = dict(
                    group_id=gdir.name,
                    model=summary["model"],
                    prompt_index=summary["prompt_index"],
                    mode=mode,
                    density=row["density_mean"],
                    metrics_reused_for_identical_RGB=reused,
                    scores=scores,
                )
                per_video_records.append(rec)
                print(f"[TABLE3_SCORED] {gdir.name} {mode} reused={reused}", flush=True)

    agg_rows = []
    for model in manifest["models"]:
        model_label = MODEL_TO_PAPER_LABEL[model]
        for mode in MODES:
            method_label = MODE_TO_PAPER_LABEL[mode]
            sub = [r for r in per_video_records if r["model"] == model and r["mode"] == mode]
            if not sub:
                continue
            dens = float(np.mean([r["density"] for r in sub]))
            iq = float(np.mean([r["scores"]["ImgQual"] for r in sub]))
            sc = float(np.mean([r["scores"]["SubCons"] for r in sub]))
            if mode == "dense":
                psnr_str = ""
                ssim_str = ""
                lpips_str = ""
            else:
                mean_mse = float(np.mean([r["scores"]["video_MSE"] for r in sub]))
                psnr_val = -10.0 * math.log10(mean_mse) if mean_mse > 0 else float("inf")
                ssim_val = float(np.mean([r["scores"]["SSIM"] for r in sub]))
                lpips_val = float(np.mean([r["scores"]["LPIPS"] for r in sub]))
                psnr_str = f"{psnr_val:.3f}"
                ssim_str = f"{ssim_val:.3f}"
                lpips_str = f"{lpips_val:.3f}"

            agg_rows.append(
                dict(
                    model=model_label,
                    sparse_method=method_label,
                    num_prompts=len(sub),
                    density=f"{dens:.3f}",
                    PSNR=psnr_str,
                    SSIM=ssim_str,
                    LPIPS=lpips_str,
                    ImgQual=f"{iq:.3f}",
                    SubCons=f"{sc:.3f}",
                )
            )

    # Verify exact equality between XAttn and XAttn+WaveAlign, Sparge and Sparge+WaveAlign
    by_key = {(r["model"], r["sparse_method"]): r for r in agg_rows}
    exact_preservation = []
    for m_code in manifest["models"]:
        m_lbl = MODEL_TO_PAPER_LABEL[m_code]
        for base_lbl in ("XAttn", "Sparge"):
            wa_lbl = f"{base_lbl}+WaveAlign"
            if (m_lbl, base_lbl) in by_key and (m_lbl, wa_lbl) in by_key:
                r0 = by_key[(m_lbl, base_lbl)]
                r1 = by_key[(m_lbl, wa_lbl)]
                eq = all(r0[col] == r1[col] for col in ("density", "PSNR", "SSIM", "LPIPS", "ImgQual", "SubCons"))
                assert eq, f"Metric mismatch between {base_lbl} and {wa_lbl} on {m_lbl}: {r0} vs {r1}"
                exact_preservation.append(dict(model=m_lbl, family=base_lbl, metrics_identical=True))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(agg_rows)

    payload = dict(
        mode=manifest["mode"],
        num_prompts=manifest["num_prompts"],
        prompt_indices=manifest["prompt_indices"],
        steps=manifest["steps"],
        sparse_warmup_steps=manifest["sparse_warmup_steps"],
        sparse_warmup_layers=manifest["sparse_warmup_layers"],
        all_bitwise_RGB_and_latent_pairs_identical=True,
        exact_metric_preservation=exact_preservation,
        aggregated_table=agg_rows,
        per_video_records=per_video_records,
    )
    save_json(out_json, payload)
    print(f"[TABLE3_COMPLETE] Wrote {out_csv} and {out_json}", flush=True)
    return payload


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Reproduce Table III E2E quality & consistency evaluation")
    ap.add_argument("--mode", choices=["subset", "full"], default="subset", help="Run 2-prompt subset or full 20-prompt benchmark")
    ap.add_argument("--num-prompts", type=int, default=None, help="Number of Penguin prompts in subset mode (default: 2)")
    ap.add_argument("--prompt-indices", type=int, nargs="*", default=None, help="Explicit Penguin prompt indices (e.g. 1 8)")
    ap.add_argument("--models", nargs="+", choices=["wan21", "ltx"], default=["wan21", "ltx"])
    ap.add_argument("--steps", type=int, default=40, help="Denoising steps per video (40 for Table III)")
    ap.add_argument("--sparse-warmup-steps", type=int, default=4, help="Initial dense warmup steps (4 = first 10%% of 40 steps)")
    ap.add_argument("--sparse-warmup-layers", type=int, default=1, help="Initial dense warmup layers per remaining step")
    ap.add_argument("--seed", type=int, default=20261012)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    default_out = Path(os.environ.get("OUT", str(AE_DIR / "outputs/h100_results")))
    ap.add_argument("--work-dir", type=Path, default=default_out / "table3_e2e")
    ap.add_argument("--out-csv", type=Path, default=default_out / "table3_live.csv")
    ap.add_argument("--out-json", type=Path, default=default_out / "table3_live.json")
    ap.add_argument("--wan-python", default=None)
    ap.add_argument("--eval-python", default=None)
    ap.add_argument("--wan-model-dir", default=os.environ.get("WAN_MODEL", str(AE_DIR.parent / "models/Wan2.1-D")))
    ap.add_argument("--ltx-model-dir", default=os.environ.get("LTX_MODEL", str(AE_DIR.parent / "models/LTX-2.3-D")))
    ap.add_argument("--e2e-source-dir", default=None)
    ap.add_argument("--fa4-overlay-dir", default=None)
    ap.add_argument("--cutlass-dsl-dir", default=None)
    ap.add_argument("--checkpoints-dir", type=Path, default=AE_DIR / "outputs/table3-checkpoints")
    ap.add_argument("--score-only", action="store_true", help="Internal/standalone flag: score already-generated groups")
    ap.add_argument("--score-check", action="store_true", help="Verify pretrained LPIPS/MUSIQ/DINO models on GPU and exit")
    return ap.parse_args()


def main() -> None:
    from runtime_sources import ensure_fa4_bridge, ensure_runtime_tree, resolve_wan_python

    args = parse_args()
    if args.score_check:
        score_check_gpu(args.checkpoints_dir)
        return
    if args.score_only:
        score_generated_groups(args.work_dir, args.checkpoints_dir, args.out_csv, args.out_json)
        return

    all_prompts = json.loads((VENDOR_T3 / "penguin_prompts.json").read_text())
    if args.mode == "full":
        selected_prompts = all_prompts
    else:
        if args.prompt_indices:
            idx_set = set(args.prompt_indices)
            selected_prompts = [p for p in all_prompts if int(p["index"]) in idx_set]
            if len(selected_prompts) != len(idx_set):
                raise ValueError(f"Unknown prompt indices requested: {args.prompt_indices}")
        else:
            n = 2 if args.num_prompts is None else int(args.num_prompts)
            selected_prompts = all_prompts[:n]

    args._resolved_e2e_source_dir = ensure_runtime_tree("e2e_unified", args.e2e_source_dir)
    sync_unified_runtime(Path(args._resolved_e2e_source_dir))
    args._resolved_wan_python = resolve_wan_python(args.wan_python)
    args._resolved_fa4_overlay, args._resolved_cutlass_pkg = ensure_fa4_bridge(args.fa4_overlay_dir, args.cutlass_dsl_dir)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    groups_root = args.work_dir / "groups"
    groups_root.mkdir(parents=True, exist_ok=True)

    group_dirs = []
    for model in args.models:
        for p_item in selected_prompts:
            gid = f"{model}_penguin{int(p_item['index']):03d}_seed{args.seed}"
            gdir = groups_root / gid
            job = build_group_plan(model, p_item, args)
            run_generation_group(gdir, job, args)
            group_dirs.append(str(gdir))

    manifest = dict(
        mode=args.mode,
        num_prompts=len(selected_prompts),
        prompt_indices=[int(p["index"]) for p in selected_prompts],
        models=list(args.models),
        steps=int(args.steps),
        sparse_warmup_steps=int(args.sparse_warmup_steps),
        sparse_warmup_layers=int(args.sparse_warmup_layers),
        group_dirs=group_dirs,
    )
    save_json(args.work_dir / "RUN_MANIFEST.json", manifest)

    eval_py = os.path.abspath(args.eval_python) if args.eval_python else str(args._resolved_wan_python)
    score_cmd = [
        eval_py,
        str(Path(__file__).resolve()),
        "--score-only",
        "--work-dir",
        str(args.work_dir),
        "--checkpoints-dir",
        str(args.checkpoints_dir),
        "--out-csv",
        str(args.out_csv),
        "--out-json",
        str(args.out_json),
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), PYTHONDONTWRITEBYTECODE="1")
    rc = subprocess.call(score_cmd, env=env)
    if rc != 0:
        raise RuntimeError(f"Quality metric evaluation failed with rc={rc}")


if __name__ == "__main__":
    main()
