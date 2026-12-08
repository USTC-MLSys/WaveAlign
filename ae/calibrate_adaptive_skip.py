#!/usr/bin/env python3
"""Offline Per-Combination Policy Calibration for Adaptive Reordering Skip (§IV-E).

For each of the 4 evaluated (DiT-model x sparse-attention) combinations:
  - wan21_xattention (Wan2.1-T2V-14B + XAttention, H=40)
  - wan21_sparge     (Wan2.1-T2V-14B + SpargeAttn, H=40)
  - ltx_xattention   (LTX2.3-22B     + XAttention, H=32)
  - ltx_sparge       (LTX2.3-22B     + SpargeAttn, H=32)

Profiles paired Original vs. Forced-reorder latencies (including all reordering overhead)
and exact {seqlen, density, Sw, Sg} features on an independent calibration trajectory,
learns a cost-sensitive decision tree via beam search with one-step lookahead (max_depth=4,
max_leaves=8), and writes the 4 frozen profiles to ae/vendor/e2e_runtime/profiles/.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

AE_DIR = Path(__file__).resolve().parent
for _p in (AE_DIR, AE_DIR / "vendor/e2e_runtime"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import adaptive_guard
from runtime_sources import ensure_fa4_bridge, ensure_runtime_tree, resolve_wan_python

# Independent offline calibration prompt & seed
CALIBRATION_PROMPT = (
    "A locked-off wide shot of a quiet lakeside cabin at dawn. "
    "The cabin, trees, and mountains stay still; faint mist moves slowly over calm water. "
    "Natural realistic lighting."
)
CALIBRATION_SEED = 2026101001
BENCHMARK_FORBIDDEN_SEEDS = {42}

COMBINATIONS = [
    dict(
        combination="wan21_xattention",
        model="wan21",
        model_label="Wan2.1-T2V-14B",
        family="xattention",
        height=1280,
        width=720,
        fps=16,
        layers=40,
        heads=40,
        levels=[(41, 39600), (109, 100800), (161, 147600), (241, 219600), (321, 291600)],
    ),
    dict(
        combination="wan21_sparge",
        model="wan21",
        model_label="Wan2.1-T2V-14B",
        family="sparge",
        height=1280,
        width=720,
        fps=16,
        layers=40,
        heads=40,
        levels=[(41, 39600), (109, 100800), (161, 147600), (241, 219600), (321, 291600)],
    ),
    dict(
        combination="ltx_xattention",
        model="ltx",
        model_label="LTX2.3-22B",
        family="xattention",
        height=1920,
        width=1216,
        fps=24,
        layers=48,
        heads=32,
        levels=[(241, 70680), (401, 116280), (601, 173280), (801, 230280), (1001, 287280)],
    ),
    dict(
        combination="ltx_sparge",
        model="ltx",
        model_label="LTX2.3-22B",
        family="sparge",
        height=1920,
        width=1216,
        fps=24,
        layers=48,
        heads=32,
        levels=[(241, 70680), (401, 116280), (601, 173280), (801, 230280), (1001, 287280)],
    ),
]


def save_json(path: Path, data: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sync_runtime_sources(e2e_source_dir: Path) -> None:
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
        shutil.copyfile(AE_DIR / "vendor/table3_eval/quality_export.py", src_root / "quality_export.py")


def run_calibration_pair(
    group_dir: Path,
    spec: dict,
    frames: int,
    logical_length: int,
    steps: int,
    args: argparse.Namespace,
) -> list[dict]:
    assert CALIBRATION_SEED not in BENCHMARK_FORBIDDEN_SEEDS
    is_ltx = spec["model"] == "ltx"
    job = dict(
        id=group_dir.name,
        model=spec["model"],
        family=spec["family"],
        frames=frames,
        logical_length=logical_length,
        height=spec["height"],
        width=spec["width"],
        fps=spec["fps"],
        layers=spec["layers"],
        heads=spec["heads"],
        steps=int(steps),
        schedule_steps=40,
        sparse_warmup_steps=0,
        sparse_warmup_layers=0,
        seed=CALIBRATION_SEED,
        prompt=CALIBRATION_PROMPT,
        guidance_scale=4.0,
        guidance_scale_high=None if is_ltx else 3.0,
        flow_shift=None if is_ltx else 12.0,
        threshold=0.9,
        stride=32,
        chunk_size=4096,
        output_type="latent",
        modes=["original", "svd"],
    )

    pair_file = group_dir / "PAIRED_RECORDS.json"
    plan_file = group_dir / "group_plan.json"
    if args.resume and pair_file.is_file() and plan_file.is_file():
        if json.loads(plan_file.read_text()) == job:
            cached = json.loads(pair_file.read_text())
            if len(cached) == steps * spec["layers"] * 2:
                print(f"[CALIB_RESUME] {group_dir.name}: {len(cached)} paired calls", flush=True)
                return cached

    if group_dir.exists():
        shutil.rmtree(group_dir)
    group_dir.mkdir(parents=True, exist_ok=True)
    save_json(group_dir / "group_plan.json", job)

    src_dir = Path(args._resolved_e2e_source_dir) / spec["model"] / "source"
    py_bin = str(args._resolved_wan_python)

    env = dict(os.environ)
    for k in list(env):
        if k.startswith(("VLLM_", "SPARSE_", "SPARGE_", "XATTN_", "WAN_CAPTURE_", "LTX_CAPTURE_", "FIG10_", "UNIFIED_", "WAVEALIGN_")) and k != "VLLM_CACHE_ROOT":
            del env[k]

    py_paths = [
        str(src_dir),
        str(args._resolved_fa4_overlay),
        str(args._resolved_cutlass_pkg),
        str(AE_DIR),
    ]
    env.update(
        PYTHONPATH=os.pathsep.join(py_paths),
        WAVEALIGN_AE_DIR=str(AE_DIR),
        WAVEALIGN_EXTRACT_CALIBRATION_FEATURES="1",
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
        VLLM_OMNI_SKIP_DUMMY_RUN="1",
        VLLM_RPC_BASE_PATH="/tmp",
        VLLM_BASE_NUM_LAYERS=str(spec["layers"]),
        VLLM_NUM_LAYERS=str(spec["layers"]),
        VLLM_BLOCK_M="128",
        VLLM_BLOCK_N="128",
        VLLM_ATTENTION_LOG="0",
        VLLM_ATTENTION_TIMING="0",
        VLLM_DENOISE_STEP_TIMING="1",
        VLLM_BENCH_SKIP_SAVE="1",
        VLLM_BENCH_TINY_OUTPUT="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1" if is_ltx else "4",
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
        py_bin,
        str(src_dir / "text_to_video.py"),
        "--model",
        os.path.abspath(model_path),
        "--prompt",
        CALIBRATION_PROMPT,
        "--seed",
        str(CALIBRATION_SEED),
        "--height",
        str(spec["height"]),
        "--width",
        str(spec["width"]),
        "--num-frames",
        str(frames),
        "--num-inference-steps",
        "40",
        "--guidance-scale",
        "4.0",
        "--enforce-eager",
        "--same-process-repeat",
        "2",
        "--output-type",
        "latent",
        "--skip-save",
        "--force-exit-after-save",
        "--output",
        str(group_dir / "unused.mp4"),
    ]
    if is_ltx:
        argv += ["--model-class-name", "LTX23Pipeline", "--fps", "24", "--enable-layerwise-offload"]
    else:
        argv += ["--guidance-scale-high", "3.0", "--flow-shift", "12.0"]

    t0 = time.perf_counter()
    print(f"[CALIB_START] {group_dir.name} (L={logical_length}, steps={steps})...", flush=True)
    with (group_dir / "generation.log").open("w") as log_f:
        rc = subprocess.call(argv, env=env, cwd=str(src_dir), stdout=log_f, stderr=subprocess.STDOUT)
    elapsed_s = time.perf_counter() - t0
    if rc != 0:
        raise RuntimeError(f"Calibration job {group_dir.name} failed (rc={rc}); check {group_dir / 'generation.log'}")

    orig_calls = [json.loads(line) for line in (group_dir / "original/calls.jsonl").read_text().splitlines() if line]
    svd_calls = [json.loads(line) for line in (group_dir / "svd/calls.jsonl").read_text().splitlines() if line]
    assert len(orig_calls) == len(svd_calls) == steps * spec["layers"] * 2

    paired: list[dict] = []
    skip_wins = 0
    for o, s in zip(orig_calls, svd_calls):
        assert (o["step"], o["layer"], o["branch"]) == (s["step"], s["layer"], s["branch"])
        assert o["per_head_nnz"] == s["per_head_nnz"], "Calibration pair NNZ mismatch"
        probe = o["calibration_probe"]
        assert probe is not None
        feats = probe["features"]
        orig_ms = float(o["attention_full_wall_ms"])
        forc_ms = float(s["attention_full_wall_ms"])
        if orig_ms <= forc_ms:
            skip_wins += 1
        rec_id = f"calib_{spec['combination']}_L{logical_length}_s{o['step']}_l{o['layer']:02d}_{o['branch']}"
        sig_payload = json.dumps(
            dict(
                seed=CALIBRATION_SEED,
                prompt=CALIBRATION_PROMPT,
                comb=spec["combination"],
                L=logical_length,
                step=o["step"],
                layer=o["layer"],
                branch=o["branch"],
                per_head_nnz=o["per_head_nnz"],
            ),
            sort_keys=True,
        ).encode()
        paired.append(
            dict(
                id=rec_id,
                combination=spec["combination"],
                model=spec["model"],
                family=spec["family"],
                frames=frames,
                step=int(o["step"]),
                layer=int(o["layer"]),
                branch=str(o["branch"]),
                weight_group=f"{spec['combination']}_L{logical_length}",
                seqlen=float(feats["seqlen"]),
                density=float(feats["density"]),
                Sw=float(feats["Sw"]),
                Sg=float(feats["Sg"]),
                original_ms=orig_ms,
                forced_total_ms=forc_ms,
                guard_ms=float(probe["guard_ms"]),
            )
        )
    save_json(pair_file, paired)
    print(
        f"[CALIB_DONE] {group_dir.name} in {elapsed_s:.1f}s | {len(paired)} calls, "
        f"skip_favorable={skip_wins}/{len(paired)} ({100.0 * skip_wins / len(paired):.1f}%)",
        flush=True,
    )
    return paired


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=2, help="Denoising steps per calibration length (default: 2)")
    ap.add_argument(
        "--combinations",
        nargs="+",
        choices=[c["combination"] for c in COMBINATIONS],
        default=[c["combination"] for c in COMBINATIONS],
    )
    default_out = Path(os.environ.get("OUT", str(AE_DIR / "outputs/h100_results")))
    ap.add_argument("--work-dir", type=Path, default=default_out / "adaptive_calibration")
    ap.add_argument("--profiles-dir", type=Path, default=AE_DIR / "vendor/e2e_runtime/profiles")
    ap.add_argument("--out-json", type=Path, default=default_out / "adaptive_skip_calibration.json")
    ap.add_argument("--out-csv", type=Path, default=default_out / "adaptive_skip_calibration.csv")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--e2e-source-dir", type=Path, default=None)
    ap.add_argument("--wan-python", type=Path, default=None)
    ap.add_argument("--wan-model-dir", type=Path, default=Path(os.environ.get("WAN_MODEL", str(AE_DIR.parent / "models/Wan2.1-D"))))
    ap.add_argument("--ltx-model-dir", type=Path, default=Path(os.environ.get("LTX_MODEL", str(AE_DIR.parent / "models/LTX-2.3-D"))))
    ap.add_argument("--fa4-overlay", type=Path, default=None)
    ap.add_argument("--cutlass-pkg", type=Path, default=None)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    args = ap.parse_args()

    args._resolved_e2e_source_dir = ensure_runtime_tree("e2e_unified", args.e2e_source_dir)
    args._resolved_wan_python = resolve_wan_python(args.wan_python)
    args._resolved_fa4_overlay, args._resolved_cutlass_pkg = ensure_fa4_bridge(args.fa4_overlay, args.cutlass_pkg)
    args.profiles_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []
    summary_profiles: dict[str, dict] = {}

    for spec in COMBINATIONS:
        comb = spec["combination"]
        if comb not in args.combinations:
            continue
        comb_records: list[dict] = []
        for frames, logical_length in spec["levels"]:
            gdir = args.work_dir / f"{comb}_f{frames}"
            recs = run_calibration_pair(gdir, spec, frames, logical_length, args.steps, args)
            comb_records.extend(recs)

        tree_model = adaptive_guard.fit_cost_sensitive_tree(
            comb_records,
            max_depth=4,
            max_leaves=8,
            min_samples_leaf=4,
            beam_width=12,
            lookahead=True,
        )
        skip_pred = sum(1 for r in comb_records if adaptive_guard.predict_tree(tree_model["tree"], r) == "skip")
        profile_doc = dict(
            combination=comb,
            model=spec["model"],
            model_label=spec["model_label"],
            family=spec["family"],
            calibration_prompt=CALIBRATION_PROMPT,
            calibration_seed=CALIBRATION_SEED,
            calibration_lengths=[lvl[1] for lvl in spec["levels"]],
            calibration_steps=args.steps,
            predicted_calibration_skips=skip_pred,
            **tree_model,
        )
        prof_path = args.profiles_dir / f"{comb}.json"
        save_json(prof_path, profile_doc)
        try:
            rel_prof = str(prof_path.resolve().relative_to(AE_DIR.parent.resolve()))
        except ValueError:
            rel_prof = str(prof_path)
        summary_profiles[comb] = dict(
            profile_path=rel_prof,
            training_samples=len(comb_records),
            predicted_skips=skip_pred,
            leaves=tree_model["leaves"],
            actual_depth=tree_model["actual_depth"],
            active_features=tree_model["active_features"],
            total_regret_ms=round(tree_model["total_regret_ms"], 3),
            weighted_regret=round(tree_model["weighted_regret"], 6),
        )
        print(
            f"[PROFILE_SAVED] {comb} -> {prof_path} (leaves={tree_model['leaves']}, "
            f"depth={tree_model['actual_depth']}, active={tree_model['active_features']}, "
            f"skips={skip_pred}/{len(comb_records)})",
            flush=True,
        )
        all_records.extend(comb_records)

    if all_records:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_records[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(all_records)
    save_json(
        args.out_json,
        dict(
            calibration_prompt=CALIBRATION_PROMPT,
            calibration_seed=CALIBRATION_SEED,
            profiles=summary_profiles,
            total_paired_invocations=len(all_records),
        ),
    )


if __name__ == "__main__":
    main()
