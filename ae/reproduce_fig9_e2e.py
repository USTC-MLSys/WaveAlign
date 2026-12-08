#!/usr/bin/env python3
"""Reproduce Fig. 9 E2E video generation latency & speedup on H100 (with online Adaptive Skip enabled by default).

Supports configurable execution modes:
  --mode subset        Quick 4-step verification on representative lengths across all 4 panels
                       (default: --steps 4 --levels 0 2 4; reports and plots measured 4-step
                       latency and speedup directly).
  --mode prefix4-all   Quick 4-step verification across all 4 panels x all 5 sequence lengths
                       x all 4 methods = 80 runs.
  --mode full          Complete end-to-end reproduction: run all 40 denoising steps across all
                       4 panels x all 5 sequence lengths x all 4 methods = 80 full 40-step runs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

AE_DIR = Path(__file__).resolve().parent
if str(AE_DIR) not in sys.path:
    sys.path.insert(0, str(AE_DIR))
PROFILES_DIR = AE_DIR / "vendor/e2e_runtime/profiles"

PANELS = [
    dict(key="wan21_xattention", model="wan21", model_label="Wan2.1-T2V-14B", family="xattention", family_label="XAttn", title="Wan2.1-T2V-14B (XAttn)"),
    dict(key="wan21_sparge", model="wan21", model_label="Wan2.1-T2V-14B", family="sparge", family_label="Sparge", title="Wan2.1-T2V-14B (Sparge)"),
    dict(key="ltx_xattention", model="ltx", model_label="LTX2.3-22B", family="xattention", family_label="XAttn", title="LTX2.3 (XAttn)"),
    dict(key="ltx_sparge", model="ltx", model_label="LTX2.3-22B", family="sparge", family_label="Sparge", title="LTX2.3 (Sparge)"),
]

WAN_LEVELS = [
    (161, 147600),
    (241, 219600),
    (321, 291600),
    (401, 363600),
    (481, 435600),
]
LTX_LEVELS = [
    (601, 173280),
    (801, 230280),
    (1001, 287280),
    (1201, 344280),
    (1401, 401280),
]

MODE_TO_LABEL = {
    "original": "Original",
    "clustering": "Clustering",
    "kmeans": "K-means",
    "adaptive": "WaveAlign",
    "svd": "WaveAlign",
}
PLOT_SERIES = [
    ("Original", "#4E79A7", ".."),
    ("Clustering", "#F28E2B", "\\\\"),
    ("K-means", "#59A14F", "xx"),
    ("WaveAlign", "#E15759", "//"),
]

FIG9_PROMPT = "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage."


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
        if PROFILES_DIR.is_dir():
            dst_prof = cons_dir / "profiles"
            dst_prof.mkdir(parents=True, exist_ok=True)
            for pf in PROFILES_DIR.glob("*.json"):
                shutil.copyfile(pf, dst_prof / pf.name)
        shutil.copyfile(AE_DIR / "vendor/table3_eval/quality_export.py", src_root / "quality_export.py")
    wan_pipe_src = AE_DIR / "vendor/runtime_sources/common/vllm_omni/diffusion/models/wan2_2/pipeline_wan2_2.py"
    wan_pipe_dst = e2e_source_dir / "wan21/source/vllm_omni/diffusion/models/wan2_2/pipeline_wan2_2.py"
    if wan_pipe_src.is_file() and wan_pipe_dst.parent.is_dir():
        shutil.copyfile(wan_pipe_src, wan_pipe_dst)


def build_group_plan(panel: dict, level_idx: int, steps: int, modes: list[str]) -> dict:
    is_ltx = panel["model"] == "ltx"
    frames, logical_length = (LTX_LEVELS if is_ltx else WAN_LEVELS)[level_idx]
    gid = f"{panel['model']}_{panel['family']}_f{frames}"
    return dict(
        id=gid,
        level=level_idx,
        model=panel["model"],
        model_label=panel["model_label"],
        family=panel["family"],
        family_label=panel["family_label"],
        frames=frames,
        logical_length=logical_length,
        height=1920 if is_ltx else 1280,
        width=1216 if is_ltx else 720,
        fps=24 if is_ltx else 16,
        layers=48 if is_ltx else 40,
        heads=32 if is_ltx else 40,
        steps=int(steps),
        schedule_steps=40,
        sparse_warmup_steps=0,
        sparse_warmup_layers=0,
        seed=42,
        prompt=FIG9_PROMPT,
        guidance_scale=4.0,
        guidance_scale_high=None if is_ltx else 3.0,
        flow_shift=None if is_ltx else 12.0,
        threshold=0.9,
        stride=32,
        chunk_size=4096,
        output_type="latent",
        modes=list(modes),
    )


def summarize_group(group_dir: Path) -> dict:
    job = json.loads((group_dir / "group_plan.json").read_text())
    log_txt = (group_dir / "generation.log").read_text(errors="replace")
    pieces = re.split(r"\[FIG10_E2E_BEGIN\] mode=(\w+) run=\d+/\d+", log_txt)
    chunks = {pieces[i]: pieces[i + 1] for i in range(1, len(pieces), 2)}

    steps = int(job["steps"])
    expected_keys = {(s, l, b) for s in range(steps) for l in range(job["layers"]) for b in ("positive", "negative")}

    rows = []
    orig_calls = None
    orig_sched = None
    for mode in job["modes"]:
        dest = group_dir / mode
        chunk = chunks.get(mode, "")
        calls = [json.loads(s) for s in (dest / "calls.jsonl").read_text().splitlines() if s.strip()]
        assert len(calls) == len(expected_keys) and {(c["step"], c["layer"], c["branch"]) for c in calls} == expected_keys
        assert all(c["mode"] == mode and c["heads"] == job["heads"] and c["logical_length"] == job["logical_length"] for c in calls)
        guard_wall_ms = 0.0
        if mode in ("clustering", "kmeans"):
            assert all(c["appends_our_Stage2"] is False for c in calls)
        elif mode == "svd":
            assert all(c["appends_our_Stage2"] is True and c["permutation_executed"] is True for c in calls)
        elif mode == "adaptive":
            assert all(c.get("constructor_CUDA_includes_guard") is True and isinstance(c.get("adaptive_decision"), dict) for c in calls)
            for c in calls:
                dec = c["adaptive_decision"]
                guard_wall_ms += float(dec.get("guard_wall_ms", 0.0))
                if dec["actual_skip"]:
                    assert c["permutation_executed"] is False and c["appends_our_Stage2"] is False
                else:
                    assert c["permutation_executed"] is True and c["appends_our_Stage2"] is True
        else:
            assert all(c["permutation_executed"] is False for c in calls)

        sched = json.loads((dest / "SCHEDULE.json").read_text())
        assert len(sched["timesteps"]) == 40 and sched["executed_prefix_steps"] == steps

        out_meta_path = dest / "output.json"
        assert out_meta_path.is_file(), f"Missing {out_meta_path} in {group_dir.name} mode={mode}"
        out_meta = json.loads(out_meta_path.read_text())
        assert out_meta.get("output_type") == "latent", f"Expected latent output in {out_meta_path}, got {out_meta}"

        step_timings = [json.loads(x) for x in re.findall(r"\[DENOISE_STEP_TIMING\] (\{[^\n]+\})", chunk)]
        assert len(step_timings) == steps and [x["step"] for x in step_timings] == list(range(steps))

        end_m = re.findall(r"\[SAME_PROCESS_REPLAY\] end run=\d+/\d+ generation_ms=([0-9.]+)", chunk)
        gen_wall_s = float(end_m[-1]) / 1000.0 if end_m else None

        if mode == "original":
            orig_calls = calls
            orig_sched = sched
        else:
            assert orig_calls is not None and orig_sched is not None
            for a, b in zip(orig_calls, calls):
                for k in ("step", "layer", "branch", "per_head_nnz"):
                    assert a.get(k) == b.get(k), f"Mismatch in {group_dir.name} mode={mode} key={k}"
            assert sched["timesteps"] == orig_sched["timesteps"]

        comps = {
            k: sum(float(c[k]) for c in calls)
            for k in (
                "selector_wall_ms",
                "constructor_CUDA_ms",
                "Q_gather_CUDA_ms",
                "mask_metadata_CUDA_ms",
                "kernel_CUDA_ms",
                "restore_CUDA_ms",
                "attention_full_wall_ms",
            )
        }
        comps["adaptive_guard_wall_ms"] = guard_wall_ms
        denoise_s = sum(float(x["elapsed_ms"]) for x in step_timings) / 1000.0

        rows.append(
            dict(
                model=job["model"],
                model_label=job["model_label"],
                family=job["family"],
                family_label=job["family_label"],
                frames=job["frames"],
                length=job["logical_length"],
                mode=mode,
                label=MODE_TO_LABEL[mode],
                adaptive_enabled=(mode == "adaptive"),
                executed_steps=steps,
                scheduler_steps=40,
                calls=len(calls),
                actual_Denoising_s=denoise_s,
                generation_wall_s=gen_wall_s,
                components=comps,
            )
        )

    orig_row = next(r for r in rows if r["mode"] == "original")
    for r in rows:
        r["measured_speedup"] = orig_row["actual_Denoising_s"] / r["actual_Denoising_s"]
        r["Denoising_speedup"] = orig_row["actual_Denoising_s"] / r["actual_Denoising_s"]
        r["attention_path_speedup"] = orig_row["components"]["attention_full_wall_ms"] / r["components"]["attention_full_wall_ms"]

    summary = dict(
        status="complete",
        id=job["id"],
        model=job["model"],
        family=job["family"],
        frames=job["frames"],
        length=job["logical_length"],
        executed_steps=steps,
        rows=rows,
    )
    save_json(group_dir / "SUMMARY.json", summary)
    return summary


def execute_model_job(group_dir: Path, job: dict, args: argparse.Namespace) -> dict:
    if group_dir.exists():
        shutil.rmtree(group_dir)
    group_dir.mkdir(parents=True, exist_ok=True)
    save_json(group_dir / "group_plan.json", job)

    is_ltx = job["model"] == "ltx"
    src_dir = Path(args._resolved_e2e_source_dir) / job["model"] / "source"
    wan_python = str(args._resolved_wan_python)

    env = dict(os.environ)
    for k in list(env):
        if k.startswith(("VLLM_", "SPARSE_", "SPARGE_", "XATTN_", "WAN_CAPTURE_", "LTX_CAPTURE_", "FIG10_", "UNIFIED_")) and k != "VLLM_CACHE_ROOT":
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
        VLLM_BASE_NUM_LAYERS=str(job["layers"]),
        VLLM_NUM_LAYERS=str(job["layers"]),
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
        "latent",
        "--skip-save",
        "--fps",
        str(job["fps"]),
        "--force-exit-after-save",
        "--output",
        str(group_dir / "unused.mp4"),
    ]
    if is_ltx:
        argv += ["--model-class-name", "LTX23Pipeline", "--enable-layerwise-offload", "--audio-sample-rate", "48000"]
    else:
        argv += ["--guidance-scale-high", "3.0", "--flow-shift", "12.0"]

    t0 = time.perf_counter()
    print(
        f"[FIG9_GROUP_START] {group_dir.name} ({job['logical_length']//1000}K tokens, steps={job['steps']}, modes={job['modes']})...",
        flush=True,
    )
    with (group_dir / "generation.log").open("w") as log_f:
        rc = subprocess.call(argv, env=env, cwd=str(src_dir), stdout=log_f, stderr=subprocess.STDOUT)
    elapsed_s = time.perf_counter() - t0
    save_json(group_dir / "EXIT.json", dict(returncode=rc, elapsed_s=round(elapsed_s, 2)))
    if rc != 0:
        raise RuntimeError(f"Fig. 9 group {group_dir.name} failed (rc={rc}); check {group_dir / 'generation.log'}")

    summary = summarize_group(group_dir)
    sp_str = ", ".join(
        f"{r['label']}({r['mode']})={r['measured_speedup']:.4f}x"
        for r in summary["rows"]
    )
    print(f"[FIG9_GROUP_DONE] {group_dir.name} in {elapsed_s:.1f}s | {sp_str}", flush=True)
    return summary


def _summary_matches_contract(
    group_dir: Path,
    existing: dict,
    panel: dict,
    level_idx: int,
    args: argparse.Namespace,
    *,
    require_on_disk_artifacts: bool = True,
) -> bool:
    """Strictly verify that a cached group SUMMARY.json satisfies the requested steps and modes."""
    wa_mode = "adaptive" if args.adaptive_skip else "svd"
    full_modes = ["original", wa_mode, "clustering", "kmeans"]
    expected_job = build_group_plan(panel, level_idx, args.steps, full_modes)

    if existing.get("status") != "complete":
        return False
    if int(existing.get("executed_steps", -1)) != int(args.steps):
        return False
    if int(existing.get("frames", -1)) != int(expected_job["frames"]):
        return False
    if int(existing.get("length", -1)) != int(expected_job["logical_length"]):
        return False
    if wa_mode == "adaptive" and not (PROFILES_DIR / f"{panel['model']}_{panel['family']}.json").is_file():
        return False

    rows_by_mode = {r.get("mode"): r for r in existing.get("rows", [])}
    if not set(full_modes).issubset(rows_by_mode.keys()):
        return False

    expected_calls = int(args.steps) * int(expected_job["layers"]) * 2

    for m in full_modes:
        r = rows_by_mode[m]
        if int(r.get("executed_steps", -1)) != int(args.steps):
            return False
        if int(r.get("calls", -1)) != expected_calls:
            return False
        if m == "adaptive" and not bool(r.get("adaptive_enabled", False)):
            return False

    if require_on_disk_artifacts:
        plan_file = group_dir / "group_plan.json"
        if not plan_file.is_file():
            return False
        saved_plan = json.loads(plan_file.read_text())
        for k in (
            "model", "family", "frames", "logical_length", "height", "width",
            "fps", "layers", "heads", "steps", "schedule_steps",
            "sparse_warmup_steps", "sparse_warmup_layers", "seed", "prompt",
            "guidance_scale", "guidance_scale_high", "flow_shift",
            "threshold", "stride", "chunk_size", "output_type",
        ):
            if saved_plan.get(k) != expected_job.get(k):
                return False
        for m in full_modes:
            out_file = group_dir / m / "output.json"
            if not out_file.is_file():
                return False
            out_meta = json.loads(out_file.read_text())
            if out_meta.get("output_type") != "latent":
                return False

    return True


def run_fig9_group(groups_root: Path, panel: dict, level_idx: int, args: argparse.Namespace) -> dict:
    wa_mode = "adaptive" if args.adaptive_skip else "svd"
    full_modes = ["original", wa_mode, "clustering", "kmeans"]
    job = build_group_plan(panel, level_idx, args.steps, full_modes)
    group_dir = groups_root / job["id"]
    summary_file = group_dir / "SUMMARY.json"

    if args.resume and summary_file.exists():
        existing = json.loads(summary_file.read_text())
        if _summary_matches_contract(group_dir, existing, panel, level_idx, args, require_on_disk_artifacts=True):
            print(
                f"[RESUME] Group already complete (steps={args.steps}, mode={wa_mode}): {group_dir.name}",
                flush=True,
            )
            return existing
        print(
            f"[RESUME_INVALIDATED] Existing {group_dir.name} (steps={existing.get('executed_steps')}) "
            f"does not match requested steps={args.steps}; re-running group.",
            flush=True,
        )

    return execute_model_job(group_dir, job, args)


def write_outputs_and_plot(summaries: list[dict], args: argparse.Namespace) -> None:
    wa_target_mode = "adaptive" if args.adaptive_skip else "svd"
    measured_idx = {}
    for s in summaries:
        for r in s["rows"]:
            if r["label"] == "WaveAlign" and r["mode"] != wa_target_mode:
                continue
            measured_idx[(r["model"], r["family"], int(r["frames"]), r["label"])] = r

    csv_rows = []
    plot_slots = []
    for panel in PANELS:
        levels = LTX_LEVELS if panel["model"] == "ltx" else WAN_LEVELS
        for frames, seq_len in levels:
            for label, color, hatch in PLOT_SERIES:
                mr = measured_idx.get((panel["model"], panel["family"], frames, label))
                if mr is not None:
                    sp = float(mr["measured_speedup"])
                    measured_s = float(mr["actual_Denoising_s"])
                    exec_steps = int(mr["executed_steps"])
                    csv_rows.append(
                        dict(
                            model=panel["model_label"],
                            sparse_method=panel["family_label"],
                            frames=frames,
                            seq_len=seq_len,
                            method=label,
                            adaptive_skip_enabled=bool(mr.get("adaptive_enabled", False)),
                            executed_steps=exec_steps,
                            measured_time_s=f"{measured_s:.3f}",
                            measured_speedup=f"{sp:.4f}",
                        )
                    )
                else:
                    measured_s = None
                    exec_steps = int(args.steps)
                plot_slots.append(
                    dict(
                        panel_key=panel["key"],
                        frames=frames,
                        seq_len=seq_len,
                        label=label,
                        color=color,
                        hatch=hatch,
                        executed_steps=exec_steps,
                        plotted_time_s=measured_s,
                    )
                )

    if csv_rows:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(csv_rows)

    save_json(
        args.out_json,
        dict(
            mode=args.mode,
            steps=args.steps,
            levels=args.levels,
            adaptive_skip_enabled=args.adaptive_skip,
            completed_groups=len([s for s in summaries if any(r["mode"] == wa_target_mode for r in s["rows"])]),
            completed_bars=len(csv_rows),
            rows=csv_rows,
            groups=summaries,
        ),
    )

    try:
        import matplotlib
    except ImportError:
        cand_py = args.plot_python or os.environ.get("GPU_PY") or str(AE_DIR / "outputs/fa4-env/bin/python")
        plot_py = os.path.abspath(cand_py)
        if Path(plot_py).exists() and plot_py != os.path.abspath(sys.executable):
            cmd = [
                plot_py,
                str(Path(__file__).resolve()),
                "--plot-only",
                "--mode",
                args.mode,
                "--work-dir",
                str(args.work_dir),
                "--out-csv",
                str(args.out_csv),
                "--out-json",
                str(args.out_json),
                "--out-pdf",
                str(args.out_pdf),
            ]
            if not args.adaptive_skip:
                cmd.append("--forced-reorder")
            subprocess.check_call(cmd)
            return
        raise

    from paper_plot_styles import plot_fig9_paper_style
    plot_fig9_paper_style(plot_slots, args.out_pdf)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Reproduce Fig. 9 E2E latency & speedup across Wan2.1 and LTX2.3")
    ap.add_argument(
        "--mode",
        choices=["subset", "prefix4-all", "full"],
        default="subset",
        help="subset (4 steps on representative lengths), prefix4-all (4 steps on all 5 lengths), or full (40 steps on all 5 lengths)",
    )
    ap.add_argument("--steps", type=int, default=None, help="Override denoising steps (default: 4 for subset/prefix4-all, 40 for full)")
    ap.add_argument("--levels", type=int, nargs="+", default=None, help="Sequence-length level indices in 0..4 (default: 0 2 4 for subset, 0 1 2 3 4 otherwise)")
    ap.add_argument("--panels", nargs="+", choices=[p["key"] for p in PANELS], default=[p["key"] for p in PANELS])
    ap.add_argument("--adaptive-skip", dest="adaptive_skip", action="store_true", default=True, help="Enable online Adaptive Skip guard (default: True)")
    ap.add_argument("--forced-reorder", dest="adaptive_skip", action="store_false", help="Disable Adaptive Skip and force two-stage reorder on all calls")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    default_out = Path(os.environ.get("OUT", str(AE_DIR / "outputs/h100_results")))
    ap.add_argument("--work-dir", type=Path, default=default_out / "fig9_e2e")
    ap.add_argument("--out-csv", type=Path, default=default_out / "fig9_live.csv")
    ap.add_argument("--out-json", type=Path, default=default_out / "fig9_live.json")
    ap.add_argument("--out-pdf", type=Path, default=default_out / "fig9_live.pdf")
    ap.add_argument("--wan-python", default=None)
    ap.add_argument("--plot-python", default=None)
    ap.add_argument("--plot-only", action="store_true", help="Re-aggregate and plot existing completed groups without running GPU jobs")
    ap.add_argument("--wan-model-dir", default=os.environ.get("WAN_MODEL", str(AE_DIR.parent / "models/Wan2.1-D")))
    ap.add_argument("--ltx-model-dir", default=os.environ.get("LTX_MODEL", str(AE_DIR.parent / "models/LTX-2.3-D")))
    ap.add_argument("--e2e-source-dir", default=None)
    ap.add_argument("--fa4-overlay-dir", default=None)
    ap.add_argument("--cutlass-dsl-dir", default=None)
    args = ap.parse_args()
    if args.steps is None:
        args.steps = 40 if args.mode == "full" else 4
    if args.levels is None:
        args.levels = [0, 2, 4] if args.mode == "subset" else [0, 1, 2, 3, 4]
    return args


def main() -> None:
    from runtime_sources import ensure_fa4_bridge, ensure_runtime_tree, resolve_wan_python

    args = parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    groups_root = args.work_dir / "groups"
    groups_root.mkdir(parents=True, exist_ok=True)

    selected_panels = [p for p in PANELS if p["key"] in args.panels]
    summaries = []

    for lvl in range(5):
        for panel in PANELS:
            frames, _ = (LTX_LEVELS if panel["model"] == "ltx" else WAN_LEVELS)[lvl]
            gdir = groups_root / f"{panel['model']}_{panel['family']}_f{frames}"
            existing_file = gdir / "SUMMARY.json"
            if existing_file.exists():
                existing_doc = json.loads(existing_file.read_text())
                if _summary_matches_contract(
                    gdir,
                    existing_doc,
                    panel,
                    lvl,
                    args,
                    require_on_disk_artifacts=not args.plot_only,
                ):
                    summaries.append(existing_doc)

    if args.plot_only:
        if not summaries:
            raise RuntimeError(
                f"No completed Fig. 9 summaries in {groups_root} match steps={args.steps}"
            )
        write_outputs_and_plot(summaries, args)
        return

    args._resolved_e2e_source_dir = ensure_runtime_tree("e2e_unified", args.e2e_source_dir)
    sync_unified_runtime(Path(args._resolved_e2e_source_dir))
    args._resolved_wan_python = resolve_wan_python(args.wan_python)
    args._resolved_fa4_overlay, args._resolved_cutlass_pkg = ensure_fa4_bridge(args.fa4_overlay_dir, args.cutlass_dsl_dir)

    for lvl in args.levels:
        if lvl < 0 or lvl > 4:
            raise ValueError(f"Invalid level {lvl}; expected 0..4")
        for panel in selected_panels:
            summary = run_fig9_group(groups_root, panel, lvl, args)
            summaries = [s for s in summaries if s["id"] != summary["id"]] + [summary]
            write_outputs_and_plot(summaries, args)

    write_outputs_and_plot(summaries, args)
    print(f"[FIG9_COMPLETE] Wrote {args.out_csv}, {args.out_json}, and {args.out_pdf}", flush=True)


if __name__ == "__main__":
    main()
