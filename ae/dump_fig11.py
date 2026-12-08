"""Collect one native-length Wan capture using the instrumented generation pipeline."""
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from prepare_fig11 import AE, STEP, LAYER, check_native_capture


def stop_generation(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def dump_native(args):
    import fcntl
    from runtime_sources import ensure_fa4_bridge, ensure_runtime_tree, resolve_wan_python

    out = args.dump_to.resolve()
    source = ensure_runtime_tree("wan_capture", args.capture_source)
    model = args.model.resolve(strict=True)
    wan_python = str(resolve_wan_python(args.wan_python))
    fa4_overlay, cutlass_pkg = ensure_fa4_bridge(
        getattr(args, "fa4_overlay", None),
        getattr(args, "cutlass_pkg", None),
    )
    settings = json.loads((AE / "evidence/fig11-f401-capture-settings.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".capture.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for frames in args.dump:
            length = ((frames - 1) // 4 + 1) * 3600
            config = dict(settings, frames=frames, logical_length=length, model=str(model),
                          capture_steps=[STEP], capture_layers=[LAYER], capture_cfg_branches=["positive"],
                          expected_points=1, output_probe_queries=8, reserve_bytes=2 * 1024**3)
            final = out / f"F{frames}"
            point_name = f"step{STEP:02d}_layer{LAYER:02d}_positive"
            if final.exists():
                if json.loads((final / "contract.json").read_text()) != config:
                    raise ValueError(f"Capture configuration changed: {final}")
                check_native_capture(final / point_name)
                continue
            attempt = Path(tempfile.mkdtemp(dir=out, prefix=f".F{frames}-"))
            (attempt / "contract.json").write_text(json.dumps(config, indent=2))
            env = os.environ.copy()
            env.update(WAN_CAPTURE_DIR=str(attempt), VLLM_OMNI_SKIP_DUMMY_RUN="1",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       TORCH_COMPILE_DISABLE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                       VLLM_MODE="no_reorder", SPARSE_MODE="xattn")
            py_parts = [str(source), str(fa4_overlay), str(cutlass_pkg)]
            if env.get("PYTHONPATH"):
                py_parts.append(env["PYTHONPATH"])
            env["PYTHONPATH"] = os.pathsep.join(py_parts)
            cmd = [wan_python, str(source / "text_to_video.py"), "--model", str(model),
                   "--prompt", config["prompt"], "--seed", str(config["seed"]),
                   "--height", str(config["height"]), "--width", str(config["width"]),
                   "--num-frames", str(frames), "--num-inference-steps", str(config["denoise_steps"]),
                   "--guidance-scale", str(config["guidance_scale"]),
                   "--guidance-scale-high", str(config["guidance_scale_high"]),
                   "--flow-shift", str(config["flow_shift"]), "--enable-layerwise-offload",
                   "--enforce-eager", "--output", str(attempt / "video.mp4")]
            print(f"Starting native F{frames}, {length} tokens. Log: {attempt}/generation.log", flush=True)
            with (attempt / "generation.log").open("x") as log:
                process = subprocess.Popen(cmd, cwd=source, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    while not (attempt / "capture_progress.json").exists():
                        if process.poll() is not None:
                            raise RuntimeError(f"Generation exited {process.returncode} before capture; see {log.name}")
                        time.sleep(2)
                finally:
                    stop_generation(process)
            progress = json.loads((attempt / "capture_progress.json").read_text())
            if progress["points"] != [[STEP, LAYER, "positive"]] or progress["completed"] != 1:
                raise ValueError(f"Unexpected capture report: {progress}")
            check_native_capture(attempt / point_name)
            attempt.rename(final)
            print(f"Verified native F{frames}: {final / point_name}", flush=True)
