#!/usr/bin/env python3
"""Self-contained runtime source-tree materializer and FA4/CUTLASS overlay bridge.

Eliminates any dependency on external host directories:
- Materializes instrumented Wan/LTX generation & capture source trees directly from
  `ae/vendor/runtime_sources/` + the repository's `vllm_omni/` tree using
  `ae/vendor/runtime_sources/MANIFEST.json`.
- Builds/resolves the isolated `fa4-overlay` + `nvidia_cutlass_dsl/dsl_packages`
  bridge directly from the installed `fa4-env` virtual environment.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

AE_DIR = Path(__file__).resolve().parent
REPO_ROOT = AE_DIR.parent
VENDOR_RS = AE_DIR / "vendor/runtime_sources"


def _materialize_single_tree(tree_key: str, dest_dir: Path, manifest: dict) -> Path:
    dest_dir = dest_dir.resolve()
    entries: dict[str, dict] = manifest["trees"][tree_key]
    stamp = dest_dir / ".wavealign_runtime_stamp.json"
    if stamp.is_file() and (dest_dir / "text_to_video.py").is_file():
        try:
            meta = json.loads(stamp.read_text())
            if meta.get("tree_key") == tree_key and meta.get("files") == len(entries) and meta.get("stamp_v") == 2:
                return dest_dir
        except Exception:
            pass
    # If user supplied an already-populated custom source tree, respect it directly.
    if (dest_dir / "text_to_video.py").is_file() and not stamp.exists():
        return dest_dir

    dest_dir.mkdir(parents=True, exist_ok=True)
    for rel, info in entries.items():
        origin = info["origin"]
        if origin == "repo":
            src = REPO_ROOT / rel
        elif origin == "common":
            src = VENDOR_RS / "common" / rel
        else:
            src = VENDOR_RS / origin / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing vendored runtime file for {tree_key}:{rel} at {src}")
        dst = dest_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    stamp.write_text(
        json.dumps({"tree_key": tree_key, "files": len(entries), "stamp_v": 2}, indent=2) + "\n"
    )
    return dest_dir


def ensure_runtime_tree(kind: str, target_dir: Path | str | None = None) -> Path:
    """Ensure the requested instrumented source tree exists on disk and return its path.

    `kind` is one of:
      - "wan_capture"   : Instrumented Wan2.1 XAttention Q/K/V capture tree (Fig. 11/14/2)
      - "wan_census"    : Instrumented Wan2.1 22-step online wave-census tree (Fig. 5)
      - "ltx_step0"     : Instrumented LTX-2.3 step-0 Q/K/V capture tree (Fig. 2)
      - "e2e_unified"   : Unified Wan2.1 + LTX-2.3 E2E benchmark tree (Calibration, Table III, Fig. 9)
    """
    manifest_path = VENDOR_RS / "MANIFEST.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing runtime manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())

    if target_dir is None:
        base = AE_DIR / "outputs/runtime_sources" / kind
    else:
        base = Path(target_dir).expanduser().resolve()

    if kind in ("wan_capture", "wan_census", "ltx_step0"):
        return _materialize_single_tree(kind, base, manifest)

    if kind == "e2e_unified":
        wan_src = _materialize_single_tree("e2e_wan21", base / "wan21/source", manifest)
        ltx_src = _materialize_single_tree("e2e_ltx", base / "ltx/source", manifest)
        for model, src_root, rt_src, rt_dst in [
            ("wan21", wan_src, AE_DIR / "vendor/e2e_runtime/wan_capture_runtime.py", "capture_runtime.py"),
            ("ltx", ltx_src, AE_DIR / "vendor/e2e_runtime/ltx_prefix_runtime.py", "ltx_prefix_runtime.py"),
        ]:
            shutil.copyfile(rt_src, src_root / rt_dst)
            cons_dir = base / model / "constructors"
            cons_dir.mkdir(parents=True, exist_ok=True)
            for helper in ("algorithms.py", "adaptive_guard.py"):
                shutil.copyfile(AE_DIR / "vendor/e2e_runtime" / helper, cons_dir / helper)
            prof_src = AE_DIR / "vendor/e2e_runtime/profiles"
            if prof_src.is_dir():
                prof_dst = cons_dir / "profiles"
                prof_dst.mkdir(parents=True, exist_ok=True)
                for pf in prof_src.glob("*.json"):
                    shutil.copyfile(pf, prof_dst / pf.name)
            q_exp = AE_DIR / "vendor/table3_eval/quality_export.py"
            if q_exp.is_file():
                shutil.copyfile(q_exp, src_root / "quality_export.py")
        wan_pipe_src = VENDOR_RS / "common/vllm_omni/diffusion/models/wan2_2/pipeline_wan2_2.py"
        wan_pipe_dst = wan_src / "vllm_omni/diffusion/models/wan2_2/pipeline_wan2_2.py"
        if wan_pipe_src.is_file() and wan_pipe_dst.parent.is_dir():
            shutil.copyfile(wan_pipe_src, wan_pipe_dst)
        return base

    raise ValueError(f"Unknown runtime source kind: {kind!r}")


def _is_patched_fa4_interface(iface: Path) -> bool:
    return iface.is_file() and ("tile_mn" in iface.read_text(errors="ignore"))


def _find_fa4_site_packages(gpu_python: Path | str | None = None) -> Path:
    # NOTE: Do NOT call .resolve() on venv python binaries, because venv/bin/python is a
    # symlink to /usr/bin/python3.12; os.path.abspath preserves the venv prefix!
    env_roots = []
    for raw_py in (
        gpu_python,
        os.environ.get("GPU_PY"),
        AE_DIR / "outputs/fa4-env/bin/python",
        sys.executable,
    ):
        if not raw_py:
            continue
        py = Path(os.path.abspath(Path(raw_py).expanduser()))
        if py.is_file() or py.is_symlink():
            env_roots.append(py.parent.parent)
    env_roots.append(Path(sys.prefix))

    for env_root in env_roots:
        for sp in sorted((env_root / "lib").glob("python*/site-packages")):
            if _is_patched_fa4_interface(sp / "flash_attn/cute/interface.py") and (
                sp / "nvidia_cutlass_dsl/dsl_packages"
            ).is_dir():
                return sp.resolve()
    raise FileNotFoundError(
        "Could not locate patched FA4 + CUTLASS environment (GPU_PY). Run first:\n"
        '  bash ae/fa4/install.sh "$PWD/ae/outputs/fa4-env"\n'
        '  export GPU_PY="$PWD/ae/outputs/fa4-env/bin/python"'
    )


def build_fa4_overlay_from_site_packages(site_packages: Path, overlay_dir: Path) -> Path:
    overlay_dir = overlay_dir.resolve()
    overlay_dir.mkdir(parents=True, exist_ok=True)
    patterns = (
        "flash_attn",
        "nvidia_cutlass_dsl*",
        "quack*",
        "tvm_ffi*",
        "apache_tvm_ffi*",
    )
    for pat in patterns:
        for item in sorted(site_packages.glob(pat)):
            dst = overlay_dir / item.name
            if dst.is_symlink() or dst.exists():
                if dst.is_symlink() and dst.resolve() == item.resolve():
                    continue
                if dst.is_symlink() or dst.is_file():
                    dst.unlink()
                else:
                    shutil.rmtree(dst)
            dst.symlink_to(item.resolve())
    return overlay_dir


def ensure_fa4_bridge(
    fa4_overlay: Path | str | None = None,
    cutlass_pkg: Path | str | None = None,
    gpu_python: Path | str | None = None,
) -> tuple[Path, Path]:
    """Return `(fa4_overlay_dir, cutlass_dsl_packages_dir)`, auto-building the overlay if needed."""
    ov = Path(fa4_overlay).expanduser().resolve() if fa4_overlay else None
    cp = Path(cutlass_pkg).expanduser().resolve() if cutlass_pkg else None
    if ov and cp and _is_patched_fa4_interface(ov / "flash_attn/cute/interface.py") and cp.is_dir():
        return ov, cp

    sp = _find_fa4_site_packages(gpu_python)
    target_ov = ov if ov is not None else (sp.parent.parent.parent / "fa4-overlay")
    build_fa4_overlay_from_site_packages(sp, target_ov)
    target_cp = cp if (cp is not None and cp.is_dir()) else (sp / "nvidia_cutlass_dsl/dsl_packages")
    return target_ov.resolve(), target_cp.resolve()


def resolve_wan_python(wan_python: Path | str | None = None) -> Path:
    """Locate and validate the Wan/LTX vLLM-Omni generation Python executable."""
    if wan_python is not None:
        p = Path(wan_python).expanduser()
        if p.is_file():
            return Path(os.path.abspath(p))
        raise FileNotFoundError(
            f"Wan/LTX generation Python not found at {p}.\n"
            'Install the generation environment first via:\n'
            '  bash ae/wan_env/install.sh "$PWD/ae/outputs/wan-env"'
        )
    for cand in (os.environ.get("WAN_PY"), AE_DIR / "outputs/wan-env/bin/python"):
        if cand and Path(cand).expanduser().is_file():
            return Path(os.path.abspath(Path(cand).expanduser()))
    raise FileNotFoundError(
        "Wan/LTX generation Python environment not found.\n"
        'Install it via:\n'
        '  bash ae/wan_env/install.sh "$PWD/ae/outputs/wan-env"\n'
        'and export WAN_PY="$PWD/ae/outputs/wan-env/bin/python".'
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--kind",
        choices=["all", "wan_capture", "wan_census", "ltx_step0", "e2e_unified"],
        default="all",
    )
    ap.add_argument("--out", type=Path, default=None, help="Target directory (for single kind) or parent directory (for all)")
    args = ap.parse_args()
    if args.kind == "all":
        parent = (args.out or (AE_DIR / "outputs/runtime_sources")).resolve()
        for k in ("wan_capture", "wan_census", "ltx_step0", "e2e_unified"):
            p = ensure_runtime_tree(k, parent / k)
            print(f"[READY] {k:<12} -> {p}")
    else:
        p = ensure_runtime_tree(args.kind, args.out)
        print(f"[READY] {args.kind:<12} -> {p}")


if __name__ == "__main__":
    main()
