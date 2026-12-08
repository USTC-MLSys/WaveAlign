"""Inspect Fig. 11 input provenance and verify native Wan captures before kernel replay."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

AE = Path(__file__).resolve().parent
FRAME_COUNTS = (161, 241, 321, 401, 481)
STEP, LAYER = 16, 24


def show_plan():
    print("frames  tokens  resolution   step/layer")
    for frames in FRAME_COUNTS:
        length = (1 + (frames - 1) // 4) * 3600
        print(f"{frames:>6} {length:>7}  720x1280     {STEP}/{LAYER}")


def native_provenance(folder, meta):
    """Verify that a Fig. 11 capture directory matches its expected Wan2.1 geometry and point metadata."""
    frames = meta["frame"]
    if frames not in FRAME_COUNTS:
        raise ValueError(f"{folder}: unexpected native frame count {frames}")
    length = (1 + (frames - 1) // 4) * 3600
    fields = {"height": 720, "width": 1280, "logical_length": length,
              "denoise_step": STEP, "layer": LAYER, "cfg_branch": "positive"}
    for key, value in fields.items():
        if meta[key] != value:
            raise ValueError(f"{folder}: expected {key}={value}, found {meta[key]}")
    if meta.get("status") != "captured" or not meta.get("mask", {}).get("used_for_generation"):
        raise ValueError(f"{folder}: missing generating-call mask or complete capture")
    config = json.loads((folder.parent / "contract.json").read_text())
    progress = json.loads((folder.parent / "capture_progress.json").read_text())
    for key, value in dict(frames=frames, height=720, width=1280, logical_length=length,
                           denoise_steps=40, heads=40, head_dim=128).items():
        if config.get(key) != value:
            raise ValueError(f"{folder}: native generation contract mismatch for {key}")
    if [STEP, LAYER, "positive"] not in progress["points"] or not (folder / "online_output_probe.pt").is_file():
        raise ValueError(f"{folder}: missing recorded native attention call or output probe")
    return frames, fields


def check_native_capture(folder):
    sys.path.insert(0, str(AE / "table2_anchor"))
    import qkv_codec

    meta = json.loads((folder / "metadata.json").read_text())
    frames, fields = native_provenance(folder, meta)
    length = fields["logical_length"]
    for key in ("q", "k", "v"):
        record = meta["tensors"][key]
        shape = [1, 40, length, 128]
        if (record["shape"] != shape or record["dtype"] != "bfloat16" or record["layout"] != "BHLD"
                or record["raw_bytes"] != 2 * 40 * length * 128):
            raise ValueError(f"{folder}: invalid {key} tensor metadata")
        count = sum(len(raw) for raw in qkv_codec.iter_chunks(folder / f"{key}.bf16zs"))
        if count != record["raw_bytes"]:
            raise ValueError(f"{folder}: decoded {key} failed its byte-size check")
    print(json.dumps({"frames": frames, **fields, "verified": True}))
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-dir", action="append", type=Path, default=[],
                        help="a native capture directory with metadata.json and q/k/v.bf16zs")
    parser.add_argument("--require-full-sweep", action="store_true",
                        help="expect one verified native capture for each of the five frame counts")
    parser.add_argument("--dump", nargs="+", type=int, choices=FRAME_COUNTS, metavar="FRAMES",
                        help="run native generation to the paper capture position for each frame count")
    parser.add_argument("--dump-to", type=Path)
    parser.add_argument("--capture-source", type=Path, default=None,
                        help="optional directory for instrumented Wan text_to_video.py (auto-materialized from ae/vendor/runtime_sources if omitted or absent)")
    parser.add_argument("--wan-python", type=Path, default=None,
                        help="Python executable in the Wan generation environment (defaults to $WAN_PY or ae/outputs/wan-env/bin/python)")
    parser.add_argument("--model", type=Path, help="local Wan2.1-T2V-14B model directory")
    parser.add_argument("--fa4-overlay", type=Path, default=None, help="optional FA4 overlay dir (auto-resolved from fa4-env)")
    parser.add_argument("--cutlass-pkg", type=Path, default=None, help="optional CUTLASS dsl_packages dir (auto-resolved from fa4-env)")
    args = parser.parse_args()
    if args.dump:
        if not all((args.dump_to, args.model)):
            parser.error("--dump requires --dump-to and --model")
        if args.native_dir or args.require_full_sweep or sys.flags.optimize:
            parser.error("use --dump separately from verification options, without -O")
        from dump_fig11 import dump_native
        dump_native(args)
        return
    if not args.native_dir and not args.require_full_sweep:
        show_plan()
        return
    if sys.flags.optimize:
        parser.error("run without -O so the archived decoder checks stream integrity")
    frames = [check_native_capture(folder) for folder in args.native_dir]
    if len(set(frames)) != len(frames):
        parser.error("duplicate native frame count")
    if args.require_full_sweep and set(frames) != set(FRAME_COUNTS):
        parser.error(f"missing native frame counts: {sorted(set(FRAME_COUNTS) - set(frames))}")


if __name__ == "__main__":
    main()
