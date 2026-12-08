"""Generate Fig. 11 selector masks (minference, sparge, flexprefill) live on a native Wan capture.

Uses standalone algorithm implementations in ae/vendor/ via selectors_lib.py.
"""
import argparse
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch

from prepare_fig11 import AE, native_provenance
from selectors_lib import build_selector_mask, VENDOR_DIR

sys.path.insert(0, str(AE / "table2_anchor"))
from qkv_codec import load


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("source_pool", nargs="?", type=Path, default=None,
                        help="Optional vendor directory path (defaults to ae/vendor)")
    parser.add_argument("--families", nargs="+", choices=["minference", "flexprefill", "sparge"],
                        default=["minference", "sparge", "flexprefill"])
    args = parser.parse_args()
    meta = json.loads((args.capture / "metadata.json").read_text())
    frames, _ = native_provenance(args.capture, meta)
    rows = math.ceil(meta["logical_length"] / 128)
    output = args.capture / "selectors"
    output.mkdir(exist_ok=True)

    todo = []
    for family in args.families:
        target = output / family
        if (target / "selector.json").is_file() and (target / "mask.npz").is_file():
            rec = json.loads((target / "selector.json").read_text())
            if rec.get("family") != family or rec.get("frames") != frames:
                raise ValueError(f"Selector metadata mismatch at {target}")
            with np.load(target / "mask.npz", allow_pickle=False) as f:
                shape = tuple(f["shape"])
            if shape != (40, rows, rows):
                raise ValueError(f"Unexpected selector mask shape {shape} at {target}")
            print(frames, family, f"density={rec['density']:.4f}", "(verified existing)", flush=True)
        else:
            todo.append(family)

    if not todo:
        return

    torch.backends.cuda.matmul.allow_tf32 = False
    q, k = [load(args.capture / f"{name}.bf16zs", meta["tensors"][name], device="cuda") for name in "qk"]
    for family in todo:
        mask, config = build_selector_mask(
            family, q, k, model_kind="wan", layer=meta["layer"],
            frames=frames,
        )
        if mask.shape != (40, rows, rows) or not mask.any(-1).all():
            raise ValueError(f"Invalid {family} native block mask")
        raw = mask.cpu().numpy()
        record = dict(
            family=family,
            frames=frames,
            layer=meta["layer"],
            logical_length=meta["logical_length"],
            density=float(raw.mean()),
            parameters=config,
        )
        target = output / family
        pending = Path(tempfile.mkdtemp(dir=output, prefix=f".{family}-"))
        np.savez_compressed(pending / "mask.npz", shape=raw.shape, bits=np.packbits(raw, bitorder="little"))
        (pending / "selector.json").write_text(json.dumps(record, indent=2) + "\n")
        pending.rename(target)
        print(frames, family, f"density={record['density']:.4f}", flush=True)


if __name__ == "__main__":
    main()
