"""Clean E2E row-reordering constructor bridge for Table III and Fig. 9."""
from __future__ import annotations

import os
import sys
from pathlib import Path

AE_DIR = Path(os.environ.get("WAVEALIGN_AE_DIR", Path(__file__).resolve().parents[2]))
if str(AE_DIR) not in sys.path:
    sys.path.insert(0, str(AE_DIR))

import fig11_baselines
import paper_constructor

PARAMETERS = {
    "original": {"row_order": "identity", "stage2": False},
    "dense": {"row_order": "identity", "stage2": False},
    "xattention_original": {"row_order": "identity", "stage2": False},
    "sparge_original": {"row_order": "identity", "stage2": False},
    "svd": {"method": "mfcsi_rib_s1_nnz_s2", "rank": 2, "iterations": 15, "wave_size": 132, "stage2": True},
    "adaptive": {"method": "adaptive_skip_tree_plus_mfcsi_rib_s1_nnz_s2", "rank": 2, "iterations": 15, "wave_size": 132, "stage2": True, "adaptive_guard": True},
    "xattention_svd": {"method": "mfcsi_rib_s1_nnz_s2", "rank": 2, "iterations": 15, "wave_size": 132, "stage2": True},
    "sparge_svd": {"method": "mfcsi_rib_s1_nnz_s2", "rank": 2, "iterations": 15, "wave_size": 132, "stage2": True},
    "clustering": {"family": "clustering", "spectral_dim": 1, "clusters": 16, "power_iterations": 20, "kmeans_iterations": 8, "seed": 42, "stage2": False},
    "kmeans": {"family": "kmeans", "clusters": 16, "max_iterations": 20, "seed": 42, "stage2": False},
}

PURITY_STATS = {"forbidden_stage2_calls": 0}
MODES = ["original", "svd", "clustering", "kmeans"]


def build(mask, mode: str):
    if mode in ("original", "dense", "xattention_original", "sparge_original"):
        return None
    if mode in ("svd", "xattention_svd", "sparge_svd"):
        s1 = paper_constructor.stage1(mask)
        return paper_constructor.stage2(s1, mask)
    if mode in ("clustering", "kmeans"):
        return fig11_baselines.construct(mask, mode)
    raise ValueError(f"Unsupported E2E reorder mode: {mode!r}")


_WARMED_ALGOS: set[tuple[str, int, int, str]] = set()


def warmup_mode(mode: str, heads: int, length: int, device: str = "cuda") -> None:
    import torch

    eff = "svd" if mode == "adaptive" else mode
    if eff in ("original", "dense", "xattention_original", "sparge_original"):
        return
    key = (eff, int(heads), int(length), str(device))
    if key in _WARMED_ALGOS:
        return
    rows = min(256, max(16, (int(length) + 127) // 128))
    dummy = torch.zeros((int(heads), rows, rows), dtype=torch.bool, device=device)
    diag = torch.arange(rows, device=device)
    dummy[:, diag, diag] = True
    dummy[:, :, 0] = True
    _ = build(dummy, eff)
    torch.cuda.synchronize()
    del dummy
    _WARMED_ALGOS.add(key)

