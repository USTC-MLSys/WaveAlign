"""Paper §IV-E Adaptive Reordering Skip: Offline Cost-Sensitive Tree Learner & Online GPU Guard.

Implements:
1. Exact §IV-E feature extraction {seqlen, density, Sw, Sg} on both CPU (reference) and GPU (fused Triton):
   - Wave reuse factor r(B) = sum_{q in B} NNZ(q) / |union_{q in B} KV(q)|
   - Sw: arithmetic mean over consecutive W=132 waves in original row order across heads
   - Sg: arithmetic mean over uniform-without-replacement row groups matching wave sizes across heads
2. Exact §IV-E offline policy learning:
   - Stratum-weighted latency regret relative to faster profiled path
   - Beam search (max_depth=4, max_leaves=8) with one-step child-split lookahead
   - Active-feature witness verification across decision regions
3. Per-(DiT-model, sparse-method) frozen profile loading & online GPU decision guard.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from itertools import combinations
import json
import math
from pathlib import Path
import time

import numpy as np

try:
    import torch
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    _HAS_TORCH_TRITON = True
except ModuleNotFoundError:  # CPU-only environment (e.g. --self-test-cpu without CUDA/Triton)
    torch = None  # type: ignore[assignment]
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    libdevice = None  # type: ignore[assignment]
    _HAS_TORCH_TRITON = False


def _inference_mode():
    if _HAS_TORCH_TRITON:
        return torch.inference_mode()
    return lambda fn: fn


def _triton_jit(fn):
    if _HAS_TORCH_TRITON:
        return triton.jit(fn)
    return fn

FEATURE_NAMES = ("seqlen", "density", "Sw", "Sg")
DEFAULT_WAVE_ROWS = 132
DEFAULT_SAMPLE_SEED = 20261011

PROFILES_DIR = Path(__file__).resolve().parent / "profiles"
_LOADED_PROFILES: dict[str, dict] = {}
_WARMED: set[tuple[int, int, str]] = set()


# ---------------------------------------------------------------------------
# 1. Feature Extraction: CPU Reference & Fused Triton GPU Implementation
# ---------------------------------------------------------------------------
@lru_cache(maxsize=32)
def global_sample_indices_np(
    heads: int,
    rows: int,
    wave_rows: int = DEFAULT_WAVE_ROWS,
    seed: int = DEFAULT_SAMPLE_SEED,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = np.empty((heads, rows), dtype=np.int32)
    for h in range(heads):
        for start in range(0, rows, wave_rows):
            w = min(wave_rows, rows - start)
            idx[h, start : start + w] = rng.choice(rows, size=w, replace=False)
    idx.setflags(write=False)
    return idx


@lru_cache(maxsize=8)
def _global_sample_indices_gpu(
    heads: int,
    rows: int,
    wave_rows: int,
    seed: int,
    device_str: str,
) -> torch.Tensor:
    arr = global_sample_indices_np(heads, rows, wave_rows, seed).copy()
    return torch.tensor(arr, device=device_str, dtype=torch.int32)


def clear_gpu_caches() -> None:
    _global_sample_indices_gpu.cache_clear()


def compute_features_cpu(
    mask_np: np.ndarray,
    seqlen: int,
    wave_rows: int = DEFAULT_WAVE_ROWS,
    seed: int = DEFAULT_SAMPLE_SEED,
) -> dict[str, float]:
    heads, rows, cols = mask_np.shape
    idx = global_sample_indices_np(heads, rows, wave_rows, seed)
    sw_list: list[float] = []
    sg_list: list[float] = []
    for h in range(heads):
        mh = mask_np[h]
        gh = mh[idx[h]]
        for start in range(0, rows, wave_rows):
            end = min(rows, start + wave_rows)
            w_loc = mh[start:end]
            w_glb = gh[start:end]
            u_loc = int(w_loc.any(axis=0).sum())
            u_glb = int(w_glb.any(axis=0).sum())
            sw_list.append(float(w_loc.sum()) / u_loc if u_loc > 0 else 0.0)
            sg_list.append(float(w_glb.sum()) / u_glb if u_glb > 0 else 0.0)
    return dict(
        seqlen=float(seqlen),
        density=float(mask_np.sum() / (heads * rows * cols)),
        Sw=float(np.mean(sw_list)),
        Sg=float(np.mean(sg_list)),
    )


@_triton_jit
def _bit_or(a, b):
    return a | b


@_triton_jit
def _pack_mask_kernel(
    mask,
    packed,
    R: tl.constexpr,
    C: tl.constexpr,
    PW: tl.constexpr,
    BR: tl.constexpr = 64,
    BC: tl.constexpr = 256,
):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    vals = tl.load(
        mask + rows[:, None] * C + cols[None, :],
        (rows[:, None] < R) & (cols[None, :] < C),
        other=0,
    ).to(tl.uint32)
    bits = tl.reshape(vals, (BR, BC // 32, 32))
    words = tl.sum(bits << tl.arange(0, 32)[None, None, :], axis=2).to(tl.uint32)
    out_cols = tl.program_id(1) * (BC // 32) + tl.arange(0, BC // 32)
    tl.store(
        packed + rows[:, None] * PW + out_cols[None, :],
        words,
        (rows[:, None] < R) & (out_cols[None, :] < PW),
    )


@_triton_jit
def _both_waves_kernel(
    packed,
    indices,
    visits,
    unions,
    ROWS: tl.constexpr,
    PW: tl.constexpr,
    WAVES: tl.constexpr,
    W: tl.constexpr,
    TILES: tl.constexpr,
    GROUPS: tl.constexpr,
    BW: tl.constexpr = 16,
    BR: tl.constexpr = 256,
):
    group = tl.program_id(0)
    head = group // WAVES
    wave = group % WAVES
    r = wave * W + tl.arange(0, BR)
    valid = (tl.arange(0, BR) < W) & (r < ROWS)
    c = tl.program_id(1) * BW + tl.arange(0, BW)
    selected = tl.load(indices + head * ROWS + r, valid, other=0)
    local = tl.load(
        packed + (head * ROWS + r[:, None]) * PW + c[None, :],
        valid[:, None] & (c[None, :] < PW),
        other=0,
    )
    glob = tl.load(
        packed + (head * ROWS + selected[:, None]) * PW + c[None, :],
        valid[:, None] & (c[None, :] < PW),
        other=0,
    )
    lv = tl.sum(tl.sum(libdevice.popc(local.to(tl.int32)), 0), 0)
    gv = tl.sum(tl.sum(libdevice.popc(glob.to(tl.int32)), 0), 0)
    lu = tl.sum(libdevice.popc(tl.reduce(local, 0, _bit_or).to(tl.int32)), 0)
    gu = tl.sum(libdevice.popc(tl.reduce(glob, 0, _bit_or).to(tl.int32)), 0)
    dest = group * TILES + tl.program_id(1)
    tl.store(visits + dest, lv)
    tl.store(visits + GROUPS * TILES + dest, gv)
    tl.store(unions + dest, lu)
    tl.store(unions + GROUPS * TILES + dest, gu)


@_triton_jit
def _finish_features_kernel(
    visits,
    unions,
    out,
    GROUPS: tl.constexpr,
    TILES: tl.constexpr,
    CELLS: tl.constexpr,
    BG: tl.constexpr,
    BT: tl.constexpr,
):
    g = tl.arange(0, BG)
    t = tl.arange(0, BT)
    offset = g[:, None] * TILES + t[None, :]
    valid = (g[:, None] < GROUPS) & (t[None, :] < TILES)
    lv = tl.sum(tl.load(visits + offset, valid, other=0).to(tl.int64), 1)
    gv = tl.sum(tl.load(visits + GROUPS * TILES + offset, valid, other=0).to(tl.int64), 1)
    lu = tl.sum(tl.load(unions + offset, valid, other=0).to(tl.int64), 1)
    gu = tl.sum(tl.load(unions + GROUPS * TILES + offset, valid, other=0).to(tl.int64), 1)
    sw = tl.sum(tl.where(lu > 0, lv.to(tl.float64) / tl.maximum(lu, 1), 0.0), 0) / GROUPS
    sg = tl.sum(tl.where(gu > 0, gv.to(tl.float64) / tl.maximum(gu, 1), 0.0), 0) / GROUPS
    density = tl.sum(lv, 0).to(tl.float64) / CELLS
    tl.store(out, density)
    tl.store(out + 1, sw)
    tl.store(out + 2, sg)


@_inference_mode()
def compute_features_gpu(
    mask: torch.Tensor,
    seqlen: int,
    wave_rows: int = DEFAULT_WAVE_ROWS,
    seed: int = DEFAULT_SAMPLE_SEED,
) -> dict[str, float]:
    heads, rows, cols = map(int, mask.shape)
    total_rows = heads * rows
    pw = triton.cdiv(cols, 32)
    rb, cb = triton.cdiv(total_rows, 64), triton.cdiv(cols, 256)
    packed = torch.empty((total_rows, pw), dtype=torch.uint32, device=mask.device)
    _pack_mask_kernel[(rb, cb)](mask, packed, total_rows, cols, pw, num_warps=8)
    waves = triton.cdiv(rows, wave_rows)
    groups = heads * waves
    tiles = triton.cdiv(pw, 16)
    indices = _global_sample_indices_gpu(heads, rows, wave_rows, seed, str(mask.device))
    visits = torch.empty((2 * groups * tiles,), dtype=torch.int32, device=mask.device)
    unions = torch.empty_like(visits)
    out = torch.empty((3,), dtype=torch.float64, device=mask.device)
    _both_waves_kernel[(groups, tiles)](
        packed, indices, visits, unions, rows, pw, waves, wave_rows, tiles, groups, num_warps=8
    )
    _finish_features_kernel[(1,)](
        visits,
        unions,
        out,
        groups,
        tiles,
        mask.numel(),
        triton.next_power_of_2(groups),
        triton.next_power_of_2(tiles),
        num_warps=8,
    )
    density, sw, sg = out.cpu().tolist()
    del packed, visits, unions, out
    return dict(seqlen=float(seqlen), density=float(density), Sw=float(sw), Sg=float(sg))


# ---------------------------------------------------------------------------
# 2. Cost-Sensitive Decision Tree Learner (§IV-E: Beam Search + Lookahead)
# ---------------------------------------------------------------------------
def predict_tree(tree: dict, feat: dict) -> str:
    node = tree
    while "feature" in node:
        f = node["feature"]
        node = node["left"] if float(feat[f]) <= float(node["threshold"]) else node["right"]
    act = node["action"]
    if isinstance(act, (int, bool)):
        return "reorder" if bool(act) else "skip"
    return str(act)


def count_leaves(node: dict) -> int:
    if "feature" not in node:
        return 1
    return count_leaves(node["left"]) + count_leaves(node["right"])


def tree_depth(node: dict) -> int:
    if "feature" not in node:
        return 0
    return 1 + max(tree_depth(node["left"]), tree_depth(node["right"]))


def used_features(node: dict) -> set[str]:
    if "feature" not in node:
        return set()
    return {str(node["feature"])} | used_features(node["left"]) | used_features(node["right"])


def active_features(tree: dict, feature_names: tuple[str, ...] = FEATURE_NAMES) -> set[str]:
    """Exact axis-aligned witness check: f is active iff varying only f flips Skip <-> Reorder."""
    regions: list[tuple[str, dict[str, tuple[float, float]]]] = []

    def walk(node: dict, bounds: dict[str, tuple[float, float]]) -> None:
        if "feature" not in node:
            regions.append((predict_tree(node, {}), bounds))
            return
        f = str(node["feature"])
        thr = float(node["threshold"])
        lo, hi = bounds[f]
        if lo < min(hi, thr):
            b_left = dict(bounds)
            b_left[f] = (lo, min(hi, thr))
            walk(node["left"], b_left)
        if max(lo, thr) < hi:
            b_right = dict(bounds)
            b_right[f] = (max(lo, thr), hi)
            walk(node["right"], b_right)

    walk(tree, {f: (-math.inf, math.inf) for f in feature_names})
    present = used_features(tree)
    active: set[str] = set()
    for (a1, b1), (a2, b2) in combinations(regions, 2):
        if a1 == a2:
            continue
        disjoint = {f for f in feature_names if max(b1[f][0], b2[f][0]) >= min(b1[f][1], b2[f][1])}
        if len(disjoint) == 1:
            active.update(disjoint & present)
    return active


def _tree_signature(node: dict):
    if "feature" not in node:
        return ("leaf", node["action"])
    return (
        node["feature"],
        round(float(node["threshold"]), 10),
        _tree_signature(node["left"]),
        _tree_signature(node["right"]),
    )


def fit_cost_sensitive_tree(
    records: list[dict],
    *,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
    max_depth: int = 4,
    max_leaves: int = 8,
    min_samples_leaf: int = 2,
    beam_width: int = 12,
    candidates_per_direction: int = 4,
    lookahead: bool = True,
) -> dict:
    """Learn a cost-sensitive decision tree (§IV-E) minimizing weighted latency regret."""
    assert len(records) >= 2 * max(1, min_samples_leaf), "Insufficient calibration records"
    n = len(records)
    x = np.array([[float(r[f]) for f in feature_names] for r in records], dtype=np.float64)
    assert np.isfinite(x).all(), "Non-finite feature value in calibration records"

    # Stratum-normalized weights (§IV-E weighted latency regret relative to faster profiled path)
    group_faster_sum: dict[str, float] = defaultdict(float)
    groups: list[str] = []
    for r in records:
        g = str(r.get("weight_group", int(round(float(r["seqlen"])))))
        groups.append(g)
        faster = min(float(r["original_ms"]), float(r["forced_total_ms"]))
        group_faster_sum[g] += max(faster, 1e-3)
    num_groups = max(1, len(group_faster_sum))

    # Regret matrix: col 0 = skip regret, col 1 = reorder regret
    w_regret = np.zeros((n, 2), dtype=np.float64)
    raw_regret = np.zeros((n, 2), dtype=np.float64)
    for i, r in enumerate(records):
        orig_c = float(r["original_ms"]) + float(r.get("guard_ms", 0.0))
        forc_c = float(r["forced_total_ms"]) + float(r.get("guard_ms", 0.0))
        best_c = min(orig_c, forc_c)
        raw_regret[i, 0] = orig_c - best_c
        raw_regret[i, 1] = forc_c - best_c
        scale = num_groups * group_faster_sum[groups[i]]
        w_regret[i, 0] = raw_regret[i, 0] / scale
        w_regret[i, 1] = raw_regret[i, 1] / scale

    def make_leaf(ids: tuple[int, ...], depth: int, action_idx: int | None = None) -> dict:
        arr = np.asarray(ids, dtype=np.int64)
        sums = w_regret[arr].sum(axis=0)
        if action_idx is None:
            action_idx = int(sums[1] < sums[0])
        return dict(
            action="reorder" if action_idx == 1 else "skip",
            samples=int(len(ids)),
            depth=int(depth),
            weighted_regret=float(sums[action_idx]),
            regret_ms=float(raw_regret[arr, action_idx].sum()),
            _ids=ids,
        )

    @lru_cache(maxsize=None)
    def best_extra_split_regret(ids: tuple[int, ...], child_depth: int) -> float:
        if child_depth >= max_depth or len(ids) < 2 * min_samples_leaf:
            return math.inf
        arr = np.asarray(ids, dtype=np.int64)
        best = math.inf
        for j in range(len(feature_names)):
            order = arr[np.argsort(x[arr, j], kind="stable")]
            vals = x[order, j]
            cuts = np.flatnonzero(vals[:-1] < vals[1:]) + 1
            cuts = cuts[(cuts >= min_samples_leaf) & (cuts <= len(arr) - min_samples_leaf)]
            if len(cuts) == 0:
                continue
            cs = w_regret[order].cumsum(axis=0)
            lc = cs[cuts - 1]
            rc = cs[-1] - lc
            cand_min = float(np.minimum(lc[:, 0] + rc[:, 1], lc[:, 1] + rc[:, 0]).min())
            if cand_min < best:
                best = cand_min
        return best

    split_cache: dict[tuple[tuple[int, ...], int, bool], list[tuple[dict, float]]] = {}

    def expand_leaf(leaf: dict, can_lookahead: bool) -> list[tuple[dict, float]]:
        ids: tuple[int, ...] = leaf["_ids"]
        depth: int = leaf["depth"]
        ckey = (ids, depth, can_lookahead)
        if ckey in split_cache:
            return split_cache[ckey]
        if depth >= max_depth or len(ids) < 2 * min_samples_leaf:
            return []
        arr = np.asarray(ids, dtype=np.int64)
        out: list[tuple[dict, float]] = []
        for j, fname in enumerate(feature_names):
            order = arr[np.argsort(x[arr, j], kind="stable")]
            vals = x[order, j]
            cuts = np.flatnonzero(vals[:-1] < vals[1:]) + 1
            cuts = cuts[(cuts >= min_samples_leaf) & (cuts <= len(arr) - min_samples_leaf)]
            if len(cuts) == 0:
                continue
            cs = w_regret[order].cumsum(axis=0)
            lc = cs[cuts - 1]
            rc = cs[-1] - lc
            parts = [
                (tuple(sorted(order[: int(c)].tolist())), tuple(sorted(order[int(c) :].tolist())))
                for c in cuts
            ]
            if can_lookahead:
                f_left = np.array([best_extra_split_regret(a, depth + 1) for a, _ in parts])
                f_right = np.array([best_extra_split_regret(b, depth + 1) for _, b in parts])
            for al, ar in ((0, 1), (1, 0)):
                scores = lc[:, al] + rc[:, ar]
                future = scores.copy()
                if can_lookahead:
                    gain_l = np.maximum(0.0, lc[:, al] - f_left)
                    gain_r = np.maximum(0.0, rc[:, ar] - f_right)
                    future = scores - np.maximum(gain_l, gain_r)
                    best_idx = np.lexsort((np.arange(len(cuts)), scores, future))[:candidates_per_direction]
                else:
                    best_idx = np.argsort(scores, kind="stable")[:candidates_per_direction]
                for k in best_idx:
                    c = int(cuts[k])
                    thr = float((vals[c - 1] + vals[c]) * 0.5)
                    ids_l, ids_r = parts[k]
                    left_node = make_leaf(ids_l, depth + 1, al)
                    right_node = make_leaf(ids_r, depth + 1, ar)
                    sub = dict(
                        feature=fname,
                        threshold=thr,
                        samples=len(ids),
                        depth=depth,
                        weighted_regret=float(left_node["weighted_regret"] + right_node["weighted_regret"]),
                        regret_ms=float(left_node["regret_ms"] + right_node["regret_ms"]),
                        left=left_node,
                        right=right_node,
                    )
                    out.append((sub, float(future[k])))
        split_cache[ckey] = out
        return out

    def enum_leaves(node: dict, path: tuple[str, ...] = ()):
        if "feature" not in node:
            yield path, node
        else:
            yield from enum_leaves(node["left"], path + ("left",))
            yield from enum_leaves(node["right"], path + ("right",))

    def replace_path(node: dict, path: tuple[str, ...], sub: dict) -> dict:
        if not path:
            return sub
        l = replace_path(node["left"], path[1:], sub) if path[0] == "left" else node["left"]
        r = replace_path(node["right"], path[1:], sub) if path[0] == "right" else node["right"]
        return dict(
            feature=node["feature"],
            threshold=node["threshold"],
            samples=node["samples"],
            depth=node["depth"],
            weighted_regret=float(l["weighted_regret"] + r["weighted_regret"]),
            regret_ms=float(l["regret_ms"] + r["regret_ms"]),
            left=l,
            right=r,
        )

    def strip_internal(node: dict) -> dict:
        if "feature" not in node:
            return dict(
                action=node["action"],
                samples=node["samples"],
                depth=node["depth"],
                regret_ms=round(float(node["regret_ms"]), 6),
                weighted_regret=round(float(node["weighted_regret"]), 8),
            )
        return dict(
            feature=node["feature"],
            threshold=float(node["threshold"]),
            samples=node["samples"],
            depth=node["depth"],
            left=strip_internal(node["left"]),
            right=strip_internal(node["right"]),
        )

    def rank_key(t: dict):
        return (
            round(float(t["weighted_regret"]), 12),
            round(float(t["regret_ms"]), 9),
            count_leaves(t),
            tree_depth(t),
        )

    root = make_leaf(tuple(range(n)), 0)
    best_tree = root
    frontier = [root]
    diversity_axes = ("Sw", "Sg")

    for leaf_cnt in range(2, max_leaves + 1):
        buckets: dict[tuple[bool, ...], list[tuple[dict, float]]] = defaultdict(list)
        for tree in frontier:
            for path, lf in enum_leaves(tree):
                can_la = bool(lookahead and leaf_cnt < max_leaves and lf["depth"] + 1 < max_depth)
                for sub, fut_local in expand_leaf(lf, can_la):
                    cand = replace_path(tree, path, sub)
                    u = used_features(cand)
                    cov = tuple(f in u for f in diversity_axes)
                    fut_total = float(tree["weighted_regret"]) - float(lf["weighted_regret"]) + fut_local
                    buckets[cov].append((cand, fut_total))
        frontier = []
        for cov, cand_list in sorted(buckets.items()):
            if lookahead:
                cand_list.sort(key=lambda z: (round(z[1], 12), rank_key(z[0])))
            else:
                cand_list.sort(key=lambda z: rank_key(z[0]))
            seen = set()
            kept = 0
            for cand, _ in cand_list:
                sig = _tree_signature(cand)
                if sig in seen:
                    continue
                seen.add(sig)
                frontier.append(cand)
                kept += 1
                if kept >= beam_width:
                    break
        if not frontier:
            break
        for cand in frontier:
            act_set = active_features(cand, feature_names)
            # Only accept trees where every present feature is genuinely active (no dead splits)
            if act_set != used_features(cand):
                continue
            if rank_key(cand) < rank_key(best_tree):
                best_tree = cand

    chosen = best_tree
    clean_tree = strip_internal(chosen)
    act_feats = sorted(active_features(clean_tree, feature_names))
    return dict(
        schema="wavealign-cost-sensitive-tree-v2",
        features=list(feature_names),
        feature_config=dict(
            wave_rows=DEFAULT_WAVE_ROWS,
            seed=DEFAULT_SAMPLE_SEED,
            aggregation="equal_mean_over_head_waves",
            global_sampling="uniform_without_replacement_within_each_wave",
        ),
        max_depth=max_depth,
        max_leaves=max_leaves,
        actual_depth=tree_depth(clean_tree),
        leaves=count_leaves(clean_tree),
        lookahead=lookahead,
        beam_width=beam_width,
        min_samples_leaf=min_samples_leaf,
        training_samples=n,
        weighted_regret=float(chosen["weighted_regret"]),
        total_regret_ms=float(chosen["regret_ms"]),
        active_features=act_feats,
        tree=clean_tree,
    )


# ---------------------------------------------------------------------------
# 3. Online Per-Combination Guard Execution
# ---------------------------------------------------------------------------
def load_profile(model: str, family: str) -> dict:
    comb = f"{model}_{family}"
    if comb in _LOADED_PROFILES:
        return _LOADED_PROFILES[comb]
    env_override = Path(
        __import__("os").environ.get("WAVEALIGN_ADAPTIVE_PROFILES_DIR", str(PROFILES_DIR))
    )
    path = env_override / f"{comb}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing per-combination Adaptive Skip profile for {comb!r} at {path}. "
            f"Run calibrate_adaptive_skip.py first."
        )
    prof = json.loads(path.read_text())
    assert prof.get("combination") == comb, f"Profile combination mismatch: {prof.get('combination')} != {comb}"
    _LOADED_PROFILES[comb] = prof
    return prof


@_inference_mode()
def warmup(length: int, heads: int, device: str = "cuda") -> None:
    key = (int(length), int(heads), str(device))
    if key in _WARMED:
        return
    rows = (int(length) + 127) // 128
    dummy = torch.zeros((int(heads), rows, rows), dtype=torch.bool, device=device)
    dummy[:, 0, 0] = True
    _ = compute_features_gpu(dummy, int(length))
    torch.cuda.synchronize()
    del dummy
    _WARMED.add(key)


@_inference_mode()
def decide(mask: torch.Tensor, seqlen: int, *, model: str, family: str) -> dict:
    prof = load_profile(model, family)
    fcfg = prof.get("feature_config", {})
    wave_rows = int(fcfg.get("wave_rows", DEFAULT_WAVE_ROWS))
    seed = int(fcfg.get("seed", DEFAULT_SAMPLE_SEED))

    t0 = time.perf_counter()
    values = compute_features_gpu(mask, seqlen, wave_rows=wave_rows, seed=seed)
    node = prof["tree"]
    depth = 0
    while "feature" in node:
        feat = node["feature"]
        left = float(values[feat]) <= float(node["threshold"])
        node = node["left" if left else "right"]
        depth += 1
    assert depth <= 4, f"Tree depth {depth} exceeded §IV-E max_depth=4"
    act_str = predict_tree(node, values)
    reorder = act_str == "reorder"
    guard_ms = (time.perf_counter() - t0) * 1000.0
    return dict(
        combination=f"{model}_{family}",
        action=act_str,
        reorder=reorder,
        actual_skip=not reorder,
        depth=depth,
        guard_wall_ms=guard_ms,
        features=values,
    )


@_inference_mode()
def decide_and_build(
    mask: torch.Tensor,
    seqlen: int,
    algorithms,
    *,
    model: str,
    family: str,
):
    info = decide(mask, seqlen, model=model, family=family)
    order = algorithms.build(mask, "svd") if info["reorder"] else None
    return order, info


def _self_test_cpu() -> None:
    rng = np.random.default_rng(17)
    m = rng.random((4, 30, 30)) < 0.25
    m[:, 0, 0] = True
    feats = compute_features_cpu(m, 3840)
    assert feats["Sw"] > 0 and feats["Sg"] > 0 and 0 < feats["density"] < 1

    # Verify 1-step lookahead discovers a true 2D (Sw, Sg) diagonal boundary (Sw >> Sg -> skip)
    recs = []
    idx = 0
    for seqlen in (98304.0, 147600.0, 291600.0):
        for sw, sg in ((56.0, 55.6), (61.3, 55.6), (61.3, 61.0), (78.0, 77.8)):
            idx += 1
            if seqlen < 120000.0:
                orig, forc = 95.0, 104.0  # short -> skip
            elif seqlen > 200000.0:
                orig, forc = 720.0, 640.0  # long -> reorder
            elif sw - sg > 4.0:
                orig, forc = 292.0, 301.0  # already wave-localized -> skip
            else:
                orig, forc = 440.0, 402.0  # dispersed -> reorder
            recs.append(
                dict(
                    id=f"tr_{idx}",
                    seqlen=seqlen,
                    density=0.45,
                    Sw=sw,
                    Sg=sg,
                    original_ms=orig,
                    forced_total_ms=forc,
                    guard_ms=0.25,
                )
            )
    # Duplicate once to satisfy min_samples_leaf=2 cleanly
    recs2 = recs + [dict(r, id=r["id"] + "_b") for r in recs]
    tm = fit_cost_sensitive_tree(recs2, min_samples_leaf=2, max_depth=4, max_leaves=8)
    assert tm["total_regret_ms"] < 1e-6, f"Expected zero regret with lookahead, got {tm['total_regret_ms']}"
    assert {"seqlen", "Sw", "Sg"} <= set(tm["active_features"]), tm["active_features"]
    print(
        f"[SELF_TEST_OK] adaptive_guard.py: leaves={tm['leaves']}, depth={tm['actual_depth']}, "
        f"active_features={tm['active_features']}, regret={tm['total_regret_ms']:.6f}ms"
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test-cpu", action="store_true")
    args = ap.parse_args()
    if args.self_test_cpu:
        _self_test_cpu()
