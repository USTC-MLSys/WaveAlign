"""Live row-reordering constructors for Table II, Fig. 11, Fig. 12, Fig. 13, and Fig. 14.

Every constructor computes its per-head row permutation [H, R] live from the input
boolean block mask [H, R, C].
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import math
import multiprocessing
from multiprocessing import shared_memory
from pathlib import Path
import time
import numpy as np
import torch
import triton
import triton.language as tl

from fig11_baselines import construct as _fig11_construct
from paper_constructor import stage1 as _wa_stage1, stage2 as _wa_stage2

AE_DIR = Path(__file__).resolve().parent
KAHYPAR_INI = AE_DIR / "vendor" / "kahypar.ini"
WAVE = 132

# Constants for MinHash / LSH / SplitMix64 support hash
PRIME = 4294967291
MULTIPLIERS = (2654435761, 2246822519, 3266489917, 668265263)
INCREMENTS = (1013904223, 3266489917, 668265263, 374761393)
INF = 1 << 62
LSH_CONSTANTS = (
    0x9E3779B185EBCA87,
    0xC2B2AE3D27D4EB4F,
    0x165667B19E3779F9,
    0x85EBCA77C2B2AE63,
)
HASH_SEED = 42


def identity_order(mask: torch.Tensor) -> torch.Tensor:
    return torch.arange(mask.shape[1], device=mask.device, dtype=torch.int64)[None].expand(mask.shape[0], -1).contiguous()


# ---------------------------------------------------------------------------
# 1. MinHash & LSH (GPU)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=32)
def _hash_columns(columns: int, device_str: str):
    col = torch.arange(columns, device=device_str, dtype=torch.int64) + 1
    return tuple((col * a + b) % PRIME for a, b in zip(MULTIPLIERS, INCREMENTS))


def _minhash_signatures(mask: torch.Tensor):
    nnz = mask.sum(2, dtype=torch.int64)
    empty = INF + torch.arange(mask.shape[1], device=mask.device, dtype=torch.int64)
    sigs = [
        torch.where(nnz > 0, torch.where(mask, col[None, None], INF).amin(2), empty[None])
        for col in _hash_columns(mask.shape[2], str(mask.device))
    ]
    return sigs


def _lexicographic_sort(keys: list[torch.Tensor]) -> torch.Tensor:
    h, n = keys[0].shape
    order = torch.arange(n, device=keys[0].device, dtype=torch.int64)[None].expand(h, -1).contiguous()
    for key in reversed(keys):
        local = key.gather(1, order).argsort(dim=1, stable=True)
        order = order.gather(1, local)
    return order.contiguous()


@torch.inference_mode()
def minhash_stage1(mask: torch.Tensor) -> torch.Tensor:
    return _lexicographic_sort(_minhash_signatures(mask))


def _signed64(value: int) -> int:
    return value if value < (1 << 63) else value - (1 << 64)


@torch.inference_mode()
def lsh_stage1(mask: torch.Tensor, bands: int = 2) -> torch.Tensor:
    sigs = _minhash_signatures(mask)
    width = len(sigs) // bands
    keys = []
    for band in range(bands):
        val = torch.full_like(sigs[0], _signed64(LSH_CONSTANTS[band]))
        for local in range(width):
            val = val ^ (sigs[band * width + local] * _signed64(LSH_CONSTANTS[local + 1]))
            val = (val << 13) | ((val >> 51) & ((1 << 13) - 1))
        keys.append(val ^ (-(1 << 63)))
    return _lexicographic_sort(keys)


# ---------------------------------------------------------------------------
# 2. Support XOR Hash (GPU Triton + CPU fallback)
# ---------------------------------------------------------------------------
def _column_keys_numpy(columns: int) -> np.ndarray:
    values = np.arange(columns, dtype=np.uint64) + np.uint64(1 + HASH_SEED)
    values += np.uint64(0x9E3779B97F4A7C15)
    values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return values ^ (values >> np.uint64(31))


@lru_cache(maxsize=32)
def _column_keys(columns: int, device_str: str) -> torch.Tensor:
    return torch.from_numpy(_column_keys_numpy(columns).view(np.int64).copy()).to(device_str)


@triton.jit
def _xor_op(left, right):
    return left ^ right


@triton.jit
def _fingerprint_kernel(Mask, Keys, Output, N: tl.constexpr, C: tl.constexpr, B: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    columns = tl.arange(0, B)
    active = tl.load(Mask + (head * N + row) * C + columns, columns < C, other=0)
    keys = tl.load(Keys + columns, columns < C, other=0).to(tl.uint64)
    values = tl.where(active, keys, tl.full((B,), 0, tl.uint64))
    digest = tl.reduce(values, 0, _xor_op)
    biased = digest ^ tl.full((), 9223372036854775808, tl.uint64)
    tl.store(Output + head * N + row, biased.to(tl.int64))


@torch.inference_mode()
def support_hash_stage1(mask: torch.Tensor) -> torch.Tensor:
    mask = mask.contiguous()
    heads, rows, columns = mask.shape
    if not mask.is_cuda:
        arr = mask.numpy()
        keys = _column_keys_numpy(columns)
        digest = np.stack([
            np.bitwise_xor.reduce(np.where(head, keys[None], np.uint64(0)), axis=1)
            for head in arr
        ])
        biased = np.bitwise_xor(digest, np.uint64(1 << 63)).view(np.int64)
        return torch.from_numpy(np.argsort(biased, axis=1, kind="stable")).long()
    keys = _column_keys(columns, str(mask.device))
    fingerprints = torch.empty((heads, rows), device=mask.device, dtype=torch.int64)
    _fingerprint_kernel[(rows, heads)](
        mask, keys, fingerprints, rows, columns, triton.next_power_of_2(columns), num_warps=4
    )
    return fingerprints.argsort(dim=1, stable=True).contiguous()


# ---------------------------------------------------------------------------
# 3. Centroid (GPU Triton + CPU fallback)
# ---------------------------------------------------------------------------
@triton.jit
def _row_moments_kernel(MASK, DEGREE, SUM_COLUMN, COLUMNS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, BLOCK)
    hit = tl.load(MASK + row * COLUMNS + column, column < COLUMNS, other=0)
    degree = tl.sum(hit.to(tl.int32), 0)
    weighted = tl.sum(tl.where(hit, column, 0), 0)
    tl.store(DEGREE + row, degree)
    tl.store(SUM_COLUMN + row, weighted)


@torch.inference_mode()
def centroid_stage1(mask: torch.Tensor) -> torch.Tensor:
    mask = mask.contiguous()
    heads, rows, columns = mask.shape
    if not mask.is_cuda:
        degree = mask.sum(2, dtype=torch.int64)
        weighted = (mask.to(torch.int64) * torch.arange(columns, dtype=torch.int64)).sum(2)
    else:
        degree = torch.empty((heads, rows), dtype=torch.int64, device=mask.device)
        weighted = torch.empty_like(degree)
        _row_moments_kernel[(heads * rows,)](
            mask, degree, weighted, columns, triton.next_power_of_2(columns), num_warps=4
        )
    key = torch.where(degree > 0, weighted.double() / degree.clamp_min(1), -1.0)
    return key.argsort(dim=1, stable=True).contiguous()


# ---------------------------------------------------------------------------
# 4. Graph Partitioning (GPU Triton ASPLOS'17 balanced overlap-graph)
# ---------------------------------------------------------------------------
@triton.jit
def _graph_grow(W, Degree, Order, N: tl.constexpr, WAVE_SZ: tl.constexpr, B: tl.constexpr):
    h = tl.program_id(0)
    r = tl.arange(0, B)
    remaining = r < N
    degree = tl.load(Degree + h * N + r, r < N, 0)
    affinity = tl.full((B,), 0, tl.int32)
    for p in range(N):
        boundary = (p == 0) | (p % WAVE_SZ == 0)
        affinity = tl.where(boundary, 0, affinity)
        score = tl.where(remaining, tl.where(boundary, degree, affinity), -2147483647)
        best = tl.max(score, 0)
        chosen = tl.min(tl.where(remaining & (score == best), r, 2147483647), 0)
        tl.store(Order + h * N + p, chosen)
        weights = tl.load(W + (h * N + chosen) * N + r, r < N, 0)
        affinity += weights
        degree -= weights
        remaining = remaining & (r != chosen)


@triton.jit
def _graph_pair_refine(W, Order, Starts, Sizes, Pairs, Gains,
                       N: tl.constexpr, K: tl.constexpr, NP: tl.constexpr,
                       LIMIT: tl.constexpr, APPLY: tl.constexpr, B: tl.constexpr):
    h, p = tl.program_id(0), tl.program_id(1)
    ca, cb = tl.load(Pairs + p * 2), tl.load(Pairs + p * 2 + 1)
    na = tl.load(Sizes + h * K + ca, ca < K, 0)
    nb = tl.load(Sizes + h * K + cb, cb < K, 0)
    total_gain = tl.full((), 0, tl.int32)
    if (na > 0) & (nb > 0):
        sa = tl.load(Starts + h * K + ca)
        sb = tl.load(Starts + h * K + cb)
        x = tl.arange(0, B)
        a = tl.load(Order + h * N + sa + x, x < na, 0)
        b = tl.load(Order + h * N + sb + x, x < nb, 0)
        active = tl.full((), True, tl.int1)
        step = 0
        while active & (step < LIMIT):
            aa = tl.load(W + h * N * N + a[:, None] * N + a[None, :], (x[:, None] < na) & (x[None, :] < na), 0)
            own_a = tl.sum(aa, 1)
            bb = tl.load(W + h * N * N + b[:, None] * N + b[None, :], (x[:, None] < nb) & (x[None, :] < nb), 0)
            own_b = tl.sum(bb, 1)
            ab = tl.load(W + h * N * N + a[:, None] * N + b[None, :], (x[:, None] < na) & (x[None, :] < nb), 0)
            da = tl.sum(ab, 1) - own_a
            db = tl.sum(ab, 0) - own_b
            gain = da[:, None] + db[None, :] - 2 * ab
            gain = tl.where((x[:, None] < na) & (x[None, :] < nb), gain, -2147483647)
            best = tl.max(tl.max(gain, 1), 0)
            active = best > 0
            if active:
                if APPLY:
                    flat = x[:, None] * B + x[None, :]
                    chosen = tl.min(tl.min(tl.where(gain == best, flat, 2147483647), 1), 0)
                    ia, ib = chosen // B, chosen % B
                    va = tl.sum(tl.where(x == ia, a, 0), 0)
                    vb = tl.sum(tl.where(x == ib, b, 0), 0)
                    a = tl.where(x == ia, vb, a)
                    b = tl.where(x == ib, va, b)
                    total_gain += best
                else:
                    total_gain = best
            step += 1
        if APPLY:
            tl.store(Order + h * N + sa + x, a, x < na)
            tl.store(Order + h * N + sb + x, b, x < nb)
    tl.store(Gains + h * NP + p, total_gain)


@triton.jit
def _graph_sort_parts(Order, Starts, Sizes, N: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    h, c = tl.program_id(0), tl.program_id(1)
    start, size = tl.load(Starts + h * K + c), tl.load(Sizes + h * K + c)
    x = tl.arange(0, B)
    v = tl.load(Order + h * N + start + x, x < size, 2147483647)
    v = tl.sort(v, descending=False)
    tl.store(Order + h * N + start + x, v, x < size)


def _pair_rounds(count: int):
    ids = list(range(count + count % 2))
    rounds = []
    for _ in range(len(ids) - 1):
        rounds.append([(ids[i], ids[-i - 1]) for i in range(len(ids) // 2)])
        ids = ids[:1] + ids[-1:] + ids[1:-1]
    return rounds


@lru_cache(maxsize=16)
def _graph_layout(heads: int, rows: int, wave: int, device_str: str):
    caps = []
    for _ in range(heads):
        left, sizes = rows, []
        while left > 0:
            sz = min(left, wave)
            sizes.append(sz)
            left -= sz
        caps.append(sizes)
    count = max(map(len, caps))
    sizes_t = torch.tensor([s + [0] * (count - len(s)) for s in caps], device=device_str, dtype=torch.int32)
    starts_t = (sizes_t.cumsum(1) - sizes_t).to(torch.int32)
    rounds = [torch.tensor(r, device=device_str, dtype=torch.int32) for r in _pair_rounds(count)]
    return starts_t, sizes_t, rounds


@torch.inference_mode()
def graph_stage1(mask: torch.Tensor, wave: int = WAVE, max_sweeps: int = 4, swaps_per_pair: int = 16) -> torch.Tensor:
    assert mask.is_cuda and mask.dtype == torch.bool and mask.ndim == 3
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        mf = mask.float()
        w = torch.bmm(mf, mf.transpose(1, 2)).to(torch.int32)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    w.diagonal(dim1=1, dim2=2).zero_()
    h, n, _ = w.shape
    starts, sizes, rounds = _graph_layout(h, n, wave, str(w.device))
    count = sizes.shape[1]
    order = torch.empty((h, n), device=w.device, dtype=torch.int64)
    degree = w.sum(2, dtype=torch.int32)
    _graph_grow[(h,)](w, degree, order, n, wave, triton.next_power_of_2(n))
    for _ in range(max_sweeps if count > 1 else 0):
        gains = torch.empty((len(rounds), h, rounds[0].shape[0]), dtype=torch.int32, device=w.device)
        for i, pairs in enumerate(rounds):
            _graph_pair_refine[(h, pairs.shape[0])](
                w, order, starts, sizes, pairs, gains[i],
                n, count, pairs.shape[0], swaps_per_pair, True, triton.next_power_of_2(wave), num_warps=8
            )
        if not any(gains.sum((0, 2), dtype=torch.int64).cpu().tolist()):
            break
    _graph_sort_parts[(h, count)](order, starts, sizes, n, count, triton.next_power_of_2(wave))
    return order.contiguous()


# ---------------------------------------------------------------------------
# 5. Hypergraph Partitioning (CPU KaHyPar k-way km1 + exact capacity repair)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _NetSpec:
    window: int
    offset: int
    weight: int


def _fa4_default_occurrences(arr: np.ndarray):
    rows, cols = np.nonzero(arr)
    rows = rows.astype(np.int64, copy=False)
    cols = cols.astype(np.int64, copy=False)
    counts = arr.sum(axis=1, dtype=np.int64)
    starts = np.empty_like(counts)
    starts[0] = 0
    if counts.size > 1:
        np.cumsum(counts[:-1], out=starts[1:])
    ascending_rank = np.arange(rows.size, dtype=np.int64) - starts[rows]
    phases = counts[rows] - 1 - ascending_rank
    return rows, cols, phases


def _build_temporal_nets(rows: np.ndarray, cols: np.ndarray, phases: np.ndarray, num_kv_blocks: int):
    specs = [_NetSpec(32, 0, 1), _NetSpec(100000, 0, 32)]
    edge_indices = [np.zeros(1, dtype=np.int64)]
    edge_pins = []
    edge_weights = []
    pin_base = 0
    for spec in specs:
        net_ids = (phases + spec.offset) // spec.window * num_kv_blocks + cols
        order = np.argsort(net_ids, kind="stable")
        sorted_ids = net_ids[order]
        sorted_rows = rows[order]
        starts = np.concatenate((np.zeros(1, dtype=np.int64), np.flatnonzero(sorted_ids[1:] != sorted_ids[:-1]) + 1))
        ends = np.concatenate((starts[1:], np.array([sorted_ids.size], dtype=np.int64)))
        sizes = ends - starts
        valid = sizes >= 2
        valid_sizes = sizes[valid]
        keep_pins = np.repeat(valid, sizes)
        pins = sorted_rows[keep_pins].astype(np.int64, copy=False)
        edge_pins.append(pins)
        edge_weights.append(np.full(valid_sizes.size, spec.weight, dtype=np.int64))
        if valid_sizes.size:
            edge_indices.append(pin_base + np.cumsum(valid_sizes, dtype=np.int64))
            pin_base += int(valid_sizes.sum())
    indices = np.concatenate(edge_indices)
    pins = np.concatenate(edge_pins) if edge_pins else np.empty(0, dtype=np.int64)
    weights = np.concatenate(edge_weights) if edge_weights else np.empty(0, dtype=np.int64)
    return indices, pins, weights


def _partition_exact_kahypar(num_rows: int, targets: np.ndarray, indices: np.ndarray, pins: np.ndarray, weights: np.ndarray, config_path: str, seed: int = 17):
    import kahypar
    k = len(targets)
    if k == 1 or len(weights) == 0:
        parts = np.repeat(np.arange(k, dtype=np.int64), targets)
        return parts
    hg = kahypar.Hypergraph(num_rows, len(weights), indices, pins, k, weights, np.ones(num_rows, dtype=np.int64))
    ctx = kahypar.Context()
    ctx.loadINIconfiguration(str(config_path))
    ctx.setK(k)
    ctx.setEpsilon(0.0)
    ctx.setSeed(seed)
    ctx.setCustomTargetBlockWeights(targets.tolist())
    ctx.suppressOutput(True)
    ctx.writePartitionFile(False)
    kahypar.partition(hg, ctx)
    parts = np.fromiter((hg.blockID(v) for v in range(num_rows)), dtype=np.int64, count=num_rows)
    sizes = np.bincount(parts, minlength=k)
    if not np.array_equal(sizes, targets):
        edge_ids = np.repeat(np.arange(len(weights), dtype=np.int32), np.diff(indices))
        counts = np.zeros((len(weights), k), dtype=np.int32)
        np.add.at(counts, (edge_ids, parts[pins]), 1)
        order = np.argsort(pins, kind="stable")
        incident = edge_ids[order]
        offsets = np.r_[0, np.cumsum(np.bincount(pins, minlength=num_rows))]
        while np.any(sizes > targets):
            deficits = np.flatnonzero(sizes < targets)
            best = None
            for source in np.flatnonzero(sizes > targets):
                for vertex in np.flatnonzero(parts == source):
                    edges = incident[offsets[vertex]:offsets[vertex + 1]]
                    removal = int(weights[edges][counts[edges, source] == 1].sum())
                    for target in deficits:
                        delta = int(weights[edges][counts[edges, target] == 0].sum()) - removal
                        item = (delta, int(vertex), int(source), int(target))
                        if best is None or item < best:
                            best = item
            delta, vertex, source, target = best
            edges = incident[offsets[vertex]:offsets[vertex + 1]]
            counts[edges, source] -= 1
            counts[edges, target] += 1
            parts[vertex] = target
            sizes[source] -= 1
            sizes[target] += 1
    assert np.array_equal(sizes, targets)
    return parts


def _hg_head_worker(task):
    shm_name, shape, head, wave, config_path = task
    shm = shared_memory.SharedMemory(name=shm_name)
    try:
        arr = np.ndarray(shape, dtype=np.bool_, buffer=shm.buf)[head]
        rows, cols = shape[1], shape[2]
        k = math.ceil(rows / wave)
        targets = np.asarray([wave] * (k - 1) + [rows - wave * (k - 1)], dtype=np.int64)
        if np.all(arr == arr[:1]):
            order = np.arange(rows, dtype=np.int64)
        else:
            occ = _fa4_default_occurrences(arr)
            indices, pins, weights = _build_temporal_nets(*occ, cols)
            parts = _partition_exact_kahypar(rows, targets, indices, pins, weights, config_path, seed=17)
            groups = [np.flatnonzero(parts == label) for label in range(len(targets))]
            full = [g for g in groups if len(g) == wave]
            tail = [g for g in groups if len(g) != wave]
            full.sort(key=lambda g: float(g.mean()))
            order = np.concatenate(full + tail)
        return head, order
    finally:
        shm.close()


@torch.inference_mode()
def hypergraph_stage1(mask: torch.Tensor, wave: int = WAVE, max_workers: int = 6) -> torch.Tensor:
    device = mask.device
    cpu_arr = mask.detach().cpu().contiguous().numpy()
    heads, rows, cols = cpu_arr.shape
    shm = shared_memory.SharedMemory(create=True, size=cpu_arr.nbytes)
    try:
        buf = np.ndarray(cpu_arr.shape, dtype=np.bool_, buffer=shm.buf)
        buf[:] = cpu_arr
        tasks = [(shm.name, cpu_arr.shape, h, wave, str(KAHYPAR_INI)) for h in range(heads)]
        out = np.empty((heads, rows), dtype=np.int64)
        if heads == 1 or max_workers <= 1:
            for t in tasks:
                h, order = _hg_head_worker(t)
                out[h] = order
        else:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=min(max_workers, heads), mp_context=ctx) as pool:
                for h, order in pool.map(_hg_head_worker, tasks):
                    out[h] = order
    finally:
        shm.close()
        shm.unlink()
    return torch.from_numpy(out).to(device=device, dtype=torch.int64).contiguous()


# ---------------------------------------------------------------------------
# Unified Dispatcher
# ---------------------------------------------------------------------------
def build_order(mask: torch.Tensor, method: str) -> torch.Tensor:
    if method == "original":
        return identity_order(mask)
    if method in ("wavealign", "svd"):
        return _wa_stage2(_wa_stage1(mask), mask)
    if method == "stage1_only":
        return _wa_stage1(mask)
    if method == "stage2_only":
        return _wa_stage2(identity_order(mask), mask)
    if method in ("clustering", "kmeans"):
        return _fig11_construct(mask, method)
    if method in ("hypergraph", "mixed_hg_s1"):
        return hypergraph_stage1(mask)
    if method in ("minhash", "hash_s1"):
        return minhash_stage1(mask)
    if method in ("lsh", "lsh_s1"):
        return lsh_stage1(mask)
    if method in ("graph", "graph_s1"):
        return graph_stage1(mask)
    if method in ("hash", "support_hash_s1"):
        return support_hash_stage1(mask)
    if method in ("centroid", "centroid_s1"):
        return centroid_stage1(mask)
    raise ValueError(f"Unknown reordering method: {method}")


def _self_test_cpu():
    rng = np.random.default_rng(20261206)
    mask = torch.from_numpy(rng.random((2, 150, 150)) < 0.25)
    idx = torch.arange(150)
    mask[:, idx, idx] = True
    ident = identity_order(mask)
    for m in (
        "original",
        "wavealign",
        "stage1_only",
        "stage2_only",
        "minhash",
        "lsh",
        "hash",
        "centroid",
        "hypergraph",
    ):
        t0 = time.perf_counter()
        order = build_order(mask, m)
        dt = (time.perf_counter() - t0) * 1000
        assert order.shape == (2, 150) and order.dtype == torch.int64
        assert torch.equal(order.sort(dim=1).values, ident), f"Bijection failed for {m}"
        print(f"CPU self-test OK: {m:<12} ({dt:.2f} ms)")


if __name__ == "__main__":
    _self_test_cpu()
