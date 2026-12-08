"""Standalone live GPU mask selectors, Random-20% control, and Circular-KV Dense reference.

All masks are computed live on GPU from captured Q/K tensors using the algorithm
implementations in ae/vendor/.
"""
from __future__ import annotations

import ast
import difflib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
import numpy as np
import torch
import torch.nn.functional as F

AE_DIR = Path(__file__).resolve().parent
VENDOR_DIR = AE_DIR / "vendor"

# MInference reference vertical-slash block fractions from the default 364K (2,841-block) profile;
# vertical_blocks and slash_block_deltas scale proportionally with block count ceil(L / 128).
MINFERENCE_REF_BLOCKS = 2841
MINFERENCE_REF_VERTICAL = 512
MINFERENCE_REF_SLASH = 1024

_LOADED = {}


def _load_module(name: str, path: Path):
    if name not in _LOADED:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        _LOADED[name] = mod
    return _LOADED[name]


def get_xattn_estimator():
    if "xattn_estimate" not in _LOADED:
        src = VENDOR_DIR / "official_xattention"
        utils = _load_module("ae_vendor_xattn_utils", src / "utils.py")
        kernels = _load_module("ae_vendor_xattn_kernels", src / "kernels.py")
        p = src / "Xattention.py"
        fn = next(n for n in ast.parse(p.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "xattn_estimate")
        ns = {
            "torch": torch,
            "math": math,
            "F": F,
            **vars(utils),
            **{n: getattr(kernels, n) for n in ("flat_group_gemm", "flat_group_gemm_fuse_reshape", "softmax_fuse_block_sum")},
        }
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(p), "exec"), ns)
        _LOADED["xattn_estimate"] = ns["xattn_estimate"]
    return _LOADED["xattn_estimate"]


@torch.inference_mode()
def build_selector_mask(
    family: str,
    q_bhld: torch.Tensor,
    k_bhld: torch.Tensor,
    *,
    model_kind: str = "wan",
    layer: int = 24,
    frames: int | None = None,
    fig11_minference_budgets: bool = False,
    xattn_threshold: float = 0.7,
    xattn_stride: int = 8,
    xattn_norm: float = 1.0,
) -> tuple[torch.Tensor, dict]:
    """Compute [H, R, R] boolean block mask live on GPU from BHLD BF16 Q and K."""
    assert q_bhld.ndim == 4 and q_bhld.shape[0] == 1 and q_bhld.shape == k_bhld.shape
    heads = q_bhld.shape[1]
    length = q_bhld.shape[2]
    rows = math.ceil(length / 128)
    padded = rows * 128
    diagonal = torch.arange(rows, device=q_bhld.device)

    if family == "xattention":
        est = get_xattn_estimator()
        chunk_size = 2048 if xattn_stride == 4 else 4096
        parts = []
        for first in range(0, heads, 4):
            qq = q_bhld[:, first : first + 4].contiguous()
            kk = k_bhld[:, first : first + 4].contiguous()
            if padded != length:
                qq = F.pad(qq, (0, 0, 0, padded - length))
                kk = F.pad(kk, (0, 0, 0, padded - length))
            scores, selected = est(
                qq,
                kk,
                block_size=128,
                stride=xattn_stride,
                norm=xattn_norm,
                threshold=xattn_threshold,
                select_mode="inverse",
                use_triton=True,
                causal=False,
                kdb=1,
                chunk_size=chunk_size,
                keep_sink=False,
                keep_recent=False,
            )
            part = selected[0, :, :rows, :rows].bool().contiguous()
            part[:, diagonal, diagonal] = True
            parts.append(part)
            del scores, selected, qq, kk
        mask = torch.cat(parts, dim=0).contiguous()
        params = dict(
            threshold=xattn_threshold,
            stride=xattn_stride,
            norm=xattn_norm,
            chunk_size=chunk_size,
            block_size=128,
            force_diagonal=True,
        )
        return mask, params

    if family == "sparge":
        sp = _load_module("ae_vendor_sparge", VENDOR_DIR / "sparge_helper.py")
        param_file = VENDOR_DIR / ("SPARGE_PARAMETERS.json" if model_kind == "wan" else "LTX_SPARGE_PARAMETERS.json")
        all_params = json.loads(param_file.read_text())["parameters"][str(layer)]
        chunks = []
        for start in range(0, heads, 4):
            sl = slice(start, start + 4)
            sim = torch.tensor(all_params["simthreshd1"][sl], device=q_bhld.device)
            cdf = torch.tensor(all_params["cdfthreshd"][sl], device=q_bhld.device)
            part = sp.get_block_map_meansim(
                q_bhld[:, sl].contiguous(),
                k_bhld[:, sl].contiguous(),
                is_causal=False,
                BLKQ=128,
                BLKK=128,
                simthreshd1=sim,
                cdfthreshd=cdf,
                topk=None,
                return_lut=False,
                attention_sink=True,
            )[0].bool()
            part[:, diagonal, diagonal] = True
            chunks.append(part.contiguous())
        mask = torch.cat(chunks, dim=0).contiguous()
        return mask, dict(model_kind=model_kind, layer=layer, attention_sink=True, force_diagonal=True)

    if family == "minference":
        mi = _load_module("ae_vendor_minference", VENDOR_DIR / "minference_selector.py")
        v_blk = max(1, int(round(rows * MINFERENCE_REF_VERTICAL / MINFERENCE_REF_BLOCKS)))
        s_blk = max(2, int(round(rows * MINFERENCE_REF_SLASH / MINFERENCE_REF_BLOCKS)))
        q_cnt = 128
        anchors = "quartiles"
        config = dict(
            pattern="vertical_slash",
            selector_block=128,
            vertical_blocks=int(v_blk),
            slash_block_deltas=int(s_blk),
            force_sink_blocks=1,
            force_local_deltas=[0, -1],
            query_count=int(q_cnt),
            anchors=anchors,
        )
        masks = []
        for h in range(heads):
            sc = mi.scores(q_bhld[0, h], k_bhld[0, h], query_count=int(q_cnt), anchors=anchors)
            masks.append(mi.mask_from_scores(*sc, config))
        mask = torch.stack(masks).contiguous()
        return mask, config

    if family == "flexprefill":
        flex = _load_module("ae_vendor_flexprefill", VENDOR_DIR / "flexprefill_noncausal_selector.py")
        config = dict(gamma=0.7, tau=0.2, min_budget=16, max_budget=None)
        ids = flex.select_noncausal_flexprefill_blocks(
            q_bhld.transpose(1, 2).contiguous(),
            k_bhld.transpose(1, 2).contiguous(),
            **config,
        )[0]
        mask = torch.zeros((heads, rows, rows), dtype=torch.bool, device=q_bhld.device)
        for h, selected in enumerate(ids):
            mask[h].view(-1)[selected] = True
        mask[:, diagonal, diagonal] = True
        return mask.contiguous(), config

    raise ValueError(f"Unknown selector family: {family}")


@torch.inference_mode()
def build_random_rowcv1_mask(
    heads: int,
    mb: int,
    nb: int,
    density: float = 0.20,
    device: str | torch.device = "cuda",
    *,
    seed: int = 42,
    target_cv: float = 1.0,
) -> torch.Tensor:
    """Random-column control mask [heads, mb, nb] bool with exact row-mean NNZ and CV=1.0."""
    device = torch.device(device)
    mean_nnz = max(1, min(nb, int(round(nb * abs(float(density))))))
    target_total = mb * mean_nnz
    low = max(1, min(nb, int(round(mean_nnz * (1.0 - target_cv)))))
    n_low = mb // 2
    n_high = mb // 2
    n_mid = mb - n_low - n_high
    middle = mean_nnz
    remaining = target_total - n_low * low - n_mid * middle
    high = remaining // max(1, n_high)
    high_remainder = remaining % max(1, n_high)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    mask = torch.zeros((heads, mb, nb), dtype=torch.bool, device=device)
    max_nnz = int(high + (1 if high_remainder else 0))
    base_counts = torch.cat((
        torch.full((n_low,), low, dtype=torch.int32, device=device),
        torch.full((n_high,), high, dtype=torch.int32, device=device),
        torch.full((n_mid,), middle, dtype=torch.int32, device=device),
    ))
    if high_remainder:
        base_counts[n_low : n_low + high_remainder] += 1
    for h in range(heads):
        counts = base_counts[torch.randperm(mb, generator=gen, device=device)]
        for start in range(0, mb, 128):
            end = min(start + 128, mb)
            scores = torch.rand((end - start, nb), device=device, generator=gen)
            idx = scores.topk(max_nnz, dim=-1, largest=True, sorted=False).indices
            local_counts = counts[start:end].to(torch.long)
            keep = torch.arange(max_nnz, device=device).view(1, -1) < local_counts.view(-1, 1)
            r_idx = torch.arange(start, end, device=device).view(-1, 1).expand_as(idx)[keep]
            mask[h, r_idx, idx[keep]] = True
    assert int(mask.sum().item()) == heads * target_total
    return mask.contiguous()


def prepare_circular_dense_backend(overlay_dir: Path) -> Path:
    """Create an isolated copy of flash_attn supporting UPPER_BOUND_REFERENCE_POOL_BLOCKS=16."""
    import flash_attn
    pkg_src = Path(flash_attn.__file__).resolve().parent
    pkg_dst = overlay_dir / "flash_attn"
    if (overlay_dir / ".patched_ok").exists():
        return overlay_dir
    if pkg_dst.exists():
        shutil.rmtree(pkg_dst)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(pkg_src, pkg_dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    iface = pkg_dst / "cute" / "interface.py"
    before = iface.read_text()
    after = before
    needle = "    dtype = torch2cute_dtype_map[q_dtype]\n"
    insert = (
        needle
        + '    reference_kv_pool = int(__import__("os").environ.get("UPPER_BOUND_REFERENCE_POOL_BLOCKS", "0"))\n'
        + "    assert reference_kv_pool in (0, 16)\n"
        + "    if reference_kv_pool:\n"
        + "        assert block_sparse_tensors is None and page_table is None and arch // 10 == 9\n"
    )
    assert after.count(needle) == 1, "Unexpected flash_attn interface.py layout"
    after = after.replace(needle, insert)
    ck_needle = "    compile_key = (\n        dtype,\n        head_dim,\n        head_dim_v,\n        qhead_per_kvhead,\n        nheads_per_kv,"
    assert after.count(ck_needle) == 1
    after = after.replace(ck_needle, ck_needle.replace("        dtype,", "        dtype,\n        reference_kv_pool,"))
    start = after.index("            fa_fwd = FlashAttentionForwardSm90(")
    stop = after.index("            )", start)
    chunk = after[start:stop]
    assert chunk.count("paged_kv_non_tma=") == 1
    after = after[:start] + chunk + "                reference_kv_pool=reference_kv_pool,\n" + after[stop:]
    iface.write_text(after)

    sm90 = pkg_dst / "cute" / "flash_fwd_sm90.py"
    s_before = sm90.read_text()
    s_after = s_before
    s_after = s_after.replace(
        "        paged_kv_non_tma: bool = False,\n",
        "        paged_kv_non_tma: bool = False,\n        reference_kv_pool: int = 0,\n",
    )
    s_after = s_after.replace(
        "        self.intra_wg_overlap = intra_wg_overlap\n",
        "        self.reference_kv_pool = reference_kv_pool\n        self.intra_wg_overlap = intra_wg_overlap\n",
    )
    tma_needle = "            src_idx = block if const_expr(page_idx is None) else page_idx\n"
    assert s_after.count(tma_needle) == 1
    s_after = s_after.replace(
        tma_needle,
        tma_needle
        + "            if const_expr(self.reference_kv_pool > 0):\n"
        + "                src_idx = src_idx & (self.reference_kv_pool - 1)\n",
    )
    sm90.write_text(s_after)
    diff_txt = "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True), fromfile="orig/interface.py", tofile="ref/interface.py"))
    diff_txt += "".join(difflib.unified_diff(s_before.splitlines(True), s_after.splitlines(True), fromfile="orig/flash_fwd_sm90.py", tofile="ref/flash_fwd_sm90.py"))
    (overlay_dir / "REFERENCE_ONLY_PATCH.diff").write_text(diff_txt)
    (overlay_dir / ".patched_ok").write_text("ok\n")
    return overlay_dir


@torch.inference_mode()
def build_circular_kv_tensors(
    k_bhld: torch.Tensor,
    v_bhld: torch.Tensor,
    logical_length: int,
    pool_blocks: int = 16,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, list[list[int]]]:
    """Build [1, L, H, D] BLHD periodic 16-block stratified real KV tensors for circular-KV dense reference."""
    heads = k_bhld.shape[1]
    full_blocks = logical_length // 128
    total_blocks = math.ceil(logical_length / 128)
    rng = np.random.default_rng(seed)
    edges = np.linspace(0, full_blocks, pool_blocks + 1, dtype=np.int64)
    columns = np.array([[int(rng.integers(edges[j], edges[j + 1])) for j in range(pool_blocks)] for _ in range(heads)])
    dev = k_bhld.device
    tokens = torch.tensor(columns.T, device=dev)[:, None, :] * 128 + torch.arange(128, device=dev)[None, :, None]
    h_idx = torch.arange(heads, device=dev)[None, None, :]
    mapping = torch.arange(total_blocks, device=dev).remainder(pool_blocks)
    out = []
    for tensor in (k_bhld, v_bhld):
        pool = tensor[0, h_idx, tokens, :].contiguous()  # [pool_blocks, 128, H, D]
        full = pool[mapping].reshape(1, -1, heads, 128)[:, :logical_length].contiguous()
        out.append(full)
    return out[0], out[1], columns.tolist()
