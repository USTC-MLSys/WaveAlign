"""Unified Wan2.1-T2V-14B E2E runtime supporting configurable steps (1..40) and modes."""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False

AE_DIR = Path(os.environ["WAVEALIGN_AE_DIR"])
GROUP = Path(os.environ["FIG10_GROUP_DIR"])
if str(AE_DIR / "vendor/e2e_runtime") not in sys.path:
    sys.path.insert(0, str(AE_DIR / "vendor/e2e_runtime"))
if str(AE_DIR / "vendor") not in sys.path:
    sys.path.insert(0, str(AE_DIR / "vendor"))

import adaptive_guard
import algorithms

assert algorithms.PARAMETERS["clustering"]["stage2"] is False
assert algorithms.PARAMETERS["kmeans"]["stage2"] is False

from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
from flash_attn.cute.interface import _flash_attn_fwd, flash_attn_func
from native_xattention import xattn_estimate
from sparge_helper import get_block_map_meansim

PLAN = json.loads((GROUP / "group_plan.json").read_text())
SPARGE_FILE = AE_DIR / "vendor/SPARGE_PARAMETERS.json"
PARAMETERS = json.loads(SPARGE_FILE.read_text())
GPU_PARAMETERS: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

VALID_MODES = {
    "dense",
    "xattention_original",
    "xattention_svd",
    "sparge_original",
    "sparge_svd",
    "original",
    "svd",
    "adaptive",
    "clustering",
    "kmeans",
}

CONTEXT: dict[str, object] = {}
SEEN: set[tuple[int, int, str]] = set()
PENDING: list[tuple[dict, torch.Tensor, dict | None]] = []
ACTIVE = None
DEST = None
STREAM = None
DUMMY = False


def save(path: Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def target_steps() -> int:
    return int(PLAN["steps"])


def resolve_family(mode: str) -> str:
    if mode == "dense":
        return "dense"
    if mode.startswith("sparge"):
        return "sparge"
    if mode.startswith("xattention"):
        return "xattention"
    return str(PLAN["family"])


def prepare_request(req) -> None:
    global DUMMY
    DUMMY = "dummy_req_id" in getattr(req, "request_ids", [])
    if DUMMY:
        req.sampling_params.output_type = "latent"


def prefix_timesteps(scheduler):
    if DUMMY:
        return scheduler.timesteps
    return scheduler.timesteps[: target_steps()]


def save_schedule(scheduler) -> None:
    if DUMMY:
        return
    assert scheduler.num_inference_steps == int(PLAN.get("schedule_steps", 40))
    mode = json.loads((GROUP / "active.json").read_text())["mode"]
    if mode == "adaptive" or "adaptive" in PLAN.get("modes", []) or os.environ.get("WAVEALIGN_EXTRACT_CALIBRATION_FEATURES") == "1":
        adaptive_guard.warmup(int(PLAN["logical_length"]), 40, "cuda")
    algorithms.warmup_mode(mode, 40, int(PLAN["logical_length"]), "cuda")
    save(
        GROUP / mode / "SCHEDULE.json",
        dict(
            schedule_steps=int(PLAN.get("schedule_steps", 40)),
            executed_prefix_steps=target_steps(),
            scheduler_class=type(scheduler).__name__,
            config=dict(scheduler.config),
            timesteps=scheduler.timesteps.detach().cpu().tolist(),
            sigmas=scheduler.sigmas.detach().cpu().tolist(),
        ),
    )
    gc.collect()
    torch.cuda.empty_cache()


def set_step(step: int, timestep: torch.Tensor, scheduler) -> None:
    global ACTIVE, DEST, STREAM
    if DUMMY:
        return
    steps = target_steps()
    if step == 0:
        ACTIVE = json.loads((GROUP / "active.json").read_text())
        assert int(ACTIVE["steps"]) == steps
        assert ACTIVE["mode"] in VALID_MODES, ACTIVE["mode"]
        DEST = GROUP / ACTIVE["mode"]
        DEST.mkdir(parents=True, exist_ok=True)
        assert not (DEST / "calls.jsonl").exists(), f"Preserve existing attempt: {DEST}"
        SEEN.clear()
        PENDING.clear()
        STREAM = (DEST / "calls.jsonl").open("x")
        save(
            DEST / "START.json",
            dict(
                config=ACTIVE,
                pid=os.getpid(),
                FA4_module=_flash_attn_fwd.__module__,
                tf32=torch.backends.cuda.matmul.allow_tf32,
            ),
        )
    assert step < steps and scheduler.num_inference_steps == int(PLAN.get("schedule_steps", 40))
    CONTEXT.clear()
    CONTEXT.update(step=int(step), timestep=float(timestep.item()), branch=None)
    print("[ALIGNED_STEP]", ACTIVE["mode"], step, CONTEXT["timestep"], flush=True)


def start_forward(model, branch: str) -> None:
    if DUMMY:
        return
    assert branch in ("positive", "negative") and len(model.blocks) == 40
    CONTEXT["branch"] = branch
    for layer, block in enumerate(model.blocks):
        block.attn1._qkv_capture_layer = layer


def gather(q: torch.Tensor, order: torch.Tensor):
    batch, length, heads, dim = q.shape
    shape = (batch, length // 128, 128, heads, dim)
    index = order.T[None, :, None, :, None].expand(shape)
    return q.reshape(shape).gather(1, index).reshape_as(q).contiguous(), index


def restore(output: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    blocked = output.reshape(index.shape)
    result = torch.empty_like(blocked)
    result.scatter_(1, index, blocked)
    return result.reshape_as(output)


def metadata_from_mask(mask: torch.Tensor) -> BlockSparseTensorsTorch:
    heads, rows, columns = mask.shape
    counts = mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.argsort(~mask, dim=2, stable=True).int()
    valid = torch.arange(columns, device=mask.device)[None, None, :] < counts[:, :, None]
    indices = (indices * valid.int()).unsqueeze(0).contiguous()
    counts = counts.unsqueeze(0).contiguous()
    return BlockSparseTensorsTorch(
        full_block_cnt=counts,
        full_block_idx=indices,
        mask_block_cnt=torch.zeros_like(counts),
        mask_block_idx=torch.zeros_like(indices),
        block_size=(128, 128),
    )


@torch.inference_mode()
def attention(module, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_metadata=None) -> torch.Tensor:
    if DUMMY:
        val = flash_attn_func(q, k, v, causal=False)
        return val[0] if isinstance(val, tuple) else val
    mode = str(ACTIVE["mode"])
    family = resolve_family(mode)
    key = (int(CONTEXT["step"]), int(module._qkv_capture_layer), str(CONTEXT["branch"]))
    assert key not in SEEN and q.shape == k.shape == v.shape
    assert q.shape[0] == 1 and q.shape[2:] == (40, 128)
    length = getattr(module, "_qkv_capture_logical_length", q.shape[1])
    assert length == int(ACTIVE["logical_length"]) and q.dtype == torch.bfloat16
    assert attn_metadata is None or getattr(attn_metadata, "attn_mask", None) is None
    k_attention = k[:, :length].contiguous()
    v_attention = v[:, :length].contiguous()
    del k, v
    if q.shape[1] == length and length % 128:
        padding = (0, 0, 0, 0, 0, (-length) % 128)
        q = F.pad(q, padding).contiguous()
    else:
        q = q.contiguous()
    padded_length = q.shape[1]
    rows = padded_length // 128

    warmup_steps = int(PLAN.get("sparse_warmup_steps", 0))
    warmup_layers = int(PLAN.get("sparse_warmup_layers", 0))
    is_warmup_dense = (family != "dense") and (key[0] < warmup_steps or key[1] < warmup_layers)

    torch.cuda.synchronize()
    started = time.perf_counter()
    if family == "dense" or is_warmup_dense:
        mask = torch.ones((40, rows, rows), dtype=torch.bool, device=q.device)
    elif family == "xattention":
        k_pad = F.pad(k_attention, (0, 0, 0, 0, 0, (-length) % 128)) if length % 128 else k_attention
        scores, selected = xattn_estimate(
            q.transpose(1, 2),
            k_pad.transpose(1, 2),
            block_size=128,
            stride=int(PLAN.get("stride", 32)),
            norm=1,
            threshold=float(PLAN.get("threshold", 0.9)),
            select_mode="inverse",
            use_triton=True,
            causal=False,
            chunk_size=int(PLAN.get("chunk_size", 4096)),
            kdb=1,
        )
        mask = selected[0, :, :rows, :rows].bool().contiguous()
        del scores, selected, k_pad
    elif family == "sparge":
        layer_str = str(key[1])
        if layer_str not in GPU_PARAMETERS:
            frozen = PARAMETERS["parameters"][layer_str]
            GPU_PARAMETERS[layer_str] = (
                torch.tensor(frozen["simthreshd1"], device=q.device),
                torch.tensor(frozen["cdfthreshd"], device=q.device),
            )
        sim, cdf = GPU_PARAMETERS[layer_str]
        parts = []
        for first in range(0, 40, 4):
            qq = q[:, :length, first : first + 4].transpose(1, 2).contiguous()
            kk = k_attention[:, :length, first : first + 4].transpose(1, 2).contiguous()
            selected = get_block_map_meansim(
                qq,
                kk,
                is_causal=False,
                BLKQ=128,
                BLKK=128,
                simthreshd1=sim[first : first + 4],
                cdfthreshd=cdf[first : first + 4],
                topk=None,
                return_lut=False,
                attention_sink=True,
            )[0].bool()
            diagonal = torch.arange(rows, device=q.device)
            selected[:, diagonal, diagonal] = True
            parts.append(selected)
            del qq, kk, selected
        mask = torch.cat(parts).contiguous()
        del parts
    else:
        raise ValueError(f"Unknown selector family: {family!r}")

    torch.cuda.synchronize()
    selector_ms = (time.perf_counter() - started) * 1000.0

    events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
    started = time.perf_counter()
    events[0].record()
    if is_warmup_dense:
        order, adaptive_info = None, None
    elif mode == "adaptive":
        order, adaptive_info = adaptive_guard.decide_and_build(
            mask, length, algorithms, model="wan21", family=family
        )
    else:
        order, adaptive_info = algorithms.build(mask, mode), None
    events[1].record()
    query, index = (q, None) if order is None else gather(q, order)
    del q
    events[2].record()
    ordered = mask if order is None else mask.gather(1, order[:, :, None].expand_as(mask))
    metadata = metadata_from_mask(ordered)
    del ordered
    events[3].record()
    output = _flash_attn_fwd(
        query,
        k_attention,
        v_attention,
        causal=False,
        tile_mn=(128, 128),
        num_splits=1,
        block_sparse_tensors=metadata,
        return_lse=False,
    )[0]
    events[4].record()
    output = output if index is None else restore(output, index)
    events[5].record()
    events[5].synchronize()
    wall_ms = (time.perf_counter() - started) * 1000.0
    parts_ms = [events[i].elapsed_time(events[i + 1]) for i in range(5)]

    calib_info = None
    if mode == "original" and os.environ.get("WAVEALIGN_EXTRACT_CALIBRATION_FEATURES") == "1":
        torch.cuda.synchronize()
        t_c0 = time.perf_counter()
        c_feats = adaptive_guard.compute_features_gpu(mask, length)
        torch.cuda.synchronize()
        c_guard_ms = (time.perf_counter() - t_c0) * 1000.0
        calib_info = dict(features=c_feats, guard_ms=c_guard_ms)

    row = dict(
        step=key[0],
        layer=key[1],
        branch=key[2],
        timestep=CONTEXT["timestep"],
        mode=mode,
        family=family,
        heads=40,
        logical_length=length,
        padded_length=padded_length,
        mask_cells=mask.numel(),
        selector_wall_ms=selector_ms,
        constructor_CUDA_ms=parts_ms[0],
        Q_gather_CUDA_ms=parts_ms[1],
        mask_metadata_CUDA_ms=parts_ms[2],
        kernel_CUDA_ms=parts_ms[3],
        restore_CUDA_ms=parts_ms[4],
        attention_full_wall_ms=wall_ms,
        permutation_executed=order is not None,
        dense_warmup_fallback=is_warmup_dense,
        appends_our_Stage2=(order is not None) if mode == "adaptive" else mode in ("svd", "xattention_svd", "sparge_svd"),
        constructor_CUDA_includes_guard=mode == "adaptive",
        adaptive_decision=adaptive_info,
        calibration_probe=calib_info,
        baseline_parameters=algorithms.PARAMETERS.get(mode, {}),
    )
    if family == "sparge":
        row.update(
            CDF_multiplier=1.0,
            similarity_clamp=False,
            parameter_layer=key[1],
            execution_layer=key[1],
        )
    elif family == "xattention":
        row.update(CDF=float(PLAN.get("threshold", 0.9)), stride=int(PLAN.get("stride", 32)), parameter_fitting=False)

    nnz = metadata.full_block_cnt.sum(2, dtype=torch.int64).flatten().detach().cpu()
    PENDING.append((row, nnz))
    SEEN.add(key)
    out_trim = output[:, :length].contiguous()
    del query, k_attention, v_attention, mask, metadata, order, index, output
    return out_trim


def step_done(step: int) -> None:
    if DUMMY:
        return
    assert sum(k[0] == step for k in SEEN) == 80


def flush_step(step: int) -> None:
    if DUMMY:
        return
    assert len(PENDING) == 80 and all(r["step"] == step for r, _ in PENDING)
    counts = torch.stack([n for _, n in PENDING]).cpu().tolist()
    for (row, _), values in zip(PENDING, counts):
        row.update(per_head_nnz=values, mask_nnz=sum(values), aggregate_density=sum(values) / row["mask_cells"])
        STREAM.write(json.dumps(row) + "\n")
    STREAM.flush()
    PENDING.clear()
    save(DEST / "PURITY.json", algorithms.PURITY_STATS)
    print("[ALIGNED_STEP_COMPLETE]", ACTIVE["mode"], step, flush=True)


def finish() -> None:
    if DUMMY:
        return
    steps = target_steps()
    assert SEEN == {(s, l, b) for s in range(steps) for l in range(40) for b in ("positive", "negative")}
    assert not PENDING
    STREAM.close()
    save(
        DEST / "ATTENTION_COMPLETE.json",
        dict(
            calls=80 * steps,
            prefix_steps=steps,
            schedule_steps=int(PLAN.get("schedule_steps", 40)),
            heads=40,
            real_generating_QKV=True,
        ),
    )
    adaptive_guard.clear_gpu_caches()
    gc.collect()
    torch.cuda.empty_cache()


def save_output(latents: torch.Tensor, output, output_type: str) -> None:
    if DUMMY:
        save(
            GROUP / "DUMMY_COMPLETE.json",
            dict(model_warmup=True, VAE_decode=False, output_validation=False, latent_shape=list(latents.shape)),
        )
        return
    if output_type == "latent":
        save(
            DEST / "output.json",
            dict(
                output_type=output_type,
                VAE_decoded=False,
                output_validation_performed=False,
                latent_shape=list(latents.shape),
                attention_KV_logical_length_preserved=True,
            ),
        )
    else:
        import numpy as np
        assert isinstance(latents, torch.Tensor)
        if isinstance(output, torch.Tensor):
            dec_shape = list(output.shape)
        elif isinstance(output, np.ndarray):
            dec_shape = list(np.ascontiguousarray(output).shape)
        else:
            dec_shape = list(np.ascontiguousarray(np.stack([np.asarray(x) for x in output])).shape)
        save(
            DEST / "output.json",
            dict(
                output_type=output_type,
                VAE_decoded=True,
                output_validation_performed=False,
                latent_shape=list(latents.shape),
                decoded_shape=dec_shape,
                attention_KV_logical_length_preserved=True,
            ),
        )
