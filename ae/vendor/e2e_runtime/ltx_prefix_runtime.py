"""Unified LTX-2.3-22B E2E runtime supporting configurable steps (1..40) and modes."""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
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
from flash_attn.cute.interface import _flash_attn_fwd
from native_xattention import xattn_estimate
from sparge_helper import get_block_map_meansim

PLAN = json.loads((GROUP / "group_plan.json").read_text())
LTX_SPARGE_FILE = AE_DIR / "vendor/LTX_SPARGE_PARAMETERS.json"
LTX_PARAMETERS = json.loads(LTX_SPARGE_FILE.read_text())
LTX_GPU_PARAMETERS: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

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

MODE = None
DEST = None
STREAM = None
CONTEXT: dict[str, object] = {}
SEEN: set[tuple[int, int, str]] = set()
PENDING: list[tuple[dict, torch.Tensor, dict | None]] = []


def save(path: Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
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


def save_schedule(scheduler, audio_scheduler) -> None:
    global MODE, DEST, STREAM
    assert STREAM is None or STREAM.closed
    assert not PENDING
    active = json.loads((GROUP / "active.json").read_text())
    MODE = str(active["mode"])
    assert MODE in VALID_MODES, MODE
    if MODE == "adaptive" or "adaptive" in PLAN.get("modes", []) or os.environ.get("WAVEALIGN_EXTRACT_CALIBRATION_FEATURES") == "1":
        adaptive_guard.warmup(int(PLAN["logical_length"]), 32, "cuda")
    algorithms.warmup_mode(MODE, 32, int(PLAN["logical_length"]), "cuda")
    steps = target_steps()
    assert int(active["steps"]) == steps
    DEST = GROUP / MODE
    DEST.mkdir(parents=True, exist_ok=True)
    assert not (DEST / "calls.jsonl").exists(), f"Preserve existing mode attempt: {DEST}"
    STREAM = (DEST / "calls.jsonl").open("x")
    SEEN.clear()
    CONTEXT.clear()
    sched_steps = int(PLAN.get("schedule_steps", 40))
    assert scheduler.num_inference_steps == sched_steps and len(scheduler.timesteps) == sched_steps
    assert len(audio_scheduler.timesteps) == sched_steps
    save(
        DEST / "SCHEDULE.json",
        dict(
            scheduler_steps=sched_steps,
            executed_prefix_steps=steps,
            scheduler_class=type(scheduler).__name__,
            config=dict(scheduler.config),
            timesteps=scheduler.timesteps.detach().cpu().tolist(),
            sigmas=scheduler.sigmas.detach().cpu().tolist(),
            audio_timesteps=audio_scheduler.timesteps.detach().cpu().tolist(),
            audio_sigmas=audio_scheduler.sigmas.detach().cpu().tolist(),
        ),
    )


def set_step(step: int, timestep: torch.Tensor, scheduler, transformer, cfg: bool) -> None:
    steps = target_steps()
    assert len(transformer.transformer_blocks) == 48 and cfg and step < steps
    CONTEXT.clear()
    CONTEXT.update(step=int(step), timestep=float(timestep.item()), sigma=float(scheduler.sigmas[step].item()))
    for layer, block in enumerate(transformer.transformer_blocks):
        block.attn1._unified_ltx_video_layer = layer
    print("[LTX_PREFIX_STEP]", MODE, json.dumps(CONTEXT), flush=True)


def metadata(mask: torch.Tensor) -> BlockSparseTensorsTorch:
    heads, rows, columns = mask.shape
    counts = mask.sum(-1, dtype=torch.int32)
    indices = torch.empty(mask.shape, device=mask.device, dtype=torch.int32)
    for first in range(0, heads, 4):
        order = torch.argsort(~mask[first : first + 4], dim=2, stable=True)
        indices[first : first + 4].copy_(order)
        del order
    valid = torch.arange(columns, device=mask.device)[None, None, :] < counts[:, :, None]
    indices.masked_fill_(~valid, 0)
    indices = indices.unsqueeze(0).contiguous()
    counts = counts.unsqueeze(0).contiguous()
    return BlockSparseTensorsTorch(
        full_block_cnt=counts,
        full_block_idx=indices,
        mask_block_cnt=torch.zeros_like(counts),
        mask_block_idx=torch.zeros_like(indices),
        block_size=(128, 128),
    )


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


@torch.inference_mode()
def attention(attn, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_metadata=None) -> torch.Tensor:
    layer = getattr(attn, "_unified_ltx_video_layer", None)
    if layer is None:
        return attn.attn(q, k, v, attn_metadata)
    length = int(PLAN["logical_length"])
    padded = ((length + 127) // 128) * 128
    rows = padded // 128
    assert q.shape == k.shape == v.shape == (2, length, 32, 128) and q.dtype == torch.bfloat16
    assert attn_metadata is None or getattr(attn_metadata, "attn_mask", None) is None
    family = resolve_family(MODE)
    output = torch.empty_like(q)

    for batch, branch in [(0, "negative"), (1, "positive")]:
        key = (int(CONTEXT["step"]), int(layer), branch)
        assert key not in SEEN
        qq = q[batch : batch + 1]
        kk = k[batch : batch + 1]
        vv = v[batch : batch + 1]
        warmup_steps = int(PLAN.get("sparse_warmup_steps", 0))
        warmup_layers = int(PLAN.get("sparse_warmup_layers", 0))
        is_warmup_dense = (family != "dense") and (key[0] < warmup_steps or key[1] < warmup_layers)
        torch.cuda.synchronize()
        start = time.perf_counter()
        if family == "dense" or is_warmup_dense:
            mask = torch.ones((32, rows, rows), dtype=torch.bool, device=q.device)
        else:
            parts = []
            for first in range(0, 32, 4):
                query_chunk = qq[:, :, first : first + 4].transpose(1, 2).contiguous()
                keys_chunk = kk[:, :, first : first + 4].transpose(1, 2).contiguous()
                if family == "xattention":
                    scores, selected = xattn_estimate(
                        query_chunk,
                        keys_chunk,
                        block_size=128,
                        stride=int(PLAN.get("stride", 32)),
                        norm=1,
                        threshold=float(PLAN.get("threshold", 0.9)),
                        chunk_size=int(PLAN.get("chunk_size", 4096)),
                        select_mode="inverse",
                        use_triton=True,
                        causal=False,
                        kdb=1,
                        keep_sink=False,
                        keep_recent=False,
                    )
                    parts.append(selected[0, :, :rows, :rows].bool().contiguous())
                    del scores, selected
                elif family == "sparge":
                    if layer not in LTX_GPU_PARAMETERS:
                        frozen = LTX_PARAMETERS["parameters"][str(layer)]
                        LTX_GPU_PARAMETERS[layer] = (
                            torch.tensor(frozen["simthreshd1"], device=q.device),
                            torch.tensor(frozen["cdfthreshd"], device=q.device),
                        )
                    all_sim, all_cdf = LTX_GPU_PARAMETERS[layer]
                    selected = get_block_map_meansim(
                        query_chunk,
                        keys_chunk,
                        is_causal=False,
                        BLKQ=128,
                        BLKK=128,
                        simthreshd1=all_sim[first : first + 4],
                        cdfthreshd=all_cdf[first : first + 4],
                        topk=None,
                        return_lut=False,
                        attention_sink=True,
                    )[0].bool()
                    diagonal = torch.arange(rows, device=q.device)
                    selected[:, diagonal, diagonal] = True
                    parts.append(selected.contiguous())
                    del selected
                else:
                    raise ValueError(f"Unknown LTX selector family: {family!r}")
                del query_chunk, keys_chunk
            mask = torch.cat(parts).contiguous()
            del parts

        assert mask.shape == (32, rows, rows) and bool(mask.any(2).all())
        query = F.pad(qq, (0, 0, 0, 0, 0, padded - length)) if padded != length else qq
        query = query.contiguous()
        kk = kk.contiguous()
        vv = vv.contiguous()
        torch.cuda.synchronize()
        selector_ms = 1000.0 * (time.perf_counter() - start)

        events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
        start = time.perf_counter()
        events[0].record()
        if is_warmup_dense:
            order, adaptive_info = None, None
        elif MODE == "adaptive":
            order, adaptive_info = adaptive_guard.decide_and_build(
                mask, length, algorithms, model="ltx", family=family
            )
        else:
            order, adaptive_info = algorithms.build(mask, MODE), None
        events[1].record()
        query, index = (query, None) if order is None else gather(query, order)
        events[2].record()
        ordered = mask if order is None else mask.gather(1, order[:, :, None].expand_as(mask))
        md = metadata(ordered)
        events[3].record()
        value = _flash_attn_fwd(
            query,
            kk,
            vv,
            causal=False,
            tile_mn=(128, 128),
            num_splits=1,
            block_sparse_tensors=md,
            return_lse=False,
        )[0]
        events[4].record()
        value = value if index is None else restore(value, index)
        events[5].record()
        events[5].synchronize()
        elapsed = 1000.0 * (time.perf_counter() - start)
        durations = [events[i].elapsed_time(events[i + 1]) for i in range(5)]
        output[batch : batch + 1].copy_(value[:, :length])

        calib_info = None
        if MODE == "original" and os.environ.get("WAVEALIGN_EXTRACT_CALIBRATION_FEATURES") == "1":
            torch.cuda.synchronize()
            t_c0 = time.perf_counter()
            c_feats = adaptive_guard.compute_features_gpu(mask, length)
            torch.cuda.synchronize()
            c_guard_ms = (time.perf_counter() - t_c0) * 1000.0
            calib_info = dict(features=c_feats, guard_ms=c_guard_ms)

        row = dict(
            step=key[0],
            layer=layer,
            branch=branch,
            batch_index=batch,
            mode=MODE,
            family=family,
            timestep=CONTEXT["timestep"],
            sigma=CONTEXT["sigma"],
            heads=32,
            logical_length=length,
            padded_Q_length=padded,
            mask_cells=mask.numel(),
            selector_wall_ms=selector_ms,
            constructor_CUDA_ms=durations[0],
            Q_gather_CUDA_ms=durations[1],
            mask_metadata_CUDA_ms=durations[2],
            kernel_CUDA_ms=durations[3],
            restore_CUDA_ms=durations[4],
            attention_full_wall_ms=elapsed,
            permutation_executed=order is not None,
            dense_warmup_fallback=is_warmup_dense,
            appends_our_Stage2=(order is not None) if MODE == "adaptive" else MODE in ("svd", "xattention_svd", "sparge_svd"),
            constructor_CUDA_includes_guard=MODE == "adaptive",
            adaptive_decision=adaptive_info,
            calibration_probe=calib_info,
            baseline_parameters=algorithms.PARAMETERS.get(MODE, {}),
        )
        if family == "sparge":
            row.update(
                parameter_layer=layer,
                execution_layer=layer,
                CDF_multiplier=1.0,
                similarity_clamp=False,
                attention_sink=True,
                force_diagonal=True,
                parameter_fitting=False,
            )
        elif family == "xattention":
            row.update(
                threshold=float(PLAN.get("threshold", 0.9)),
                stride=int(PLAN.get("stride", 32)),
                norm=1,
                chunk_size=int(PLAN.get("chunk_size", 4096)),
                parameter_fitting=False,
            )

        counts = md.full_block_cnt.sum(2, dtype=torch.int64).flatten()
        PENDING.append((row, counts))
        SEEN.add(key)
        del query, kk, vv, value, mask, ordered, md, order, index

    return output


def flush_step(step: int) -> None:
    assert len(PENDING) == 96 and all(row["step"] == step for row, _ in PENDING)
    counts = torch.stack([values for _, values in PENDING]).cpu().tolist()
    for (row, _), values in zip(PENDING, counts):
        row.update(per_head_nnz=values, mask_nnz=sum(values), density=sum(values) / row["mask_cells"])
        STREAM.write(json.dumps(row) + "\n")
    STREAM.flush()
    PENDING.clear()
    save(DEST / "PURITY.json", algorithms.PURITY_STATS)
    print("[LTX_PREFIX_STEP_COMPLETE]", MODE, step, flush=True)


def finish(output_type: str, latents: torch.Tensor, audio_latents: torch.Tensor) -> None:
    assert not PENDING
    steps = target_steps()
    expected = {(s, l, b) for s in range(steps) for l in range(48) for b in ("negative", "positive")}
    assert SEEN == expected
    STREAM.close()
    save(
        DEST / "ATTENTION_COMPLETE.json",
        dict(
            status="complete",
            video_layer_forwards=48 * steps,
            branch_attention_calls=96 * steps,
            heads_per_branch=32,
            steps=steps,
            scheduler_steps=int(PLAN.get("schedule_steps", 40)),
            VAE_decode=output_type != "latent",
            full_output_validation=False,
            full_native_length=int(PLAN["logical_length"]),
            video_latent_shape=list(latents.shape),
            audio_latent_shape=list(audio_latents.shape),
        ),
    )
    print("[LTX_PREFIX_COMPLETE]", MODE, "layers", 48 * steps, "branch_calls", 96 * steps, flush=True)
    adaptive_guard.clear_gpu_caches()
    gc.collect()
    torch.cuda.empty_cache()


def save_output(video, audio, output_type: str) -> None:
    if output_type == "latent":
        save(
            DEST / "output.json",
            dict(
                VAE_decoded=False,
                output_type=output_type,
                attention_KV_logical_length_preserved=True,
            ),
        )
        return

    assert isinstance(video, (torch.Tensor, np.ndarray))
    assert isinstance(audio, (torch.Tensor, np.ndarray))

    save(
        DEST / "output.json",
        dict(
            VAE_decoded=True,
            output_type=output_type,
            decoded_shape=list(video.shape),
            audio_decoded_shape=list(audio.shape),
            attention_KV_logical_length_preserved=True,
        ),
    )
