# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import ctypes
import gc
import os
import time
from itertools import chain
from typing import Any

import torch
from torch import nn
from torch.distributed.tensor import DTensor
from vllm.logger import init_logger

from vllm_omni.diffusion.hooks import HookRegistry, ModelHook
from vllm_omni.platforms import current_omni_platform

from .base import OffloadBackend, OffloadConfig
from .module_collector import ModuleDiscovery

logger = init_logger(__name__)

_LIBC: Any | None = None


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _rss_gib() -> float | None:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        return None
    return None


def _trace_mem(message: str, device: torch.device | str | None = None) -> None:
    if not (_env_flag("VLLM_OMNI_TRACE_LOAD") or _env_flag("VLLM_OMNI_LAYERWISE_DIAG")):
        return
    parts = [f"[LTX_POST_LOAD_TRACE] {message}"]
    rss_gib = _rss_gib()
    if rss_gib is not None:
        parts.append(f"rss={rss_gib:.2f}GiB")
    if torch.cuda.is_available():
        cuda_device = torch.device(device) if device is not None else torch.device("cuda")
        if cuda_device.type == "cuda":
            parts.append(f"cuda_alloc={torch.cuda.memory_allocated(cuda_device) / 1024**3:.2f}GiB")
            parts.append(f"cuda_reserved={torch.cuda.memory_reserved(cuda_device) / 1024**3:.2f}GiB")
    logger.warning(" ".join(parts))


def _malloc_trim() -> bool:
    global _LIBC
    try:
        if _LIBC is None:
            _LIBC = ctypes.CDLL("libc.so.6")
        return bool(_LIBC.malloc_trim(0))
    except Exception:
        return False


def _release_cpu_memory(message: str, device: torch.device | str | None = None) -> None:
    start = time.perf_counter()
    collected = gc.collect()
    trimmed = _malloc_trim()
    _trace_mem(
        f"{message} gc_collected={collected} malloc_trim={trimmed} elapsed={time.perf_counter() - start:.3f}s",
        device,
    )


def _tensor_diag(name: str, tensor: torch.Tensor) -> str:
    local = tensor.to_local() if isinstance(tensor, DTensor) else tensor
    ptr = "meta"
    if not local.is_meta and local.numel() > 0:
        ptr = str(local.data_ptr())
    return (
        f"{name}:device={local.device},dtype={local.dtype},shape={tuple(local.shape)},"
        f"stride={tuple(local.stride())},numel={local.numel()},meta={local.is_meta},ptr={ptr}"
    )


class LayerwiseOffloadHook(ModelHook):
    """Hook for layerwise (transformer-block-wise) CPU offloading.

    The hook instance retains parameters for both the current registered block
    module and those for the next block, as well as flattened CPU tensors which
    record the parameters of the current block module, so that these parameters
    could be re-materialized on device in an overlapping way.
    This hook should be registered to each of the transformer blocks in DiT
    module(s) of the target pipeline.

    Based on implementations from:
    https://github.com/sgl-project/sglang/blob/v0.5.8/python/sglang/multimodal_gen/runtime/utils/layerwise_offload.py
    """

    _HOOK_NAME = "layerwise_offload"
    _diag_calls = 0

    def __init__(
        self,
        next_block: nn.Module,
        device: torch.device,
        stream: current_omni_platform.Stream | None = None,
        pin_memory: bool = True,
    ):
        assert isinstance(next_block, nn.Module), "transformer block must be type `torch.nn.Module`"

        self.next_block = next_block
        self.device = device
        self.copy_stream = stream or current_omni_platform.current_stream()
        self.pin_memory = pin_memory

        # Per-block synchronization primitive: set after H2D copy completes.
        self._prefetch_done: current_omni_platform.Event | None = None

        # Backward link to the hook that is responsible for prefetching *this* block's weights
        self._prev_hook: LayerwiseOffloadHook | None = None

        self.next_block_parameters: dict[str, nn.Parameter] = {}
        self.next_block_buffers: dict[str, torch.Tensor] = {}
        self.dtype_cpu_flattened_weights: dict[torch.dtype, torch.Tensor] = {}
        self.dtype_metadata: dict[torch.dtype, list[dict[str, Any]]] = {}
        self._debug_label = next_block.__class__.__name__

    @staticmethod
    def _is_dtensor(t: torch.Tensor) -> bool:
        return isinstance(t, DTensor)

    @staticmethod
    def _set_tensor_storage(target: torch.Tensor, value: torch.Tensor) -> None:
        if LayerwiseOffloadHook._is_dtensor(target):
            target._local_tensor = value
        else:
            target.data = value

    @staticmethod
    def _make_offload_placeholder(tensor: torch.Tensor) -> torch.Tensor:
        if LayerwiseOffloadHook._is_dtensor(tensor):
            local_shape = tuple(tensor.to_local().shape)
            return torch.empty(local_shape, device="meta", dtype=tensor.dtype)
        return torch.empty((0,), device=tensor.device, dtype=tensor.dtype)

    @staticmethod
    def _is_materialized_tensor(t: torch.Tensor) -> bool:
        if LayerwiseOffloadHook._is_dtensor(t):
            local_t = t.to_local()
            return not local_t.is_meta
        return not t.is_meta and t.data.numel() > 0

    def initialize_hook(self, module: nn.Module) -> nn.Module:
        # This all happen during the hook instance being registered to hook registry;
        # the input module is kept intact
        module = super().initialize_hook(module)

        self.block_parameters: dict[str, nn.Parameter] = dict(module.named_parameters())
        self.block_buffers: dict[str, torch.Tensor] = dict(module.named_buffers())

        self.next_block_parameters: dict[str, nn.Parameter] = dict(self.next_block.named_parameters())
        self.next_block_buffers: dict[str, torch.Tensor] = dict(self.next_block.named_buffers())

        # Pre-allocate gpu tensors in a flattened way
        param_numel = sum(p.numel() for p in self.next_block_parameters.values())
        buffer_numel = sum(b.numel() for b in self.next_block_buffers.values())
        _trace_mem(
            f"layerwise initialize_hook start module={module.__class__.__name__} "
            f"next={self.next_block.__class__.__name__} "
            f"next_param_numel={param_numel} next_buffer_numel={buffer_numel} "
            f"pin_memory={self.pin_memory}",
            self.device,
        )
        start = time.perf_counter()
        self.dtype_cpu_flattened_weights, self.dtype_metadata = LayerwiseOffloadHook._to_cpu(
            self.next_block_parameters,
            self.next_block_buffers,
            self.device,
            self.pin_memory,
        )
        elapsed = time.perf_counter() - start
        _trace_mem(f"layerwise initialize_hook done elapsed={elapsed:.3f}s", self.device)

        return module

    @staticmethod
    def _to_cpu(
        params: dict[str, nn.Parameter],
        bufs: dict[str, torch.Tensor],
        device: torch.device,
        pin_memory: bool = True,
    ) -> tuple[dict[torch.dtype, torch.Tensor], dict[torch.dtype, list[dict[str, Any]]]]:
        """Helper method to move block parameters and buffers to CPU, flattening by dtype.

        Consolidates parameters and buffers into contiguous CPU tensors grouped by dtype
        for GPU transfers. Replaces original tensors with empty placeholders.

        Returns:
            Tuple of
                flattened CPU tensors by dtype,
                metadata for reconstruction by dtype
        """
        dtype_grouped_weights: dict[torch.dtype, dict[str, torch.Tensor]] = {}
        dtype_cpu_flattened_weights: dict[torch.dtype, torch.Tensor] = {}
        # NOTE: order does matter
        dtype_metadata: dict[torch.dtype, list[dict[str, Any]]] = {}

        for name, param_or_buf in chain(params.items(), bufs.items()):
            dtype = param_or_buf.dtype
            if dtype not in dtype_grouped_weights:
                dtype_grouped_weights[dtype] = {}
            dtype_grouped_weights[dtype][name] = param_or_buf

        for dtype, name2weights in dtype_grouped_weights.items():
            # total # of parameters + buffers
            total_numel = 0
            num_tensors = 0
            for _, t in name2weights.items():
                local_t = t.to_local() if hasattr(t, "to_local") else t
                total_numel += local_t.numel()
                num_tensors += 1
                del local_t
            total_gib = total_numel * torch.tensor([], dtype=dtype).element_size() / 1024**3
            _trace_mem(
                f"layerwise _to_cpu allocate dtype={dtype} num_tensors={num_tensors} "
                f"numel={total_numel} size={total_gib:.2f}GiB pin_memory={pin_memory}",
                device,
            )
            cpu_tensor = torch.empty(total_numel, dtype=dtype, device="cpu", pin_memory=pin_memory)
            _trace_mem(f"layerwise _to_cpu allocated dtype={dtype} size={total_gib:.2f}GiB", device)

            current_offset = 0
            if dtype not in dtype_metadata:
                dtype_metadata[dtype] = []

            for name, original_tensor in name2weights.items():
                local_tensor = original_tensor.to_local() if hasattr(original_tensor, "to_local") else original_tensor
                numel = local_tensor.numel()
                cpu_tensor[current_offset : current_offset + numel].copy_(local_tensor.flatten())
                dtype_metadata[dtype].append(
                    {
                        "name": name,
                        "offset": current_offset,
                        "numel": numel,
                        "shape": local_tensor.shape,
                    }
                )

                LayerwiseOffloadHook._set_tensor_storage(
                    original_tensor, LayerwiseOffloadHook._make_offload_placeholder(original_tensor)
                )
                current_offset += numel
                del local_tensor

            dtype_cpu_flattened_weights[dtype] = cpu_tensor
            _trace_mem(f"layerwise _to_cpu copied dtype={dtype} size={total_gib:.2f}GiB", device)

        return dtype_cpu_flattened_weights, dtype_metadata

    def pin_cpu_flattened_weights(self, trim_after_each_dtype: bool = True) -> None:
        """Convert this hook's flattened CPU weights to pinned memory.

        This is used by the deferred-pin path: first flatten every block into
        regular pageable CPU memory and release original module weights, then
        convert each flat block to pinned memory one at a time to avoid the
        direct-pin peak where original weights and pinned flats coexist.
        """
        if not self.dtype_cpu_flattened_weights:
            self.pin_memory = True
            return

        for dtype in list(self.dtype_cpu_flattened_weights.keys()):
            cpu_weight = self.dtype_cpu_flattened_weights[dtype]
            if cpu_weight.is_pinned():
                continue

            size_gib = cpu_weight.numel() * cpu_weight.element_size() / 1024**3
            _trace_mem(
                f"layerwise deferred pin convert start label={self._debug_label} "
                f"dtype={dtype} size={size_gib:.2f}GiB",
                self.device,
            )
            start = time.perf_counter()
            pinned_weight = cpu_weight.pin_memory()
            self.dtype_cpu_flattened_weights[dtype] = pinned_weight
            del cpu_weight
            _trace_mem(
                f"layerwise deferred pin convert done label={self._debug_label} "
                f"dtype={dtype} size={size_gib:.2f}GiB elapsed={time.perf_counter() - start:.3f}s",
                self.device,
            )

            if trim_after_each_dtype:
                _release_cpu_memory(
                    f"layerwise deferred pin release pageable label={self._debug_label} dtype={dtype}",
                    self.device,
                )

        self.pin_memory = True

    @property
    def is_materialized(self) -> bool:
        """Check whether this block's parameters hold real data on device."""
        for param in self.block_parameters.values():
            return LayerwiseOffloadHook._is_materialized_tensor(param)

        return True

    @classmethod
    def _should_log_diag(cls) -> bool:
        if not _env_flag("VLLM_OMNI_LAYERWISE_DIAG"):
            return False
        limit = _env_int("VLLM_OMNI_LAYERWISE_DIAG_LIMIT", 8)
        if limit >= 0 and cls._diag_calls >= limit:
            return False
        cls._diag_calls += 1
        return True

    def _log_diag(self, module: nn.Module, stage: str, kwargs: dict[str, Any] | None = None) -> None:
        prev_hook = self._prev_hook
        prev_event = getattr(prev_hook, "_prefetch_done", None)
        parts = [
            f"layerwise diag stage={stage}",
            f"label={self._debug_label}",
            f"module={module.__class__.__name__}",
            f"is_materialized={self.is_materialized}",
            f"prev_label={getattr(prev_hook, '_debug_label', None)}",
            f"prev_event={prev_event is not None}",
            f"self_event={self._prefetch_done is not None}",
        ]
        if kwargs is not None:
            for tensor_name in (
                "hidden_states",
                "audio_hidden_states",
                "encoder_hidden_states",
                "audio_encoder_hidden_states",
                "temb",
                "temb_audio",
            ):
                value = kwargs.get(tensor_name)
                if isinstance(value, torch.Tensor):
                    parts.append(_tensor_diag(f"input[{tensor_name}]", value))
        for name, param in list(self.block_parameters.items())[:5]:
            parts.append(_tensor_diag(f"param[{name}]", param))
        for special_name in (
            "scale_shift_table",
            "audio_scale_shift_table",
            "norm1.weight",
        ):
            if special_name in self.block_parameters:
                parts.append(_tensor_diag(f"param[{special_name}]", self.block_parameters[special_name]))
        _trace_mem(" ".join(parts), self.device)

    @torch.compiler.disable
    def prefetch_layer(self, non_blocking: bool = True) -> None:
        """Copy layer weights from CPU -> GPU.

        Pre-fetch target block in an asynchronous way with compute - memory copy overlap,
        with non_blocking set to True.
        """
        self.copy_stream.wait_stream(current_omni_platform.current_stream())

        layer_params = self.next_block_parameters
        layer_bufs = self.next_block_buffers

        evt = current_omni_platform.Event()
        gpu_weights: dict[torch.dtype, torch.Tensor] = {}

        with current_omni_platform.stream(self.copy_stream):
            for dtype, cpu_weight in self.dtype_cpu_flattened_weights.items():
                gpu_weight = torch.empty(cpu_weight.shape, dtype=dtype, device=self.device)
                gpu_weight.copy_(cpu_weight, non_blocking=non_blocking)
                gpu_weights[dtype] = gpu_weight

            evt.record(self.copy_stream)

        for dtype, ordered_metadata in self.dtype_metadata.items():
            # ordered_metadata: list[dict[str, Any]]
            gpu_weight = gpu_weights[dtype]

            for metadata in ordered_metadata:
                target_name = metadata["name"]
                target_param_or_buf = (
                    layer_params[target_name] if target_name in layer_params else layer_bufs[target_name]
                )

                LayerwiseOffloadHook._set_tensor_storage(
                    target_param_or_buf,
                    gpu_weight[metadata["offset"] : metadata["offset"] + metadata["numel"]].view(metadata["shape"]),
                )

        self._prefetch_done = evt

    @torch.compiler.disable
    def offload_layer(self) -> None:
        """Free GPU memory for layer by replacing tensors with empty placeholders.
        This function does not actually offload weights from GPU back to CPU.
        """
        evt = self._prefetch_done
        if evt is not None:
            current_omni_platform.current_stream().wait_event(evt)

        self._prefetch_done = None

        # free GPU residency
        for _, param in self.block_parameters.items():
            LayerwiseOffloadHook._set_tensor_storage(param, LayerwiseOffloadHook._make_offload_placeholder(param))
        for _, buf in self.block_buffers.items():
            LayerwiseOffloadHook._set_tensor_storage(buf, LayerwiseOffloadHook._make_offload_placeholder(buf))

    def pre_forward(self, module: nn.Module, *args: Any, **kwargs: Any) -> tuple[tuple, dict]:
        log_diag = self._should_log_diag()
        if log_diag:
            self._log_diag(module, "pre_forward_enter", kwargs)

        if log_diag and _env_flag("VLLM_OMNI_LAYERWISE_DIAG_SYNC"):
            prev_hook = self._prev_hook
            prev_event = getattr(prev_hook, "_prefetch_done", None)
            if prev_event is not None:
                current_omni_platform.current_stream().wait_event(prev_event)
                _trace_mem(f"layerwise diag waited prev event label={self._debug_label}", self.device)
            if torch.cuda.is_available() and torch.device(self.device).type == "cuda":
                torch.cuda.synchronize(self.device)
                _trace_mem(f"layerwise diag cuda synchronize done label={self._debug_label}", self.device)

        # if the previous hook was skipped and the weights are not on device,
        # (e.g. by cache-dit block caching), ask the previous hook to
        # synchronously prefetch *this* block's weights before computation
        if not self.is_materialized and self._prev_hook is not None:
            self._prev_hook.prefetch_layer(non_blocking=False)

        self.prefetch_layer(non_blocking=True)

        if log_diag:
            self._log_diag(module, "pre_forward_after_prefetch", kwargs)

        return args, kwargs

    def post_forward(self, module: nn.Module, output: Any) -> Any:
        self.offload_layer()

        return output


def apply_block_hook(
    module: nn.Module,
    next_block: nn.Module,
    device: torch.device,
    stream: current_omni_platform.Stream | None = None,
    pin_memory: bool = True,
) -> LayerwiseOffloadHook:
    registry = HookRegistry.get_or_create(module)
    hook = LayerwiseOffloadHook(next_block, device, stream, pin_memory)
    registry.register_hook(LayerwiseOffloadHook._HOOK_NAME, hook)

    return hook


def remove_block_hook(module: nn.Module) -> None:
    registry: HookRegistry | None = getattr(module, "_hook_registry", None)
    if registry is not None:
        registry.remove_hook(LayerwiseOffloadHook._HOOK_NAME)
        logger.debug("Removed offload hook from %s", module.__class__.__name__)


class LayerWiseOffloadBackend(OffloadBackend):
    """Layer-wise (block-level) offloading backend.

    Implements sliding window offloading where only a small number of transformer
    blocks reside on GPU at a time. Blocks are prefetched asynchronously while
    previous blocks compute, and freed after use.
    """

    def __init__(self, config: OffloadConfig, device: torch.device):
        super().__init__(config, device)

        self.copy_stream = current_omni_platform.Stream()
        self._blocks: list[list[nn.Module]] = []
        self._hooks: list[LayerwiseOffloadHook] = []

    def _deferred_pin_hooks(self, hooks: list[LayerwiseOffloadHook], dit_name: str) -> None:
        trim_after_each_dtype = _env_flag("VLLM_OMNI_DEFER_PIN_TRIM", "1")
        _trace_mem(
            f"layerwise deferred pin start name={dit_name} hooks={len(hooks)} "
            f"trim_after_each_dtype={trim_after_each_dtype}",
            self.device,
        )
        start = time.perf_counter()
        for i, hook in enumerate(hooks):
            _trace_mem(
                f"layerwise deferred pin hook start name={dit_name} index={i}/{len(hooks) - 1} "
                f"label={hook._debug_label}",
                self.device,
            )
            hook.pin_cpu_flattened_weights(trim_after_each_dtype=trim_after_each_dtype)
            _trace_mem(
                f"layerwise deferred pin hook done name={dit_name} index={i}/{len(hooks) - 1} "
                f"label={hook._debug_label}",
                self.device,
            )
        _trace_mem(
            f"layerwise deferred pin done name={dit_name} elapsed={time.perf_counter() - start:.3f}s",
            self.device,
        )

    def enable(self, pipeline: nn.Module) -> None:
        if self.enabled:
            logger.warning("LayerWiseOffloadBackend already enabled")
            return

        defer_pin_cpu_memory = self.config.pin_cpu_memory and _env_flag("VLLM_OMNI_DEFER_PIN_CPU_MEMORY", "0")
        hook_pin_cpu_memory = self.config.pin_cpu_memory and not defer_pin_cpu_memory
        _trace_mem(
            f"layerwise enable start pin_cpu_memory={self.config.pin_cpu_memory} "
            f"defer_pin_cpu_memory={defer_pin_cpu_memory} hook_initial_pin_cpu_memory={hook_pin_cpu_memory}",
            self.device,
        )
        start = time.perf_counter()
        modules = ModuleDiscovery.discover(pipeline)
        _trace_mem(
            f"layerwise discovered dits={modules.dit_names} encoders={modules.encoder_names} "
            f"resident={modules.resident_names} num_vaes={len(modules.vaes)} "
            f"elapsed={time.perf_counter() - start:.3f}s",
            self.device,
        )
        if not modules.dits:
            logger.warning("No DiT/transformer modules found, skipping layer-wise offloading")
            return

        # Move encoders to GPU (they stay resident)
        for name, enc in zip(modules.encoder_names, modules.encoders):
            _trace_mem(f"layerwise encoder.to start name={name}", self.device)
            start = time.perf_counter()
            enc.to(self.device)
            _trace_mem(f"layerwise encoder.to done name={name} elapsed={time.perf_counter() - start:.3f}s", self.device)

        # Move VAE(s) to GPU if available
        for i, vae in enumerate(modules.vaes):
            try:
                _trace_mem(f"layerwise vae.to start index={i}", self.device)
                start = time.perf_counter()
                vae.to(self.device, non_blocking=True)
                _trace_mem(f"layerwise vae.to done index={i} elapsed={time.perf_counter() - start:.3f}s", self.device)
            except Exception as exc:
                logger.debug("Failed to move VAE to GPU: %s", exc)

        # Move resident modules to GPU (small modules needed every forward)
        for name, module in zip(modules.resident_names, modules.resident_modules):
            try:
                _trace_mem(f"layerwise resident.to start name={name}", self.device)
                start = time.perf_counter()
                module.to(self.device)
                _trace_mem(
                    f"layerwise resident.to done name={name} elapsed={time.perf_counter() - start:.3f}s",
                    self.device,
                )
            except Exception as exc:
                logger.debug("Failed to move resident module %s to GPU: %s", name, exc)

        logger.info("Applying layer-wise offloading on %s", modules.dit_names)

        # Apply block-wise offloading hook for each of the blocks in DiT model(s)
        # Note that there might exist multiple DiT models in specific pipelines
        for i, dit_module in enumerate(modules.dits):
            dit_name = modules.dit_names[i]
            logger.info(f"Applying hooks on {dit_name} ({dit_module.__class__.__name__})")
            _trace_mem(f"layerwise dit start name={dit_name} class={dit_module.__class__.__name__}", self.device)

            start = time.perf_counter()
            blocks_attr_names, blocks = LayerWiseOffloadBackend.get_blocks_from_dit(dit_module)
            _trace_mem(
                f"layerwise get_blocks done name={dit_name} attrs={blocks_attr_names} "
                f"num_blocks={len(blocks)} elapsed={time.perf_counter() - start:.3f}s",
                self.device,
            )

            if not blocks:
                logger.warning(
                    "Target layers (blocks) not found. Skipping offloading on %s (%s)",
                    dit_name,
                    dit_module.__class__.__name__,
                )
                dit_module.to(self.device)
                continue

            num_blocks = len(blocks)
            if num_blocks <= 1:
                logger.warning(
                    "#Target layers (blocks) <= 1. Skipping offloading on %s (%s)",
                    dit_name,
                    dit_module.__class__.__name__,
                )
                dit_module.to(self.device)
                continue

            # Move non-block modules to GPU (they stay resident)
            _trace_mem(f"layerwise move non-block children start name={dit_name}", self.device)
            start = time.perf_counter()
            for name, m in dit_module.named_children():
                if name not in blocks_attr_names:
                    m.to(self.device)
                    logger.debug(f"Moved {name} to device {self.device}")
                else:
                    logger.debug(f"Skipped blocks module {name}")
            _trace_mem(
                f"layerwise move non-block children done name={dit_name} elapsed={time.perf_counter() - start:.3f}s",
                self.device,
            )

            # Move top-level params/buffers to GPU (dit_module's own, not sub-modules)
            _trace_mem(f"layerwise move top-level params start name={dit_name}", self.device)
            start = time.perf_counter()
            for param in dit_module._parameters.values():
                if param is not None:
                    param.data = param.data.to(self.device, non_blocking=True)

            for buffer in dit_module._buffers.values():
                if buffer is not None:
                    buffer.data = buffer.data.to(self.device, non_blocking=True)
            _trace_mem(
                f"layerwise move top-level params done name={dit_name} elapsed={time.perf_counter() - start:.3f}s",
                self.device,
            )

            # Pre-fetch the first layer by manually calling the hook function on the last layer;
            # For subsequent requests, the first layer/block will be pre-fetched
            # during the last layer compute of the previous request.
            last_block, first_block = blocks[-1], blocks[0]
            _trace_mem(f"layerwise apply last hook start name={dit_name}", self.device)
            start = time.perf_counter()
            last_hook = apply_block_hook(
                last_block,
                first_block,
                self.device,
                self.copy_stream,
                hook_pin_cpu_memory,
            )
            last_hook._debug_label = f"{dit_name}.block[{num_blocks - 1}]->block[0]"
            _trace_mem(
                f"layerwise apply last hook done name={dit_name} elapsed={time.perf_counter() - start:.3f}s",
                self.device,
            )
            if not defer_pin_cpu_memory:
                _trace_mem(f"layerwise prefetch first layer start name={dit_name}", self.device)
                start = time.perf_counter()
                last_hook.prefetch_layer(non_blocking=False)
                _trace_mem(
                    f"layerwise prefetch first layer done name={dit_name} elapsed={time.perf_counter() - start:.3f}s",
                    self.device,
                )

            block_hooks: list[LayerwiseOffloadHook] = [last_hook]
            # Register hook for each of blocks
            for i, block in enumerate(blocks[:-1]):
                next_block = blocks[(i + 1) % num_blocks]
                _trace_mem(f"layerwise apply block hook start name={dit_name} index={i}/{num_blocks - 2}", self.device)
                start = time.perf_counter()
                hook = apply_block_hook(
                    block,
                    next_block,
                    self.device,
                    self.copy_stream,
                    hook_pin_cpu_memory,
                )
                hook._debug_label = f"{dit_name}.block[{i}]->block[{(i + 1) % num_blocks}]"
                _trace_mem(
                    f"layerwise apply block hook done name={dit_name} index={i}/{num_blocks - 2} "
                    f"elapsed={time.perf_counter() - start:.3f}s",
                    self.device,
                )
                block_hooks.append(hook)

            # NOTE(yuanheng-zhao): We make each hook gets a backward reference to the hook
            # that is responsible for prefetching its block's weights. This is specifically a
            # workaround for that arbitrary blocks are skipped by caching systems (e.g., cache-dit)
            for i in range(len(block_hooks)):
                block_hooks[i]._prev_hook = block_hooks[i - 1]

            if defer_pin_cpu_memory:
                self._deferred_pin_hooks(block_hooks, dit_name)
                _trace_mem(f"layerwise prefetch first layer start name={dit_name}", self.device)
                start = time.perf_counter()
                last_hook.prefetch_layer(non_blocking=False)
                _trace_mem(
                    f"layerwise prefetch first layer done name={dit_name} elapsed={time.perf_counter() - start:.3f}s",
                    self.device,
                )

            logger.info(f"Layer-wise offloading enabled on {num_blocks} layers (blocks)")

            # Track hooked blocks for cleanup
            self._hooks.extend(block_hooks)
            self._blocks.append(blocks)

        if len(self._blocks) > 0 and len(self._blocks[0]) > 0:
            self.enabled = True

    def disable(self) -> None:
        if not self.enabled:
            return

        for blocks in self._blocks:
            for block in blocks:
                remove_block_hook(block)

        self._blocks.clear()
        self._hooks.clear()
        self.enabled = False
        logger.info("Layer-wise offloading disabled")

    @staticmethod
    def get_blocks_attr_names(model: nn.Module) -> list[str]:
        """Get block attribute names from model class."""
        attrs: list[str] = getattr(model.__class__, "_layerwise_offload_blocks_attrs", [])

        if not attrs:
            old_attr = getattr(model.__class__, "_layerwise_offload_blocks_attr", None)
            if old_attr is not None:
                logger.warning(
                    "'_layerwise_offload_blocks_attr' is deprecated, "
                    "please use '_layerwise_offload_blocks_attrs' instead. "
                    "Example: _layerwise_offload_blocks_attrs = ['blocks']"
                )
                attrs = [old_attr] if isinstance(old_attr, str) else list(old_attr)

        return attrs

    @staticmethod
    def set_blocks_attr_names(model: nn.Module, names: list[str]) -> None:
        if not hasattr(model.__class__, "_layerwise_offload_blocks_attrs"):
            setattr(model.__class__, "_layerwise_offload_blocks_attrs", names)

    @staticmethod
    def get_blocks_from_dit(model: nn.Module) -> tuple[list[str], list[nn.Module]]:
        """
        Retrieve blocks and attribute names from provided DiT model. Blocks attribute names
        are found by `_layerwise_offload_blocks_attrs` set to DiT models. For example,

        ```
        class WanTransformer3DModel(nn.Module):
            _layerwise_offload_blocks_attrs = ["blocks"]
        ```

        Returns:
            Tuple of (blocks_attr_names, blocks)
        """
        blocks_attr_names = LayerWiseOffloadBackend.get_blocks_attr_names(model)
        if not blocks_attr_names:
            logger.warning(
                f"No _layerwise_offload_blocks_attrs defined for {model.__class__.__name__}, "
                "skipping layerwise offloading"
            )
            return [], []

        blocks = []
        for name in blocks_attr_names:
            attr = getattr(model, name, None)
            if attr is None:
                raise AttributeError(
                    f"Attribute '{name}' declared in _layerwise_offload_blocks_attrs "
                    f"does not exist on model {model.__class__.__name__}"
                )
            try:
                attr_iter = iter(attr)
            except TypeError:
                if isinstance(attr, nn.Module):
                    logger.warning(
                        "Attribute '%s' on %s is not iterable; treating it as one block.",
                        name,
                        model.__class__.__name__,
                    )
                    blocks.append(attr)
                    continue

                logger.warning(
                    "Attribute '%s' on %s is not iterable (got %s); skipping it.",
                    name,
                    model.__class__.__name__,
                    type(attr).__name__,
                )
            else:
                blocks.extend(attr_iter)

        if not blocks:
            logger.warning(
                "No blocks found in %s for %s, skipping layerwise offloading",
                blocks_attr_names,
                model.__class__.__name__,
            )
            return [], []

        return blocks_attr_names, blocks
