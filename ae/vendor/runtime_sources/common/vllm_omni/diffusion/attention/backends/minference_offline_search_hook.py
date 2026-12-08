# SPDX-License-Identifier: Apache-2.0
"""Bridge real T2V Q/K tensors to the isolated MInference search worker.

The model process stays in the vllm-omni environment.  When explicitly
enabled, this hook writes one transient layer payload, invokes the isolated
search interpreter, and removes the payload before model execution continues.
No full-model QKV corpus is retained.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import torch


_TRUE_VALUES = {"1", "true", "yes", "on"}


def _enabled(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in _TRUE_VALUES


def _target_steps() -> set[int] | None:
    raw = os.environ.get("VLLM_MINFERENCE_SEARCH_STEPS", "0").strip().lower()
    if raw in {"", "*", "all"}:
        return None
    return {int(value.strip()) for value in raw.split(",") if value.strip()}


def _target_layers(num_layers: int) -> set[int] | None:
    raw = os.environ.get("VLLM_MINFERENCE_SEARCH_LAYERS", "all").strip().lower()
    if raw in {"", "*", "all"}:
        return None
    result: set[int] = set()
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start_raw, end_raw = item.split("-", 1)
            start, end = int(start_raw), int(end_raw)
            result.update(range(min(start, end), max(start, end) + 1))
        else:
            result.add(int(item))
    invalid = sorted(layer for layer in result if not 0 <= layer < num_layers)
    if invalid:
        raise ValueError(
            "VLLM_MINFERENCE_SEARCH_LAYERS contains out-of-range layers: "
            f"{invalid}; num_layers={num_layers}"
        )
    return result


def _layer_is_complete(output_root: Path, layer: int) -> bool:
    return (output_root / "layers" / f"layer_{layer:03d}.json").is_file()


def maybe_run_minference_offline_search(
    call_idx: int,
    query_bhld: torch.Tensor,
    key_bhld: torch.Tensor,
    *,
    num_layers: int,
    model_label: str,
    frames: str | None,
    height: str | None,
    width: str | None,
) -> bool:
    """Run one isolated layer search and return whether the hook was active."""

    if not _enabled("VLLM_MINFERENCE_OFFLINE_SEARCH"):
        return False
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")

    step = int(call_idx // num_layers)
    layer = int(call_idx % num_layers)
    target_steps = _target_steps()
    target_layers = _target_layers(num_layers)
    if (
        target_steps is not None
        and step not in target_steps
        or target_layers is not None
        and layer not in target_layers
    ):
        return True

    output_raw = os.environ.get("VLLM_MINFERENCE_SEARCH_OUTPUT_ROOT", "").strip()
    if not output_raw:
        raise ValueError(
            "VLLM_MINFERENCE_SEARCH_OUTPUT_ROOT is required when "
            "VLLM_MINFERENCE_OFFLINE_SEARCH=1"
        )
    output_root = Path(output_raw).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "layers").mkdir(exist_ok=True)
    staging_root = output_root / ".staging"
    staging_root.mkdir(exist_ok=True)

    if _layer_is_complete(output_root, layer):
        print(
            f"[MINFERENCE_SEARCH][skip] step={step} layer={layer} complete",
            flush=True,
        )
        return True

    search_python = Path(
        os.environ.get(
            "VLLM_MINFERENCE_SEARCH_PYTHON",
            "python3",
        )
    ).expanduser()
    search_script_raw = os.environ.get(
        "VLLM_MINFERENCE_SEARCH_SCRIPT", ""
    ).strip()
    if not search_script_raw:
        raise ValueError(
            "VLLM_MINFERENCE_SEARCH_SCRIPT is required when "
            "VLLM_MINFERENCE_OFFLINE_SEARCH=1"
        )
    search_script = Path(search_script_raw).expanduser().resolve()
    if not search_python.is_file():
        raise FileNotFoundError(f"search interpreter not found: {search_python}")
    if not search_script.is_file():
        raise FileNotFoundError(f"search worker not found: {search_script}")

    if query_bhld.ndim != 4 or key_bhld.ndim != 4:
        raise ValueError(
            "search bridge expects BHLD Q/K tensors, got "
            f"q={tuple(query_bhld.shape)} k={tuple(key_bhld.shape)}"
        )
    if query_bhld.shape != key_bhld.shape:
        raise ValueError(
            "search bridge currently requires equal Q/K shapes, got "
            f"q={tuple(query_bhld.shape)} k={tuple(key_bhld.shape)}"
        )
    if query_bhld.shape[0] != 1:
        raise ValueError(
            "search calibration requires batch size 1, got "
            f"B={query_bhld.shape[0]}"
        )

    payload_path = staging_root / f"step{step}_layer{layer:03d}_qk.pt"
    payload = {
        "q": query_bhld.detach().contiguous().cpu(),
        "k": key_bhld.detach().contiguous().cpu(),
        "meta": {
            "schema": "t2v_minference_search_qk_v1",
            "call_idx": int(call_idx),
            "step": step,
            "layer": layer,
            "num_layers": int(num_layers),
            "model_label": model_label,
            "model_path": os.environ.get("VLLM_MINFERENCE_SEARCH_MODEL_PATH"),
            "prompt": os.environ.get("VLLM_MINFERENCE_SEARCH_PROMPT"),
            "seed": os.environ.get("VLLM_MINFERENCE_SEARCH_SEED"),
            "search_code_fingerprint": os.environ.get(
                "VLLM_MINFERENCE_SEARCH_CODE_FINGERPRINT"
            ),
            "frames": frames,
            "height": height,
            "width": width,
            "q_shape": list(query_bhld.shape),
            "k_shape": list(key_bhld.shape),
            "dtype": str(query_bhld.dtype).removeprefix("torch."),
        },
    }
    torch.save(payload, payload_path)
    del payload

    command = [
        str(search_python),
        str(search_script),
        "--input",
        str(payload_path),
        "--output-root",
        str(output_root),
        "--layer",
        str(layer),
        "--num-layers",
        str(num_layers),
        "--model-label",
        model_label,
        "--query-chunk",
        os.environ.get("VLLM_MINFERENCE_SEARCH_QUERY_CHUNK", "256"),
        "--upstream-root",
        os.environ.get(
            "VLLM_MINFERENCE_SEARCH_UPSTREAM_ROOT",
            "./MInference",
        ),
    ]
    print(
        "[MINFERENCE_SEARCH][start] "
        f"model={model_label} step={step} layer={layer}/{num_layers - 1} "
        f"shape={tuple(query_bhld.shape)}",
        flush=True,
    )
    try:
        subprocess.run(command, check=True)
    finally:
        payload_path.unlink(missing_ok=True)

    print(
        f"[MINFERENCE_SEARCH][done] model={model_label} layer={layer}",
        flush=True,
    )
    if (
        _enabled("VLLM_MINFERENCE_SEARCH_STOP_AFTER_COMPLETE")
        and layer
        == (
            num_layers - 1
            if target_layers is None
            else max(target_layers)
        )
    ):
        marker = (
            "VLLM_MINFERENCE_SEARCH_STOP_AFTER_COMPLETE: intentional stop "
            f"after target layer {layer}"
        )
        print(marker, flush=True)
        raise RuntimeError(marker)
    return True


__all__ = ["maybe_run_minference_offline_search"]
