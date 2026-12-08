"""Live H100 block-sparse kernel and four-component row-reordering overhead harness."""
import argparse
import json
import math
import sys
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parent
FIELDS = ("full_block_cnt", "full_block_idx", "mask_block_cnt", "mask_block_idx")


def require(condition, message):
    if not condition:
        raise ValueError(message)


FAMILIES = ("xattention", "sparge", "minference", "flexprefill")


def measure_components(q, mask, reordered_output, original_output, expected_order, builder=None):
    import torch
    sys.path.insert(0, str(ROOT.parent))
    from paper_constructor import stage1, stage2

    def timed(operation):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        value = operation()
        end.record()
        end.synchronize()
        return value, start.elapsed_time(end)

    samples = []
    for repeat in range(4):
        order, construction = timed(builder or (lambda: stage2(stage1(mask), mask)))
        require(torch.equal(order, expected_order), "rebuilt row order differs")
        rows = order.shape[1]
        shape = (1, rows, 128, order.shape[0], q.shape[-1])
        def gather():
            index = order.T[None, :, None, :, None].expand(shape)
            return q.reshape(shape).gather(1, index).reshape_as(q).contiguous(), index
        (query, index), q_ms = timed(gather)
        ordered_mask, mask_ms = timed(lambda: mask.gather(1, order[:, :, None].expand_as(mask)))
        def restore():
            blocked = reordered_output.reshape(shape)
            return torch.zeros_like(blocked).scatter_(1, index, blocked).reshape_as(reordered_output)
        restored, restore_ms = timed(restore)
        require(torch.equal(restored.view(torch.int16), original_output.view(torch.int16)), "component restore")
        del restored, query, ordered_mask
        if repeat:
            samples.append(dict(constructor_ms=construction, Q_gather_ms=q_ms,
                                mask_gather_ms=mask_ms, restore_ms=restore_ms))
    return samples


def native_inputs(folder, family):
    meta = json.loads((folder / "metadata.json").read_text())
    sys.path.insert(0, str(ROOT.parent))
    from prepare_fig11 import native_provenance
    native_provenance(folder, meta)
    length = meta["logical_length"]
    require(meta["layer"] == 24 and meta["denoise_step"] == 16 and meta["cfg_branch"] == "positive",
            "native Fig. 11 capture position")
    require(meta["status"] == "captured" and all(meta["tensors"][k]["shape"] == [1, 40, length, 128]
                                                for k in "qkv"), "native capture metadata")
    case = folder if family == "xattention" else folder / "selectors" / family
    if family != "xattention":
        selector = json.loads((case / "selector.json").read_text())
        require(selector["family"] == family, "native selector family")
    with np.load(case / "mask.npz", allow_pickle=False) as f:
        shape = tuple(f["shape"])
        rows = math.ceil(length / 128)
        require(shape == (40, rows, rows), "native mask shape")
        mask = np.unpackbits(f["bits"], count=math.prod(shape), bitorder="little").reshape(shape).view(np.bool_)
    require(bool(mask.any(axis=-1).all()), "non-empty mask rows")
    return meta, mask, {}


def measure(output, family, table2_all, wavealign_costs, native_dir=None, samples=1, fig11_all=False, fig13_all=False):
    import inspect
    import torch
    import torch.nn.functional as functional
    from flash_attn.cute import interface
    from kv_compact import compact_metadata
    from qkv_codec import load

    require(native_dir is not None, "--native-dir is required (all permutations are built live from scratch)")
    meta, raw_mask, orders = native_inputs(native_dir, family)
    require("tile_mn" in inspect.signature(interface._flash_attn_fwd).parameters, "Patched FA4 interface required")
    require("H100" in torch.cuda.get_device_name(), "Table II uses H100")
    require(not output.exists(), f"choose a new output path: {output}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    with torch.inference_mode():
        def tensor(key):
            x = load((native_dir or ROOT) / f"{key}.bf16zs", meta["tensors"][key], device="cuda")
            if key == "q":
                x = functional.pad(x, (0, 0, 0, (-meta["logical_length"]) % 128))
            return x.transpose(1, 2).contiguous()

        q, k, v = (tensor(key) for key in ("q", "k", "v"))
        mask = torch.from_numpy(raw_mask).cuda()
        heads, rows, cols = mask.shape
        if native_dir:
            sys.path.insert(0, str(ROOT.parent))
            from paper_constructor import stage1, stage2
            orders = {"original": np.tile(np.arange(rows), (heads, 1)),
                      "svd": stage2(stage1(mask), mask).cpu().numpy()}
            require(np.array_equal(np.sort(orders["svd"], axis=1), orders["original"]), "native bijection")
        builders = {}
        if fig11_all:
            from fig11_baselines import construct
            builders = {
                "clustering": lambda: construct(mask, "clustering"),
                "kmeans": lambda: construct(mask, "kmeans"),
                "svd": lambda: stage2(stage1(mask), mask),
            }
            if fig13_all:
                identity = torch.arange(rows, device=mask.device).expand(heads, -1).contiguous()
                builders["stage1_only"] = lambda: stage1(mask)
                builders["stage2_only"] = lambda: stage2(identity, mask)
            for name in builders:
                if name == "svd":
                    continue
                order = builders[name]().cpu().numpy()
                require(np.array_equal(np.sort(order, axis=1), orders["original"]), name + " bijection")
                orders[name] = order
        component_samples = {}
        priority = torch.arange(cols - 1, -1, -1, device="cuda", dtype=torch.int32).expand(heads, -1).contiguous()
        md = compact_metadata(mask, priority)
        workq, worko = torch.empty_like(q), torch.empty_like(q)
        flush = torch.empty(128 * 1024**2, device="cuda", dtype=torch.uint8)

        def attention():
            interface._flash_attn_fwd(workq, k, v, causal=False, tile_mn=(128, 128), num_splits=1,
                                      block_sparse_tensors=md, out=worko, return_lse=False)

        workq.copy_(q)
        attention()
        torch.cuda.synchronize()
        original = worko.clone()
        if native_dir and family == "xattention":
            probe_record = torch.load(native_dir / "online_output_probe.pt", map_location="cpu", weights_only=True)
            probe = probe_record["output_blhd"].contiguous()
            ids = probe_record["query_indices"].to(q.device)
            require(torch.equal(original.index_select(1, ids).cpu().view(torch.int16), probe.view(torch.int16)),
                    "Original replay differs from generating attention at sampled queries")
        times = {}
        event_samples = {}
        for name, order_cpu in orders.items():
            order = torch.from_numpy(order_cpu).cuda().long()
            index = order.T[None, :, None, :, None].expand(1, rows, 128, heads, 128)
            workq.copy_(q.reshape(index.shape).gather(1, index).reshape_as(q))
            fresh = compact_metadata(mask.gather(1, order[:, :, None].expand_as(mask)), priority)
            for field in FIELDS:
                getattr(md, field).copy_(getattr(fresh, field))
            del fresh
            attention()
            restored = torch.empty_like(worko).reshape(index.shape)
            restored.scatter_(1, index, worko.reshape(index.shape))
            require(torch.equal(restored.reshape_as(original).view(torch.int16), original.view(torch.int16)),
                    f"{name} output differs after inverse permutation")
            del restored
            event_samples[name] = []
            for _ in range(samples):
                flush.fill_(1)
                torch.cuda.synchronize()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                with torch.cuda.nvtx.range(f"wavealign_{name}"):
                    start.record()
                    attention()
                    end.record()
                    end.synchronize()
                event_samples[name].append(start.elapsed_time(end))
            times[name] = median(event_samples[name])
            if fig11_all and name in builders:
                component_samples[name] = measure_components(q, mask, worko, original, order, builders[name])
            elif wavealign_costs and name == "svd":
                components = measure_components(q, mask, worko, original, order)
    result = dict(family=family, scope="fresh CUDA Event, live-reordered kernel replay", device=torch.cuda.get_device_name(),
                  torch=torch.__version__, cuda=torch.version.cuda,
                  samples_per_method=samples, all_40_heads_bitwise=True,
                  kernel_ms=times, kernel_speedup=times["original"] / times["svd"])
    if fig11_all:
        result["component_samples_ms"] = component_samples
        result["total_ms"] = {n: t + median(sum(row.values()) for row in component_samples[n])
                              if n in component_samples else t for n, t in times.items()}
        components = component_samples["svd"]
    if table2_all:
        result["kernel_speedups"] = {name: times["original"] / value for name, value in times.items()}
    if wavealign_costs:
        result["scope"] = "CUDA Event kernels and separate WaveAlign component samples"
        result["wavealign_component_samples_ms"] = components
        result["wavealign_component_speedups"] = [times["original"] / (times["svd"] + sum(s.values()))
                                                  for s in components]
    if native_dir:
        result.update(scope="native Wan Fig. 11 input, freshly constructed WaveAlign order, CUDA Events",
                      frames=meta["frame"], logical_length=meta["logical_length"], step=meta["denoise_step"],
                      layer=meta["layer"], cfg_branch=meta["cfg_branch"], kernel_event_samples_ms=event_samples,
                      generation_probe_verified=(family == "xattention"))
    if fig13_all:
        result["scope"] = "native F401 Fig. 13 ablation, published mask, six freshly built orders"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="cmd", required=True)
    run = cmd.add_parser("run", help="measure block-sparse attention kernels and reordering components on H100")
    run.add_argument("--family", choices=FAMILIES, default="xattention")
    run.add_argument("--table2-all", action="store_true", help="measure all eight live Table II orders")
    run.add_argument("--wavealign-costs", action="store_true", help="also time the four WaveAlign components")
    run.add_argument("--native-dir", type=Path, help="native Fig. 11 capture with Q/K/V and same-call mask")
    run.add_argument("--fig11-all", action="store_true", help="measure all four Fig. 11 orders and their costs on native inputs")
    run.add_argument("--fig13-all", action="store_true", help="include Stage 1 only and Stage 2 only for the F401 ablation")
    run.add_argument("--samples", type=int, default=1, help="CUDA Event repetitions per method in this process")
    run.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.table2_all and (args.family != "xattention" or args.native_dir):
        parser.error("Table II uses the native F401 XAttention anchor")
    if args.fig13_all:
        if not args.native_dir or json.loads((args.native_dir / "metadata.json").read_text())["frame"] != 401:
            parser.error("--fig13-all requires the F401 native capture")
        args.fig11_all = True
    if args.fig11_all and not args.native_dir:
        parser.error("--fig11-all requires --native-dir")
    if args.samples < 1:
        parser.error("--samples must be positive")
    require(sys.flags.optimize == 0, "run without -O to retain tensor validation assertions")
    measure(args.output, args.family, args.table2_all, args.wavealign_costs, args.native_dir, args.samples, args.fig11_all, args.fig13_all)


if __name__ == "__main__":
    main()
