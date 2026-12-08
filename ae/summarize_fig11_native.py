"""Validate and summarize all 80 native Fig. 11 H100 latency and overhead bars."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

FRAMES = (161, 241, 321, 401, 481)
FAMILIES = ("minference", "flexprefill", "xattention", "sparge")
MODES = ("original", "clustering", "kmeans", "svd")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    base = args.captures

    output = []
    missing = []
    for frames in FRAMES:
        for family in FAMILIES:
            path = base / "all-orders" / f"F{frames}-{family}.json"
            if not path.is_file():
                missing.append(path.name)
                continue
            result = json.loads(path.read_text())
            cap = base / f"F{frames}/step16_layer24_positive"
            meta = json.loads((cap / "metadata.json").read_text())
            assert result["frames"] == frames and result["family"] == family
            assert result["logical_length"] == meta["logical_length"]
            assert result["all_40_heads_bitwise"] and (
                family != "xattention" or result["generation_probe_verified"]
            )
            assert set(result["kernel_ms"]) == set(result["total_ms"]) == set(MODES)
            orig_kernel = float(result["kernel_ms"]["original"])

            for mode in MODES:
                samples = result["kernel_event_samples_ms"][mode]
                assert len(samples) == 3 and median(samples) == result["kernel_ms"][mode]
                costs = result["component_samples_ms"].get(mode, [])
                assert len(costs) == (0 if mode == "original" else 3)
                overhead = float(median(sum(v.values()) for v in costs)) if costs else 0.0
                kernel_ms = float(median(samples))
                total_ms = kernel_ms + overhead
                assert abs(total_ms - float(result["total_ms"][mode])) < 1e-7
                output.append(
                    dict(
                        frames=frames,
                        tokens=int(result["logical_length"]),
                        family=family,
                        mode=mode,
                        kernel_ms=kernel_ms,
                        reorder_ms=overhead,
                        total_ms=total_ms,
                        normalized_kernel=kernel_ms / orig_kernel,
                        normalized_overhead=overhead / orig_kernel,
                        normalized_total=total_ms / orig_kernel,
                        kernel_speedup=orig_kernel / kernel_ms,
                        net_speedup=orig_kernel / total_ms,
                    )
                )

    if missing and not args.partial:
        raise SystemExit("Missing " + ", ".join(missing))
    if not output:
        raise SystemExit("No validated Fig. 11 results found")

    dest = base / "all-orders" / ("fig11_partial.csv" if missing else "fig11_live.csv")
    with NamedTemporaryFile("w", dir=dest.parent, newline="", delete=False) as temp:
        writer = csv.DictWriter(temp, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    Path(temp.name).replace(dest)
    print(f"{len(output)}/80 validated: {dest}")
    for row in output:
        if row["mode"] == "svd":
            print(
                row["frames"],
                row["family"],
                f"kernel={row['kernel_ms']:.3f}ms",
                f"overhead={row['reorder_ms']:.3f}ms",
                f"net_speedup={row['net_speedup']:.4f}x",
            )
    if missing:
        print("Missing", missing)


if __name__ == "__main__":
    main()
