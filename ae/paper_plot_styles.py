#!/usr/bin/env python3
"""Paper-exact Matplotlib figure renderers for HPCA 2027 #3861 (WaveAlign).

All eight figure renderers (Fig. 2, 3, 5, 9, 11, 12, 13, 14) preserve the exact
figsize, axes geometry, broken-axis layout, colors, hatches, legend frames, and
typography of the paper plotting scripts while rendering directly from measured
CSV/JSON outputs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedFormatter, FixedLocator, FormatStrFormatter, FuncFormatter, NullFormatter, NullLocator


# ---------------------------------------------------------------------------
# Shared Palette & Typography Reset Helper
# ---------------------------------------------------------------------------
PALETTE_4 = {
    "Original": "#4E79A7",
    "Clustering": "#F28E2B",
    "Cluster": "#F28E2B",
    "K-means": "#59A14F",
    "WaveAlign": "#E15759",
}
HATCHES_4 = {
    "Original": "..",
    "Clustering": "\\\\",
    "Cluster": "\\\\",
    "K-means": "xx",
    "WaveAlign": "//",
}
OVERHEAD_GRAY = "#9E9E9E"


def _reset_rc() -> None:
    matplotlib.rcdefaults()
    matplotlib.use("Agg")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


# ---------------------------------------------------------------------------
# Figure 2: Maximum Compute-Proportional Speedup Gap G (1x2 line plot)
# ---------------------------------------------------------------------------
def plot_fig2_paper_style(points: list[dict], out_pdf: Path) -> None:
    _reset_rc()
    families = ["minference", "flexprefill", "xattention", "sparge"]
    labels_map = {
        "minference": "MInference",
        "flexprefill": "FlexPrefill",
        "xattention": "XAttention",
        "sparge": "SpargeAttn",
    }
    styles = {
        "minference": ("#59A14F", "o"),
        "flexprefill": ("#F28E2B", "s"),
        "xattention": ("#D1495B", "^"),
        "sparge": ("#4E79A7", "D"),
    }
    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.labelsize": 16,
            "xtick.labelsize": 16,
            "ytick.labelsize": 17,
        }
    )
    norm_pts = []
    for p in points:
        m = str(p["model"])
        m_key = "LTX-2.3" if m.upper().startswith("LTX") else "Wan2.1-14B"
        norm_pts.append(
            dict(
                model=m_key,
                family=str(p["family"]),
                logical_length=int(float(p["logical_length"])),
                gap=float(p["gap"]),
            )
        )

    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.1), sharey=True)
    low = min(p["gap"] for p in norm_pts)
    high = max(p["gap"] for p in norm_pts)
    pad = max(0.02, (high - low) * 0.12)
    for ax, model in zip(axes, ["LTX-2.3", "Wan2.1-14B"]):
        for family in families:
            rr = sorted(
                (r for r in norm_pts if r["model"] == model and r["family"] == family),
                key=lambda r: r["logical_length"],
            )
            color, marker = styles[family]
            ax.plot(
                [r["logical_length"] / 1000.0 for r in rr],
                [r["gap"] for r in rr],
                color=color,
                marker=marker,
                label=labels_map[family],
                linewidth=2.5,
                markersize=8,
            )
        ns = sorted({r["logical_length"] for r in norm_pts if r["model"] == model})
        ax.set_xticks([n / 1000.0 for n in ns], labels=[f"{n / 1000.0:.0f}" for n in ns])
        ax.set_xlabel("Seq Length (K)", fontsize=19)
        ax.set_ylim(low - pad, high + pad)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.grid(axis="y", color="#D8D8D8", linewidth=0.75, alpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.25, top=0.77, wspace=0.06)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.55, 0.95),
        ncol=4,
        frameon=True,
        fontsize=18,
        handlelength=1.7,
        handletextpad=0.6,
        columnspacing=0.9,
    )
    pos = axes[0].get_position()
    fig.text(
        0.035,
        pos.y0 + pos.height / 2.0,
        "Maximum gap $G$",
        ha="center",
        va="center",
        rotation="vertical",
        fontsize=18,
        fontweight="bold",
    )
    for ax, title in zip(axes, ["(a) LTX2.3", "(b) Wan2.1-T2V-14B"]):
        p = ax.get_position()
        fig.text(
            p.x0 + p.width / 2.0,
            pos.y0 - 0.32 * pos.height,
            title,
            ha="center",
            va="top",
            fontsize=19,
            fontweight="bold",
        )
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.05, dpi=260)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Broken-Logarithmic Roofline Analysis of Original Kernels
# ---------------------------------------------------------------------------
def plot_fig3_paper_style(points: list[dict], out_pdf: Path) -> None:
    _reset_rc()
    ink = "#172033"
    low_pos = [0.155, 0.20, 0.65, 0.68]
    dense_pos = [0.865, 0.20, 0.095, 0.68]
    x_segments = [[100.0, 4000.0], [250000.0, 500000.0]]
    y_limits = [120.0, 1200.0]
    y_ticks = [150, 300, 450, 600, 800, 1000]
    style_map = {
        "MInference": ("o", "#059669"),
        "FlexPrefill": ("s", "#eab308"),
        "XAttention": ("^", "#2563eb"),
        "SpargeAttn": ("D", "#dc2626"),
    }

    dense_pt = next(p for p in points if "circular" in p["name"].lower() or p["name"] == "Dense")
    xref = float(dense_pt["oi"])
    yref = float(dense_pt["tflops"])
    rand_pt = next(p for p in points if "random" in p["name"].lower())
    orig_by_method = {}
    for m_name in style_map:
        pt = next(
            p
            for p in points
            if p["name"].startswith(m_name) and ("WaveAlign" not in p["name"])
        )
        orig_by_method[m_name] = pt

    if not (x_segments[1][0] < xref < x_segments[1][1]):
        x_segments[1] = [xref * 0.7, xref * 1.4]

    plt.rcParams.update(
        {
            "font.size": 7.3,
            "axes.labelsize": 7.3,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
        }
    )
    fig = plt.figure(figsize=(3.6, 1.8))
    low = fig.add_axes(low_pos)
    dense = fig.add_axes(dense_pos)
    for panel, limits in zip([low, dense], x_segments):
        panel.set_xscale("log")
        panel.set_yscale("log")
        panel.set_xlim(limits)
        panel.set_ylim(y_limits)
        panel.spines[["top", "right"]].set_visible(False)
        panel.spines[["left", "bottom"]].set_linewidth(0.85)
        panel.tick_params(axis="both", which="major", length=3.1, width=0.8, pad=2)
        panel.tick_params(axis="both", which="minor", length=1.9, width=0.6)
        panel.yaxis.set_major_locator(FixedLocator(y_ticks))
        panel.yaxis.set_major_formatter(FixedFormatter([str(v) for v in y_ticks]))
        panel.yaxis.set_minor_formatter(NullFormatter())
        panel.xaxis.set_minor_formatter(NullFormatter())
        xx = np.geomspace(*limits, num=600)
        panel.plot(xx, np.minimum(3.35 * xx, 990.0), color=ink, lw=1.5, zorder=1)
        panel.axhline(yref, color="black", ls=(0, (4, 2.5)), lw=0.8, zorder=2)

    low.set_xticks([100, 150, 300, 700, 2000, 4000], ["100", "150", "300", "700", "2000", "4000"])
    dense.set_xticks([xref], [f"{xref / 1000.0:.1f}K"])
    dense.xaxis.set_minor_locator(NullLocator())
    dense.spines["left"].set_visible(False)
    dense.tick_params(axis="y", which="both", left=False, right=False, labelleft=False, labelright=False)

    ridge = 990.0 / 3.35
    low.axvline(ridge, color="#a7afbd", ls=":", lw=0.75, zorder=0)
    fraction = math.log(ridge / x_segments[0][0]) / math.log(x_segments[0][1] / x_segments[0][0])
    banner_width = (dense_pos[0] + dense_pos[2] - low_pos[0]) / low_pos[2]
    compute_center = (banner_width + fraction) / 2.0
    low.annotate(
        "H100 peak (990)",
        xy=(compute_center, 990.0),
        xycoords=low.get_yaxis_transform(),
        xytext=(0, 1),
        textcoords="offset points",
        fontsize=6.6,
        color=ink,
        ha="center",
        va="bottom",
    )
    low.add_patch(
        Rectangle((0, 1.018), fraction - 0.004, 0.1275, transform=low.transAxes, facecolor="#e85b63", clip_on=False)
    )
    low.add_patch(
        Rectangle(
            (fraction + 0.004, 1.018),
            banner_width - fraction - 0.004,
            0.1275,
            transform=low.transAxes,
            facecolor="#5b7fe5",
            clip_on=False,
        )
    )
    low.text(
        fraction / 2.0,
        1.0815,
        "Memory-\nbound",
        transform=low.transAxes,
        fontsize=5.1,
        color="white",
        weight="bold",
        ha="center",
        va="center",
        linespacing=0.9,
    )
    low.text(
        compute_center,
        1.0815,
        "Compute-bound",
        transform=low.transAxes,
        fontsize=6.9,
        color="white",
        weight="bold",
        ha="center",
        va="center",
    )
    low.set_xlabel("Operational intensity (FLOP/B)", labelpad=1.6)
    low.xaxis.set_label_coords(banner_width / 2.0, -0.17)
    fig.text(
        0.040,
        0.535,
        "Achieved Arithmetic\nRate (TFLOP/s)",
        fontsize=7.3,
        rotation=90,
        ha="center",
        va="center",
        multialignment="center",
    )
    for edge in [low_pos[0] + low_pos[2], dense_pos[0]]:
        fig.add_artist(
            Line2D(
                [edge - 0.007, edge + 0.007],
                [0.20 - 0.007, 0.20 + 0.007],
                transform=fig.transFigure,
                color=ink,
                lw=0.8,
                clip_on=False,
            )
        )

    linear_scale = 0.5
    before_size = 30.0
    reference_size = 37.5
    control_size = 100.0 * (linear_scale ** 2)
    handles = {}
    for method in ["SpargeAttn", "FlexPrefill", "MInference", "XAttention"]:
        r = orig_by_method[method]
        marker, color = style_map[method]
        handles[method] = low.scatter(
            float(r["oi"]),
            float(r["tflops"]),
            s=before_size,
            marker=marker,
            facecolors="none",
            edgecolors=color,
            linewidths=0.9 * linear_scale,
            zorder=4,
        )
    handles["Random"] = low.scatter(
        float(rand_pt["oi"]),
        float(rand_pt["tflops"]),
        s=control_size,
        marker="X",
        c="#6b7280",
        edgecolors=ink,
        linewidths=0.5 * linear_scale,
        zorder=4,
    )
    handles["Dense"] = dense.scatter(
        xref,
        yref,
        s=reference_size,
        marker="*",
        c="black",
        edgecolors="black",
        linewidths=0.6 * linear_scale,
        zorder=5,
    )
    order = ["Dense", "MInference", "FlexPrefill", "XAttention", "SpargeAttn", "Random"]
    legend = low.legend(
        [handles[m] for m in order],
        order,
        loc="lower left",
        ncol=2,
        fontsize=5.5,
        markerscale=1.1,
        framealpha=1.0,
        fancybox=False,
        edgecolor="#aeb7c5",
        borderpad=0.3,
        labelspacing=0.5,
        handletextpad=0.35,
        handlelength=1.6,
        columnspacing=0.65,
        borderaxespad=0.5,
    )
    legend.get_frame().set_linewidth(1.0)
    for h in legend.legend_handles:
        if hasattr(h, "get_linewidths"):
            h.set_linewidths(h.get_linewidths() / linear_scale)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, dpi=400)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Wave-Level K/V Cache Pressure & Within-Wave Row Imbalance
# ---------------------------------------------------------------------------
def plot_fig5_paper_style(wave_metrics_csv: Path, out_pdf: Path) -> None:
    _reset_rc()
    methods = ("xattention", "sparge", "minference", "flexprefill")
    names = ("XAttention", "SpargeAttn", "MInference", "FlexPrefill")
    step_labels = (3, 13, 22)
    slots = {s: i for i, s in enumerate(step_labels)}
    method_ids = {m: i for i, m in enumerate(methods)}

    count = 40 * 40 * 21
    data = np.full((4, 3, count, 2), np.nan, dtype=np.float64)
    with wave_metrics_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sl = int(row["step_label"])
            if sl not in slots:
                continue
            m_idx = method_ids[row["method"]]
            s_idx = slots[sl]
            coord = (int(row["layer"]) * 40 + int(row["head"])) * 21 + int(row["wave"])
            kv = (
                float(row["kv_ratio"])
                if "kv_ratio" in row
                else float(row["footprint_bytes"]) / (50.0 * 1024.0 ** 2)
            )
            nnz_r = (
                float(row["nnz_max_over_mean"])
                if "nnz_max_over_mean" in row
                else float(row["nnz_max"]) / float(row["nnz_mean"])
            )
            data[m_idx, s_idx, coord] = (kv, nnz_r)
    if not np.isfinite(data).all():
        raise RuntimeError(f"Incomplete wave census observations in {wave_metrics_csv}")

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9.5,
            "axes.labelweight": "bold",
            "xtick.labelsize": 7.1,
            "ytick.labelsize": 8,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.6))
    fig.subplots_adjust(left=0.092, right=0.994, bottom=0.27, top=0.83, wspace=0.20)
    colors = plt.get_cmap("tab10")(np.arange(3))

    for field, ax in enumerate(axes):
        arrays, positions, palette = [], [], []
        for m_idx in range(4):
            for s_idx in range(3):
                arrays.append(data[m_idx, s_idx, :, field])
                positions.append(m_idx + (s_idx - 1) * 0.26)
                palette.append(colors[s_idx])
        result = ax.boxplot(
            arrays,
            positions=positions,
            widths=0.21,
            patch_artist=True,
            manage_ticks=False,
            whis=1.5,
            boxprops=dict(linewidth=0.65, edgecolor="#333333"),
            medianprops=dict(color="#222222", linewidth=0.85),
            whiskerprops=dict(color="#444444", linewidth=0.65),
            capprops=dict(color="#444444", linewidth=0.65),
            flierprops=dict(
                marker=".",
                markersize=0.45,
                alpha=0.18,
                markerfacecolor="#666666",
                markeredgecolor="#666666",
                markeredgewidth=0,
                rasterized=True,
            ),
        )
        for box, color in zip(result["boxes"], palette):
            box.set_facecolor(color)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#666666")
            ax.spines[side].set_linewidth(0.7)
        ax.tick_params(axis="both", length=2.5, width=0.65, pad=2)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.65)
        ax.set_xticks(range(4), names)
        ax.set_xlim(-0.55, 3.55)
        if field == 0:
            ax.set_ylabel("KV footprint / L2", labelpad=2)
            ax.set_ylim(2.0, 3.6)
            ax.set_yticks([2.0, 2.5, 3.0, 3.5])
            caption = "(a) K/V cache pressure"
        else:
            ax.set_ylabel("NNZ max / mean", labelpad=3)
            ax.set_ylim(1.0, 2.5)
            ax.set_yticks([1.0, 1.5, 2.0, 2.5])
            caption = "(b) Within-wave row imbalance"
        lower, upper = ax.get_ylim()
        for m_idx, m_name in enumerate(methods):
            for s_idx, _sl in enumerate(step_labels):
                vals = data[m_idx, s_idx, :, field]
                actual_min, actual_max = float(vals.min()), float(vals.max())
                extreme = actual_min if field == 0 else actual_max
                annotate = (
                    actual_min < lower
                    if field == 0
                    else (actual_max > upper and m_name in ("xattention", "sparge"))
                )
                if not annotate:
                    continue
                label_text = f"{extreme:.2f}" if field == 0 else f"{extreme:.1f}"
                y = 0.055 if field == 0 else 0.945
                x = m_idx + (s_idx - 1) * 0.32
                ax.text(
                    x,
                    y,
                    label_text,
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="center",
                    color=colors[s_idx],
                    fontsize=5.6,
                    rotation=0,
                    clip_on=True,
                    zorder=10,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.25),
                )
        bounds = ax.get_position()
        fig.text(
            (bounds.x0 + bounds.x1) / 2.0,
            0.135,
            caption,
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    legend = fig.legend(
        handles=[
            Patch(facecolor=colors[i], edgecolor="#444444", linewidth=0.5, label=f"Step {sl}")
            for i, sl in enumerate(step_labels)
        ],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.995),
        ncols=3,
        fontsize=9.5,
        frameon=True,
        handlelength=1.6,
        handletextpad=0.5,
        columnspacing=1.5,
        borderpad=0.35,
    )
    legend.get_frame().set_edgecolor("#cccccc")
    legend.get_frame().set_linewidth(0.6)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 9: End-to-End Video Generation Latency (1x4 grouped bar plot)
# ---------------------------------------------------------------------------
def plot_fig9_paper_style(plot_slots: list[dict], out_pdf: Path) -> None:
    _reset_rc()
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 7.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8.2,
            "axes.linewidth": 0.75,
            "hatch.linewidth": 0.5,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
        }
    )

    background = [48.9640007019043, 50.541664123535156, 563.0374755859375, 155.114990234375]
    bounds = [
        [78.10662078857422, 78.30364990234375, 180.70028686523438, 133.47557067871094],
        [205.32276916503906, 78.30364990234375, 307.9164123535156, 133.47557067871094],
        [332.5389099121094, 78.30364990234375, 435.1325378417969, 133.47557067871094],
        [459.7550048828125, 78.30364990234375, 562.3486938476562, 133.47557067871094],
    ]
    bg_width = background[2] - background[0]
    bg_height = background[3] - background[1]
    native_bbox = [0, 0, 537.368408203125, 109.31199645996094]

    fig, axes = plt.subplots(1, 4, figsize=(native_bbox[2] / 72.0, native_bbox[3] / 72.0))
    fig.subplots_adjust(
        left=(bounds[0][0] - background[0]) / bg_width,
        right=(bounds[-1][2] - background[0]) / bg_width,
        bottom=(background[3] - bounds[0][3]) / bg_height,
        top=(background[3] - bounds[0][1]) / bg_height,
        wspace=(bounds[1][0] - bounds[0][2]) / (bounds[0][2] - bounds[0][0]),
    )

    panels = [
        ("wan21_xattention", "Wan2.1-T2V-14B (XAttn)", 16.5, [0, 5, 10, 15]),
        ("wan21_sparge", "Wan2.1-T2V-14B (Sparge)", 16.5, [0, 5, 10, 15]),
        ("ltx_xattention", "LTX2.3 (XAttn)", 7.8, [0, 2.5, 5, 7.5]),
        ("ltx_sparge", "LTX2.3 (Sparge)", 4.65, [0, 1.5, 3, 4.5]),
    ]
    series_labels = ["Original", "Clustering", "K-means", "WaveAlign"]
    width = 0.17
    offsets = (np.arange(4) - 1.5) * width

    step_set = {
        int(s["executed_steps"])
        for s in plot_slots
        if s.get("plotted_time_s") is not None and s.get("executed_steps") is not None
    }
    quick_steps = next(iter(step_set)) if (len(step_set) == 1 and next(iter(step_set)) < 40) else None
    scale_div = 1.0 if quick_steps is not None else 1000.0

    for ax, (pkey, title, default_ylim, default_yticks) in zip(axes, panels):
        sub = [s for s in plot_slots if s["panel_key"] == pkey]
        all_frames = list(dict.fromkeys(int(s["frames"]) for s in sub))
        if quick_steps is not None:
            active_frames = [
                fr for fr in all_frames
                if any(s["plotted_time_s"] is not None for s in sub if int(s["frames"]) == fr)
            ]
            frames_ordered = active_frames if active_frames else all_frames
        else:
            frames_ordered = all_frames
        seq_by_frame = {int(s["frames"]): int(s["seq_len"]) for s in sub}
        lookup = {(int(s["frames"]), s["label"]): s["plotted_time_s"] for s in sub}

        measured = [float(v) / scale_div for v in lookup.values() if v is not None]
        if quick_steps is not None:
            max_v = max(measured) if measured else 100.0
            raw_step = max_v / 3.0
            mag = 10.0 ** math.floor(math.log10(max(raw_step, 1.0)))
            nice_steps = [1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0]
            spacing = min((ns * mag for ns in nice_steps if ns * mag >= raw_step), default=10.0 * mag)
            top_tick = math.ceil(max_v / spacing) * spacing
            limit = max(top_tick * 1.08, max_v * 1.12)
            yticks = [v for v in np.arange(0, top_tick + spacing * 0.5, spacing)]
        else:
            limit = default_ylim
            yticks = list(default_yticks)
            if measured and max(measured) >= limit:
                spacing = yticks[1] - yticks[0]
                top_tick = math.ceil(max(measured) / spacing) * spacing
                limit = top_tick * 1.10
                yticks = list(np.arange(0, top_tick + spacing / 2.0, spacing))

        n_groups = len(frames_ordered)
        ax.set_xlim(-0.574, max(n_groups - 1, 0) + 0.574)
        ax.set_ylim(0, limit)
        ax.set_yticks(yticks)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        xlabels = [str(math.floor(seq_by_frame[fr] / 1000.0 + 0.5)) for fr in frames_ordered]
        ax.set_xticks(np.arange(n_groups), xlabels)
        ax.set_title(title, pad=3)
        ax.set_xlabel("Sequence length (K)", labelpad=1.60)
        ax.grid(axis="y", color="#d9d9d9", linewidth=0.55, alpha=0.85)
        ax.set_axisbelow(True)
        ax.tick_params(width=0.8, length=3, pad=1.4)
        for spine in ax.spines.values():
            spine.set_color("#8f8f8f")
            spine.set_linewidth(0.75)

        bar_width = min(width, 0.14 if n_groups <= 2 else width)
        bar_offsets = (np.arange(4) - 1.5) * bar_width
        for j, fr in enumerate(frames_ordered):
            empty_offsets = []
            for offset, label in zip(bar_offsets, series_labels):
                val = lookup.get((fr, label))
                if val is None:
                    empty_offsets.append(float(offset))
                else:
                    ax.bar(
                        j + offset,
                        float(val) / scale_div,
                        bar_width,
                        color=PALETTE_4[label],
                        edgecolor="black",
                        linewidth=0.45,
                        hatch=HATCHES_4[label],
                        zorder=3,
                    )
            if empty_offsets:
                ax.text(
                    j + float(np.mean(empty_offsets)),
                    limit * 0.015,
                    "N/A",
                    rotation=90,
                    ha="center",
                    va="bottom",
                    fontsize=min(5.5, 2.8 * len(empty_offsets)),
                    color="#777777",
                )

    ylabel_txt = f"{quick_steps}-Step Time (s)" if quick_steps is not None else r"E2E Time ($10^3$ s)"
    fig.text(
        (57.4270629883 - background[0]) / bg_width,
        (background[3] - 95.8740406036) / bg_height,
        ylabel_txt,
        rotation=90,
        rotation_mode="anchor",
        ha="center",
        va="baseline",
        fontsize=9.2,
    )
    handles = [
        Patch(
            facecolor=PALETTE_4[label],
            edgecolor="black",
            linewidth=0.45,
            hatch=HATCHES_4[label],
            label=label,
        )
        for label in series_labels
    ]
    lg = fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(
            (317.329589844 - background[0]) / bg_width,
            (background[3] - 51.230445862) / bg_height,
        ),
        ncol=4,
        frameon=True,
        edgecolor="#888888",
        framealpha=1.0,
        handlelength=1.45,
        handletextpad=0.42,
        columnspacing=0.65,
        borderpad=0.30,
        borderaxespad=0,
    )
    lg.get_frame().set_linewidth(0.55)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    tmp_pdf = out_pdf.with_suffix(".rendering.pdf")
    fig.savefig(tmp_pdf, dpi=450, facecolor="white")
    tmp_pdf.replace(out_pdf)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 11: H100 Sparse-Attention Operator Latency + Reorder Overhead (1x4)
# ---------------------------------------------------------------------------
def plot_fig11_paper_style(rows: list[dict], out_pdf: Path) -> None:
    _reset_rc()
    families = ["minference", "flexprefill", "xattention", "sparge"]
    titles = ["MInference (H100)", "FlexPrefill (H100)", "XAttention (H100)", "SpargeAttn (H100)"]
    modes = ["original", "clustering", "kmeans", "svd"]
    labels = ["Original", "Cluster", "K-means", "WaveAlign"]
    colors = ["#4E79A7", "#F28E2B", "#59A14F", "#E15759"]
    hatches = ["..", "\\\\", "xx", "//"]
    frames_list = [161, 241, 321, 401, 481]
    lengths_k = [148, 220, 292, 364, 436]

    data = {}
    for r in rows:
        fam = r["family"]
        mode = r["mode"]
        if "frames" in r and r["frames"] != "":
            fr = int(r["frames"])
        else:
            fr = frames_list[lengths_k.index(int(r["label_k"]))]
        k_ms = float(r.get("native_kernel_ms", r.get("kernel_ms")))
        o_ms = float(r.get("native_overhead_ms", r.get("reorder_ms", 0.0)))
        data[(fam, fr, mode)] = (k_ms / 1000.0, o_ms / 1000.0)
    assert len(data) == 80, f"Expected 80 Fig. 11 cells, got {len(data)}"

    W, H = 869.2332153320312, 171.5
    top_rects = [
        [41.60763168334961, 47.85601806640625, 223.5201873779297, 134.82818603515625],
        [254.4453125, 47.85601806640625, 436.35784912109375, 134.82818603515625],
        [467.2829895019531, 47.85601806640625, 649.195556640625, 134.82818603515625],
        [680.1206665039062, 47.85601806640625, 862.033203125, 134.82818603515625],
    ]

    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 13,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "hatch.linewidth": 0.85,
        }
    )
    fig, axes = plt.subplots(1, 4, figsize=(W / 72.0, H / 72.0), layout=None)
    for ax, (x0, y0, x1, y1) in zip(axes, top_rects):
        ax.set_position([x0 / W, 1.0 - y1 / H, (x1 - x0) / W, (y1 - y0) / H])

    for ax, family, title in zip(axes, families, titles):
        maximum = 0.0
        for j, fr in enumerate(frames_list):
            for i, mode in enumerate(modes):
                kernel_s, overhead_s = data[(family, fr, mode)]
                maximum = max(maximum, kernel_s + overhead_s)
                x = j + [-0.27, -0.09, 0.09, 0.27][i]
                ax.bar(
                    x,
                    kernel_s,
                    0.18,
                    color=colors[i],
                    hatch=hatches[i],
                    edgecolor="black",
                    linewidth=0.7,
                    zorder=3,
                )
                if overhead_s > 0.0:
                    ax.bar(
                        x,
                        overhead_s,
                        0.18,
                        bottom=kernel_s,
                        color=OVERHEAD_GRAY,
                        hatch=None,
                        edgecolor="black",
                        linewidth=0.7,
                        zorder=4,
                    )
        ax.set_xlim(-0.52, 4.52)
        ax.set_xticks(np.arange(5), ["148", "220", "292", "364", "436"])
        ax.set_xlabel("Sequence length(K)", labelpad=3)
        ax.set_title(title, pad=4)
        limit = math.ceil(maximum * 1.04)
        ax.set_ylim(0, limit)
        ax.set_yticks([0, limit / 2.0, limit])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.tick_params(axis="both", pad=2)
        ax.grid(axis="y", color="#E6E6E6", linestyle="-", linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)

    fig.text(
        12.8 / W,
        1.0 - ((top_rects[0][1] + top_rects[0][3]) / 2.0) / H,
        "Attention latency (s)",
        rotation=90,
        ha="center",
        va="center",
        fontsize=13,
    )
    handles = [
        Patch(facecolor=c, edgecolor="black", linewidth=0.7, hatch=h, label=l)
        for c, h, l in zip(colors, hatches, labels)
    ]
    handles.append(
        Patch(facecolor=OVERHEAD_GRAY, edgecolor="black", linewidth=0.7, hatch=None, label="Reorder overhead")
    )
    legend = fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.0 - 0.8 / H),
        ncol=5,
        frameon=True,
        fancybox=True,
        framealpha=1.0,
        edgecolor="#8A8A8A",
        borderpad=0.3,
        handlelength=1.7,
        handletextpad=0.55,
        columnspacing=1.4,
    )
    legend.get_frame().set_linewidth(0.6)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, dpi=300, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 12: L2 Hit Ratio & Normalized HBM Read (1x2 grouped bar plot)
# ---------------------------------------------------------------------------
def plot_fig12_paper_style(summary: dict, out_pdf: Path) -> None:
    _reset_rc()
    fams = ["xattention", "sparge", "minference", "flexprefill"]
    labels = ["XAttn", "Sparge", "MInf", "Flex"]
    x = np.arange(len(fams), dtype=float)
    width = 0.34
    before_color = "#4E79A7"
    after_color = "#E15759"
    before_hatch = "\\\\"
    after_hatch = "//"

    before_l2 = [float(summary[f]["original_l2_hit_pct"]) for f in fams]
    after_l2 = [float(summary[f]["wavealign_l2_hit_pct"]) for f in fams]
    before_hbm = [1.0 for _ in fams]
    after_hbm = [float(summary[f]["norm_hbm_read"]) for f in fams]

    plt.rcParams.update(
        {
            "font.size": 17,
            "axes.labelsize": 19,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 17,
            "hatch.linewidth": 1.1,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.35))
    axes[0].bar(
        x - width / 2.0,
        before_l2,
        width,
        color=before_color,
        edgecolor="black",
        linewidth=0.9,
        hatch=before_hatch,
        zorder=3,
    )
    axes[0].bar(
        x + width / 2.0,
        after_l2,
        width,
        color=after_color,
        edgecolor="black",
        linewidth=0.9,
        hatch=after_hatch,
        zorder=3,
    )
    axes[0].set_ylabel("L2 hit ratio (%)", fontsize=19, fontweight="normal")
    axes[0].set_ylim(0.0, 100.0)
    axes[0].set_yticks((0.0, 50.0, 100.0))

    axes[1].bar(
        x - width / 2.0,
        before_hbm,
        width,
        color=before_color,
        edgecolor="black",
        linewidth=0.9,
        hatch=before_hatch,
        zorder=3,
    )
    axes[1].bar(
        x + width / 2.0,
        after_hbm,
        width,
        color=after_color,
        edgecolor="black",
        linewidth=0.9,
        hatch=after_hatch,
        zorder=3,
    )
    axes[1].set_ylabel("Norm. HBM read", fontsize=19, fontweight="normal")
    axes[1].set_ylim(0.0, 1.08)
    axes[1].set_yticks((0.0, 0.5, 1.0))

    for axis, panel_label, ylabel_y in zip(
        axes, ("(a) L2 hit ratio", "(b) HBM read"), (0.42, 0.38)
    ):
        axis.yaxis.label.set_y(ylabel_y)
        axis.set_xticks(x, labels)
        axis.tick_params(axis="both", width=1.0)
        axis.grid(axis="y", color="#D8D8D8", linestyle="--", linewidth=0.75, alpha=0.9, zorder=0)
        axis.set_axisbelow(True)
        axis.text(
            0.5,
            -0.25,
            panel_label,
            transform=axis.transAxes,
            ha="center",
            va="top",
            fontsize=17,
            fontweight="bold",
        )
        for spine in axis.spines.values():
            spine.set_linewidth(1.0)
            spine.set_color("black")

    legend_handles = [
        Patch(facecolor=before_color, edgecolor="black", hatch=before_hatch, label="Original"),
        Patch(facecolor=after_color, edgecolor="black", hatch=after_hatch, label="WaveAlign"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=2,
        frameon=True,
        fancybox=False,
        edgecolor="black",
        framealpha=1.0,
        handlelength=1.4,
        handletextpad=0.45,
        columnspacing=0.9,
    )
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.23, top=0.74, wspace=0.32)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 13: Two-Stage Reorder Ablation Study (1x3 grouped bar plot)
# ---------------------------------------------------------------------------
def plot_fig13_paper_style(rows: list[dict], out_pdf: Path) -> None:
    _reset_rc()
    fams = ["xattention", "sparge", "minference", "flexprefill"]
    labels = ["XAttn", "Sparge", "MInf", "Flex"]
    stages = [
        ("original", "Original", "#4E79A7", "\\\\\\"),
        ("stage1_only", "O + S1", "#F28E2B", "xxx"),
        ("clustering", "O + C", "#76B7B2", None),
        ("kmeans", "O + K", "#B07AA1", None),
        ("stage2_only", "O + S2", "#59A14F", "..."),
        ("svd", "O + S1 + S2", "#E15759", "///"),
    ]
    bank = {}
    for r in rows:
        m = "svd" if r["mode"] == "wavealign" else r["mode"]
        bank[(r["family"], m)] = dict(
            norm_k=float(r.get("norm_kernel_event", r.get("normalized_time"))),
            norm_o=float(r.get("norm_overhead_event", r.get("normalized_overhead", 0.0))),
            l2=float(r.get("l2_hit_pct", r.get("L2_request_hit_pct"))),
            hbm=float(r.get("norm_hbm_read", r.get("normalized_HBM_read"))),
        )

    plt.rcParams.update(
        {
            "font.size": 5.7,
            "font.weight": "normal",
            "axes.labelsize": 7.7,
            "axes.labelweight": "normal",
            "xtick.labelsize": 6.9,
            "ytick.labelsize": 6.7,
            "legend.fontsize": 7.3,
            "axes.linewidth": 1.0,
            "xtick.major.width": 1.0,
            "ytick.major.width": 1.0,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "hatch.linewidth": 0.9,
        }
    )
    time_mat = np.array([[bank[(f, m)]["norm_k"] for f in fams] for m, *_ in stages], dtype=np.float64)
    ovh_mat = np.array([[bank[(f, m)]["norm_o"] for f in fams] for m, *_ in stages], dtype=np.float64)
    l2_mat = np.array([[bank[(f, m)]["l2"] for f in fams] for m, *_ in stages], dtype=np.float64)
    hbm_mat = np.array([[bank[(f, m)]["hbm"] for f in fams] for m, *_ in stages], dtype=np.float64)

    max_tot = float(np.max(time_mat + ovh_mat))
    time_limit = max(1.14, math.ceil(max_tot * 1.06 * 100.0) / 100.0)

    fig, axes = plt.subplots(1, 3, figsize=(7.25, 1.55))
    x = np.arange(len(fams), dtype=float) * 1.08
    width = 0.205 * 4.0 / 6.0
    offsets = (np.arange(len(stages), dtype=float) - (len(stages) - 1.0) / 2.0) * width

    panel_specs = [
        (axes[0], time_mat, "Norm. attention time", "(a) Attention time", (0.0, time_limit), [0.0, 0.5, 1.0], True),
        (axes[1], l2_mat, "L2 hit ratio (%)", "(b) L2 hit ratio", (0.0, 100.0), [0.0, 50.0, 100.0], False),
        (axes[2], hbm_mat, "Norm. HBM read", "(c) HBM read", (0.0, 1.14), [0.0, 0.5, 1.0], False),
    ]
    for ax, mat, ylabel, plabel, ylim, yticks, is_time in panel_specs:
        for i, (m, _disp, color, hatch) in enumerate(stages):
            ax.bar(
                x + offsets[i],
                mat[i],
                width,
                color=color,
                edgecolor="#111111",
                linewidth=0.9,
                hatch=hatch,
                zorder=3,
            )
            if is_time and m != "original":
                ax.bar(
                    x + offsets[i],
                    ovh_mat[i],
                    width,
                    bottom=mat[i],
                    color=OVERHEAD_GRAY,
                    edgecolor="#111111",
                    linewidth=0.9,
                    hatch=None,
                    zorder=4,
                )
        ax.set_xticks(x, labels)
        ax.set_ylabel(ylabel, labelpad=4)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_xlim(x[0] - 0.55, x[-1] + 0.55)
        ax.grid(axis="y", color="#D7D7D7", linestyle="--", linewidth=0.7, alpha=0.85)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", pad=2)
        ax.text(
            0.5,
            -0.22,
            plabel,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.7,
            fontweight="bold",
        )

    axes[1].yaxis.set_label_coords(-0.19, 0.5)
    axes[2].yaxis.set_label_coords(-0.19, 0.5)

    legend_handles = [
        Patch(facecolor=color, edgecolor="#111111", linewidth=0.9, hatch=hatch, label=disp)
        for _m, disp, color, hatch in stages
    ]
    legend_handles.append(
        Patch(facecolor=OVERHEAD_GRAY, edgecolor="#111111", linewidth=0.9, hatch=None, label="Overhead")
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=7,
        frameon=True,
        fancybox=False,
        edgecolor="#111111",
        framealpha=1.0,
        borderpad=0.25,
        handlelength=1.55,
        handletextpad=0.4,
        columnspacing=0.55,
    )
    fig.subplots_adjust(left=0.07, right=0.995, top=0.80, bottom=0.20, wspace=0.28)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 14: Adaptive Skip Across Length, Density, and Similarity (1x3)
# ---------------------------------------------------------------------------
def plot_fig14_paper_style(rows: list[dict], out_pdf: Path) -> None:
    _reset_rc()
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.titlesize": 12,
            "axes.labelsize": 14,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 11,
        }
    )
    colors = {"original": "#4E79A7", "wave": "#E15759", "overhead": OVERHEAD_GRAY}
    handles = [
        Patch(facecolor=colors["original"], edgecolor="black", lw=0.8, hatch="..", label="Original"),
        Patch(facecolor=colors["wave"], edgecolor="black", lw=0.8, hatch="//", label="WaveAlign"),
        Patch(facecolor=colors["overhead"], edgecolor="black", lw=0.4, hatch="--", label="Reorder overhead"),
    ]
    titles = ["Density \u2248 39%", "Sequence length = 364K", "Sequence length = 364K"]
    xlabels = ["Sequence length (K)", "Retained density (%)", "Similarity (wave KV reuse)"]
    panel_keys = ["sequence_length", "density", ["similarity", "similarity_joint"]]

    def _extract_group(idx: int) -> list[dict]:
        pk = panel_keys[idx]
        valid = {pk} if isinstance(pk, str) else set(pk)
        sub = [r for r in rows if r["panel"] in valid]
        out = []
        for r in sub:
            is_skip = str(r.get("online_skip", r.get("skip", "False"))).lower() == "true"
            if "online_kernel_ms" in r and "original_ms" in r:
                orig_ms = float(r["original_ms"])
                core = float(r["online_kernel_ms"]) / orig_ms
                ovh = float(r["online_overhead_ms"]) / orig_ms
                sp = orig_ms / float(r["online_total_ms"])
                length_v = float(r["seqlen"])
                dens_v = float(r["density"])
                sw_v = float(r["Sw"])
            else:
                core = float(r["display_normalized_core"])
                ovh = float(r["display_normalized_overhead"])
                sp = float(r.get("speedup", 1.0 / (core + ovh)))
                length_v = float(r["length"])
                dens_v = float(r["aggregate_density"])
                sw_v = float(r["wave_KV_reuse"])
            out.append(
                dict(
                    id=r.get("id", ""),
                    skip=is_skip,
                    core=core,
                    ovh=ovh,
                    speedup=sp,
                    length=length_v,
                    density=dens_v,
                    sw=sw_v,
                )
            )
        if idx == 0:
            out.sort(key=lambda d: d["length"])
        elif idx == 1:
            out.sort(key=lambda d: d["density"])
        else:
            out.sort(key=lambda d: d["sw"])
        return out

    groups = [_extract_group(i) for i in range(3)]
    limit = max(1.22, max(d["core"] + d["ovh"] for g in groups for d in g) * 1.1 + 0.06)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    width = 0.28
    for idx, (ax, group) in enumerate(zip(axes, groups)):
        x = np.arange(len(group))
        core = np.array([d["core"] for d in group], dtype=np.float64)
        ovh = np.array([d["ovh"] for d in group], dtype=np.float64)
        ax.bar(
            x - width / 2.0,
            np.ones(len(group)),
            width,
            color=colors["original"],
            edgecolor="black",
            lw=0.8,
            hatch="..",
            zorder=3,
        )
        ax.bar(
            x + width / 2.0,
            core,
            width,
            color=colors["wave"],
            edgecolor="black",
            lw=0.8,
            hatch="//",
            zorder=3,
        )
        has_ovh = ovh > 1e-4
        if np.any(has_ovh):
            ax.bar(
                x[has_ovh] + width / 2.0,
                ovh[has_ovh],
                width,
                bottom=core[has_ovh],
                color=colors["overhead"],
                edgecolor="black",
                lw=0.4,
                hatch="--",
                zorder=4,
            )
        ticks = [
            f"{d['length'] / 1000.0:.0f}"
            if idx == 0
            else f"{100.0 * d['density']:.1f}"
            if idx == 1
            else f"{d['sw']:.2f}"
            for d in group
        ]
        ax.set_xticks(x, ticks)
        ax.tick_params(axis="x", labelsize=11 if idx == 2 else 13)
        ax.set_ylim(0, limit)
        ax.set_xlim(-0.55, len(group) - 0.35)
        ax.set_yticks(np.arange(0, limit + 0.01, 0.5))
        ax.grid(axis="y", color="#D9D9D9", lw=0.55, zorder=0)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color("#8f8f8f")
            spine.set_linewidth(0.75)
        for pos_i, d in enumerate(group):
            is_anchor = pos_i == len(group) - 1
            lbl = "Skip" if d["skip"] else (f"{d['speedup']:.3f}\u00d7" if is_anchor else f"{d['speedup']:.2f}\u00d7")
            top_y = max(1.0, d["core"] + d["ovh"])
            ax.text(
                pos_i,
                top_y + 0.025 * limit,
                lbl,
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                color=colors["wave"] if d["skip"] else "#222222",
            )
        ax.set_xlabel(xlabels[idx], labelpad=1)
        ax.set_title(titles[idx], pad=4, fontweight="bold")

    axes[0].set_ylabel("Normalized latency")
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.995),
        ncol=3,
        frameon=True,
        edgecolor="#888888",
        framealpha=1.0,
    )
    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.20, top=0.745, wspace=0.14)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, dpi=320, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI: Re-render live figures from evidence directory on CPU
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence-dir", type=Path, required=True, help="Directory containing live CSV/JSON evidence")
    ap.add_argument("--fig5-wave-csv", type=Path, default=None, help="Path to WAVE_METRICS.csv for Fig. 5")
    ap.add_argument(
        "--targets",
        nargs="+",
        default=["fig2", "fig3", "fig5", "fig11", "fig12", "fig13", "fig14"],
        choices=["fig2", "fig3", "fig5", "fig9", "fig11", "fig12", "fig13", "fig14"],
    )
    args = ap.parse_args()
    ev = args.evidence_dir.resolve()

    for t in args.targets:
        if t == "fig2":
            rows = list(csv.DictReader((ev / "fig2_live.csv").open()))
            plot_fig2_paper_style(rows, ev / "fig2_live.pdf")
        elif t == "fig3":
            obj = json.loads((ev / "fig3_roofline_live.json").read_text())
            plot_fig3_paper_style(obj["roofline_points"], ev / "fig3_live.pdf")
        elif t == "fig5":
            wcsv = args.fig5_wave_csv or (ev / "WAVE_METRICS.csv")
            if not wcsv.is_file():
                raise FileNotFoundError(f"Provide --fig5-wave-csv (missing {wcsv})")
            plot_fig5_paper_style(wcsv, ev / "fig5_live.pdf")
        elif t == "fig9":
            rows = list(csv.DictReader((ev / "fig9_live.csv").open()))
            panel_specs = [
                ("wan21", "XAttn", "wan21_xattention", [(161, 147600), (241, 219600), (321, 291600), (401, 363600), (481, 435600)]),
                ("wan21", "Sparge", "wan21_sparge", [(161, 147600), (241, 219600), (321, 291600), (401, 363600), (481, 435600)]),
                ("ltx", "XAttn", "ltx_xattention", [(601, 173280), (801, 230280), (1001, 287280), (1201, 344280), (1401, 401280)]),
                ("ltx", "Sparge", "ltx_sparge", [(601, 173280), (801, 230280), (1001, 287280), (1201, 344280), (1401, 401280)]),
            ]
            by_key = {
                (
                    "ltx" if r["model"].lower().startswith("ltx") else "wan21",
                    r["sparse_method"],
                    int(r["frames"]),
                    r["method"],
                ): (float(r["measured_time_s"]), int(r.get("executed_steps", 40)))
                for r in rows
            }
            slots = []
            for m_tag, f_lbl, pkey, lvls in panel_specs:
                for fr, sl in lvls:
                    for lbl in ("Original", "Clustering", "K-means", "WaveAlign"):
                        hit = by_key.get((m_tag, f_lbl, fr, lbl))
                        slots.append(
                            dict(
                                panel_key=pkey,
                                frames=fr,
                                seq_len=sl,
                                label=lbl,
                                executed_steps=hit[1] if hit is not None else None,
                                plotted_time_s=hit[0] if hit is not None else None,
                            )
                        )
            plot_fig9_paper_style(slots, ev / "fig9_live.pdf")
        elif t == "fig11":
            rows = list(csv.DictReader((ev / "fig11_live.csv").open()))
            plot_fig11_paper_style(rows, ev / "fig11_live.pdf")
        elif t == "fig12":
            summary = json.loads((ev / "fig12_live.json").read_text())
            plot_fig12_paper_style(summary, ev / "fig12_live.pdf")
        elif t == "fig13":
            rows = list(csv.DictReader((ev / "fig13_live.csv").open()))
            plot_fig13_paper_style(rows, ev / "fig13_live.pdf")
        elif t == "fig14":
            rows = list(csv.DictReader((ev / "fig14_live.csv").open()))
            plot_fig14_paper_style(rows, ev / "fig14_live.pdf")
        print(f"[RENDERED] {ev / f'{t}_live.pdf'}")


if __name__ == "__main__":
    main()
