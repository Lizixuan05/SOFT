#!/usr/bin/env python3
"""Standalone plotting script for scalability benchmark results.

Reads scalability_results.json and generates publication-quality figures.
Uses median with IQR error bars for robustness against outliers.

Usage:
  python plot_scalability.py                           # default input/output
  python plot_scalability.py -i results.json -o fig.png
  python plot_scalability.py --pdf                     # output as PDF
"""

import argparse
import json
import os
import statistics
import sys


def load_results(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _median_iqr(times: list[float]):
    """Return (median, q25, q75) for robust central tendency + spread."""
    s = sorted(times)
    n = len(s)
    med = statistics.median(s)
    q25 = s[n // 4] if n >= 4 else s[0]
    q75 = s[3 * n // 4] if n >= 4 else s[-1]
    return med, q25, q75


def plot(data: dict, output: str, fmt: str = "png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configs = data["config"]["experiment_configs"]
    topo_data = data["topology_calculator"]
    planner_data = data["planner"]

    model_order = ["1B", "7B", "13B", "30B", "65B", "175B"]
    cmap = plt.cm.tab10.colors
    model_color = {m: cmap[i] for i, m in enumerate(model_order)}
    model_marker = {
        "1B": "o", "7B": "s", "13B": "^", "30B": "D", "65B": "v", "175B": "p",
    }

    model_cfgs: dict[str, list] = {}
    for c in configs:
        model_cfgs.setdefault(c["model"], []).append(c)

    # ---- Build per-model series ----
    topo_series: dict[str, dict] = {}
    plan_series: dict[str, dict] = {}

    for mname in model_order:
        if mname not in model_cfgs:
            continue
        cfgs = sorted(model_cfgs[mname], key=lambda c: c["gpu_count"])

        t_gpus, t_meds, t_lo, t_hi = [], [], [], []
        p_gpus, p_meds, p_lo, p_hi = [], [], [], []

        for c in cfgs:
            gc, pp = c["gpu_count"], c["pp"]

            topo_key = f"{gc}_pp{pp}"
            if topo_key in topo_data:
                t = topo_data[topo_key]
                med, q25, q75 = _median_iqr(t["times"])
                t_gpus.append(gc)
                t_meds.append(med)
                t_lo.append(med - q25)
                t_hi.append(q75 - med)

            plan_key = f"{mname}_{gc}_pp{pp}"
            if plan_key in planner_data and planner_data[plan_key] is not None:
                p = planner_data[plan_key]
                med, q25, q75 = _median_iqr(p["times"])
                p_gpus.append(gc)
                p_meds.append(med)
                p_lo.append(med - q25)
                p_hi.append(q75 - med)

        if t_gpus:
            topo_series[mname] = dict(
                gpus=t_gpus, meds=t_meds, lo=t_lo, hi=t_hi,
            )
        if p_gpus:
            plan_series[mname] = dict(
                gpus=p_gpus, meds=p_meds, lo=p_lo, hi=p_hi,
            )

    # ---- Figure ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))

    # -- Left: Topology calculator --
    for mname in model_order:
        s = topo_series.get(mname)
        if s is None:
            continue
        ax1.errorbar(
            s["gpus"], s["meds"], yerr=[s["lo"], s["hi"]],
            marker=model_marker.get(mname, "o"), capsize=5,
            linewidth=2.2, markersize=9,
            color=model_color[mname], label=mname,
        )
    ax1.set_xlabel("GPU Count", fontsize=20)
    ax1.set_ylabel("Time (ms)", fontsize=22)
    ax1.set_xscale("log", base=2)
    ax1.set_ylim(0, 4)
    ax1.set_yticks([0, 1, 2, 3, 4])
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(labelsize=18)

    # -- Right: Planner per-rank --
    for mname in model_order:
        s = plan_series.get(mname)
        if s is None:
            continue
        ax2.errorbar(
            s["gpus"], s["meds"], yerr=[s["lo"], s["hi"]],
            marker=model_marker.get(mname, "o"), capsize=5,
            linewidth=2.2, markersize=9,
            color=model_color[mname], label=mname,
        )
    ax2.set_xlabel("GPU Count", fontsize=20)
    ax2.set_ylabel("Per-rank Time (ms)", fontsize=22)
    ax2.set_xscale("log", base=2)
    ax2.set_ylim(0, 4)
    ax2.set_yticks([0, 1, 2, 3, 4])
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(labelsize=18)

    # -- Shared legend on top of both subplots --
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=len(model_order),
        fontsize=13, title="Model", title_fontsize=14,
        bbox_to_anchor=(0.5, 1.06),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    dpi = 150 if fmt == "png" else 300
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    print(f"Saved: {output}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot scalability benchmark results")
    parser.add_argument(
        "-i", "--input", default="scalability_results.json",
        help="Input JSON file (default: scalability_results.json)",
    )
    parser.add_argument(
        "-o", "--output", default=None,
        help="Output image file (default: scalability_plot.png or .pdf)",
    )
    parser.add_argument("--pdf", action="store_true", help="Output as PDF")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"[ERROR] Input file not found: {args.input}")
        sys.exit(1)

    fmt = "pdf" if args.pdf else "png"
    output = args.output or f"scalability_plot.{fmt}"

    data = load_results(args.input)
    plot(data, output, fmt)


if __name__ == "__main__":
    main()
