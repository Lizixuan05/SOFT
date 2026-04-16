#!/usr/bin/env python3
"""Generate publication-ready failure-free overhead figures and tables.

Reads the unified CSV produced by parse_overhead_logs.py, computes
steady-state statistics (mean, std, 95% CI), and outputs:
  1. Main figure:  overhead-% bar chart across metrics
  2. Supplement:   absolute step time & throughput comparison
  3. Table (stdout): detailed numbers in LaTeX-ready format

Usage:
    python plot_failure_free_overhead.py \
        --iter-csv results/overhead_iterations.csv \
        --mem-csv  results/overhead_memory.csv   \   # optional
        --warmup 50 \
        --max-iter 500 \
        -o figures/
"""

import argparse
import os
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

try:
    import pandas as pd
except ImportError:
    sys.exit('pandas is required: pip install pandas')

# ── Plot style ────────────────────────────────────────────────────────────

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 13,
    'axes.labelsize': 15,
    'axes.titlesize': 17,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.15,
})

COLORS = {
    'baseline': '#4A90D9',
    'soft':     '#D94A4A',
}
LABELS = {
    'baseline': 'Megatron-LM (Baseline)',
    'soft':     'SOFT (Manager+Agent+Trainer)',
}


def ci95(data):
    """Return (mean, lower_err, upper_err) for 95% CI using t-distribution."""
    n = len(data)
    mean = np.mean(data)
    if n < 2:
        return mean, 0.0, 0.0
    from scipy import stats
    se = stats.sem(data)
    h = se * stats.t.ppf(0.975, n - 1)
    return mean, h, h


def compute_stats(df, warmup, max_iter):
    """Compute per-(variant, model) steady-state statistics."""
    mask = (df['iter'] > warmup)
    if max_iter is not None:
        mask = mask & (df['iter'] <= max_iter)
    ss = df[mask].copy()

    stats_rows = []
    for (variant, model), grp in ss.groupby(['variant', 'model']):
        iter_ms = grp['iter_ms'].values
        tflops = grp['tflops'].dropna().values

        mean_ms, ci_ms_lo, ci_ms_hi = ci95(iter_ms)
        mean_tflops, ci_tf_lo, ci_tf_hi = ci95(tflops) if len(tflops) else (0, 0, 0)

        stats_rows.append({
            'variant': variant,
            'model': model,
            'n_iters': len(iter_ms),
            'mean_iter_ms': mean_ms,
            'std_iter_ms': np.std(iter_ms, ddof=1) if len(iter_ms) > 1 else 0,
            'ci95_iter_ms': ci_ms_lo,
            'mean_tflops': mean_tflops,
            'std_tflops': np.std(tflops, ddof=1) if len(tflops) > 1 else 0,
            'ci95_tflops': ci_tf_lo,
        })

    return pd.DataFrame(stats_rows)


def compute_mem_stats(mem_df, warmup, max_iter):
    """Compute per-(variant, model) memory statistics from per-rank data."""
    if mem_df is None or mem_df.empty:
        return None
    mask = (mem_df['iter'] > warmup)
    if max_iter is not None:
        mask = mask & (mem_df['iter'] <= max_iter)
    ss = mem_df[mask].copy()

    stats_rows = []
    for (variant, model), grp in ss.groupby(['variant', 'model']):
        peak = grp.groupby('iter')['max_allocated_mb'].max().values
        mean_peak, ci_lo, ci_hi = ci95(peak)
        stats_rows.append({
            'variant': variant,
            'model': model,
            'mean_peak_mem_mb': mean_peak,
            'std_peak_mem_mb': np.std(peak, ddof=1) if len(peak) > 1 else 0,
            'ci95_peak_mem_mb': ci_lo,
        })
    return pd.DataFrame(stats_rows)


# ── Figure 1: Overhead % bar chart ───────────────────────────────────────

def plot_overhead_bars(stats_df, mem_stats, outdir, models):
    """Grouped bar chart showing overhead (%) for each metric per model."""
    metrics = ['Step Time', 'Throughput']
    has_mem = mem_stats is not None and not mem_stats.empty

    if has_mem:
        metrics.append('Peak Memory')

    n_metrics = len(metrics)
    n_models = len(models)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models + 1, 5), squeeze=False)

    for col, model in enumerate(models):
        ax = axes[0, col]
        base = stats_df[(stats_df['variant'] == 'baseline') & (stats_df['model'] == model)]
        soft = stats_df[(stats_df['variant'] == 'soft') & (stats_df['model'] == model)]
        if base.empty or soft.empty:
            ax.set_title(f'GPT-3 {model.upper()}\n(data missing)')
            continue

        b = base.iloc[0]
        s = soft.iloc[0]

        overheads = []
        ci_errs = []

        # Step time overhead: positive = SOFT is slower
        oh_ms = (s['mean_iter_ms'] - b['mean_iter_ms']) / b['mean_iter_ms'] * 100
        combined_ci = np.sqrt(s['ci95_iter_ms']**2 + b['ci95_iter_ms']**2) / b['mean_iter_ms'] * 100
        overheads.append(oh_ms)
        ci_errs.append(combined_ci)

        # Throughput overhead: negative = SOFT is slower (show as positive overhead)
        if s['mean_tflops'] > 0 and b['mean_tflops'] > 0:
            oh_tp = (b['mean_tflops'] - s['mean_tflops']) / b['mean_tflops'] * 100
            combined_ci_tp = np.sqrt(s['ci95_tflops']**2 + b['ci95_tflops']**2) / b['mean_tflops'] * 100
        else:
            oh_tp = 0
            combined_ci_tp = 0
        overheads.append(oh_tp)
        ci_errs.append(combined_ci_tp)

        if has_mem:
            bm = mem_stats[(mem_stats['variant'] == 'baseline') & (mem_stats['model'] == model)]
            sm = mem_stats[(mem_stats['variant'] == 'soft') & (mem_stats['model'] == model)]
            if not bm.empty and not sm.empty:
                oh_mem = (sm.iloc[0]['mean_peak_mem_mb'] - bm.iloc[0]['mean_peak_mem_mb']) / bm.iloc[0]['mean_peak_mem_mb'] * 100
                combined_ci_mem = np.sqrt(sm.iloc[0]['ci95_peak_mem_mb']**2 + bm.iloc[0]['ci95_peak_mem_mb']**2) / bm.iloc[0]['mean_peak_mem_mb'] * 100
            else:
                oh_mem = 0
                combined_ci_mem = 0
            overheads.append(oh_mem)
            ci_errs.append(combined_ci_mem)

        x = np.arange(len(overheads))
        bar_colors = ['#D94A4A' if v >= 0 else '#4A90D9' for v in overheads]
        bars = ax.bar(x, overheads, width=0.55, yerr=ci_errs,
                      color=bar_colors, edgecolor='white', linewidth=0.8,
                      capsize=4, error_kw={'linewidth': 1.2}, zorder=3)

        for i, (bar, val) in enumerate(zip(bars, overheads)):
            y_pos = bar.get_height() + ci_errs[i] + 0.3
            if val < 0:
                y_pos = bar.get_height() - ci_errs[i] - 0.8
            ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                    f'{val:+.2f}%', ha='center', va='bottom',
                    fontsize=11, fontweight='bold')

        ax.axhline(0, color='gray', linewidth=0.8, linestyle='-', zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics[:len(overheads)], rotation=15, ha='right')
        ax.set_title(f'GPT-3 {model.upper()}', fontweight='bold')
        ax.set_ylabel('Overhead (%)')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', linestyle='--', alpha=0.25, zorder=0)
        ax.set_axisbelow(True)

    plt.tight_layout()
    path_png = os.path.join(outdir, 'failure_free_overhead.png')
    path_pdf = os.path.join(outdir, 'failure_free_overhead.pdf')
    plt.savefig(path_png, bbox_inches='tight')
    plt.savefig(path_pdf, bbox_inches='tight')
    print(f'Saved: {path_png}, {path_pdf}')
    plt.close()


# ── Figure 2: Absolute comparison ────────────────────────────────────────

def plot_absolute_comparison(stats_df, outdir, models):
    """Side-by-side bars for absolute step time and throughput."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Step time
    ax = axes[0]
    x = np.arange(len(models))
    w = 0.32
    for i, variant in enumerate(['baseline', 'soft']):
        vals, errs = [], []
        for model in models:
            row = stats_df[(stats_df['variant'] == variant) & (stats_df['model'] == model)]
            if row.empty:
                vals.append(0); errs.append(0)
            else:
                vals.append(row.iloc[0]['mean_iter_ms'])
                errs.append(row.iloc[0]['ci95_iter_ms'])
        offset = -w/2 + i * w
        bars = ax.bar(x + offset, vals, w, yerr=errs, label=LABELS[variant],
                      color=COLORS[variant], edgecolor='white', linewidth=0.6,
                      capsize=3, error_kw={'linewidth': 1}, zorder=3)
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 0.5,
                        f'{val:.0f}', ha='center', va='center',
                        fontsize=9, color='white', fontweight='bold',
                        rotation=90, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels([f'GPT-3 {m.upper()}' for m in models])
    ax.set_ylabel('Step Time (ms)')
    ax.set_title('Iteration Time', fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle='--', alpha=0.25, zorder=0)
    ax.legend(frameon=True, fancybox=True, edgecolor='#cccccc')

    # Throughput
    ax = axes[1]
    for i, variant in enumerate(['baseline', 'soft']):
        vals, errs = [], []
        for model in models:
            row = stats_df[(stats_df['variant'] == variant) & (stats_df['model'] == model)]
            if row.empty:
                vals.append(0); errs.append(0)
            else:
                vals.append(row.iloc[0]['mean_tflops'])
                errs.append(row.iloc[0]['ci95_tflops'])
        offset = -w/2 + i * w
        bars = ax.bar(x + offset, vals, w, yerr=errs, label=LABELS[variant],
                      color=COLORS[variant], edgecolor='white', linewidth=0.6,
                      capsize=3, error_kw={'linewidth': 1}, zorder=3)
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 0.5,
                        f'{val:.1f}', ha='center', va='center',
                        fontsize=9, color='white', fontweight='bold',
                        rotation=90, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels([f'GPT-3 {m.upper()}' for m in models])
    ax.set_ylabel('Throughput (TFLOP/s/GPU)')
    ax.set_title('Per-GPU Throughput', fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle='--', alpha=0.25, zorder=0)
    ax.legend(frameon=True, fancybox=True, edgecolor='#cccccc')

    plt.tight_layout(w_pad=3)
    path_png = os.path.join(outdir, 'failure_free_absolute.png')
    path_pdf = os.path.join(outdir, 'failure_free_absolute.pdf')
    plt.savefig(path_png, bbox_inches='tight')
    plt.savefig(path_pdf, bbox_inches='tight')
    print(f'Saved: {path_png}, {path_pdf}')
    plt.close()


# ── Table: LaTeX-ready numbers ────────────────────────────────────────────

def print_table(stats_df, mem_stats, models):
    """Print a summary table to stdout."""
    sep = '-' * 90
    print(f'\n{sep}')
    print(f'{"Model":<10} {"Variant":<12} {"Step(ms)":<18} {"TFLOP/s/GPU":<18} '
          f'{"PeakMem(MB)":<18} {"n_iters":<8}')
    print(sep)

    for model in models:
        for variant in ['baseline', 'soft']:
            row = stats_df[(stats_df['variant'] == variant) & (stats_df['model'] == model)]
            if row.empty:
                print(f'{model:<10} {variant:<12} {"N/A":<18} {"N/A":<18} {"N/A":<18} {"N/A":<8}')
                continue
            r = row.iloc[0]
            ms_str = f'{r["mean_iter_ms"]:.1f} +/- {r["ci95_iter_ms"]:.1f}'
            tf_str = f'{r["mean_tflops"]:.2f} +/- {r["ci95_tflops"]:.2f}' if r["mean_tflops"] else 'N/A'

            mem_str = 'N/A'
            if mem_stats is not None and not mem_stats.empty:
                mr = mem_stats[(mem_stats['variant'] == variant) & (mem_stats['model'] == model)]
                if not mr.empty:
                    mem_str = f'{mr.iloc[0]["mean_peak_mem_mb"]:.0f} +/- {mr.iloc[0]["ci95_peak_mem_mb"]:.0f}'

            print(f'{model:<10} {variant:<12} {ms_str:<18} {tf_str:<18} {mem_str:<18} {int(r["n_iters"]):<8}')

        # overhead row
        brow = stats_df[(stats_df['variant'] == 'baseline') & (stats_df['model'] == model)]
        srow = stats_df[(stats_df['variant'] == 'soft') & (stats_df['model'] == model)]
        if not brow.empty and not srow.empty:
            b, s = brow.iloc[0], srow.iloc[0]
            oh_ms = (s['mean_iter_ms'] - b['mean_iter_ms']) / b['mean_iter_ms'] * 100
            oh_tf = (b['mean_tflops'] - s['mean_tflops']) / b['mean_tflops'] * 100 if b['mean_tflops'] else 0
            print(f'{"":<10} {"overhead":<12} {oh_ms:+.2f}%{"":>11} {oh_tf:+.2f}%{"":>11}')
        print(sep)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--iter-csv', required=True, help='Path to overhead_iterations.csv')
    parser.add_argument('--mem-csv', default=None, help='Path to overhead_memory.csv (optional)')
    parser.add_argument('--warmup', type=int, default=50, help='Discard first N iterations')
    parser.add_argument('--max-iter', type=int, default=None, help='Upper bound on iteration index')
    parser.add_argument('--models', nargs='+', default=None,
                        help='Model labels to plot (default: auto-detect from CSV)')
    parser.add_argument('-o', '--outdir', default='.', help='Output directory')
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.iter_csv)
    mem_df = pd.read_csv(args.mem_csv) if args.mem_csv and os.path.exists(args.mem_csv) else None

    models = args.models or sorted(df['model'].unique())
    print(f'Models: {models}')
    print(f'Warmup: discard iter <= {args.warmup}')
    if args.max_iter:
        print(f'Max iter: {args.max_iter}')

    stats_df = compute_stats(df, args.warmup, args.max_iter)
    mem_stats = compute_mem_stats(mem_df, args.warmup, args.max_iter)

    print_table(stats_df, mem_stats, models)
    plot_overhead_bars(stats_df, mem_stats, args.outdir, models)
    plot_absolute_comparison(stats_df, args.outdir, models)


if __name__ == '__main__':
    main()
