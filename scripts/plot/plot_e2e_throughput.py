import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 13,
    'axes.labelsize': 15,
    'axes.titlesize': 19,
    'xtick.labelsize': 13,
    'ytick.labelsize': 12,
    'legend.fontsize': 13.5,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.15,
})

intervals = ['60 min', '30 min', '15 min']
methods = ['SOFT', 'Megatron-LM', 'Oobleck']

data = {
    'GPT-3 1.3B': {
        'Oobleck':      [557056,  278528,  139776],
        'Megatron-LM':  [801792,  388608,  187392],
        'SOFT':         [932074,  462017,  228864],
    },
    'GPT-3 2.7B': {
        'Oobleck':      [555008,  278528,  139264],
        'Megatron-LM':  [615936,  299520,  144896],
        'SOFT':         [1090018, 543471,  267130],
    },
    'GPT-3 6.7B': {
        'Oobleck':      [460288,  227328,  115712],
        'Megatron-LM':  [371200,  168960,   81920],
        'SOFT':         [600064,  291328,  145408],
    },
}

speedups = {
    'GPT-3 1.3B': {
        'Oobleck':     [1.67, 1.66, 1.64],
        'Megatron-LM': [1.16, 1.19, 1.22],
    },
    'GPT-3 2.7B': {
        'Oobleck':     [1.96, 1.95, 1.92],
        'Megatron-LM': [1.78, 1.81, 1.84],
    },
    'GPT-3 6.7B': {
        'Oobleck':     [1.30, 1.28, 1.26],
        'Megatron-LM': [1.62, 1.72, 1.77],
    },
}

colors = {
    'Oobleck':     '#C44E52',
    'Megatron-LM': '#6DC8BE',
    'SOFT':        '#1B3A5C',
}
speedup_colors = {
    'Oobleck':     '#B03A2E',
    'Megatron-LM': '#148F77',
}
inner_text_colors = {
    'Oobleck':     '#FFFFFF',
    'Megatron-LM': '#1A1A1A',
    'SOFT':        '#FFFFFF',
}

fig, axes = plt.subplots(1, 3, figsize=(18, 5.0), sharey=True)

x = np.arange(len(intervals))
bar_width = 0.24
offsets = [-bar_width, 0, bar_width]
y_max = 1_100_000


def place_speedup_labels(ax, bar_dict, model, y_max):
    sp_base_gap = y_max * 0.02
    label_height = y_max * 0.035

    for i in range(len(intervals)):
        labels = []
        for method in ['Oobleck', 'Megatron-LM']:
            bar = bar_dict[method][i]
            bar_h = bar.get_height()
            bar_cx = bar.get_x() + bar.get_width() / 2
            sp = speedups[model][method][i]
            raw_y = bar_h + sp_base_gap
            labels.append({
                'method': method, 'x': bar_cx,
                'raw_y': raw_y, 'sp': sp,
            })

        labels.sort(key=lambda l: l['raw_y'])
        for k in range(1, len(labels)):
            if labels[k]['raw_y'] - labels[k-1]['raw_y'] < label_height:
                labels[k]['raw_y'] = labels[k-1]['raw_y'] + label_height

        for lb in labels:
            ax.text(
                lb['x'], lb['raw_y'],
                f'({lb["sp"]:.2f}x)',
                ha='center', va='bottom',
                fontsize=10.5, fontweight='bold',
                color=speedup_colors[lb['method']],
                zorder=5,
            )


for ax_idx, (model, model_data) in enumerate(data.items()):
    ax = axes[ax_idx]
    bar_dict = {}

    for m_idx, method in enumerate(methods):
        values = model_data[method]
        bars = ax.bar(
            x + offsets[m_idx], values, bar_width,
            label=method, color=colors[method],
            edgecolor='white', linewidth=0.6,
            zorder=3,
        )
        bar_dict[method] = bars

        for i, (bar, val) in enumerate(zip(bars, values)):
            bar_cx = bar.get_x() + bar.get_width() / 2
            bar_h = bar.get_height()
            ax.text(
                bar_cx, bar_h * 0.5,
                f'{val:,}',
                ha='center', va='center',
                fontsize=7.5, rotation=90,
                color=inner_text_colors[method],
                fontweight='bold',
                zorder=5,
            )

    place_speedup_labels(ax, bar_dict, model, y_max)

    ax.set_title(model, fontweight='bold', pad=10)
    ax.set_xlabel('Failure-free Interval', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(intervals)

    ax.set_ylim(0, y_max)
    ax.yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda v, _: f'{int(v):,}'))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(200_000))

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle='--', alpha=0.25, zorder=0)
    ax.set_axisbelow(True)

axes[0].set_ylabel('Throughput (Consumed Samples)', fontsize=14)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels,
    loc='lower center', ncol=3,
    bbox_to_anchor=(0.5, -0.04),
    frameon=True, fancybox=True,
    edgecolor='#cccccc', facecolor='white',
    fontsize=13, handlelength=1.8,
    columnspacing=2.5,
)

plt.tight_layout(w_pad=2.5)
plt.savefig('e2e_throughput.png', bbox_inches='tight', pad_inches=0.2)
plt.savefig('e2e_throughput.pdf', bbox_inches='tight', pad_inches=0.2)
print('Saved: e2e_throughput.png / e2e_throughput.pdf')
