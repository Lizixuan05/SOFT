import matplotlib.pyplot as plt
import numpy as np


def main():
    plt.rcParams.update(
        {
            "font.size": 16,
            "axes.titlesize": 22,
            "axes.labelsize": 20,
            "xtick.labelsize": 18,
            "ytick.labelsize": 14,
            "legend.fontsize": 16,
        }
    )

    models = ["GPT-3 1.3B", "GPT-3 2.7B", "GPT-3 6.7B"]
    methods = ["SOFT", "Megatron", "Oobleck"]

    # Normalized throughput for each model.
    # Keep SOFT as 1.0 baseline within each model.
    values = {
        "GPT-3 1.3B": {"Megatron": 0.80, "Oobleck": 0.55, "SOFT": 1.00},
        "GPT-3 2.7B": {"Megatron": 0.61, "Oobleck": 0.51, "SOFT": 1.00},
        "GPT-3 6.7B": {"Megatron": 0.68, "Oobleck": 0.88, "SOFT": 1.00},
    }

    for model in models:
        if set(values[model].keys()) != set(methods):
            raise ValueError(f"Data keys mismatch for model {model}.")

    x = np.arange(len(models))
    bar_width = 0.22
    offsets = [-bar_width, 0.0, bar_width]
    colors = {
        "Megatron": "#6DC8BE",
        "Oobleck": "#C44E52",
        "SOFT": "#1B3A5C",
    }

    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    bar_groups = {}
    for idx, method in enumerate(methods):
        y = [values[model][method] for model in models]
        bars = ax.bar(
            x + offsets[idx],
            y,
            width=bar_width,
            color=colors[method],
            label=method,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        bar_groups[method] = bars

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Normalized Throughput")
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.11, 0.2))
    ax.grid(axis="y", linestyle="--", alpha=0.28, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for method in methods:
        for bar in bar_groups[method]:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=13,
            )

    ax.legend(
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.16),
        frameon=True,
        edgecolor="#d0d0d0",
    )

    plt.tight_layout()
    output_png = "normalized_throughput_bar_all_models.png"
    output_pdf = "normalized_throughput_bar_all_models.pdf"
    plt.savefig(output_png, dpi=180)
    plt.savefig(output_pdf)
    print(f"Saved figure to: {output_png} / {output_pdf}")

    # Uncomment for interactive display:
    # plt.show()


if __name__ == "__main__":
    main()
