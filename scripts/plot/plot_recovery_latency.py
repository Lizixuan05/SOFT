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

    # Recovery latency in seconds for each model/method.
    # Replace these values with your measured data when needed.
    values = {
        "GPT-3 1.3B": {"SOFT": 11.3, "Megatron": 60.7, "Oobleck": 15.2},
        "GPT-3 2.7B": {"SOFT": 15.19, "Megatron": 75.0, "Oobleck": 0},
        "GPT-3 6.7B": {"SOFT": 27.3, "Megatron": 168.0, "Oobleck": 0},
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
    ax.set_ylabel("Recovery Latency (s)")
    y_max = max(v for model_vals in values.values() for v in model_vals.values())
    ax.set_ylim(0, y_max * 1.2)
    ax.grid(axis="y", linestyle="--", alpha=0.28, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for method in methods:
        for bar in bar_groups[method]:
            h = bar.get_height()
            if method == "Oobleck" and h == 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    y_max * 0.04,
                    "×",
                    ha="center",
                    va="bottom",
                    fontsize=24,
                    fontweight="bold",
                    color=colors["Oobleck"],
                )
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + y_max * 0.02,
                f"{h:.1f}",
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
    output_png = "recovery_latency_bar_all_models.png"
    output_pdf = "recovery_latency_bar_all_models.pdf"
    plt.savefig(output_png, dpi=180)
    plt.savefig(output_pdf)
    print(f"Saved figure to: {output_png} / {output_pdf}")

    # Uncomment for interactive display:
    # plt.show()


if __name__ == "__main__":
    main()
