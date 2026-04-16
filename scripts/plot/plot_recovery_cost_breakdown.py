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
            "legend.fontsize": 14,
        }
    )

    # Keep style consistent with previous figures.
    colors = {
        "soft": "#1B3A5C",
        "megatron": "#6DC8BE",
        "oobleck": "#C44E52",
        "neutral": "#A8A8A8",
    }

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # (a) Recovery Cost Breakdown (left subplot).
    x_labels = ["Base", "SOFT"]
    x_left = np.arange(len(x_labels))
    width = 0.55

    base_reinit = 21.863
    base_load_ckpt = 11.43
    base_rollback = 40.707
    soft_total = 14.81

    base_bottom = 0.0
    for name, val, color in (
        ("Reinit", base_reinit, colors["megatron"]),
        ("Load Ckpt", base_load_ckpt, colors["oobleck"]),
        ("Rollback", base_rollback, colors["neutral"]),
    ):
        ax_left.bar(
            x_left[0],
            val,
            width,
            bottom=base_bottom,
            label=name,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        base_bottom += val

    ax_left.bar(
        x_left[1],
        soft_total,
        width,
        label="SOFT",
        color=colors["soft"],
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )

    ax_left.set_xticks(x_left)
    ax_left.set_xticklabels(x_labels)
    ax_left.set_ylabel("Recovery time (s)")
    ymax_left = max(base_bottom, soft_total)
    ax_left.set_ylim(0, ymax_left * 1.15)
    ax_left.grid(axis="y", linestyle="--", alpha=0.28, zorder=0)
    ax_left.set_axisbelow(True)
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)
    ax_left.legend(loc="upper right", ncol=2, frameon=True, edgecolor="#d0d0d0")

    # (b) Impact of Asynchronous Recovery (right subplot).
    variants = ["Base", "SOFT\n(only online)", "SOFT\n(full)"]
    recovery_time = [75.0, 23.51, 15.19]
    x_right = np.arange(len(variants))
    bars_right = ax_right.bar(
        x_right,
        recovery_time,
        color=[colors["oobleck"], colors["megatron"], colors["soft"]],
        width=0.55,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    ax_right.set_xticks(x_right)
    ax_right.set_xticklabels(variants)
    ax_right.set_ylabel("Recovery time (s)")
    ymax_right = max(recovery_time)
    ax_right.set_ylim(0, ymax_right * 1.18)
    ax_right.grid(axis="y", linestyle="--", alpha=0.28, zorder=0)
    ax_right.set_axisbelow(True)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["right"].set_visible(False)

    for bar, value in zip(bars_right, recovery_time):
        ax_right.text(
            bar.get_x() + bar.get_width() / 2,
            value + ymax_right * 0.02,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=13,
        )
    plt.tight_layout(w_pad=2.0)

    output_png = "recovery_analysis_combined.png"
    output_pdf = "recovery_analysis_combined.pdf"
    plt.savefig(output_png, dpi=180)
    plt.savefig(output_pdf)
    print(f"Saved figure to: {output_png} / {output_pdf}")

    # plt.show()


if __name__ == "__main__":
    main()
