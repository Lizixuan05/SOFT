import matplotlib.pyplot as plt
import numpy as np


def main():
    plt.rcParams.update(
        {
            "font.size": 16,
            "axes.titlesize": 22,
            "axes.labelsize": 20,
            "xtick.labelsize": 16,
            "ytick.labelsize": 14,
            "legend.fontsize": 16,
        }
    )

    # Ablation study: recovery time (replace values if needed).
    variants = ["Base", "SOFT\n(only online)", "SOFT\n(full)"]
    recovery_time = [75, 23.51, 15.19]

    if len(variants) != len(recovery_time):
        raise ValueError("variants and recovery_time length mismatch.")

    x = np.arange(len(variants))
    colors = ["tab:gray", "tab:orange", "tab:green"]

    plt.figure(figsize=(8.0, 4.5))
    bars = plt.bar(x, recovery_time, color=colors, width=0.55)

    plt.xticks(x, variants)
    plt.ylabel("Recovery time (s)")
    ymax = max(recovery_time)
    plt.ylim(0, ymax * 1.18)
    plt.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, value in zip(bars, recovery_time):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=15,
        )

    plt.tight_layout()
    output_path = "ablation_recovery_time_bar.png"
    plt.savefig(output_path, dpi=180)
    print(f"Saved figure to: {output_path}")

    # plt.show()


if __name__ == "__main__":
    main()
