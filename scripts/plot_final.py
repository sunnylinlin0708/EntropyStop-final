"""Draw the final project figures from the validated result tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLORS = {
    "VanillaAE": "#8793A6",
    "EntropyAE": "#234C79",
    "BSSAE": "#CB6C31",
    "SilhouetteAE": "#A94666",
    "SmoothAE-EMA": "#087C70",
    "SmoothAE-MA": "#7959A8",
}
INK = "#172B41"
MUTED = "#526277"
GRID = "#DEE6EF"


def start_figure(title, subtitle, *, panels=1, size=(12.5, 7)):
    fig, axes = plt.subplots(1, panels, figsize=size, squeeze=False)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.78, bottom=0.19, wspace=0.38)
    fig.text(0.07, 0.94, title, color=INK, fontsize=24, weight="bold", va="top")
    fig.text(0.07, 0.865, subtitle, color=MUTED, fontsize=12, va="top")
    for ax in axes[0]:
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7, colors=INK)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    return fig, axes[0]


def save(fig, folder, name, note):
    fig.text(0.07, 0.04, note, color=MUTED, fontsize=10)
    fig.savefig(folder / name, dpi=220, facecolor="white")
    plt.close(fig)


def plot_dataset_auc(rows, folder):
    pivot = rows.pivot(index="dataset", columns="method", values="AUC_mean")
    pivot = pivot.loc[sorted(pivot.index, key=lambda name: int(name.split("_", 1)[0]))]
    labels = [Path(name).stem.split("_", 1)[1] for name in pivot.index]
    fig, (ax,) = start_figure(
        "Detection performance by dataset",
        "Mean AUC across five seeds at a learning rate of 0.001",
        size=(14, 7.6),
    )
    x = np.arange(len(pivot))
    width = 0.125
    for position, (method, color) in enumerate(COLORS.items()):
        offset = (position - (len(COLORS) - 1) / 2) * width
        ax.bar(x + offset, pivot[method], width, color=color, label=method)
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 1.03), ylabel="Mean AUC")
    ax.tick_params(axis="x", labelrotation=33)
    ax.grid(axis="y", color=GRID)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.063, 0.835),
               ncol=6, frameon=False, fontsize=10)
    save(fig, folder, "auc_by_dataset.png", "Source  Same-GPU benchmark across 12 ADBench datasets.")


def plot_ranks(summary, folder):
    fig, axes = start_figure(
        "Average method ranks",
        "Rank 1 is best. Each dataset contributes one rank based on its five-seed mean.",
        panels=2,
    )
    methods = summary.sort_values("AUC_mean_rank").index.to_list()
    y = np.arange(len(methods))
    for ax, metric in zip(axes, ("AUC", "AP")):
        values = summary.loc[methods, f"{metric}_mean_rank"]
        ax.hlines(y, 1, values, color=GRID, linewidth=2)
        ax.scatter(values, y, color=[COLORS[m] for m in methods], s=70, zorder=3)
        for row, value in zip(y, values):
            ax.text(value + 0.16, row, f"{value:.2f}", color=INK, va="center")
        ax.set(title=f"{metric} rank", xlim=(1, 6.1), xticks=range(1, 7),
               yticks=y, yticklabels=methods)
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID)
    fig.subplots_adjust(left=0.16)
    save(fig, folder, "average_rank.png", "Source  Same-GPU benchmark. Tied methods share the average rank.")


def plot_training_time(summary, folder):
    fig, (ax,) = start_figure(
        "Relative training time",
        "Each dataset's mean time is divided by its VanillaAE mean, then all datasets are averaged.",
    )
    methods = summary.sort_values("mean_relative_train_time").index.to_list()
    values = summary.loc[methods, "mean_relative_train_time"]
    ax.barh(methods, values, color=[COLORS[m] for m in methods], height=0.57)
    for row, value in enumerate(values):
        ax.text(value + 0.035, row, f"{value:.2f}×", color=INK, va="center")
    ax.axvline(1, color=MUTED, linestyle="--", linewidth=1)
    ax.set(xlim=(0, 1.18 * values.max()), xlabel="Mean relative time  |  VanillaAE = 1.00")
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID)
    fig.subplots_adjust(left=0.16)
    save(fig, folder, "training_time.png", "Source  Same-GPU benchmark with synchronized CUDA timing.")


def plot_learning_rates(rows, folder):
    fig, axes = start_figure(
        "Learning-rate sensitivity",
        "EntropyAE, EMA (α = 0.3), and moving average (w = 5) across 12 datasets and five seeds",
        panels=2,
    )
    rates = sorted(rows.lr.unique())
    x = np.arange(len(rates))
    for ax, metric in zip(axes, ("AUC", "AP")):
        pivot = rows.pivot(index="lr", columns="method", values=f"{metric}_mean").loc[rates]
        for method, marker in (("EntropyAE", "o"), ("SmoothAE-EMA", "s"), ("SmoothAE-MA", "^")):
            ax.plot(x, pivot[method], color=COLORS[method], marker=marker,
                    label=method, linewidth=2.5, markersize=7)
        ax.set(xticks=x, xticklabels=[f"{rate:g}" for rate in rates], xlim=(-0.17, len(rates) - 0.83),
               xlabel="Learning rate", ylabel=f"Mean {metric}")
        ax.grid(axis="y", color=GRID)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(0.063, 0.835), ncol=3, frameon=False)
    save(fig, folder, "lr_sensitivity.png", "Source  D sensitivity runs. Points are descriptive means.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/final"))
    parser.add_argument("--out", type=Path, default=Path("figures/final"))
    args = parser.parse_args()
    results = ROOT / args.results
    out = ROOT / args.out
    datasets = pd.read_csv(results / "dataset_summary.csv")
    summary = pd.read_csv(results / "method_summary.csv").set_index("method")
    lr = pd.read_csv(results / "lr_summary.csv")
    out.mkdir(parents=True, exist_ok=True)
    plot_dataset_auc(datasets, out)
    plot_ranks(summary, out)
    plot_training_time(summary, out)
    plot_learning_rates(lr, out)
    print(f"Final figures: {out}")


if __name__ == "__main__":
    main()
