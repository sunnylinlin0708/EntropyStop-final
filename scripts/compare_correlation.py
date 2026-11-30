
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Compare B and C correlations and plot their curves.")
parser.add_argument("--analysis", default="results/altmetric/analysis")
parser.add_argument("--figures", default="figures/altmetric")
args = parser.parse_args()
out = ROOT / args.analysis

# B 的相關性結果
b = pd.read_csv(
    ROOT / "results/analysis/correlation_summary.csv"
)

# C 的相關性結果
c = pd.read_csv(
    out / "correlation.csv"
)

# 將 Entropy 相關性方向反轉
b["EntropyAE"] = -b["pearson_r_entropy_auc"]

b = b[["dataset", "seed", "EntropyAE"]]

# 將兩個新方法轉成欄位
c = c.pivot(
    index=["dataset", "seed"],
    columns="method",
    values="pearson_r"
).reset_index()

# 依照資料集與 seed 合併
merged = b.merge(
    c,
    on=["dataset", "seed"],
    how="inner",
    validate="one_to_one"
)

# 確認配對完整
if len(merged) != 60:
    raise ValueError(
        f"Expected 60 dataset-seed pairs, got {len(merged)}"
    )

merged.to_csv(
    out / "correlation_comparison.csv",
    index=False
)

# 每個資料集取五次 seed 平均
summary = merged.groupby("dataset")[
    ["EntropyAE", "BSSAE", "SilhouetteAE"]
].mean()

summary.to_csv(
    out / "correlation_mean.csv"
)

print(summary)

# 繪製長條圖
ax = summary.plot(
    kind="bar",
    figsize=(14, 6)
)

ax.axhline(0, color="black", linewidth=0.8)
ax.set_ylabel("Direction-aligned Pearson r")
ax.set_xlabel("Dataset")
ax.set_title("Correlation with AUC")
ax.set_ylim(-1, 1)

plt.xticks(rotation=45, ha="right")
plt.tight_layout()

figures = ROOT / args.figures
figures.mkdir(parents=True, exist_ok=True)

plt.savefig(
    figures / "correlation_comparison.png",
    dpi=300
)

plt.close(ax.figure)

# Keep each method's own AUC series on the common optimizer-update axis.
for dataset in ("18_Ionosphere", "14_glass", "39_vertebral", "26_optdigits"):
    seed = 0
    curves = [
        ("EntropyAE", ROOT / f"results/analysis/curves/{dataset}_seed{seed}.csv",
         "Loss entropy", 1),
        ("BSSAE", out / f"curves/{dataset}_BSSAE_seed{seed}.csv", "BSS/TSS", -1),
        ("SilhouetteAE", out / f"curves/{dataset}_SilhouetteAE_seed{seed}.csv",
         "Mean silhouette", -1),
    ]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8), layout="constrained")
    for axis, (method, path, label, sign) in zip(axes, curves):
        data = pd.read_csv(path)
        auc = data.dropna(subset=["AUC"])
        axis.plot(data["iter"], sign * data["metric_value"], color="#236b8e",
                  linewidth=0.9)
        axis.set_ylabel(label, color="#236b8e")
        axis.set_title(method, loc="left", fontsize=10)
        auc_axis = axis.twinx()
        auc_axis.plot(auc["iter"], auc["AUC"], color="#a34627", linewidth=1.1)
        auc_axis.set_ylabel("AUC", color="#a34627")
        auc_axis.set_ylim(0, 1)
    axes[-1].set_xlabel("Optimizer update (zero-based)")
    fig.suptitle(f"{dataset} — seed {seed}")
    fig.savefig(figures / f"{dataset}_seed{seed}_metric_auc.png", dpi=180)
    plt.close(fig)
