"""Validate the experiment grids and build the tables for the final comparison."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import read_dataset_list
from src.logger import BASELINE_FIELDS

METHODS = ("VanillaAE", "EntropyAE", "BSSAE", "SilhouetteAE", "SmoothAE-EMA", "SmoothAE-MA")
D_METHODS = ("EntropyAE", "SmoothAE-EMA", "SmoothAE-MA")
METRICS = ("AUC", "AP")


def read_grid(path, datasets, lrs, configurations):
    rows = pd.read_csv(path)
    if list(rows.columns) != BASELINE_FIELDS:
        raise ValueError(f"Unexpected columns in {path}")
    rows["configuration"] = rows["extra_param"].str.removeprefix("batch_size=1024;epoch=250")
    expected = {
        (dataset, seed, lr, method, config)
        for dataset, seed, lr, (method, config) in product(datasets, range(5), lrs, configurations)
    }
    observed = set(zip(rows.dataset, rows.seed, rows.lr, rows.method, rows.configuration))
    if observed != expected or len(rows) != len(expected):
        raise ValueError(f"Invalid grid in {path}: {len(rows)} rows, {len(expected)} expected, "
                         f"{len(expected - observed)} missing keys, {len(observed - expected)} extras")
    if not rows[list(METRICS)].apply(lambda col: col.between(0, 1)).all().all():
        raise ValueError(f"Missing or invalid AUC/AP in {path}")
    if not (np.isfinite(rows.train_time_sec) & rows.train_time_sec.gt(0)).all():
        raise ValueError(f"Missing or invalid training time in {path}")
    stopping = rows.loc[rows.method.ne("VanillaAE")]
    if not (
        stopping.stop_iter.ge(0) & stopping.stop_iter.lt(stopping.total_iter)
        & stopping.k.eq(100) & stopping.R_down.eq(0.01)
    ).all():
        raise ValueError(f"Invalid stopping settings or counters in {path}")
    return rows


def write_table(table, folder, filename):
    table.to_csv(folder / filename, index=False, float_format="%.9g")


def report_benchmark(benchmark, out):
    per_dataset = benchmark.groupby(["dataset", "method"], as_index=False).agg(
        AUC_mean=("AUC", "mean"), AUC_seed_std=("AUC", "std"),
        AP_mean=("AP", "mean"), AP_seed_std=("AP", "std"),
        train_time_sec=("train_time_sec", "mean"), mean_updates=("total_iter", "mean"),
    )
    for metric in METRICS:
        per_dataset[f"{metric}_mean"] = per_dataset[f"{metric}_mean"].round(9)
        per_dataset[f"{metric}_rank"] = per_dataset.groupby("dataset")[f"{metric}_mean"].rank(
            ascending=False, method="average"
        )
    vanilla_time = per_dataset.loc[per_dataset.method.eq("VanillaAE")].set_index("dataset").train_time_sec
    per_dataset["relative_train_time"] = per_dataset.train_time_sec / per_dataset.dataset.map(vanilla_time)
    summary = per_dataset.groupby("method").agg(
        AUC_mean=("AUC_mean", "mean"), AUC_dataset_std=("AUC_mean", "std"),
        AP_mean=("AP_mean", "mean"), AP_dataset_std=("AP_mean", "std"),
        AUC_mean_rank=("AUC_rank", "mean"), AP_mean_rank=("AP_rank", "mean"),
        mean_relative_train_time=("relative_train_time", "mean"),
        mean_train_time_sec=("train_time_sec", "mean"),
    ).reindex(METHODS)
    seed_scores = benchmark.groupby(["method", "seed"])[list(METRICS)].mean()
    seed_std = seed_scores.groupby("method").std().rename(columns=lambda col: f"{col}_seed_std")
    summary = summary.join(seed_std).reset_index()
    summary["total_relative_train_time"] = summary.mean_train_time_sec / vanilla_time.mean()
    write_table(per_dataset, out, "dataset_summary.csv")
    write_table(summary, out, "method_summary.csv")

    tests = []
    for metric in METRICS:
        paired = per_dataset.pivot(index="dataset", columns="method", values=f"{metric}_mean")
        for method in METHODS[2:]:
            delta = (paired[method] - paired["EntropyAE"]).round(9)
            statistic, p_value = (0.0, 1.0)
            if delta.ne(0).any():
                statistic, p_value = wilcoxon(delta, alternative="greater", zero_method="wilcox")
            tests.append({
                "metric": metric, "method": method, "reference": "EntropyAE",
                "alternative": "greater", "n_datasets": len(delta),
                "wins": delta.gt(0).sum(), "ties": delta.eq(0).sum(), "losses": delta.lt(0).sum(),
                "mean_delta": delta.mean(), "median_delta": delta.median(),
                "statistic": statistic, "p_value": p_value,
            })
    write_table(pd.DataFrame(tests), out, "wilcoxon.csv")


def report_sensitivity(rows, out, prefix):
    per_dataset = rows.groupby(["lr", "dataset", "method", "configuration"], as_index=False).agg(
        AUC_mean=("AUC", "mean"), AP_mean=("AP", "mean"), mean_updates=("total_iter", "mean"),
    )
    ref = per_dataset.loc[per_dataset.method.eq("EntropyAE"),
                          ["lr", "dataset", "AUC_mean", "AP_mean", "mean_updates"]]
    paired = per_dataset.merge(ref, on=["lr", "dataset"], suffixes=("", "_reference"),
                               validate="many_to_one")
    paired["configuration"] = paired["configuration"].str.removeprefix(";")
    for col in ("AUC_mean", "AP_mean", "mean_updates"):
        paired[f"{col}_delta"] = paired[col] - paired[f"{col}_reference"]
    fields = ["AUC_mean", "AP_mean", "mean_updates", "AUC_mean_delta", "AP_mean_delta", "mean_updates_delta"]
    summary = paired.groupby(["lr", "method", "configuration"], as_index=False)[fields].mean()
    write_table(paired, out, f"{prefix}_by_dataset.csv")
    write_table(summary, out, f"{prefix}_summary.csv")


def main():
    datasets = read_dataset_list(ROOT / "configs" / "datasets.txt")
    out = ROOT / "results" / "final"
    a_config = [("VanillaAE", ""), ("EntropyAE", "")]
    c_config = [(method, ";cluster=exact_1d_kmeans") for method in METHODS[2:4]]
    d_config = [("EntropyAE", ""), ("SmoothAE-EMA", ";alpha=0.3"), ("SmoothAE-MA", ";window=5")]
    param_config = [
        ("EntropyAE", ""), ("SmoothAE-EMA", ";alpha=0.1"), ("SmoothAE-EMA", ";alpha=0.5"),
        ("SmoothAE-MA", ";window=3"), ("SmoothAE-MA", ";window=10"),
    ]
    a = read_grid(ROOT / "results/baseline/baseline_results.csv", datasets, [0.001], a_config)
    c = read_grid(ROOT / "results/altmetric/altmetric_results.csv", datasets, [0.001], c_config)
    smooth = ROOT / "results" / "smooth"
    d = read_grid(smooth / "main/smooth_results.csv", datasets, [0.001], d_config)
    lr = read_grid(smooth / "lr_sensitivity/smooth_results.csv", datasets, [0.01, 0.1], d_config)
    params = read_grid(smooth / "parameter_sensitivity/smooth_results.csv", datasets, [0.001], param_config)
    benchmark = read_grid(out / "benchmark_results.csv", datasets, [0.001], a_config + c_config + d_config[1:])
    repeated = d.loc[d.method.eq("EntropyAE")].merge(
        params.loc[params.method.eq("EntropyAE")], on=["dataset", "seed"],
        suffixes=("_main", "_sweep"), validate="one_to_one",
    )
    if not all(repeated[f"{col}_main"].eq(repeated[f"{col}_sweep"]).all()
               for col in (*METRICS, "stop_iter", "total_iter")):
        raise ValueError("EntropyAE changed between the D main comparison and the parameter sweep")

    combined = pd.concat([
        a.assign(source="A"), c.assign(source="C"),
        d.loc[d.method.ne("EntropyAE")].assign(source="D"),
    ], ignore_index=True)
    write_table(combined.drop(columns="configuration"), out, "combined_results.csv")
    report_benchmark(benchmark, out)
    report_sensitivity(pd.concat([d, lr], ignore_index=True), out, "lr")
    report_sensitivity(pd.concat([d, params.loc[params.method.ne("EntropyAE")]], ignore_index=True),
                       out, "parameter")
    print(f"Verified {len(combined)} source results and {len(benchmark)} matched GPU benchmark results.")
    print(f"Final tables: {out}")


if __name__ == "__main__":
    main()
