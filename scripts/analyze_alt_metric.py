
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import EntropyStopRule, run_experiment, read_dataset_list
from src.logger import CSVStepLogger
from src.alt_metric_stop import bss_metric, silhouette_metric


METRICS = {
    "BSSAE": bss_metric,
    "SilhouetteAE": silhouette_metric
}


def summarize_curve(log_path):
    df = pd.read_csv(log_path)
    valid = df.dropna(subset=["metric_value", "AUC"])
    if len(valid) < 2 or valid["metric_value"].nunique() < 2 or valid["AUC"].nunique() < 2:
        r = np.nan
    else:
        r, _ = pearsonr(-valid["metric_value"], valid["AUC"])
    return df, r


def rebuild_correlations(out, datasets, seeds):
    """Recover the correlation table from complete full-run curve logs."""
    with (ROOT / "results/analysis/correlation_summary.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        expected_updates = {
            (row["dataset"], int(row["seed"])): int(row["total_updates"])
            for row in csv.DictReader(f)
        }
    records = []
    for dataset in datasets:
        for seed in seeds:
            for method in METRICS:
                log = out / "curves" / f"{Path(dataset).stem}_{method}_seed{seed}.csv"
                df, r = summarize_curve(log)
                if len(df) != expected_updates[(dataset, seed)] or not np.array_equal(
                    df["iter"].to_numpy(), np.arange(len(df))
                ):
                    raise ValueError(f"Incomplete full-run curve: {log}")
                if (
                    not np.isfinite(df["metric_value"]).all()
                    or not df["dataset"].eq(dataset).all()
                    or not df["method"].eq(method).all()
                    or not df["seed"].eq(seed).all()
                ):
                    raise ValueError(f"Invalid full-run curve: {log}")
                rule = EntropyStopRule()
                for value in df["metric_value"]:
                    if rule.step(value):
                        break
                selected = df.iloc[rule.best_iter]
                records.append({
                    "dataset": dataset, "method": method, "seed": seed,
                    "pearson_r": r, "best_iter": rule.best_iter,
                    "stop_trigger_iter": rule.stop_trigger_iter,
                    "total_iter": len(df), "AUC": selected["AUC"], "AP": selected["AP"],
                })
    pd.DataFrame(records).to_csv(out / "correlation.csv", index=False)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[0, 1, 2, 3, 4])
    parser.add_argument("--out",
                        default="results/altmetric/analysis")
    parser.add_argument(
        "--from-curves", action="store_true",
        help="Rebuild the correlation table from complete existing 500-epoch logs",
    )

    args = parser.parse_args()

    datasets = args.datasets or read_dataset_list(
        ROOT / "configs" / "datasets.txt"
    )

    out = ROOT / args.out
    if args.from_curves:
        if args.datasets or args.seeds != [0, 1, 2, 3, 4]:
            parser.error("--from-curves requires the full dataset and seed grid")
        rebuild_correlations(out, datasets, args.seeds)
        return

    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output directory already exists: {out}. Choose a new --out.")

    records = []

    for dataset in dict.fromkeys(datasets):

        for seed in dict.fromkeys(args.seeds):

            for method, metric_fn in METRICS.items():

                print(f"Running {dataset} {method} seed={seed}")

                log_path = out / "curves" / (
                    f"{Path(dataset).stem}_{method}_seed{seed}.csv"
                )

                # 使用 B 的共用框架
                with CSVStepLogger(log_path) as logger:

                    result = run_experiment(
                        ROOT / "data" / dataset,

                        method=method,
                        seed=seed,

                        epochs=500,
                        batch_size=1024,
                        lr=0.001,

                        k=100,
                        R_down=0.01,
                        n_eval=1024,

                        metric_fn=metric_fn,

                        full_run=True,

                        step_logger=logger,
                        auc_every_step=False
                    )

                _, r = summarize_curve(log_path)

                records.append({
                    "dataset": dataset,
                    "method": method,
                    "seed": seed,
                    "pearson_r": r,
                    "best_iter": result.stop_iter,
                    "stop_trigger_iter": result.stop_trigger_iter,
                    "total_iter": result.total_iter,
                    "AUC": result.AUC,
                    "AP": result.AP
                })

                # 每完成一組就儲存
                pd.DataFrame(records).to_csv(
                    out / "correlation.csv",
                    index=False
                )

                print(f"Pearson r = {r:.6f}")

    print("All correlation experiments completed.")


if __name__ == "__main__":
    main()
