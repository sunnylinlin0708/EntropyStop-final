"""Benchmark all six main methods with the same GPU and timing settings."""

import argparse
import csv
import sys
from itertools import product
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.alt_metric_stop import bss_metric, silhouette_metric
from src.common import read_dataset_list, run_experiment
from src.logger import BASELINE_FIELDS, append_result
from src.smooth_stop import EMAStopRule, MAStopRule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/final/benchmark_results.csv")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required for this GPU benchmark")

    datasets = read_dataset_list(ROOT / "configs/datasets.txt")
    methods = (
        ("VanillaAE", None, None, ""),
        ("EntropyAE", None, None, ""),
        ("BSSAE", bss_metric, None, ";cluster=exact_1d_kmeans"),
        ("SilhouetteAE", silhouette_metric, None, ";cluster=exact_1d_kmeans"),
        ("SmoothAE-EMA", None, EMAStopRule, ";alpha=0.3"),
        ("SmoothAE-MA", None, MAStopRule, ";window=5"),
    )
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with out.open("x", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(BASELINE_FIELDS)
    except FileExistsError:
        parser.error(f"Benchmark already exists: {out}. Choose a new --out.")

    print(f"GPU: {torch.cuda.get_device_name(0)} | torch: {torch.__version__}", flush=True)
    run_experiment(ROOT / "data" / datasets[0], method="VanillaAE", epochs=3)
    runs = list(product(datasets, range(5), methods))
    for index, (dataset, seed, (method, metric, rule_type, config)) in enumerate(runs, 1):
        rule = rule_type() if rule_type is not None else None
        result = run_experiment(
            ROOT / "data" / dataset, method=method, seed=seed, metric_fn=metric,
            stop_rule=rule, synchronize_timing=True,
        )
        row = result.baseline_row()
        row["extra_param"] += config
        append_result(out, row)
        print(f"[{index}/{len(runs)}] {dataset} seed={seed} {method}: "
              f"{row['train_time_sec']:.4f}s", flush=True)


if __name__ == "__main__":
    main()
