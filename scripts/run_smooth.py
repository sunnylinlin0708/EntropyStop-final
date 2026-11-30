"""Compare entropy smoothing with the original EntropyAE stopping rule."""

import argparse
import math
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import read_dataset_list, run_experiment
from src.logger import append_result
from src.smooth_stop import EMAStopRule, MAStopRule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", help="Use configs/datasets.txt by default")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--lrs", nargs="+", type=float, default=[0.001])
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.3])
    parser.add_argument("--windows", nargs="+", type=int, default=[5])
    parser.add_argument("--out", default="results/smooth/main", help="New output directory")
    args = parser.parse_args()

    if any(not math.isfinite(lr) or lr <= 0 for lr in args.lrs):
        parser.error("--lrs must be finite and positive")
    if any(not 0 < alpha <= 1 for alpha in args.alphas):
        parser.error("--alphas must be in (0, 1]")
    if any(window < 1 for window in args.windows):
        parser.error("--windows must be positive")

    datasets = args.datasets or read_dataset_list(ROOT / "configs" / "datasets.txt")
    for name in datasets:
        if Path(name).name != name or not (ROOT / "data" / name).is_file():
            parser.error(f"Dataset file not found in data/: {name}")

    out = ROOT / args.out
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output directory already exists: {out}. Choose a new --out.")
    results_file = out / "smooth_results.csv"

    methods = [("EntropyAE", None, {})]
    methods.extend(
        ("SmoothAE-EMA", EMAStopRule, {"alpha": alpha})
        for alpha in dict.fromkeys(args.alphas)
    )
    methods.extend(
        ("SmoothAE-MA", MAStopRule, {"window": window})
        for window in dict.fromkeys(args.windows)
    )
    runs = product(
        dict.fromkeys(datasets), dict.fromkeys(args.seeds), dict.fromkeys(args.lrs), methods
    )
    for dataset, seed, lr, (method, rule_type, parameters) in runs:
        configuration = "".join(f";{key}={value}" for key, value in parameters.items())
        print(f"Running {dataset} | seed={seed} | lr={lr} | {method}{configuration}", flush=True)
        rule = rule_type(**parameters) if rule_type is not None else None
        result = run_experiment(ROOT / "data" / dataset, method=method, seed=seed, lr=lr, stop_rule=rule)
        row = result.baseline_row()
        row["extra_param"] += configuration
        append_result(results_file, row)
        print(
            f"AUC={result.AUC:.6f} AP={result.AP:.6f} "
            f"best_iter={result.stop_iter} total_iter={result.total_iter}",
            flush=True,
        )
    print(f"Results: {results_file}")


if __name__ == "__main__":
    main()
