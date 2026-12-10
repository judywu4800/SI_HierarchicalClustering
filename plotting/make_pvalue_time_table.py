"""Create a compact min/mean/median/max p-value runtime table."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_pvalue_time import REPO_ROOT, load_dataset


DEFAULT_DATASETS = ("cond_power_es", "cond_power_es_ari")
RECOVERY_LABELS = {
    "cond_power_es": "exact",
    "cond_power_es_ari": "approximate",
}


def summarize_runtime(data):
    group_columns = [
        "recovery_definition",
        "dataset",
        "method",
        "K",
        "linkage",
    ]

    def summarize_group(group):
        runtime = pd.to_numeric(group["pvalue_time"], errors="coerce")
        runtime = runtime[np.isfinite(runtime) & (runtime >= 0)]
        return pd.Series(
            {
                "median_seconds": runtime.median(),
                "mean_seconds": runtime.mean(),
            }
        )

    table = (
        data.groupby(group_columns, dropna=False, sort=True)
        .apply(summarize_group, include_groups=False)
        .reset_index()
    )
    table = table.sort_values(
        ["recovery_definition", "K", "linkage", "method"]
    ).reset_index(drop=True)
    table = table[
        [
            "recovery_definition",
            "K",
            "linkage",
            "method",
            "median_seconds",
            "mean_seconds",
        ]
    ]
    return table.rename(
        columns={
            "recovery_definition": "Recovery",
            "linkage": "Linkage",
            "method": "Method",
            "median_seconds": "Median time",
            "mean_seconds": "Mean time",
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        help="Dataset folders under results/raw",
    )
    parser.add_argument(
        "--K",
        type=int,
        nargs="+",
        default=[2],
        help="K values to include (default: 2)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            REPO_ROOT
            / "results"
            / "raw"
            / "summary"
            / "pvalue_time"
            / "pvalue_time_table_K2.csv"
        ),
    )
    args = parser.parse_args()

    frames = []
    for dataset in args.datasets:
        recovery_definition = RECOVERY_LABELS.get(dataset, dataset)
        frames.append(load_dataset(dataset, recovery_definition))

    combined = pd.concat(frames, ignore_index=True)
    combined = combined[combined["K"].isin(args.K)]
    if combined.empty:
        raise ValueError(f"No timing rows found for K={args.K}")
    table = summarize_runtime(combined)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)

    print("\nP-value runtime summary (seconds):")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nSaved table: {args.output.resolve()}")


if __name__ == "__main__":
    main()
