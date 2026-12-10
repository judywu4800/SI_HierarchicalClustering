"""Summarize p-value runtimes from exact and approximate power datasets."""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
FILE_PATTERN = re.compile(r"_K(?P<K>\d+)_(?P<linkage>[^.]+)\.csv$")


def identify_method(path, df):
    if "method" in df.columns:
        method = df["method"].dropna()
        if not method.empty:
            return str(method.iloc[0])
    name = path.name.lower()
    if "barber" in name:
        return "Barber"
    if "gao" in name:
        return "Gao"
    if name.startswith("reject_effect_size"):
        return "Randomized"
    if "fission" in name:
        return "Fission"
    return path.stem


def summarize_values(data, group_columns):
    def one_group(group):
        runtime = pd.to_numeric(group["pvalue_time"], errors="coerce")
        valid = runtime[np.isfinite(runtime) & (runtime >= 0)]
        return pd.Series({
            "n_total": len(group),
            "n_timed": len(valid),
            "timed_fraction": len(valid) / len(group) if len(group) else np.nan,
            "mean_seconds": valid.mean(),
            "median_seconds": valid.median(),
            "sd_seconds": valid.std(ddof=1),
            "q25_seconds": valid.quantile(0.25),
            "q75_seconds": valid.quantile(0.75),
            "p05_seconds": valid.quantile(0.05),
            "p95_seconds": valid.quantile(0.95),
            "total_seconds": valid.sum(),
        })

    result = (
        data.groupby(group_columns, dropna=False, sort=True)
        .apply(one_group, include_groups=False)
        .reset_index()
    )
    result[["n_total", "n_timed"]] = result[["n_total", "n_timed"]].astype("int64")
    return result


def load_dataset(dataset, recovery_definition):
    dataset_dir = REPO_ROOT / "results" / "raw" / dataset
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    frames = []
    skipped = []
    for path in sorted(dataset_dir.glob("*.csv")):
        header = pd.read_csv(path, nrows=0)
        if "pvalue_time" not in header.columns:
            skipped.append(path.name)
            continue

        usecols = ["pvalue_time"]
        for optional in ("delta", "method"):
            if optional in header.columns:
                usecols.append(optional)
        df = pd.read_csv(path, usecols=usecols)

        match = FILE_PATTERN.search(path.name)
        if match is None:
            print(f"Skipping unrecognized filename: {path}")
            continue

        df["dataset"] = dataset
        df["recovery_definition"] = recovery_definition
        df["method"] = identify_method(path, df)
        df["K"] = int(match.group("K"))
        df["linkage"] = match.group("linkage").lower()
        df["source_file"] = path.name
        if "delta" not in df.columns:
            df["delta"] = np.nan
        frames.append(df)

    if skipped:
        print(
            f"{dataset}: skipped {len(skipped)} CSV file(s) without "
            f"pvalue_time (for example, {skipped[0]})."
        )
    if not frames:
        raise ValueError(f"No CSV files with pvalue_time found in {dataset_dir}")
    return pd.concat(frames, ignore_index=True)


def make_comparison(summary):
    keys = ["method", "K", "linkage"]
    measures = [
        "n_total", "n_timed", "timed_fraction", "mean_seconds",
        "median_seconds", "sd_seconds", "q25_seconds", "q75_seconds",
        "p05_seconds", "p95_seconds", "total_seconds",
    ]
    exact = summary[summary["recovery_definition"] == "exact"][keys + measures]
    approx = summary[summary["recovery_definition"] == "approximate"][keys + measures]
    comparison = exact.merge(
        approx,
        on=keys,
        how="outer",
        suffixes=("_exact", "_approximate"),
        validate="one_to_one",
    )
    comparison["mean_approx_over_exact"] = (
        comparison["mean_seconds_approximate"]
        / comparison["mean_seconds_exact"].replace(0, np.nan)
    )
    comparison["median_approx_over_exact"] = (
        comparison["median_seconds_approximate"]
        / comparison["median_seconds_exact"].replace(0, np.nan)
    )
    return comparison.sort_values(keys).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact-dataset", required=True)
    parser.add_argument("--approximate-dataset", required=True)
    parser.add_argument(
        "--output-folder",
        default="pvalue_time",
        help="Subfolder under results/raw/summary",
    )
    args = parser.parse_args()

    combined = pd.concat(
        [
            load_dataset(args.exact_dataset, "exact"),
            load_dataset(args.approximate_dataset, "approximate"),
        ],
        ignore_index=True,
    )
    combined["pvalue_time"] = pd.to_numeric(
        combined["pvalue_time"], errors="coerce"
    )
    combined["delta"] = pd.to_numeric(combined["delta"], errors="coerce")

    overall = summarize_values(
        combined,
        ["recovery_definition", "dataset", "method", "K", "linkage"],
    )
    by_delta = summarize_values(
        combined,
        ["recovery_definition", "dataset", "method", "K", "linkage", "delta"],
    )
    comparison = make_comparison(overall)

    output_dir = REPO_ROOT / "results" / "raw" / "summary" / args.output_folder
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.exact_dataset}_vs_{args.approximate_dataset}"
    outputs = {
        "overall": output_dir / f"{stem}_overall.csv",
        "by_delta": output_dir / f"{stem}_by_delta.csv",
        "comparison": output_dir / f"{stem}_comparison.csv",
    }
    overall.to_csv(outputs["overall"], index=False)
    by_delta.to_csv(outputs["by_delta"], index=False)
    comparison.to_csv(outputs["comparison"], index=False)

    print("\nOverall p-value runtime summary (seconds):")
    print(
        overall[
            ["recovery_definition", "method", "K", "linkage", "n_timed",
             "mean_seconds", "median_seconds", "q25_seconds", "q75_seconds"]
        ].to_string(index=False)
    )
    for label, path in outputs.items():
        print(f"Saved {label}: {path}")


if __name__ == "__main__":
    main()
