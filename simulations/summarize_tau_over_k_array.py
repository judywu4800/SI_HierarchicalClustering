"""Combine tau-over-K job-array outputs and select tau."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from select_tau_over_k import summarize_and_select


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taus", nargs="+", type=float, required=True)
    parser.add_argument("--k-min", type=int, required=True)
    parser.add_argument("--k-max", type=int, required=True)
    parser.add_argument("--B", dest="repeats", type=int, required=True)
    parser.add_argument(
        "--weighting",
        choices=["min", "uniform", "inverse-k", "custom"],
        default="inverse-k",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        help="Custom weights ordered from k-min through k-max.",
    )
    parser.add_argument(
        "--tasks-dir",
        type=Path,
        help="Directory containing task_*.csv files. Defaults to OUTDIR/tasks.",
    )
    parser.add_argument("--outdir", type=Path, required=True)
    return parser.parse_args()


def plot_selection(summary: pd.DataFrame, tau_star: float, path: Path) -> None:
    """Plot the integrated loss and Equation (24) second-order score."""
    tau = summary["tau"].to_numpy(dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(tau, summary["R_hat"], marker="o")
    axes[0].axvline(
        tau_star, color="tab:red", linestyle="--", label=f"selected tau={tau_star:g}"
    )
    axes[0].set(
        xlabel="tau",
        ylabel="K-integrated mean WCSS/TSS",
        title="Clustering loss over tau",
    )
    axes[0].legend()

    axes[1].plot(tau, summary["U"], marker="o")
    axes[1].axvline(tau_star, color="tab:red", linestyle="--")
    axes[1].set(
        xlabel="tau",
        ylabel="U(tau)",
        title="Second-order selection score",
    )
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    taus = np.unique(np.asarray(args.taus, dtype=float))
    n_ks = args.k_max - args.k_min + 1
    expected = len(taus) * n_ks * args.repeats
    tasks_dir = args.tasks_dir if args.tasks_dir is not None else args.outdir / "tasks"
    files = sorted(tasks_dir.glob("task_*.csv"))
    fits = pd.concat((pd.read_csv(path) for path in files), ignore_index=True)
    fits = fits[
        fits["tau"].isin(taus)
        & fits["K"].between(args.k_min, args.k_max)
    ].copy()
    if len(fits) != expected:
        raise RuntimeError(
            f"Expected {expected} matching task files, found {len(fits)}."
        )
    if fits["task_id"].duplicated().any():
        raise RuntimeError("Task IDs are duplicated; refusing to summarize.")

    expected_ks = np.arange(args.k_min, args.k_max + 1)
    observed_taus = np.sort(fits["tau"].unique())
    observed_ks = np.sort(fits["K"].unique())
    counts = fits.groupby(["tau", "K"]).size().to_numpy()
    if (
        not np.allclose(observed_taus, taus)
        or not np.array_equal(observed_ks, expected_ks)
        or not np.all(counts == args.repeats)
    ):
        raise RuntimeError("Task files do not match the requested tau/K/B grid.")

    tau_star, by_k, summary = summarize_and_select(
        fits, args.weighting, args.weights
    )
    args.outdir.mkdir(parents=True, exist_ok=True)
    fits.sort_values("task_id").to_csv(args.outdir / "tau_k_fits.csv", index=False)
    by_k.to_csv(args.outdir / "tau_k_summary.csv", index=False)
    summary.to_csv(args.outdir / "tau_summary.csv", index=False)
    (args.outdir / "selected_tau.txt").write_text(f"{tau_star:g}\n")
    plot_selection(summary, tau_star, args.outdir / "tau_selection_over_k.png")

    print(f"selected_tau={tau_star:g}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
