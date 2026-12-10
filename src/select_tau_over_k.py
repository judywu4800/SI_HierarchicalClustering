"""Select tau by averaging randomized clustering quality over a range of K.

For every candidate (tau, K), randomized clustering is fit B times. By default,
take the minimum WCSS/TSS over K within each repeat, then average over B.
The uniform, inverse-k, and custom modes retain the previous weighted rule.
The selected tau maximizes the second-order score used by Equation (24).

Example
-------
python src/select_tau_over_k.py \
    --taus 0.025 0.05 0.1 0.25 0.5 1 5 \
    --k-min 2 --k-max 10 --B 50 --weighting min
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from rand_hclust import AgglomerativeClustering  # noqa: E402


def make_weights(
    ks: np.ndarray,
    weighting: str,
    custom_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Return normalized weights for the requested K values."""
    if weighting == "uniform":
        raw = np.ones(len(ks), dtype=float)
    elif weighting == "inverse-k":
        raw = 1.0 / ks
    elif weighting == "custom":
        if custom_weights is None:
            raise ValueError("custom weighting requires --weights.")
        raw = np.asarray(custom_weights, dtype=float)
        if len(raw) != len(ks):
            raise ValueError(
                f"Expected {len(ks)} custom weights for K={ks.tolist()}, "
                f"but received {len(raw)}."
            )
        if np.any(~np.isfinite(raw)) or np.any(raw < 0) or raw.sum() <= 0:
            raise ValueError("Custom weights must be finite, nonnegative, and not all zero.")
    else:
        raise ValueError(f"Unknown weighting rule: {weighting}")
    return raw / raw.sum()


def evaluate_tau_k_grid(
    X: np.ndarray,
    taus: np.ndarray,
    ks: np.ndarray,
    repeats: int,
    linkage: str,
    seed: int,
) -> pd.DataFrame:
    """Independently fit every (tau, K) combination ``repeats`` times."""
    tss = float(np.sum((X - X.mean(axis=0)) ** 2))
    if tss <= 0:
        raise ValueError("TSS must be positive.")

    # A distinct reproducible seed is used for every (tau, K, repeat) fit.
    seed_sequence = np.random.SeedSequence(seed)
    child_seeds = iter(seed_sequence.spawn(len(taus) * len(ks) * repeats))
    rows: list[dict] = []

    for tau in taus:
        for k in ks:
            for repeat in range(repeats):
                fit_seed = int(next(child_seeds).generate_state(1)[0])
                model = AgglomerativeClustering(
                    X,
                    tau=float(tau),
                    n_clusters=int(k),
                    linkage=linkage,
                    random_state=fit_seed,
                )
                model.fit(dendrogram=False)
                wcss = float(model.compute_wcss())
                rows.append(
                    {
                        "tau": float(tau),
                        "K": int(k),
                        "repeat": repeat,
                        "seed": fit_seed,
                        "WCSS": wcss,
                        "TSS": tss,
                        "WCSS_TSS": wcss / tss,
                    }
                )

    return pd.DataFrame(rows)


def summarize_and_select(
    fits: pd.DataFrame,
    weighting: str = "min",
    custom_weights: np.ndarray | None = None,
) -> tuple[float, pd.DataFrame, pd.DataFrame]:
    """Aggregate over K (min within each repeat by default), then over repeats."""
    by_k = (
        fits.groupby(["tau", "K"], as_index=False)
        .agg(
            mean_WCSS_TSS=("WCSS_TSS", "mean"),
            sd_WCSS_TSS=("WCSS_TSS", "std"),
            B=("WCSS_TSS", "size"),
        )
        .sort_values(["tau", "K"])
        .reset_index(drop=True)
    )

    if weighting == "min":
        # Algorithm 4: minimum across K within b, THEN mean across b.
        # Never take the minimum of the per-K repetition averages.
        if fits.duplicated(["tau", "repeat", "K"]).any():
            raise ValueError("Expected one fit per (tau, repeat, K) for one data set.")
        grid = fits.pivot(index=["tau", "repeat"], columns="K", values="WCSS_TSS")
        if not np.isfinite(grid.to_numpy()).all():
            raise ValueError("Each (tau, repeat) must have finite scores for every K.")
        per_repeat = grid.min(axis=1).rename("min_WCSS_TSS").reset_index()
        summary = (
            per_repeat.groupby("tau", as_index=False)
            .agg(R_hat=("min_WCSS_TSS", "mean"))
            .sort_values("tau")
            .reset_index(drop=True)
        )
    else:
        ks = np.sort(by_k["K"].unique()).astype(int)
        weights = make_weights(ks, weighting, custom_weights)
        weight_map = dict(zip(ks, weights))
        by_k["weight"] = by_k["K"].map(weight_map)
        by_k["weighted_mean"] = by_k["weight"] * by_k["mean_WCSS_TSS"]
    
        summary = (
            by_k.groupby("tau", as_index=False)
            .agg(R_hat=("weighted_mean", "sum"))
            .sort_values("tau")
            .reset_index(drop=True)
        )

    if len(summary) < 3:
        raise ValueError("At least three distinct tau values are required.")

    x = summary["tau"].to_numpy(dtype=float)
    y = summary["R_hat"].to_numpy(dtype=float)
    if np.any(np.diff(x) <= 0):
        raise ValueError("Tau values must be distinct and strictly increasing.")

    delta_r = np.diff(y) / np.diff(x)
    u_score = np.full(len(x), np.nan, dtype=float)
    u_score[1:-1] = (delta_r[1:] - delta_r[:-1]) / (x[2:] - x[:-2])
    best_index = int(np.nanargmax(u_score))

    summary["delta_R"] = np.r_[delta_r, np.nan]
    summary["U"] = u_score
    summary["selected"] = False
    summary.loc[best_index, "selected"] = True
    return float(x[best_index]), by_k, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--taus",
        nargs="+",
        type=float,
        default=[0.025, 0.05, 0.1, 0.25, 0.5, 1, 5],
    )
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=10)
    parser.add_argument("--B", "--repeats", dest="repeats", type=int, default=50)
    parser.add_argument(
        "--weighting",
        choices=["min", "uniform", "inverse-k", "custom"],
        default="min",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        help="Custom weights ordered from k-min through k-max.",
    )
    parser.add_argument("--linkage", default="complete")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--p", type=int, default=10)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data",
        type=Path,
        help="Optional CSV data matrix. If omitted, Gaussian null data are generated.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=REPO_ROOT / "results" / "tau_selection_over_k",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    taus = np.unique(np.asarray(args.taus, dtype=float))
    if len(taus) < 3 or np.any(taus <= 0):
        raise ValueError("Provide at least three distinct positive tau values.")
    if args.repeats < 1:
        raise ValueError("B must be positive.")

    if args.data is None:
        rng = np.random.default_rng(args.seed)
        X = rng.normal(loc=0.0, scale=args.sigma, size=(args.n, args.p))
    else:
        X = pd.read_csv(args.data).to_numpy(dtype=float)

    if X.ndim != 2 or X.shape[0] < 3:
        raise ValueError("X must be a two-dimensional matrix with at least 3 rows.")
    if not (2 <= args.k_min <= args.k_max < X.shape[0]):
        raise ValueError("Require 2 <= k-min <= k-max < number of observations.")
    ks = np.arange(args.k_min, args.k_max + 1, dtype=int)

    selection_seed = int(
        np.random.SeedSequence([args.seed, 1]).generate_state(1)[0]
    )
    fits = evaluate_tau_k_grid(
        X=X,
        taus=taus,
        ks=ks,
        repeats=args.repeats,
        linkage=args.linkage,
        seed=selection_seed,
    )
    tau_star, by_k, summary = summarize_and_select(
        fits, args.weighting, args.weights
    )

    args.outdir.mkdir(parents=True, exist_ok=True)
    fits.to_csv(args.outdir / "tau_k_fits.csv", index=False)
    by_k.to_csv(args.outdir / "tau_k_summary.csv", index=False)
    summary.to_csv(args.outdir / "tau_summary.csv", index=False)

    print(f"selected_tau={tau_star:g}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
