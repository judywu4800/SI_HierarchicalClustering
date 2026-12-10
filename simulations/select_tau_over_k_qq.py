"""Check null p-value uniformity after selecting tau over a range of K.

Each trial generates X, selects tau on X using select_tau_over_k, and computes
an inference p-value on the same X. Selection takes the minimum WCSS/TSS over K within each repetition, then
averages over repetitions before maximizing Equation (24) (default min mode).
The p-value does not additionally correct for tau selection.

Example (run from the repository root):
    python simulations/select_tau_over_k_qq.py --k-min 2 --k-max 10 \
        --weighting min --B 50 --qq-trials 100 --K 2

Selection K values (--k-min/--k-max) are separate from inference K (--K).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import kstest


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from rand_hclust import AgglomerativeClustering
from utils import generate_null_data, naive_p_value_random_pair
from select_tau_over_k import evaluate_tau_k_grid, summarize_and_select, make_weights


def run_adaptive_tau_trial(
    trial: int,
    seed: int,
    n: int,
    p: int,
    sigma: float,
    taus: np.ndarray,
    selection_repeats: int,
    n_clusters: int,
    linkage: str,
    ks: np.ndarray,
    weighting: str,
    custom_weights: list[float] | None,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate X, select tau on X, and calculate a p-value on the same X."""
    seed_sequence = np.random.SeedSequence(seed)
    data_seed, selection_seed, inference_seed = seed_sequence.spawn(3)
    rng = np.random.default_rng(data_seed)
    X = generate_null_data(n, p, np.zeros(p), sigma, rng=rng)

    fits = evaluate_tau_k_grid(
        X,
        taus,
        ks,
        selection_repeats,
        linkage,
        int(selection_seed.generate_state(1)[0]),
    )
    tau_star, by_k, summary = summarize_and_select(fits, weighting, custom_weights)
    by_k.insert(0, "trial", trial)
    fits.insert(0, "trial", trial)
    summary.insert(0, "trial", trial)

    result = {
        "trial": trial,
        "selected_tau": tau_star,
        "pvalue": np.nan,
        "naive_pvalue": np.nan,
        "status": "unknown failure",
    }
    try:
        result["naive_pvalue"] = naive_p_value_random_pair(X, n_clusters, linkage)
        final_seed = int(inference_seed.generate_state(1)[0])
        model = AgglomerativeClustering(
            X,
            tau=tau_star,
            n_clusters=n_clusters,
            linkage=linkage,
            random_state=final_seed,
        )
        model.fit()
        c1, c2 = model.K_clusters[0], model.K_clusters[1]
        pvalue, _ = model.merge_inference_F_random_pair(c1, c2, limit=50)
        result["pvalue"] = float(pvalue)
        result["status"] = "ok" if np.isfinite(pvalue) else "non-finite p-value"
    except Exception as exc:
        result["status"] = f"{type(exc).__name__}: {exc}"
    return result, fits, summary, by_k


def plot_adaptive_diagnostics(
    trial_summaries: pd.DataFrame,
    trial_results: pd.DataFrame,
    path: Path,
) -> None:
    """Plot the across-trial metric curve and selected-tau frequencies."""
    curve = trial_summaries.groupby("tau", as_index=False).agg(
        mean_metric=("R_hat", "mean"),
        sd_metric=("R_hat", "std"),
    )
    counts = trial_results["selected_tau"].value_counts().sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].errorbar(
        curve["tau"], curve["mean_metric"], yerr=curve["sd_metric"].fillna(0),
        marker="o", capsize=3,
    )
    axes[0].set(
        xlabel="tau",
        ylabel="Aggregated WCSS/TSS (mean across trials)",
        title="Tau selection over K",
    )
    axes[1].bar(counts.index.astype(str), counts.to_numpy())
    axes[1].set(
        xlabel="selected tau",
        ylabel="number of trials",
        title="Equation (24) tau selections",
    )
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_adaptive_uniform_qq(pvalues: np.ndarray, path: Path) -> None:
    """Q-Q plot when the selected tau can differ from trial to trial."""
    finite = np.asarray(pvalues, dtype=float)
    finite = finite[np.isfinite(finite)]
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    if len(finite):
        observed = np.sort(finite)
        expected = (np.arange(1, len(observed) + 1) - 0.5) / len(observed)
        ax.scatter(expected, observed, s=18, alpha=0.75)
    else:
        ax.text(0.5, 0.5, "No finite p-values", ha="center", va="center")
    ax.plot([0, 1], [0, 1], "--", color="tab:red", lw=1.5)
    ax.set(
        xlim=(0, 1), ylim=(0, 1),
        xlabel="Theoretical Uniform(0,1) quantiles",
        ylabel="Observed p-value quantiles",
        title=f"Adaptive-tau p-value Q-Q plot (n={len(finite)})",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taus", nargs="+", type=float, default=[0.025, 0.05, 0.1, 0.25, 0.5, 1, 5])
    parser.add_argument("--selection-repeats", "--B", "--t", dest="selection_repeats", type=int, default=50)
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=5)
    parser.add_argument("--weighting", choices=["min", "uniform", "inverse-k", "custom"], default="min")
    parser.add_argument("--weights", nargs="+", type=float,
                        help="Custom weights ordered from k-min through k-max.")
    parser.add_argument("--qq-trials", type=int, default=100)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--p", type=int, default=10)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--clusters", "--K", dest="clusters", type=int, default=2)
    parser.add_argument("--linkage", default="complete")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=Path, default=REPO_ROOT / "results" / "tau_selection_over_k_qq")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    taus = np.unique(np.asarray(args.taus, dtype=float))
    if len(taus) < 3 or np.any(~np.isfinite(taus)) or np.any(taus <= 0):
        raise ValueError("Provide at least three distinct finite positive tau values.")
    if args.n < 3 or args.p < 1 or not np.isfinite(args.sigma) or args.sigma <= 0:
        raise ValueError("Require n >= 3, p >= 1, and finite sigma > 0.")
    if not 2 <= args.k_min <= args.k_max < args.n:
        raise ValueError("Require 2 <= k-min <= k-max < n.")
    if not 2 <= args.clusters < args.n:
        raise ValueError("Require 2 <= inference K < n.")
    ks = np.arange(args.k_min, args.k_max + 1, dtype=int)
    if args.weighting != "min":
        make_weights(ks, args.weighting, args.weights)
    if args.selection_repeats < 1 or args.qq_trials < 1:
        raise ValueError("selection-repeats and qq-trials must both be positive.")

    args.outdir.mkdir(parents=True, exist_ok=True)
    main_seed = np.random.SeedSequence(args.seed)
    trial_seeds = [int(s.generate_state(1)[0]) for s in main_seed.spawn(args.qq_trials)]
    outputs = Parallel(n_jobs=args.n_jobs)(
        delayed(run_adaptive_tau_trial)(
            trial=i,
            seed=trial_seeds[i],
            n=args.n,
            p=args.p,
            sigma=args.sigma,
            taus=taus,
            selection_repeats=args.selection_repeats,
            n_clusters=args.clusters,
            linkage=args.linkage,
            ks=ks,
            weighting=args.weighting,
            custom_weights=args.weights,
        )
        for i in range(args.qq_trials)
    )
    trial_results = pd.DataFrame([item[0] for item in outputs])
    all_fits = pd.concat([item[1] for item in outputs], ignore_index=True)
    all_summaries = pd.concat([item[2] for item in outputs], ignore_index=True)
    all_by_k = pd.concat([item[3] for item in outputs], ignore_index=True)
    all_by_k.to_csv(args.outdir / "tau_k_summary_by_trial.csv", index=False)
    trial_results.to_csv(args.outdir / "trial_results.csv", index=False)
    all_fits.to_csv(args.outdir / "tau_k_fit_repeats.csv", index=False)
    all_summaries.to_csv(args.outdir / "tau_summary_by_trial.csv", index=False)

    plot_adaptive_diagnostics(
        all_summaries,
        trial_results,
        args.outdir / "tau_selection_across_trials.png",
    )
    finite = trial_results.loc[np.isfinite(trial_results["pvalue"]), "pvalue"].to_numpy()
    plot_adaptive_uniform_qq(
        finite,
        args.outdir / f"pvalue_uniform_qq_n{args.n}_p{args.p}_K_{args.clusters}.png",
    )
    ks_statistic, ks_pvalue = (np.nan, np.nan)
    if len(finite):
        ks = kstest(finite, "uniform")
        ks_statistic, ks_pvalue = float(ks.statistic), float(ks.pvalue)
    pd.DataFrame(
        [{
            "finite_pvalues": len(finite),
            "requested_trials": args.qq_trials,
            "mean_pvalue": float(np.mean(finite)) if len(finite) else np.nan,
            "ks_statistic": ks_statistic,
            "ks_pvalue": ks_pvalue,
            "tau_selection_corrected_in_pvalue": False,
        }]
    ).to_csv(args.outdir / "uniformity_summary.csv", index=False)

    print(f"Finite p-values: {len(finite)}/{args.qq_trials}")
    print("Selected tau counts:")
    print(trial_results["selected_tau"].value_counts().sort_index().to_string())
    print(f"KS test vs Uniform(0,1): statistic={ks_statistic:.4g}, p={ks_pvalue:.4g}")
    print(f"Outputs: {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
