"""Plot a 1x4 uniform Q-Q grid after selecting tau over K."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kstest


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results" / "raw" / "select_tau_over_K_val",
        help="Base directory containing the parameter-specific folders.",
    )
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--p", type=int, default=2)
    parser.add_argument("--K", type=int, default=2)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    linkages = ["complete", "average", "single", "minimax"]
    linkage_titles = ["Complete", "Average", "Single", "Minimax"]
    letters = ["(a)", "(b)", "(c)", "(d)"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharex=True, sharey=True)

    for col_idx, (ax, linkage, linkage_title) in enumerate(
        zip(axes, linkages, linkage_titles)
    ):
        pattern = f"{linkage}_n{args.n}_p{args.p}_K{args.K}_*/trial_results.csv"
        trial_files = sorted(args.results_dir.glob(pattern))
        if len(trial_files) != 1:
            raise ValueError(
                f"Expected exactly one result for {linkage}; found {len(trial_files)} "
                f"matching {args.results_dir / pattern}."
            )
        results = pd.read_csv(trial_files[0])
        print(f"{linkage}: source={trial_files[0].parent.name}, total={len(results)}")
        pvalues = results["pvalue"].to_numpy(dtype=float)
        pvalues = np.sort(pvalues[np.isfinite(pvalues)])
        if len(pvalues) == 0:
            raise RuntimeError(f"No finite p-values found for {linkage} linkage.")

        theoretical = (np.arange(1, len(pvalues) + 1) - 0.5) / len(pvalues)
        ks_result = kstest(pvalues, "uniform")
        print(
            f"{linkage}: finite={len(pvalues)}, "
            f"KS statistic={ks_result.statistic:.6g}, "
            f"KS p-value={ks_result.pvalue:.6g}"
        )

        ax.scatter(theoretical, pvalues, s=18, alpha=0.8, color="tab:blue")
        ax.plot([0, 1], [0, 1], "--", color="black", linewidth=1.2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Theoretical quantiles", fontsize=12)
        ax.set_title(f"{letters[col_idx]} {linkage_title} (K={args.K})", fontsize=13)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.tick_params(labelsize=10)

    axes[0].set_ylabel("Observed p-value quantiles", fontsize=12)
    plt.tight_layout(rect=[0, 0.01, 1, 0.97])
    output = args.output or (
        REPO_ROOT/ "results" / "figures" / f"tau_selection_over_k_qq_n{args.n}_p{args.p}_K{args.K}.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved figure: {output.resolve()}")


if __name__ == "__main__":
    main()
