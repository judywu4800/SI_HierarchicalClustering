"""Plot conditional-power diagnostics against effect size.

The script produces four figures for a requested K:
  1. conditional power: #reject / #trials with a non-missing test result;
  2. recovery rate;
  3. mean ARI;
  4. overall rejection rate: #reject / #all trials.

All x-axes use effect size.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator
from scipy.stats import norm


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
BASE_PATH = None
OUTPUT_DIR = None

DATASETS = {
    "cond_power_es": "cond_power_es_true_sig11",
    "cond_power_es_ari": "cond_power_es_ari_true_sig11",
}

LINKAGES = ["Complete", "Average", "Single", "Minimax"]
LETTERS = ["(a)", "(b)", "(c)", "(d)"]

METHODS = {
    "RC(3)": {
        "filename": "reject_effect_size_K{K}_{linkage}.csv",
        "color": "#7B9669",
        "marker": "o",
        "linestyle": "-",
        "tau": 0.1,
    },
    "Gao et al.": {
        "filename": "rejection_es_gao_K{K}_{linkage}.csv",
        "color": "#F7B718",
        "marker": "s",
        "linestyle": "--",
    },
    "Yun and Barber": {
        "filename": "rejection_es_barber_K{K}_{linkage}.csv",
        "color": "#B069DB",
        "marker": "d",
        "linestyle": "--",
    },
    "Fission": {
        "filename": "fission_reject_effect_size_K{K}_{linkage}.csv",
        "color": "#E6ACD1",
        "marker": "o",
        "linestyle": "-",
    },
}


def load_method_data(k, linkage, spec):
    path = os.path.join(
        BASE_PATH, spec["filename"].format(K=k, linkage=linkage)
    )
    if not os.path.exists(path):
        print(f"Missing file: {path}")
        return None

    df = pd.read_csv(path)
    if "tau" in spec:
        if "tau" not in df.columns:
            print(f"Missing tau column: {path}")
            return None
        df = df[np.isclose(pd.to_numeric(df["tau"], errors="coerce"), spec["tau"])]

    if df.empty:
        print(f"No usable rows: {path}")
        return None
    return df


def find_column(df, candidates, quantity):
    for column in candidates:
        if column in df.columns:
            return column
    raise ValueError(f"No {quantity} column found. Columns: {df.columns.tolist()}")


def effect_size_summary(
    df,
    ycol,
    *,
    min_count=3,
    missing_y="drop",
    proportion=False,
    alpha=0.05,
):
    """Use the same equal-width effect-size binning as plot_cond_power.py."""
    data = df[["effect_size", ycol]].copy()
    data["effect_size"] = pd.to_numeric(data["effect_size"], errors="coerce")
    data[ycol] = pd.to_numeric(data[ycol], errors="coerce")
    data = data.dropna(subset=["effect_size"])
    if missing_y == "zero":
        data[ycol] = data[ycol].fillna(0.0)
    else:
        data = data.dropna(subset=[ycol])

    if data.empty:
        return pd.DataFrame()

    n_bins = 8
    x_min, x_max = data["effect_size"].min(), data["effect_size"].max()
    edges = np.linspace(x_min, x_max, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    data["bin"] = pd.cut(
        data["effect_size"], bins=edges, include_lowest=True,
        right=True, labels=False
    )
    data = data.dropna(subset=["bin"])
    data["bin"] = data["bin"].astype(int)
    summary = data.groupby("bin", as_index=False).agg(
        mean=(ycol, "mean"), count=(ycol, "size"), std=(ycol, "std")
    )
    summary["x"] = summary["bin"].map(dict(enumerate(centers)))
    summary = summary[
        summary["mean"].notna() & (summary["count"] >= min_count)
    ].copy()
    if summary.empty:
        return summary

    z = norm.ppf(1 - alpha / 2)
    if proportion:
        se = np.sqrt(summary["mean"] * (1 - summary["mean"]) / summary["count"])
        summary["lower"] = np.maximum(0, summary["mean"] - z * se)
        summary["upper"] = np.minimum(1, summary["mean"] + z * se)
    else:
        se = summary["std"].fillna(0) / np.sqrt(summary["count"])
        summary["lower"] = summary["mean"] - z * se
        summary["upper"] = summary["mean"] + z * se
    return summary.sort_values("x")


def joint_power_by_delta(df, alpha=0.05):
    """Compute #(reject and recovered) / #all trials for each delta."""
    data = df[["delta", "reject"]].copy()
    data["delta"] = pd.to_numeric(data["delta"], errors="coerce")
    data["reject"] = pd.to_numeric(data["reject"], errors="coerce").fillna(0.0)
    data = data.dropna(subset=["delta"])
    summary = data.groupby("delta", as_index=False).agg(
        mean=("reject", "mean"), count=("reject", "size")
    )
    summary["x"] = summary["delta"]
    z = norm.ppf(1 - alpha / 2)
    se = np.sqrt(summary["mean"] * (1 - summary["mean"]) / summary["count"])
    summary["lower"] = np.maximum(0, summary["mean"] - z * se)
    summary["upper"] = np.minimum(1, summary["mean"] + z * se)
    return summary.sort_values("x")


def mean_by_delta(df, ycol):
    """Match plot_cond_power.py: group by delta and take the mean."""
    data = df[["delta", ycol]].copy()
    data["delta"] = pd.to_numeric(data["delta"], errors="coerce")
    data[ycol] = pd.to_numeric(data[ycol], errors="coerce")
    data = data.dropna(subset=["delta", ycol])
    summary = (
        data.groupby("delta", as_index=False)[ycol]
        .mean()
        .rename(columns={"delta": "x", ycol: "mean"})
    )
    return summary.sort_values("x")


def add_shared_legend(fig, axes, anchor_y=-0.02):
    handles_by_label = {}
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        handles_by_label.update(zip(labels, handles))
    labels = [label for label in METHODS if label in handles_by_label]
    fig.legend(
        [handles_by_label[label] for label in labels],
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, anchor_y),
        ncol=4,
        fontsize=13,
        frameon=False,
    )


def make_plot(k, metric, ylabel, output_name, *, proportion=False,
              missing_y="drop", x_axis="effect_size", show_ci=True):
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=True)

    for index, (ax, linkage) in enumerate(zip(axes, LINKAGES)):
        ax.set_title(f"{LETTERS[index]} {linkage} (K={k})", fontsize=13)
        ax.set_xlabel("Effect size" if x_axis == "effect_size" else r"$\delta$",
                      fontsize=12)
        if x_axis == "effect_size":
            ax.xaxis.set_major_locator(MultipleLocator(1))
        if index == 0:
            ax.set_ylabel(ylabel, fontsize=12)
        ax.grid(True, linestyle="--", alpha=0.4)

        for label, spec in METHODS.items():
            df = load_method_data(k, linkage, spec)
            if df is None:
                continue

            if metric == "recovery":
                ycol = find_column(
                    df,
                    ["recover", "recovered", "recovery", "recovery_rate",
                     "perfect_recovery", "is_recovered"],
                    "recovery",
                )
            elif metric == "ari":
                ycol = find_column(
                    df, ["ARI", "ari", "ARI_score", "adjusted_rand_index"], "ARI"
                )
            else:
                ycol = "reject"

            if x_axis == "delta":
                if metric == "joint_power":
                    summary = joint_power_by_delta(df)
                else:
                    summary = mean_by_delta(df, ycol)
            else:
                summary = effect_size_summary(
                    df,
                    ycol,
                    missing_y=missing_y,
                    proportion=proportion,
                )
            if summary.empty:
                continue

            plot_kwargs = dict(
                marker=spec["marker"], linestyle=spec["linestyle"],
                color=spec["color"], label=label
            )
            if show_ci:
                yerr = np.vstack([
                    summary["mean"] - summary["lower"],
                    summary["upper"] - summary["mean"],
                ])
                ax.errorbar(
                    summary["x"], summary["mean"], yerr=yerr,
                    capsize=3, **plot_kwargs
                )
            else:
                ax.plot(summary["x"], summary["mean"], **plot_kwargs)

        if not ax.lines:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    color="gray", transform=ax.transAxes)
        if proportion or metric in {"recovery", "ari"}:
            ax.set_ylim(-0.02, 1.05)

    add_shared_legend(fig, axes)
    fig.tight_layout(rect=[0, 0.08, 1, 1])

    # Use the Complete panel's x-axis for every conditional-power panel.
    if metric == "conditional_power" and x_axis == "effect_size":
        fig.canvas.draw()
        reference_xlim = axes[0].get_xlim()
        reference_ticks = axes[0].get_xticks()
        for ax in axes[1:]:
            ax.set_xticks(reference_ticks)
            ax.set_xlim(reference_xlim)

    save_path = os.path.join(OUTPUT_DIR, output_name.format(K=k))
    fig.savefig(save_path, bbox_inches="tight", dpi=400, pad_inches=0.02)
    plt.close(fig)
    print(f"Saved figure to {save_path}")


def make_power_recovery_combined_plot(k):
    """Create a 2x4 figure with conditional power above recovery rate."""
    fig, axes = plt.subplots(2, 4, figsize=(14, 8), sharey="row")
    panel_letters = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)"]
    row_settings = [
        ("conditional_power", "Conditional power", "effect_size"),
        ("recovery", "Recovery rate", "delta"),
    ]

    for row_index, (metric, ylabel, x_axis) in enumerate(row_settings):
        for col_index, linkage in enumerate(LINKAGES):
            panel_index = row_index * len(LINKAGES) + col_index
            ax = axes[row_index, col_index]
            ax.set_title(
                f"{panel_letters[panel_index]} {linkage} (K={k})", fontsize=13
            )
            ax.set_xlabel("Effect size" if x_axis == "effect_size" else r"$\delta$",
                          fontsize=12)
            if x_axis == "effect_size":
                ax.xaxis.set_major_locator(MultipleLocator(1))
            if col_index == 0:
                ax.set_ylabel(ylabel, fontsize=12)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.set_ylim(-0.02, 1.05)

            for label, spec in METHODS.items():
                df = load_method_data(k, linkage, spec)
                if df is None:
                    continue

                if metric == "recovery":
                    ycol = find_column(
                        df,
                        ["recover", "recovered", "recovery", "recovery_rate",
                         "perfect_recovery", "is_recovered"],
                        "recovery",
                    )
                else:
                    ycol = "reject"

                if x_axis == "delta":
                    summary = mean_by_delta(df, ycol)
                else:
                    summary = effect_size_summary(
                        df,
                        ycol,
                        missing_y="drop",
                        proportion=True,
                    )
                if summary.empty:
                    continue

                plot_kwargs = dict(
                    marker=spec["marker"], linestyle=spec["linestyle"],
                    color=spec["color"], label=label
                )
                if x_axis == "effect_size":
                    ax.errorbar(
                        summary["x"],
                        summary["mean"],
                        yerr=[
                            summary["mean"] - summary["lower"],
                            summary["upper"] - summary["mean"],
                        ],
                        capsize=3,
                        **plot_kwargs,
                    )
                else:
                    ax.plot(summary["x"], summary["mean"], **plot_kwargs)

            if not ax.lines:
                ax.text(
                    0.5, 0.5, "No data", ha="center", va="center",
                    fontsize=12, color="gray", transform=ax.transAxes
                )

    add_shared_legend(fig, axes.flat, anchor_y=0.025)
    fig.tight_layout(rect=[0, 0.07, 1, 1])

    # Keep all conditional-power panels on the Complete panel's x-axis scale.
    fig.canvas.draw()
    reference_xlim = axes[0, 0].get_xlim()
    reference_ticks = axes[0, 0].get_xticks()
    for col_index in range(1, len(LINKAGES)):
        axes[0, col_index].set_xticks(reference_ticks)
        axes[0, col_index].set_xlim(reference_xlim)

    save_path = os.path.join(
        OUTPUT_DIR, f"cond_power_vs_ES_and_recovery_vs_delta_K{k}_linkages.png"
    )
    fig.savefig(save_path, bbox_inches="tight", dpi=400, pad_inches=0.02)
    plt.close(fig)
    print(f"Saved figure to {save_path}")


def main():
    global BASE_PATH, OUTPUT_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument("--K", type=int, required=True)
    parser.add_argument(
        "--dataset",
        choices=DATASETS,
        default="cond_power_es",
        help="Subfolder under results/raw to use (default: cond_power_es)",
    )
    args = parser.parse_args()

    BASE_PATH = os.path.join(REPO_ROOT, "results", "raw", args.dataset)
    OUTPUT_DIR = os.path.join(
        REPO_ROOT, "results", "figures", DATASETS[args.dataset]
    )
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    make_plot(
        args.K,
        "conditional_power",
        "Conditional power",
        "cond_power_vs_ES_K{K}_linkages.png",
        proportion=True,
        missing_y="drop",
    )
    make_plot(
        args.K,
        "recovery",
        "Recovery rate",
        "recovery_rate_vs_ES_K{K}_linkages.png",
        proportion=True,
    )
    make_plot(
        args.K,
        "recovery",
        "Recovery rate",
        "recovery_rate_vs_delta_K{K}_linkages.png",
        proportion=True,
        x_axis="delta",
        show_ci=False,
    )
    make_plot(
        args.K,
        "ari",
        "ARI",
        "ARI_vs_ES_K{K}_linkages.png",
    )
    make_plot(
        args.K,
        "joint_power",
        "#(reject and recovered) / #all trials",
        "power_product_vs_delta_K{K}_linkages.png",
        proportion=True,
        missing_y="zero",
        x_axis="delta",
    )
    make_power_recovery_combined_plot(args.K)


if __name__ == "__main__":
    main()
