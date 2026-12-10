"""Plot exact and approximate recovery diagnostics in one 4-by-4 figure."""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker
from matplotlib.ticker import MultipleLocator

import plot_cond_power_es as base


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)

LINKAGES = ["Complete", "Average", "Single", "Minimax"]
TIME_LABELS = {
    "RC(3)": "RC(3)",
    "Gao et al.": "Gao",
    "Yun and Barber": "Yun-Barber",
    "Fission": "Fission",
}


def load_data(dataset, k, linkage, spec):
    path = os.path.join(
        REPO_ROOT,
        "results",
        "raw",
        dataset,
        spec["filename"].format(K=k, linkage=linkage),
    )
    if not os.path.exists(path):
        print(f"Missing file: {path}")
        return None

    df = base.pd.read_csv(path)
    if "tau" in spec:
        if "tau" not in df.columns:
            print(f"Missing tau column: {path}")
            return None
        tau = base.pd.to_numeric(df["tau"], errors="coerce")
        df = df[np.isclose(tau, spec["tau"])]

    return None if df.empty else df


def add_figure_legend(fig, axes):
    handles_by_label = {}
    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        handles_by_label.update(zip(labels, handles))
    labels = [label for label in base.METHODS if label in handles_by_label]
    fig.legend(
        [handles_by_label[label] for label in labels],
        labels,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.035),
        ncol=len(labels),
        fontsize=13,
        frameon=False,
    )


def add_time_summary(ax, dataset, k, linkage):
    runtimes = []
    for label, spec in base.METHODS.items():
        df = load_data(dataset, k, linkage, spec)
        if df is None:
            continue
        short_label = TIME_LABELS.get(label, label)
        if "pvalue_time" not in df.columns:
            continue
        runtime = base.pd.to_numeric(df["pvalue_time"], errors="coerce")
        runtime = runtime[np.isfinite(runtime) & (runtime >= 0)]
        if runtime.empty:
            continue
        median_time = runtime.median()
        runtimes.append((short_label, median_time))

    if not runtimes:
        return
    fastest_time = min(median_time for _, median_time in runtimes)
    text_areas = [
        TextArea(
            "Median p-value time (s)",
            textprops={"fontsize": 8, "ha": "right"},
        )
    ]
    for short_label, median_time in runtimes:
        digits = 4 if median_time < 1 else 3
        is_fastest = np.isclose(
            median_time, fastest_time, rtol=1e-12, atol=1e-12
        )
        text_areas.append(
            TextArea(
                f"{short_label}: {median_time:.{digits}f}",
                textprops={
                    "fontsize": 8,
                    "ha": "right",
                    "fontweight": "bold" if is_fastest else "normal",
                },
            )
        )

    summary_box = AnchoredOffsetbox(
        loc="lower right",
        child=VPacker(children=text_areas, align="right", pad=0, sep=1),
        frameon=True,
        pad=0.25,
        borderpad=0.25,
    )
    summary_box.patch.set_boxstyle("round,pad=0.3")
    summary_box.patch.set_facecolor("white")
    summary_box.patch.set_edgecolor("#B0B0B0")
    summary_box.patch.set_alpha(0.88)
    summary_box.set_zorder(10)
    ax.add_artist(summary_box)


def plot_metric(ax, dataset, k, linkage, metric, recovery_definition):
    for label, spec in base.METHODS.items():
        df = load_data(dataset, k, linkage, spec)
        if df is None:
            continue

        if metric == "conditional_power":
            summary = base.effect_size_summary(
                df, "reject", missing_y="drop", proportion=True
            )
        else:
            recovery_candidates = (
                ["ARI>=threshold"]
                if recovery_definition == "approximate"
                else ["recover", "recovered", "recovery", "recovery_rate",
                      "perfect_recovery", "is_recovered"]
            )
            recovery_col = base.find_column(
                df,
                recovery_candidates,
                "recovery",
            )
            summary = base.mean_by_delta(df, recovery_col)

        if summary.empty:
            continue

        plot_kwargs = {
            "marker": spec["marker"],
            "linestyle": spec["linestyle"],
            "color": spec["color"],
            "label": label,
        }
        if metric == "conditional_power":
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


def make_plot(k, exact_dataset, approximate_dataset, output_dir, show_time=False):
    settings = [
        ("Exact recovery", exact_dataset, "exact"),
        ("Approximate recovery", approximate_dataset, "approximate"),
    ]
    fig, axes = plt.subplots(4, 4, figsize=(14, 10.5), sharey=True)

    for group_index, (_, dataset, recovery_definition) in enumerate(settings):
        for metric_index, metric in enumerate(["conditional_power", "recovery"]):
            row = group_index * 2 + metric_index
            for col, linkage in enumerate(LINKAGES):
                ax = axes[row, col]
                if row == 0:
                    ax.set_title(
                        f"{linkage} (K={k})", fontsize=13, fontweight="bold"
                    )

                if metric == "conditional_power":
                    ax.set_xlabel("Effect size", fontsize=12)
                    ax.xaxis.set_major_locator(MultipleLocator(1))
                else:
                    ax.set_xlabel(r"$\delta$", fontsize=12)

                if col == 0:
                    ax.set_ylabel(
                        "Conditional power" if metric == "conditional_power"
                        else "Recovery rate",
                        fontsize=12,
                    )
                ax.grid(True, linestyle="--", alpha=0.4)
                ax.set_ylim(-0.02, 1.05)

                plot_metric(
                    ax, dataset, k, linkage, metric, recovery_definition
                )
                if show_time and metric == "recovery":
                    add_time_summary(ax, dataset, k, linkage)
                if not ax.lines:
                    ax.text(
                        0.5, 0.5, "No data", ha="center", va="center",
                        color="gray", transform=ax.transAxes,
                    )

        # Within each recovery definition, all conditional-power panels use
        # the narrowest effect-size range among panels that contain data.
        conditional_row = group_index * 2
        fig.canvas.draw()
        populated_axes = [
            axes[conditional_row, col]
            for col in range(len(LINKAGES))
            if axes[conditional_row, col].lines
        ]
        if populated_axes:
            reference_ax = min(
                populated_axes,
                key=lambda current_ax: np.ptp(current_ax.get_xlim()),
            )
            reference_xlim = reference_ax.get_xlim()
            reference_ticks = reference_ax.get_xticks()
            for col in range(len(LINKAGES)):
                axes[conditional_row, col].set_xticks(reference_ticks)
                axes[conditional_row, col].set_xlim(reference_xlim)

    add_figure_legend(fig, axes)
    fig.tight_layout(rect=[0.055, 0.065, 1, 1], h_pad=0.35)

    # Labels span the two rows belonging to each recovery definition.
    fig.text(
        0.058, 0.745, "Exact recovery", rotation=90,
        ha="center", va="center", fontsize=13, fontweight="bold",
    )
    fig.text(
        0.058, 0.315, "Approximate recovery", rotation=90,
        ha="center", va="center", fontsize=13, fontweight="bold",
    )

    os.makedirs(output_dir, exist_ok=True)
    suffix = "_with_time" if show_time else ""
    save_path = os.path.join(
        output_dir,
        f"cond_power_recovery_exact_vs_approx_K{k}_linkages{suffix}.png",
    )
    fig.savefig(save_path, bbox_inches="tight", dpi=400, pad_inches=0.02)
    plt.close(fig)
    print(f"Saved figure to {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--K", type=int, required=True)
    parser.add_argument("--exact-dataset", default="cond_power_es")
    parser.add_argument("--approximate-dataset", default="cond_power_es_ari")
    parser.add_argument(
        "--output-folder", default="cond_power_exact_approx_fisestsd_true_sig1",
        help="Subfolder under results/figures",
    )
    parser.add_argument(
        "--time",
        action="store_true",
        help="Add mean p-value runtime summaries to conditional-power panels",
    )
    args = parser.parse_args()

    output_dir = os.path.join(
        REPO_ROOT, "results", "figures", args.output_folder
    )
    make_plot(
        args.K,
        args.exact_dataset,
        args.approximate_dataset,
        output_dir,
        show_time=args.time,
    )


if __name__ == "__main__":
    main()
