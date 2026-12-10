"""Run one (tau, K, repeat) task for K-integrated tau selection."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from rand_hclust import AgglomerativeClustering


def decode_task(
    task_id: int, taus: np.ndarray, ks: np.ndarray, repeats: int
) -> tuple[float, int, int]:
    """Map a zero-based task ID to (tau, K, repeat)."""
    total = len(taus) * len(ks) * repeats
    if not 0 <= task_id < total:
        raise ValueError(f"task-id must be in [0, {total - 1}], got {task_id}.")
    tau_index, remainder = divmod(task_id, len(ks) * repeats)
    k_index, repeat = divmod(remainder, repeats)
    return float(taus[tau_index]), int(ks[k_index]), int(repeat)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--taus", nargs="+", type=float, required=True)
    parser.add_argument("--k-min", type=int, required=True)
    parser.add_argument("--k-max", type=int, required=True)
    parser.add_argument("--B", dest="repeats", type=int, required=True)
    parser.add_argument("--linkage", default="complete")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--p", type=int, default=10)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    data_group = parser.add_mutually_exclusive_group()
    data_group.add_argument("--data", type=Path)
    data_group.add_argument(
        "--penguins",
        action="store_true",
        help="Use the filtered and standardized Palmer penguin data.",
    )
    parser.add_argument("--outdir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    taus = np.unique(np.asarray(args.taus, dtype=float))
    if len(taus) < 3 or np.any(taus <= 0):
        raise ValueError("Provide at least three distinct positive tau values.")
    if args.repeats < 1 or args.k_min < 2 or args.k_max < args.k_min:
        raise ValueError("Require B >= 1 and 2 <= k-min <= k-max.")
    ks = np.arange(args.k_min, args.k_max + 1, dtype=int)
    tau, k, repeat = decode_task(args.task_id, taus, ks, args.repeats)

    # Every array task reconstructs exactly the same X from the data seed.
    if args.penguins:
        from palmerpenguins import load_penguins
        from sklearn.preprocessing import StandardScaler

        raw = load_penguins()
        penguins = raw.loc[
            (raw["sex"] == "female")
            & raw.notna().all(axis=1)
            & raw["year"].between(2007, 2008)
        ].copy()
        features = ["flipper_length_mm", "bill_length_mm"]
        X = StandardScaler().fit_transform(
            penguins[features].to_numpy(dtype=float)
        )
        data_source = "palmerpenguins:female_complete_year_2007_2008"
    elif args.data is None:
        data_rng = np.random.default_rng(args.seed)
        X = data_rng.normal(0.0, args.sigma, size=(args.n, args.p))
        data_source = "generated_null"
    else:
        X = pd.read_csv(args.data).to_numpy(dtype=float)
        data_source = str(args.data.resolve())

    if not (2 <= k < X.shape[0]):
        raise ValueError(f"K={k} must be smaller than n={X.shape[0]}.")
    tss = float(np.sum((X - X.mean(axis=0)) ** 2))
    if tss <= 0:
        raise ValueError("TSS must be positive.")

    # The fit seed is a deterministic function of the full task index.
    fit_seed = int(
        np.random.SeedSequence([args.seed, 1, args.task_id]).generate_state(1)[0]
    )
    model = AgglomerativeClustering(
        X,
        tau=tau,
        n_clusters=k,
        linkage=args.linkage,
        random_state=fit_seed,
    )
    model.fit(dendrogram=False)
    wcss = float(model.compute_wcss())

    row = {
        "task_id": args.task_id,
        "tau": tau,
        "K": k,
        "repeat": repeat,
        "seed": fit_seed,
        "WCSS": wcss,
        "TSS": tss,
        "WCSS_TSS": wcss / tss,
        "linkage": args.linkage,
        "data_source": data_source,
    }
    tasks_dir = args.outdir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    output = tasks_dir / f"task_{args.task_id:06d}.csv"
    # Publish the result atomically so the finalizer never sees a partial CSV.
    temporary = tasks_dir / f".task_{args.task_id:06d}_{os.getpid()}.tmp"
    pd.DataFrame([row]).to_csv(temporary, index=False)
    os.replace(temporary, output)
    print(
        f"task={args.task_id} tau={tau:g} K={k} repeat={repeat} "
        f"WCSS/TSS={row['WCSS_TSS']:.6g}"
    )


if __name__ == "__main__":
    main()
