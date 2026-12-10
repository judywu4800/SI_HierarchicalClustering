import os
import sys
import warnings
import logging
from itertools import combinations

import numpy as np
import pandas as pd

import rpy2.robjects as ro
from rpy2.robjects import default_converter, numpy2ri
from rpy2.robjects.conversion import localconverter

from palmerpenguins import load_penguins


# ============================================================
# Path setup
# ============================================================

def get_repo_root():
    return os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )


REPO_ROOT = get_repo_root()
sys.path.append(os.path.join(REPO_ROOT, "src"))

from rand_hclust import AgglomerativeClustering


warnings.filterwarnings(
    "ignore",
    category=UserWarning
)

logging.getLogger(
    "rpy2.rinterface_lib.callbacks"
).setLevel(logging.ERROR)


# ============================================================
# Load R functions
# ============================================================

def source_r_functions():
    r_func_path = os.path.join(
        REPO_ROOT,
        "src",
        "r_functions.R"
    )

    ro.r(f'source("{r_func_path}")')


# ============================================================
# Transfer data from Python to R
# ============================================================

def send_data_to_r(X, true_labels):
    X = np.asarray(X, dtype=float)
    true_labels = np.asarray(true_labels)

    with localconverter(
        default_converter + numpy2ri.converter
    ):
        ro.globalenv["X"] = ro.conversion.py2rpy(X)

        ro.globalenv["true_labels"] = (
            ro.conversion.py2rpy(true_labels)
        )


# ============================================================
# Gao method
# ============================================================

def compute_pval_gao(
    X,
    true_labels,
    K,
    k1,
    k2,
    linkage
):
    send_data_to_r(X, true_labels)

    # k1 and k2 are already 1-based.
    ro.globalenv["K_py"] = int(K)
    ro.globalenv["k1_py"] = int(k1)
    ro.globalenv["k2_py"] = int(k2)
    ro.globalenv["link_py"] = str(linkage)

    result = ro.r("""get_pval_ari(X,true_labels,K_py,k1_py, k2_py,link_py)""")

    pvalue = float(
        result.rx2("pval")[0]
    )

    ari = float(result.rx2("overall_ari")[0])
    local_ari = float(result.rx2("local_ari")[0])
    cluster_labels = np.asarray(
        result.rx2("cluster_labels"),
        dtype=int
    )

    return {
        "method": "Gao",
        "k1": int(k1),
        "k2": int(k2),
        "pvalue": pvalue,
        "Overall ARI": ari,
        "Local ARI": local_ari,
        "cluster_labels": cluster_labels
    }


# ============================================================
# Barber method
# ============================================================

def compute_pval_barber(
    X,
    true_labels,
    K,
    k1,
    k2,
    linkage="complete"
):
    send_data_to_r(X, true_labels)

    # k1 and k2 are already 1-based.
    ro.globalenv["K_py"] = int(K)
    ro.globalenv["k1_py"] = int(k1)
    ro.globalenv["k2_py"] = int(k2)
    ro.globalenv["link_py"] = str(linkage)

    result = ro.r("""get_barber_pval_ari(X,true_labels,K_py,k1_py,k2_py,link_py)""")

    pvalue = float(result.rx2("pval")[0])

    ari = float(result.rx2("overall_ari")[0])
    local_ari = float(result.rx2("local_ari")[0])

    cluster_labels = np.asarray(result.rx2("cluster_labels"),dtype=int)

    return {
        "method": "Barber",
        "k1": int(k1),
        "k2": int(k2),
        "pvalue": pvalue,
        "Overall ARI": ari,
        "Local ARI": local_ari,
        "cluster_labels": cluster_labels
    }


# ============================================================
# Naive F-test (without selection correction)
# ============================================================

def compute_pval_naive(
    X,
    true_labels,
    K,
    k1,
    k2,
    linkage="complete"
):
    from scipy.stats import f
    from sklearn.metrics import adjusted_rand_score

    model = AgglomerativeClustering(
        X,
        tau=0,
        n_clusters=K,
        linkage=linkage
    )
    model.fit()

    if len(model.K_clusters) != K:
        raise ValueError(
            f"Expected {K} clusters, but "
            f"model.K_clusters has {len(model.K_clusters)} clusters."
        )

    if not (1 <= k1 <= K and 1 <= k2 <= K):
        raise ValueError(
            f"k1 and k2 must be between 1 and {K}. "
            f"Received k1={k1}, k2={k2}."
        )

    c1 = model.K_clusters[k1 - 1]
    c2 = model.K_clusters[k2 - 1]
    indices_1 = np.asarray(c1.points, dtype=int)
    indices_2 = np.asarray(c2.points, dtype=int)
    X1 = X[indices_1]
    X2 = X[indices_2]

    n1 = len(X1)
    n2 = len(X2)
    m = n1 + n2
    p = X.shape[1]

    if m <= 2:
        pvalue = np.nan
    else:
        mean1 = X1.mean(axis=0)
        mean2 = X2.mean(axis=0)
        between_ss = (
            n1 * n2 / m
            * np.sum((mean1 - mean2) ** 2)
        )
        within_ss = (
            np.sum((X1 - mean1) ** 2)
            + np.sum((X2 - mean2) ** 2)
        )

        if within_ss == 0:
            statistic = np.inf if between_ss > 0 else np.nan
        else:
            statistic = (m - 2) * between_ss / within_ss

        pvalue = (
            np.nan
            if np.isnan(statistic)
            else f.sf(statistic, dfn=p, dfd=(m - 2) * p)
        )

    labels_pred = np.zeros(X.shape[0], dtype=int)
    for cluster_id, cluster_node in enumerate(model.K_clusters, start=1):
        labels_pred[np.asarray(cluster_node.points, dtype=int)] = cluster_id

    ari = adjusted_rand_score(true_labels, labels_pred)
    selected = np.isin(labels_pred, [k1, k2])
    local_ari = adjusted_rand_score(
        true_labels[selected],
        labels_pred[selected]
    )

    return {
        "method": "Naive",
        "k1": int(k1),
        "k2": int(k2),
        "pvalue": float(pvalue),
        "Overall ARI": float(ari),
        "Local ARI": float(local_ari),
        "cluster_labels": labels_pred
    }


# ============================================================
# Randomized method
# ============================================================

def compute_pval_rand(
    X,
    true_labels,
    tau,
    K,
    k1,
    k2,
    linkage="complete",
    seed=None
):
    from sklearn.metrics import adjusted_rand_score

    model = AgglomerativeClustering(
        X,
        tau=tau,
        n_clusters=K,
        linkage=linkage,
        random_state=seed
    )

    model.fit()

    if len(model.K_clusters) != K:
        raise ValueError(
            f"Expected {K} clusters, but "
            f"model.K_clusters has {len(model.K_clusters)} clusters."
        )

    if not (1 <= k1 <= K and 1 <= k2 <= K):
        raise ValueError(
            f"k1 and k2 must be between 1 and {K}. "
            f"Received k1={k1}, k2={k2}."
        )

    c1 = model.K_clusters[k1 - 1]
    c2 = model.K_clusters[k2 - 1]

    p_val, _ = model.merge_inference_F_random_pair(c1,c2)

    labels_pred = np.zeros(X.shape[0],dtype=int)

    for cluster_id, cluster_node in enumerate(model.K_clusters,start=1):
        observation_indices = np.asarray(cluster_node.points,dtype=int)

        labels_pred[observation_indices] = cluster_id

    if np.any(labels_pred == 0):
        missing_indices = np.where(labels_pred == 0)[0]

        raise ValueError(
            "Some observations were not assigned to a cluster: "
            f"{missing_indices}"
        )

    ari = adjusted_rand_score(true_labels,labels_pred)
    selected = np.isin(labels_pred, [k1, k2])
    local_ari = adjusted_rand_score(
        true_labels[selected],
        labels_pred[selected]
    )

    return {
        "method": "Randomized",
        "k1": int(k1),
        "k2": int(k2),
        "pvalue": float(p_val),
        "Overall ARI": float(ari),
        "Local ARI": float(local_ari),
        "cluster_labels": labels_pred
    }


# ============================================================
# Compare all four methods for one pair
# ============================================================

def compare_methods(
    X,
    true_labels,
    K,
    k1,
    k2,
    tau=0.1,
    linkage="complete",
    seed=0
):
    results = [
        compute_pval_gao(
            X=X,
            true_labels=true_labels,
            K=K,
            k1=k1,
            k2=k2,
            linkage=linkage
        ),
        compute_pval_barber(
            X=X,
            true_labels=true_labels,
            K=K,
            k1=k1,
            k2=k2,
            linkage=linkage
        ),
        compute_pval_naive(
            X=X,
            true_labels=true_labels,
            K=K,
            k1=k1,
            k2=k2,
            linkage=linkage
        ),
        compute_pval_rand(
            X=X,
            true_labels=true_labels,
            tau=tau,
            K=K,
            k1=k1,
            k2=k2,
            linkage=linkage,
            seed=seed
        )
    ]

    return pd.DataFrame(results)


# ============================================================
# Summarize the true species composition of one cluster
# ============================================================

def summarize_cluster(
    predicted_labels,
    cluster_id,
    true_labels
):
    predicted_labels = np.asarray(
        predicted_labels,
        dtype=int
    )

    true_labels = np.asarray(
        true_labels
    )

    members = true_labels[
        predicted_labels == cluster_id
    ]

    if len(members) == 0:
        return "empty"

    counts = pd.Series(
        members
    ).value_counts()

    # Show the complete composition rather than
    # only the most common species.
    composition = ", ".join(
        f"{species}: {count}"
        for species, count in counts.items()
    )

    return f"{composition} (n={len(members)})"


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    from sklearn.preprocessing import StandardScaler

    source_r_functions()

    penguins_raw = load_penguins()

    penguins = penguins_raw[
        (penguins_raw["sex"] == "female")
        & penguins_raw.notna().all(axis=1)
        & penguins_raw["year"].between(2007, 2008)
    ].copy()

    penguins = penguins.reset_index(
        drop=True
    )

    true_labels = penguins[
        "species"
    ].to_numpy()

    X = penguins[
        [
            "flipper_length_mm",
            "bill_length_mm"
        ]
    ].to_numpy(dtype=float)
    X = StandardScaler().fit_transform(X)
    K =3
    tau = 0.05
    linkage = "complete"
    seed = 1024

    results = []

    # Generate:
    # (1, 2), (1, 3), (2, 3)
    for k1, k2 in combinations(
        range(1, K + 1),
        2
    ):
        print(
            f"Computing pair ({k1}, {k2})..."
        )

        pair_result = compare_methods(
            X=X,
            true_labels=true_labels,
            K=K,
            k1=k1,
            k2=k2,
            tau=tau,
            linkage=linkage,
            seed=seed
        )

        results.append(pair_result)

    results_df = pd.concat(
        results,
        ignore_index=True
    )

    # Identify which observations/species belong
    # to the two clusters used for each p-value.
    results_df["cluster_1_species"] = (
        results_df.apply(
            lambda row: summarize_cluster(
                predicted_labels=row[
                    "cluster_labels"
                ],
                cluster_id=row["k1"],
                true_labels=true_labels
            ),
            axis=1
        )
    )

    results_df["cluster_2_species"] = (
        results_df.apply(
            lambda row: summarize_cluster(
                predicted_labels=row[
                    "cluster_labels"
                ],
                cluster_id=row["k2"],
                true_labels=true_labels
            ),
            axis=1
        )
    )

    results_df["comparison"] = (
        results_df["cluster_1_species"]
        + "  vs  "
        + results_df["cluster_2_species"]
    )

    display_columns = [
        "method",
        "k1",
        "k2",
        "comparison",
        "pvalue",
        "Local ARI",
        "Overall ARI"
    ]

    print("\nFinal results:\n")

    print(
        results_df[
            display_columns
        ].to_string(
            index=False
        )
    )

    # Optional: save the concise results.
    output_path = os.path.join(
        REPO_ROOT,
        "results",
        "raw",
        "penguin_method_comparison.csv"
    )

    results_df[
        display_columns
    ].to_csv(
        output_path,
        index=False
    )

    print(
        f"\nResults saved to:\n{output_path}"
    )

    # Print a full cross-tab for each method.
    print("\nCluster composition tables:")

    for method in results_df[
        "method"
    ].unique():
        # Cluster assignments are identical across
        # k1/k2 rows for the same fitted method, so
        # we only need the first row.
        method_row = results_df[
            results_df["method"] == method
        ].iloc[0]

        predicted_labels = np.asarray(
            method_row["cluster_labels"],
            dtype=int
        )

        table = pd.crosstab(
            pd.Series(
                true_labels,
                name="True species"
            ),
            pd.Series(
                predicted_labels,
                name="Estimated cluster"
            )
        )

        print(f"\n{method}:")
        print(table)
