import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import f


def estimate_sigma(X):
    n, p = X.shape

    sigma = np.sqrt(
        np.sum((X - X.mean(axis=0)) ** 2)
        / ((n - 1) * p)
    )

    return sigma


def gaussian_fission(X, tau=1, sigma=None, seed=None):

    X = np.asarray(X, dtype=float)

    if sigma is None:
        sigma = estimate_sigma(X)

    rng = np.random.default_rng(seed)

    noise = rng.normal(
        loc=0,
        scale=sigma,
        size=X.shape
    )

    # Use for clustering
    selection_data = X + tau * noise

    # Use for inference
    inference_data = X - noise / tau

    return selection_data, inference_data, sigma

def two_cluster_f_test(X, cluster1, cluster2):
    """
    Perform the multivariate F-test for two selected clusters.
    """
    cluster1 = np.asarray(cluster1)
    cluster2 = np.asarray(cluster2)

    X1 = X[cluster1]
    X2 = X[cluster2]

    n1 = len(X1)
    n2 = len(X2)
    p = X.shape[1]
    total_n = n1 + n2

    df_num = p
    df_den = (total_n - 2) * p

    # The test cannot be performed when both clusters are singletons
    if df_den <= 0:
        return np.nan, df_num, df_den, np.nan

    mean1 = X1.mean(axis=0)
    mean2 = X2.mean(axis=0)

    # Between-cluster sum of squares
    bcss = (
        n1 * n2 / total_n
        * np.sum((mean1 - mean2) ** 2)
    )

    # Within-cluster sum of squares
    wcss = (
        np.sum((X1 - mean1) ** 2)
        + np.sum((X2 - mean2) ** 2)
    )

    if wcss == 0:
        statistic = np.inf if bcss > 0 else np.nan
    else:
        statistic = (total_n - 2) * bcss / wcss

    if np.isnan(statistic):
        pvalue = np.nan
    else:
        pvalue = f.sf(statistic, df_num, df_den)

    return statistic, df_num, df_den, pvalue
class FissionHierarchicalClustering:

    def __init__(
        self,
        K,
        method="average",
        tau=1,
        sigma=None,
        seed=None
    ):
        self.K = K
        self.method = method
        self.tau = tau
        self.sigma = sigma
        self.seed = seed

    def fit(self, X):

        self.selection_data, self.inference_data, self.sigma_used = (
            gaussian_fission(
                X,
                tau=self.tau,
                sigma=self.sigma,
                seed=self.seed
            )
        )

        self.tree = linkage(
            self.selection_data,
            method=self.method
        )

        self.labels = fcluster(
            self.tree,
            self.K,
            criterion="maxclust"
        )

        return self

    def test(self, cluster1, cluster2):
        idx1 = np.where(self.labels == cluster1)[0]
        idx2 = np.where(self.labels == cluster2)[0]

        statistic, dfn, dfd, pvalue = two_cluster_f_test(
            self.inference_data,
            idx1,
            idx2
        )

        return {
            "cluster1": cluster1,
            "cluster2": cluster2,
            "members1": idx1,
            "members2": idx2,
            "statistic": statistic,
            "df_num": dfn,
            "df_den": dfd,
            "pvalue": pvalue
        }

