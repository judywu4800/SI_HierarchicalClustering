import random
import sys, os
def get_repo_root():
    return os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )

REPO_ROOT = get_repo_root()
sys.path.append(os.path.join(REPO_ROOT, "src"))
import numpy as np
import matplotlib.pyplot as plt
from utils import *
import rpy2.robjects as ro
from rpy2.robjects.conversion import localconverter
from rpy2.robjects import default_converter
from rpy2.robjects import numpy2ri, r
import warnings
import logging
from datetime import datetime
from multiprocessing import Pool
import numpy as np
import os


warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("rpy2.rinterface_lib.callbacks").setLevel(logging.ERROR)

def init_worker():
    r_func_path = os.path.join(REPO_ROOT, "src", "r_functions.R")
    ro.r(f'source("{r_func_path}")')

def compute_pval_gao_es(X, true_labels,true_means, sigma=1, K=3, ari_threshold=0.8, linkage = "complete", seed=None):
    r_func_path = os.path.join(REPO_ROOT, "src", "r_functions.R")
    ro.r(f'source("{r_func_path}")')
    with localconverter(default_converter + numpy2ri.converter):
        ro.globalenv['X'] = ro.conversion.py2rpy(X)
        ro.globalenv['true_mean_py'] = ro.conversion.py2rpy(true_means)
        ro.globalenv['true_labels_py'] = ro.conversion.py2rpy(true_labels)
    ro.globalenv['K_py'] = K
    ro.globalenv['sigma_py'] = sigma
    ro.globalenv['link_py'] = linkage
    ro.globalenv['seed'] = int(seed)
    ro.globalenv['ari_threshold'] = float(ari_threshold)
    result = ro.r("get_gao_pval_cond_es_ari(X,true_labels_py,true_mean_py,sigma_py, K_py, link_py, ari_threshold, seed)")
    return result
def compute_power_Gao(n,sigma, K, delta, alpha,linkage, ari_threshold=0.8, p=2, num_trials=10000, rng= None, data_seeds=None):
    if rng is None:
        rng = np.random.default_rng()
    n_each = n//K
    p_values = []
    effect_sizes = []
    size10s_all = []
    recovered_all = []
    ari_all = []
    ari_selected_all = []
    pvalue_times = []
    for trial_id in range(num_trials):
        data_seed = rng.integers(1e9) if data_seeds is None else data_seeds[trial_id]
        trial_rng = np.random.default_rng(data_seed)
        X, true_labels, true_means = generate_data_barbers(n_each, delta, sigma, n_clusters=K, true_mean = True, rng=trial_rng)
        trial_seed = int(trial_rng.integers(1e9))
        #X, true_labels, true_means = generate_3cluster_data(n, p, delta, sigma, random_state=trial_seed,
        #                                                    return_labels=True, return_means=True)
        pval, effect, size10, recovered, ari, ari_selected, pvalue_time = np.array(compute_pval_gao_es(X,true_labels, true_means, sigma=sigma, K=K, ari_threshold= ari_threshold, linkage=linkage, seed = trial_seed))

        p_values.append(float(pval))
        effect_sizes.append(float(effect))
        #size10s_all.append(int(size10))
        recovered_all.append(int(recovered))
        ari_all.append(float(ari))
        ari_selected_all.append(int(ari_selected))
        pvalue_times.append(float(pvalue_time))
    p_values = np.array(p_values, dtype=float)

    rejection = np.where(
        np.isfinite(p_values),
        (p_values < alpha).astype(float),
        np.nan
    )
    return rejection, effect_sizes, p_values, recovered_all, ari_all, ari_selected_all, pvalue_times #size10s_all

def run_single_delta_gao(n,delta, K, linkage, ari_threshold=0.8, p=2, num_trials=2000, base_seed=0, data_seeds=None):
    delta = float(delta)
    base_seed = int(base_seed)
    rng = np.random.default_rng(base_seed + int(delta * 1000))
    return compute_power_Gao(n,1, K, delta, 0.05, linkage, ari_threshold, p,num_trials, rng=rng, data_seeds=data_seeds)



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--linkage", type=str, required=True, choices=["single", "average","complete"])
    parser.add_argument("--K", type=int, default=3)
    parser.add_argument("--num_trials", type=int, default=2000)
    args = parser.parse_args()


    random.seed(0)
    np.random.seed(0)

    n=60
    p=2
    K = args.K
    linkage = args.linkage
    n_trials = args.num_trials
    ari_threshold = 0.8
    deltas = np.linspace(0, 10, 10)
    delta_list = np.repeat(deltas, n_trials)
    alpha = 0.05
    num_workers = os.cpu_count()

    print(f"\n=== Running Gao ES linkage={linkage}, K={K}, num_trials={n_trials} ===")

    # Match our method: one master RNG, one seed vector per delta.
    data_rng = np.random.default_rng(0)
    data_seed_batches = [data_rng.integers(1e9, size=n_trials) for _ in deltas]

    with Pool(processes=num_workers, initializer=init_worker) as pool:
        results_gao = pool.starmap(run_single_delta_gao, [(n, delta, K, linkage, ari_threshold, p, n_trials, 0, seeds) for delta, seeds in zip(deltas, data_seed_batches)])

    rejections_all, effect_all, size10s_all, recovered_all, ari_all, ari_selected_all, pvalue_time_all = zip(*results_gao)
    #rejections_all, effect_all, size10s_all, recovered_all, ari_all = zip(*results_gao)
    rejections_all = np.concatenate(rejections_all, axis=0)
    effect_all = np.concatenate(effect_all, axis=0)
    size10s_all = np.concatenate(size10s_all, axis=0)
    recovered_all = np.concatenate(recovered_all, axis=0)
    ari_all = np.concatenate(ari_all, axis=0)
    ari_selected_all = np.concatenate(ari_selected_all, axis=0)
    pvalue_time_all = np.concatenate(pvalue_time_all, axis=0)

    df_gao = pd.DataFrame({
        "tau": ["NA"] * len(effect_all),
        "delta": delta_list,
        "effect_size": effect_all,
        "reject": rejections_all,
        "min_size>=10": size10s_all,
        "recovered": recovered_all,
        "ARI": ari_all,
        "ARI>=threshold": ari_selected_all,
        "pvalue_time": pvalue_time_all,
        "method": ["Gao"] * len(effect_all),
        "linkage": [linkage] * len(effect_all)
    })
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    output_dir = os.path.join(base_dir, "results/raw/cond_power_es_ari")
    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, f"rejection_es_gao_K{K}_{linkage}.csv")
    df_gao.to_csv(csv_path, index=False)

    print(f"Saved results to {csv_path}")
