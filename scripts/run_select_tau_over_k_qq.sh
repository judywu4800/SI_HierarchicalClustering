#!/bin/bash
#SBATCH --job-name=tau_over_k_qq
#SBATCH --output=/home/judydw/SI_HierarchicalClustering/logs/tau_K_qq/tau_over_k_qq_%A_%a.out
#SBATCH --error=/home/judydw/SI_HierarchicalClustering/logs/tau_K_qq/tau_over_k_qq_%A_%a.err
# One array task per linkage; each runs the full uniformity simulation.
#SBATCH --array=0-3
#SBATCH --time=25:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

set -euo pipefail

LINKAGES=(average complete single minimax)
LINKAGE=${LINKAGES[${SLURM_ARRAY_TASK_ID:?Submit this script with sbatch}]}
TAUS=(0.025 0.05 0.1 0.25 0.5 1 5)
K_MIN=2
K_MAX=5
# For each tau: minimum across K within each repeat, then mean over B repeats.
WEIGHTING="min"
# For WEIGHTING="custom", provide one weight per K, in increasing K order.
WEIGHTS=()
B=50
QQ_TRIALS=200
N=60
P=2
SIGMA=1
INFERENCE_K=2
BASE_SEED=42

REPO_DIR="/home/judydw/SI_HierarchicalClustering"
OUTDIR="results/raw/tau_selection_over_k_qq_${WEIGHTING}/${LINKAGE}_n${N}_p${P}_K${INFERENCE_K}_selectK${K_MIN}-${K_MAX}_${WEIGHTING}_B${B}_trials${QQ_TRIALS}_seed${BASE_SEED}"

WEIGHT_ARGS=()
if [[ "${WEIGHTING}" == "custom" ]]; then
    if (( ${#WEIGHTS[@]} != K_MAX - K_MIN + 1 )); then
        echo "Provide one custom weight for each K from K_MIN to K_MAX." >&2
        exit 2
    fi
    WEIGHT_ARGS=(--weights "${WEIGHTS[@]}")
fi

module purge
source /sw/pkgs/arc/python3.10-anaconda/2023.03/etc/profile.d/conda.sh
conda activate rac-env

cd "${REPO_DIR}"
mkdir -p "${OUTDIR}"
export PYTHONPATH="$PWD/src:$PWD/simulations:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg

echo "Starting linkage=${LINKAGE}, trials=${QQ_TRIALS} at $(date)"

python simulations/select_tau_over_k_qq.py \
    --taus "${TAUS[@]}" \
    --k-min "${K_MIN}" \
    --k-max "${K_MAX}" \
    --weighting "${WEIGHTING}" \
    "${WEIGHT_ARGS[@]}" \
    --B "${B}" \
    --qq-trials "${QQ_TRIALS}" \
    --n "${N}" \
    --p "${P}" \
    --sigma "${SIGMA}" \
    --K "${INFERENCE_K}" \
    --linkage "${LINKAGE}" \
    --seed "${BASE_SEED}" \
    --n-jobs "${SLURM_CPUS_PER_TASK}" \
    --outdir "${OUTDIR}"

echo "Finished linkage=${LINKAGE} at $(date)"
