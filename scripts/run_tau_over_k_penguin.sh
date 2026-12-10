#!/bin/bash
#SBATCH --job-name=tau_over_k
#SBATCH --output=/home/judydw/SI_HierarchicalClustering/logs/tau_over_k_min/tau_over_k_%a.out
#SBATCH --error=/home/judydw/SI_HierarchicalClustering/logs/tau_over_k_min/tau_over_k_%a.err
#SBATCH --array=0-1399
#SBATCH --time=00:15:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1

set -euo pipefail

# ===================== Experiment settings =====================
TAUS=(0.025 0.05 0.1 0.25 0.5 1 5)
K_MIN=2
K_MAX=5
B=50
LINKAGE="complete"
BASE_SEED=42

REPO_DIR="/home/judydw/SI_HierarchicalClustering"
OUTDIR="results/raw/penguin_tau_selection_over_k_min/${LINKAGE}_K${K_MIN}-${K_MAX}_B${B}_seed${BASE_SEED}"
# ===============================================================

N_TAUS=${#TAUS[@]}
N_K=$((K_MAX - K_MIN + 1))
N_TASKS=$((N_TAUS * N_K * B))

if (( SLURM_ARRAY_TASK_MAX >= N_TASKS )); then
    echo "Configuration error: maximum task ID is ${SLURM_ARRAY_TASK_MAX}, but the largest valid ID is $((N_TASKS - 1))." >&2
    exit 2
fi

if (( SLURM_ARRAY_TASK_COUNT < N_TASKS )); then
    echo "Smoke test: running ${SLURM_ARRAY_TASK_COUNT} of ${N_TASKS} total tasks."
fi

module purge
source /sw/pkgs/arc/python3.10-anaconda/2023.03/etc/profile.d/conda.sh
conda activate rac-env

cd "${REPO_DIR}"
mkdir -p logs "${OUTDIR}/tasks"
export PYTHONPATH="$PWD/src:$PWD/simulations:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python simulations/penguin_select_tau_over_k_array_task.py \
    --task-id "${SLURM_ARRAY_TASK_ID}" \
    --taus "${TAUS[@]}" \
    --k-min "${K_MIN}" \
    --k-max "${K_MAX}" \
    --B "${B}" \
    --linkage "${LINKAGE}" \
    --penguins \
    --seed "${BASE_SEED}" \
    --outdir "${OUTDIR}"
