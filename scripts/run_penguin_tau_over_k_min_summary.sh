#!/bin/bash
#SBATCH --job-name=penguin_tau_min_summary
#SBATCH --output=/home/judydw/SI_HierarchicalClustering/logs/tau_over_k_min/summary_%j.out
#SBATCH --error=/home/judydw/SI_HierarchicalClustering/logs/tau_over_k_min/summary_%j.err
#SBATCH --time=00:10:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1

set -euo pipefail
module purge
source /sw/pkgs/arc/python3.10-anaconda/2023.03/etc/profile.d/conda.sh
conda activate rac-env
cd /home/judydw/SI_HierarchicalClustering
export PYTHONPATH="$PWD/src:$PWD/simulations:${PYTHONPATH:-}"

# Match the tau/K/B/linkage/seed settings in run_tau_over_k.sh.
# Minimum across K within each repeat, followed by the mean over repeats.
python simulations/summarize_tau_over_k_array.py \
    --taus 0.025 0.05 0.1 0.25 0.5 1 5 \
    --k-min 2 --k-max 5 --B 50 \
    --weighting min \
    --outdir results/raw/penguin_tau_selection_over_k_min/complete_K2-5_B50_seed42
