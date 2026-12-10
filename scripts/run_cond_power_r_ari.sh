#!/bin/bash
#SBATCH --job-name=power_randomized_ari
#SBATCH --output=../logs/power/power_randomized_ari_%A_%a.log
#SBATCH --error=../logs/power/power_randomized_ari_%A_%a.err
#SBATCH --array=0-7
#SBATCH --time=08:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=32

LINKAGES=("complete" "average" "single" "minimax")
KS=(2 3)

COMBOS=()
for linkage in "${LINKAGES[@]}"; do
  for k in "${KS[@]}"; do
    COMBOS+=("${linkage}_${k}")
  done
done

PAIR=${COMBOS[$SLURM_ARRAY_TASK_ID]}
LINKAGE=${PAIR%_*}
K=${PAIR#*_}

module purge
source /sw/pkgs/arc/python3.10-anaconda/2023.03/etc/profile.d/conda.sh
module load R/4.3.1
conda activate rpy2_env

NEW_NAME="cond_power_r_ari_${LINKAGE}_K${K}"
scontrol update JobID="$SLURM_JOB_ID" JobName="$NEW_NAME"

echo "============================================="
echo " Starting $NEW_NAME (Array ID: $SLURM_ARRAY_TASK_ID)"
echo " ARI threshold: 0.8"
echo "============================================="

echo "Python executable:"
which python
python -c "import sys; print('Python executable:', sys.executable)"
echo "R HOME:"
R RHOME

cd /home/judydw/SI_HierarchicalClustering
mkdir -p logs
mkdir -p results/raw/cond_power_es_ari

export PYTHONPATH=$PWD/src:$PYTHONPATH
echo "PYTHONPATH set to: $PYTHONPATH"
echo "============================================="

python simulations/rand_cond_power_ari.py \
    --num_trials 10000 \
    --K "$K" \
    --linkage "$LINKAGE"

touch "results/raw/cond_power_es_ari/power_rand_ari_${LINKAGE}_K${K}_done.txt"
echo "Done for LINKAGE=$LINKAGE, K=$K at $(date)"
