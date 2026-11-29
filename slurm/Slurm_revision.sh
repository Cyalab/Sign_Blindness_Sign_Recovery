#!/bin/bash
#SBATCH --job-name=revision
#SBATCH --partition=nodos_gpu
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48gb
#SBATCH --time=10:00:00
#SBATCH --output=/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/logs/revision_%j.log
#SBATCH --error=/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/logs/revision_%j.err

set -e
BASE=/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico
cd $BASE
source $BASE/env_flux/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

echo "=== revision_checks en $(hostname) a $(date) ==="
python -u $BASE/codigos/revision_checks.py --kernels --cis
python -u $BASE/codigos/revision_checks.py --ablation --seeds 3 --shots 1000
echo "=== Fin $(date) ==="