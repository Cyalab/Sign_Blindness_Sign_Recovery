#!/bin/bash
#SBATCH --job-name=padding
#SBATCH --partition=nodos_gpu
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48gb
#SBATCH --time=03:00:00
#SBATCH --output=/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/logs/padding_%j.log
#SBATCH --error=/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/logs/padding_%j.err

set -e
BASE=/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico
cd $BASE
source $BASE/env_flux/bin/activate
export PYTHONUNBUFFERED=1
export HF_HOME="$BASE/modelos/.cache"

echo "=== check_padding en $(hostname) a $(date) ==="
python -u $BASE/codigos/check_padding.py --max_cases 10
echo "=== Fin $(date) ==="
