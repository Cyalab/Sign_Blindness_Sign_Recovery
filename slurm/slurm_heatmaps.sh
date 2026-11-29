#!/bin/bash
#SBATCH --job-name=heatmaps
#SBATCH --partition=nodos_gpu
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32gb
#SBATCH --time=01:30:00
#SBATCH --output=/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/logs/heatmaps_%j.log
#SBATCH --error=/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/logs/heatmaps_%j.err

set -e

module purge
source /mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/env_flux/bin/activate

export HF_HOME="/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/modelos/.cache"
export TRANSFORMERS_CACHE="$HF_HOME"
export HF_HUB_CACHE="$HF_HOME"

mkdir -p /mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/logs

echo "=== Job iniciado en $(hostname) a $(date) ==="
nvidia-smi

python /mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/codigos/heatmaps_attention.py \
    --case_id RX1011_199 \
    --head 1 \
    --output_dir /mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/resultados/heatmaps

echo "=== Job finalizado a $(date) ==="
