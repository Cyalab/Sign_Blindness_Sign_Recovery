#!/bin/bash
#SBATCH --job-name=ablation_v6
#SBATCH --partition=nodos_gpu
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48gb
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/logs/ablation_v6_%j.log
#SBATCH --error=/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/logs/ablation_v6_%j.err

set -e

module purge
source /mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/env_flux/bin/activate

export HF_HOME="/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/modelos/.cache"
export TRANSFORMERS_CACHE="$HF_HOME"
export HF_HUB_CACHE="$HF_HOME"

mkdir -p /mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/logs

echo "=== Job iniciado en $(hostname) a $(date) ==="
nvidia-smi

python /mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/codigos/ablation_surrogate_v6.py \
    --csv /mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/datos/dataset_musculoesqueletico_valido.csv \
    --output_dir /mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/resultados/ablation \
    --max_cases 10 \
    --seeds 5 \
    --sampling both

echo "=== Job finalizado a $(date) ==="