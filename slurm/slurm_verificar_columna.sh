#!/bin/bash
#SBATCH --job-name=verif_col
#SBATCH --partition=nodos_gpu
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32gb
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/logs/verif_col_%j.log
#SBATCH --error=/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/logs/verif_col_%j.err

set -e
module purge
source /mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/env_flux/bin/activate
export HF_HOME="/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/modelos/.cache"
export TRANSFORMERS_CACHE="$HF_HOME"
export HF_HUB_CACHE="$HF_HOME"

mkdir -p /mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/logs

cd /mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/codigos
python verificar_columna_heatmap.py
