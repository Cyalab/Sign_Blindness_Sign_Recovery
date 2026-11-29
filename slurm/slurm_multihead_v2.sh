#!/bin/bash
#SBATCH --job-name=multihead_v2_real
#SBATCH --partition=nodos_gpu
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32gb
#SBATCH --time=04:00:00
#SBATCH --output=multihead_v2_%j.log
#SBATCH --error=multihead_v2_%j.err

module purge
source /mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/env_flux/bin/activate

export HF_HOME="/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/modelos/.cache"
export TRANSFORMERS_CACHE="$HF_HOME"
export HF_HUB_CACHE="$HF_HOME"

nvidia-smi

python /mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/codigos/etapa_multihead_v2.py \
    --csv /mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/datos/dataset_musculoesqueletico_valido.csv \
    --output_dir /mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/resultados/multihead_v2 \
    --max_cases 10
