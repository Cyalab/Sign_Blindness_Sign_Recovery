#!/bin/bash
#SBATCH --job-name=offset
#SBATCH --partition=nodos_standard
#SBATCH --qos=cns_small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/offset_%j.log
#SBATCH --error=logs/offset_%j.err
# Uso: sbatch slurm_offset.sh [grupos]   (por defecto casos; lanzar desde la raiz del proyecto)
set -e
GRUPOS=${1:-casos}
BASE=${BASE:-$SLURM_SUBMIT_DIR}
cd $BASE && source env_flux/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
python codigos/offset_check.py --base $BASE --dtype fp32 --groups $GRUPOS
