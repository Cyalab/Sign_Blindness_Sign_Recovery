#!/bin/bash
#SBATCH --job-name=rq2_fila
#SBATCH --partition=nodos_standard
#SBATCH --qos=cns_medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/rq2_fila_%j.log
#SBATCH --error=logs/rq2_fila_%j.err
# M3 de la prerevision: Spearman F vs S dentro de cada fila.
# Uso (desde la raiz del proyecto): sbatch slurm/slurm_rq2_por_fila.sh [grupos]
set -e
GRUPOS=${1:-casos,coco_en,coco_es}
BASE=${BASE:-$SLURM_SUBMIT_DIR}
cd $BASE && source env_flux/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
python codigos/rq2_por_fila.py --base $BASE --dtype fp32 --groups $GRUPOS
