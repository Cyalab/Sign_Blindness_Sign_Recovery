#!/bin/bash
#SBATCH --job-name=analisis
#SBATCH --partition=nodos_standard
#SBATCH --qos=cns_medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/analisis_%j.log
#SBATCH --error=logs/analisis_%j.err
# Uso: sbatch slurm_analisis.sh [grupos]     (por defecto casos,coco_en,coco_es)
set -e
GRUPOS=${1:-casos,coco_en,coco_es}
BASE=${BASE:-$SLURM_SUBMIT_DIR}   # lanzar sbatch desde la raiz del proyecto
cd $BASE && source env_flux/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
python codigos/analisis_revision.py --base $BASE --dtype fp32 --groups $GRUPOS
