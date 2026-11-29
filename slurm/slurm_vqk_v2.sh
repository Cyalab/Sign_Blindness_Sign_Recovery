#!/bin/bash
#SBATCH --job-name=vqk_v2
#SBATCH --partition=nodos_gpu
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32gb
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/logs/vqk_v2_%A_h%a.log
#SBATCH --error=/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico/logs/vqk_v2_%A_h%a.err

set -e
BASE=/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico

module purge
source $BASE/env_flux/bin/activate

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

HEAD=${SLURM_ARRAY_TASK_ID}
EPOCHS=${EPOCHS:-100}
NSAMP=${NSAMP:-4000}
SPLIT=${SPLIT:-random}
OUT=$BASE/resultados/vqk_extended/${SPLIT}/head${HEAD}_${SLURM_ARRAY_JOB_ID}
mkdir -p $BASE/logs $OUT

echo "=== VQK v2 | head=$HEAD split=$SPLIT epochs=$EPOCHS n=$NSAMP | $(hostname) $(date) ==="

python -u $BASE/codigos/vqk_pilot_extended.py \
    --data $BASE/resultados/ablation/dataset_v6_10c_0-1-2-3h.pt \
    --split $SPLIT \
    --heads $HEAD \
    --out  $OUT \
    --epochs $EPOCHS \
    --n-samples $NSAMP

echo "=== Finalizado head=$HEAD $(date) | $OUT ==="
