#!/bin/bash
#SBATCH --job-name=r7
#SBATCH --partition=nodos_standard
#SBATCH --qos=cns_small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/r7_%j.log
#SBATCH --error=logs/r7_%j.err
# Uso (desde la raiz del proyecto):
#   sbatch slurm_r7.sh kernels          # bases evaluadas fuera de muestra (minutos)
#   sbatch slurm_r7.sh surrogate 0      # ablacion R7 de una cabeza (~1-3 h)
set -e
MODO=${1:-kernels}
CABEZA=${2:-0}
BASE=${BASE:-$SLURM_SUBMIT_DIR}
cd $BASE && source env_flux/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
if [ "$MODO" = "kernels" ]; then
  python codigos/r7_ablation.py --kernels
else
  python codigos/r7_ablation.py --surrogate --heads $CABEZA --seeds 3
fi
