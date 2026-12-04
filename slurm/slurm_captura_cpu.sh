#!/bin/bash
#SBATCH --job-name=captura
#SBATCH --partition=nodos_standard
#SBATCH --qos=cns_small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=logs/captura_%j.log
#SBATCH --error=logs/captura_%j.err
# Uso:  sbatch slurm_captura_cpu.sh <dtype> <grupos> [max_prompts|0] [inicio:fin]
#   p.ej. prueba: sbatch codigos/slurm_captura_cpu.sh fp32 casos 1
#         todo:   sbatch codigos/slurm_captura_cpu.sh fp32 casos,coco_en,coco_es
set -e
DTYPE=${1:-fp32}; GRUPOS=${2:-casos}; MAXP=${3:-}; SLICE=${4:-}
BASE=${BASE:-$SLURM_SUBMIT_DIR}   # lanzar sbatch desde la raiz del proyecto
cd $BASE && source env_flux/bin/activate
export HF_HOME=$BASE/modelos/.cache HF_HUB_CACHE=$BASE/modelos/.cache/hub TRANSFORMERS_CACHE=$BASE/modelos/.cache/hub
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
EXTRA=""; [ -n "$MAXP" ] && [ "$MAXP" != "0" ] && EXTRA="--max-prompts $MAXP"; [ -n "$SLICE" ] && EXTRA="$EXTRA --slice $SLICE"
echo "Nodo: $(hostname) | CPUs: $SLURM_CPUS_PER_TASK | dtype: $DTYPE | grupos: $GRUPOS $EXTRA"
python codigos/captura_revision.py --base $BASE --device cpu --phase text  --dtype $DTYPE --groups $GRUPOS $EXTRA
python codigos/captura_revision.py --base $BASE --device cpu --phase image --dtype $DTYPE --groups $GRUPOS $EXTRA
