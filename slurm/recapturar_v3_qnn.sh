#!/bin/bash
#SBATCH --partition=nodos_standard
#SBATCH --qos=cns_medium
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --time=12:00:00
#SBATCH --output=recaptura_v3_qnn_%j.log
#SBATCH --error=recaptura_v3_qnn_%j.err

set -e
source env_flux/bin/activate

python -u codigos/annex_A_evaluation_pipeline_v3.py \
  --csv dataset_musculoesqueletico_valido.csv \
  --max_cases 10 \
  --qnn_seed 42 \
  --output_dir resultados/recaptura_v3_qnn
