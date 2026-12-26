#!/bin/bash
#SBATCH --job-name=spatune_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=benchmarks/logs/%x_%j.out
#SBATCH --error=benchmarks/logs/%x_%j.err

set -euo pipefail
mkdir -p benchmarks/logs

# Activate your SpaTune conda environment
source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate spatune

DATA_DIR="${SPATUNE_DATA_DIR:-./data}"
OUT_DIR="${SPATUNE_OUT_DIR:-./results}"

python benchmarks/run_domain_benchmark.py \
  --input "${DATA_DIR}/section.h5ad" \
  --output "${OUT_DIR}/spatune_run" \
  --n-clusters 8 \
  --epochs 600 \
  --device cuda:0 \
  --seed 0
