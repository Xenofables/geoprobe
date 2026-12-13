#!/bin/bash
# Phase 1: probe the model's hidden states right after it reads each problem (no generation).
# Submit from this folder:
#   regular account: sbatch run_phase1.sbatch
#   class account:   sbatch --partition=class --account=class --qos=default run_phase1.sbatch
#   other model:     MODEL=Qwen/Qwen3-8B sbatch run_phase1.sbatch
#   other dataset:   DATASET=geometry_notations sbatch run_phase1.sbatch   (reads data/$DATASET.jsonl)
# The first job in an account also builds the Python env and downloads the model (setup_env.sh).
#SBATCH --job-name=geoprobe-phase1
#SBATCH --output=%x-%j.out
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --gres=gpu:1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source config.sh
[ -x "$ENV/bin/python" ] || bash setup_env.sh
source "$ENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv

DATASET="${DATASET:-geometry}"
RUN="${TAG}_${DATASET}_prompt"
ACTS="$WORK/acts/$RUN"
python extract_activations.py --mode prompt --model "$MODEL" \
    --data "data/$DATASET.jsonl" --out "$ACTS" --batch_size 32

python train_probes.py --data "data/$DATASET.jsonl" --acts "$ACTS" --out "results/$RUN"
echo "Plots and results.csv are in results/$RUN"
