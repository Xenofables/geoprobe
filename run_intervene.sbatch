#!/bin/bash
# Causal tests on circle_inside (intervene.py): the model thinks and answers while its layer-17
# state is pushed along its own inside->outside gap (vs. probe and random directions), or its
# template-tail states are swapped with an outside problem's. Needs the Phase 1 activations of
# data/geometry_notations.jsonl for $MODEL (DATASET=geometry_notations sbatch run_phase1.sbatch).
# Submit from this folder:
#   regular account: sbatch run_intervene.sbatch
#   class account:   sbatch --partition=class --account=class --qos=default run_intervene.sbatch
#SBATCH --job-name=geoprobe-intervene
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

python intervene.py --model "$MODEL" --data data/geometry_notations.jsonl \
    --acts "$WORK/acts/${TAG}_geometry_notations_prompt" --out "results/${TAG}_causal"
echo "Plots and CSVs are in results/${TAG}_causal"
