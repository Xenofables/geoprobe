#!/bin/bash
# Causal tests on circle_inside (intervene.py): push the model's state along its own
# inside->outside gap (vs. probe and random directions), or swap it with an opposite problem's,
# and read the answer. READOUT=think (default: the model reasons, then answers) or
# READOUT=instant (one forward pass; use a model whose instant answer tracks the truth, e.g.
# Qwen3-8B, which also needs a 24GB GPU: SBATCH_GRES=gpu:rtxa5000:1).
# Needs the Phase 1 activations of data/geometry_notations.jsonl for $MODEL
# (DATASET=geometry_notations sbatch run_phase1.sbatch).
# EXPERIMENTS (comma-separated) picks intervene.py's experiments; the default is all for the
# readout. A run with EXPERIMENTS set writes to its own folder, so earlier runs are kept.
# Submit from this folder:
#   class account: sbatch --partition=class --account=class --qos=default run_intervene.sbatch
#   8B, instant:   MODEL=Qwen/Qwen3-8B READOUT=instant SBATCH_GRES=gpu:rtxa5000:1 sbatch ... run_intervene.sbatch
#   8B, the form of the answer: MODEL=Qwen/Qwen3-8B READOUT=instant EXPERIMENTS=locate,steer_pos,das \
#                  SBATCH_GRES=gpu:rtxa5000:1 sbatch ... run_intervene.sbatch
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

READOUT="${READOUT:-think}"
EXPERIMENTS="${EXPERIMENTS:-}"
OUT="results/${TAG}_causal_${READOUT}${EXPERIMENTS:+_${EXPERIMENTS//,/-}}"
python intervene.py --readout "$READOUT" --model "$MODEL" --data data/geometry_notations.jsonl \
    --acts "$WORK/acts/${TAG}_geometry_notations_prompt" --out "$OUT" \
    ${EXPERIMENTS:+--experiments ${EXPERIMENTS//,/ }}
echo "Plots and CSVs are in $OUT"
