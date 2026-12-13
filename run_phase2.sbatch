#!/bin/bash
# Phase 2: let the model think through problems, then probe at points along its reasoning trace.
# Submit the same way as phase 1 (add --partition/--account/--qos for a class account).
# Generation is the slow part. Check your time limit with `show_qos` first, and start with
# a small N_PER_FAMILY (e.g. N_PER_FAMILY=20) to measure speed.
#SBATCH --job-name=geoprobe-phase2
#SBATCH --output=%x-%j.out
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --gres=gpu:1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source config.sh
[ -x "$ENV/bin/python" ] || bash setup_env.sh
source "$ENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv

N_PER_FAMILY="${N_PER_FAMILY:-200}"
[ -f data/geometry.jsonl ] || python make_dataset.py --n_per_family 1500 --out data/geometry.jsonl

TRACES="data/traces_${TAG}_n${N_PER_FAMILY}.jsonl"
[ -f "$TRACES" ] || python generate_traces.py --model "$MODEL" --data data/geometry.jsonl \
    --n_per_family "$N_PER_FAMILY" --out "$TRACES" --batch_size 16 --max_new_tokens 3072

ACTS="$WORK/acts/${TAG}_trace_n${N_PER_FAMILY}"
python extract_activations.py --mode trace --model "$MODEL" --data data/geometry.jsonl \
    --traces "$TRACES" --out "$ACTS" --batch_size 2 --max_len 4096

python train_probes.py --data data/geometry.jsonl --acts "$ACTS" --out "results/${TAG}_trace_n${N_PER_FAMILY}" \
    --min_items 60
echo "Plots and results.csv are in results/${TAG}_trace_n${N_PER_FAMILY}"
