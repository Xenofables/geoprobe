#!/bin/bash
# Screen which Qwen3 sizes answer circle_inside instantly (no thinking) from their internal state
# (screen_readout.py). Asks for a 24GB A5000: Qwen3-8B's bf16 weights (16GB) do not fit a 16GB A4000.
# Submit from this folder:
#   class account: sbatch --partition=class --account=class --qos=default run_screen.sbatch
#SBATCH --job-name=geoprobe-screen
#SBATCH --output=%x-%j.out
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --gres=gpu:rtxa5000:1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source config.sh
[ -x "$ENV/bin/python" ] || bash setup_env.sh
source "$ENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv

python screen_readout.py --models Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B \
    --data data/geometry_notations.jsonl --out results/screen_readout.csv
