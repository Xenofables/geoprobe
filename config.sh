# Settings shared by setup_env.sh and the sbatch scripts. Edit once.

# Where big files go (Python env, model weights, activations): the first of these that exists.
#   Regular UMIACS account: /fs/nexus-scratch/$USER (network scratch, 200GB).
#   Class account with project storage (your TA requests it, up to 100GB):
#     /fs/class-projects/fall2026/cmsc848k/$USER
#   Class account without it: your 30GB class home. A Qwen3-1.7B run needs about 15GB there
#     (Python env ~6GB, model 3.4GB, activations ~4GB for data/geometry_notations.jsonl).
# Set WORK yourself to override.
if [ -z "${WORK:-}" ]; then
  for d in "/fs/nexus-scratch/$USER" "/fs/class-projects/fall2026/cmsc848k/$USER" "$HOME"; do
    if [ -d "$d" ]; then WORK="$d/geoprobe_work"; break; fi
  done
fi
export WORK
export HF_HOME="$WORK/hf_cache"     # keep model downloads out of your home quota
export PIP_CACHE_DIR="$WORK/pip_cache"  # same for pip's download cache
export PYTHONUNBUFFERED=1  # job logs show each line as it is printed, not in 8KB bursts
ENV="$WORK/venv"

# Which model to probe. Start small, then scale up:
#   Qwen/Qwen3-1.7B (~3.4GB)  ->  Qwen/Qwen3-4B  ->  Qwen/Qwen3-8B (~16GB)
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
TAG="$(basename "$MODEL" | tr '[:upper:]' '[:lower:]')"

mkdir -p "$WORK" "$HF_HOME"
