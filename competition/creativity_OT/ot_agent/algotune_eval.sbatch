#!/bin/bash
# Runs one shard of the AlgoTune refine loop for one checkpoint and seed on one GPU.
# Required variables: ARM, SEED, SHARD_INDEX, SHARD_COUNT. Optional: MODEL_PATH, OUT, EXTRA.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/gpfs/ARORA/NETID/halo_creativity_OT/logs/della/%x_%j.out
set -euo pipefail
ROOT=/scratch/gpfs/ARORA/NETID
REPO=$ROOT/halo_creativity_OT
: "${ARM:?set ARM}" "${SEED:?set SEED}" "${SHARD_INDEX:?set SHARD_INDEX}" "${SHARD_COUNT:?set SHARD_COUNT}"
trap 'kill 0' EXIT
cd "$REPO"
export PYTHONPATH="$REPO:$ROOT/envs/halo-1.3.0-src"
export HF_HOME="$ROOT/hf_cache" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
"$ROOT/envs/halo-eval/bin/python" -m ot_agent.algotune_runner \
  --arm-name "$ARM" --model-path "${MODEL_PATH:-$ROOT/halo_ckpts/$ARM}" --seed "$SEED" \
  --out-dir "${OUT:-$REPO/runs/algotune}" --tasks-file "$ROOT/algotune/tasks.json" \
  --algotune-repo "$ROOT/algotune/AlgoTune" --algotune-python "$ROOT/envs/algotune-env/bin/python" \
  --data-dir "$ROOT/algotune/hf_subset/data" --work-dir "$ROOT/algotune/work/${SLURM_JOB_ID:-manual_$$}" \
  --shard-index "$SHARD_INDEX" --shard-count "$SHARD_COUNT" ${EXTRA:-}
