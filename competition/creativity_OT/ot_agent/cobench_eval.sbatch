#!/bin/bash
# Runs one shard of the CO-Bench Greedy Refinement evaluation for one checkpoint and seed on one GPU.
# Required variables: ARM, SEED, SHARD_INDEX, SHARD_COUNT. Optional: MODEL_PATH, OUT.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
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
"$ROOT/envs/halo-eval/bin/python" ot_agent/cobench_runner.py \
  --arm-name "$ARM" --model-path "${MODEL_PATH:-$ROOT/halo_ckpts/$ARM}" --seed "$SEED" \
  --out-dir "${OUT:-$REPO/runs/cobench}" --tasks-file "$ROOT/cobench/tasks.json" \
  --cobench-repo "$ROOT/cobench/CO-Bench" --cobench-python "$ROOT/envs/cobench-env/bin/python" \
  --work-dir "$ROOT/cobench/work/${SLURM_JOB_ID:-manual}" \
  --shard-index "$SHARD_INDEX" --shard-count "$SHARD_COUNT" ${EXTRA:-}
