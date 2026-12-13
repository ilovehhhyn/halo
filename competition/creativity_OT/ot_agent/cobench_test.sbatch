#!/bin/bash
# Scores saved CO-Bench candidates on test instances for one shard of tasks, on CPU.
# Required variables: SEED, ARMS (separated by ':'), SHARD_INDEX, SHARD_COUNT. Optional: RUNS, TASK_SCOPE, WORKERS, MEMORY_LIMIT_GIB.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --output=/scratch/gpfs/ARORA/NETID/halo_creativity_OT/logs/della/%x_%j.out
set -euo pipefail
ROOT=/scratch/gpfs/ARORA/NETID
REPO=$ROOT/halo_creativity_OT
: "${SEED:?set SEED}" "${ARMS:?set ARMS}" "${SHARD_INDEX:?set SHARD_INDEX}" "${SHARD_COUNT:?set SHARD_COUNT}"
cd "$REPO"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
"$ROOT/envs/cobench-env/bin/python" ot_agent/cobench_test_score.py \
  --runs-dir "${RUNS:-$REPO/runs/cobench}" --repo "$ROOT/cobench/CO-Bench" \
  --work-dir "$ROOT/cobench/work/test_${SLURM_JOB_ID:-manual}" \
  --max-instances 48 --workers "${WORKERS:-28}" --memory-limit-gib "${MEMORY_LIMIT_GIB:-32}" --task-scope "${TASK_SCOPE:-all}" \
  --seed "$SEED" --arms "$ARMS" --shard-index "$SHARD_INDEX" --shard-count "$SHARD_COUNT"
