#!/bin/bash
# Times every checkpoint's best AlgoTune solver on the test problems of one shard of tasks, on CPU.
# Required variables: SEED, ARMS (separated by ':'), SHARD_INDEX, SHARD_COUNT.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --output=/scratch/gpfs/ARORA/NETID/halo_creativity_OT/logs/della/%x_%j.out
set -euo pipefail
ROOT=/scratch/gpfs/ARORA/NETID
: "${SEED:?set SEED}" "${ARMS:?set ARMS}" "${SHARD_INDEX:?set SHARD_INDEX}" "${SHARD_COUNT:?set SHARD_COUNT}"
cd "$ROOT/halo_creativity_OT"
export PYTHONUNBUFFERED=1
"$ROOT/envs/algotune-env/bin/python" ot_agent/algotune_test_score.py \
  --runs-dir runs/algotune --repo "$ROOT/algotune/AlgoTune" --data-dir "$ROOT/algotune/hf_subset/data" \
  --seed "$SEED" --arms "$ARMS" --work-dir "$ROOT/algotune/work/test_${SLURM_JOB_ID:-manual}" \
  --shard-index "$SHARD_INDEX" --shard-count "$SHARD_COUNT"
