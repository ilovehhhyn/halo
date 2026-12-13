#!/bin/bash
# Runs one arm of one suite with della_eval_runner.py on one 80 GB GPU; resubmitting resumes per problem.
# Usage: sbatch --job-name=NAME --export=ALL,SUITE=...,ARM=...,OUT=...,EXTRA="--no-self-fix" ot_agent/della_eval.sbatch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/gpfs/ARORA/NETID/halo_creativity_OT/logs/della/%x_%j.out

set -euo pipefail
ROOT=/scratch/gpfs/ARORA/NETID
REPO=$ROOT/halo_creativity_OT
: "${SUITE:?set SUITE to sealed_v4 or realworld_v5}" "${ARM:?set ARM to a folder under $ROOT/halo_ckpts}" "${OUT:?set OUT to a folder under runs/}"
trap 'kill 0' EXIT
cd "$REPO"
export PYTHONPATH="$REPO:$ROOT/envs/halo-1.3.0-src"
export HF_HOME="$ROOT/hf_cache" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
"$ROOT/envs/halo-eval/bin/python" ot_agent/della_eval_runner.py \
    --suite "$SUITE" --arm-name "$ARM" --model-path "${MODEL_PATH:-$ROOT/halo_ckpts/$ARM}" --out-dir "$OUT" ${EXTRA:-}
