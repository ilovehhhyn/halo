#!/usr/bin/env bash
# Auto-pick the shortest-queue 80GB GPU partition on Princeton Della and submit v4 + v5 eval jobs.
set -euo pipefail

REPO_DIR="${1:-$PWD}"
CKPT_ROOT="${2:-/scratch/gpfs/$USER/halo_ckpts}"

echo "=== Checking available GPU partitions on Della ==="
sinfo -o "%12P %6a %10l %6D %6t %G" | grep -E "PARTITION|gpu|pli" || true
echo ""
echo "=== Pending GPU jobs by partition ==="
squeue -t PD -o "%P" | sort | uniq -c | sort -n || true

# Prefer shortest-queue GPU partition available to user (defaulting to gpu; override with PART=pli-c ./submit_della_eval.sh)
PART="${PART:-gpu}"
echo ""
echo "Submitting eval jobs to partition: $PART (override with PART=<name> if another partition above has fewer pending jobs)"

mkdir -p "$REPO_DIR/logs/della"

submit_eval() {
    local suite="$1"
    local arm="$2"
    local model_path="$3"
    local out_dir="$4"
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=halo_${suite}_${arm}
#SBATCH --partition=${PART}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --time=02:30:00
#SBATCH --output=${REPO_DIR}/logs/della/%x_%j.out

set -euo pipefail
cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}:\${PYTHONPATH:-}"
export HF_HOME="/scratch/gpfs/\${USER}/hf_cache"
export HF_HUB_OFFLINE=0
export PYTHONUNBUFFERED=1

python3 ot_agent/della_eval_runner.py \
    --suite "${suite}" \
    --arm-name "${arm}" \
    --model-path "${model_path}" \
    --out-dir "${out_dir}"
EOF
}

# 1. Sealed v4 Math Eval (9 tasks x 3 seeds x K=6, uniform 1-step self-fix)
submit_eval sealed_v4 v4-final-merged "${CKPT_ROOT}/v4-final-merged" "${REPO_DIR}/runs/sealed_eval_v4_selffix"
submit_eval sealed_v4 v4-r1-merged "${CKPT_ROOT}/v4-r1-merged" "${REPO_DIR}/runs/sealed_eval_v4_selffix"

# 2. Real-World v5 Eval (6 tasks x 2 seeds x K=6, uniform 1-step self-fix)
submit_eval realworld_v5 v5-rw-grad-ot-merged "${CKPT_ROOT}/v5-rw-grad-ot-merged" "${REPO_DIR}/runs/realworld_eval_v5"
submit_eval realworld_v5 v5-rw-emb-ot-merged "${CKPT_ROOT}/v5-rw-emb-ot-merged" "${REPO_DIR}/runs/realworld_eval_v5"
submit_eval realworld_v5 v5-rw-no-ot-merged "${CKPT_ROOT}/v5-rw-no-ot-merged" "${REPO_DIR}/runs/realworld_eval_v5"
submit_eval realworld_v5 v4-final-merged "${CKPT_ROOT}/v4-final-merged" "${REPO_DIR}/runs/realworld_eval_v5"

echo "All 6 Della eval jobs submitted! Monitor with: squeue -u \$USER"
