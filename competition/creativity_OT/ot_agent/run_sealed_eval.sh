#!/usr/bin/env bash
# Scores one model on the nine sealed math tasks: seeds 11, 23, 37, six attempts per seed, no repair step.
# Usage: bash competition/creativity_OT/ot_agent/run_sealed_eval.sh MODEL [OUT_DIR]
#   MODEL    a HuggingFace repository ID or a local folder with the merged weights
#   OUT_DIR  where the result files go; the default is outside the repository tree
set -euo pipefail
: "${1:?usage: run_sealed_eval.sh MODEL [OUT_DIR]; MODEL must be a HuggingFace repository ID or a local folder}"
MODEL="$1"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARM="$(basename "$MODEL")"
OUT="${2:-${TMPDIR:-/tmp}/halo_creativity_sealed_eval/$ARM}"
cd "$PROJECT"
export PYTHONPATH="$PROJECT${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
python ot_agent/della_eval_runner.py --suite sealed_v4 --arm-name "$ARM" --model-path "$MODEL" \
    --out-dir "$OUT" --seeds 11,23,37 --no-self-fix
python ot_agent/print_sealed_score.py "$OUT/$ARM.json"
