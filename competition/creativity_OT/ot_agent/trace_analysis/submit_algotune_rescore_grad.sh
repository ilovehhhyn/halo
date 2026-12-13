#!/bin/bash
# Waits until the gradient v5 model has finished all 40 AlgoTune tasks, keeps a copy of the three-model
# repaired scores, then submits the rescoring of all four models on CPU, one task per job, so the four
# models of a task are timed on the same node.
set -u
cd /scratch/gpfs/ARORA/NETID/halo_creativity_OT
ARMS=nem-untouched:nem-v2-dapo:v5-rw-emb-ot-merged:v5-rw-grad-ot-merged
for attempt in $(seq 1 360); do
  n=$(ls runs/algotune/per_task | grep -c "^v5-rw-grad-ot-merged__s11__")
  echo "$(date +%T) gradient v5 AlgoTune records: $n of 40"
  if [ "$n" -ge 40 ]; then
    mkdir -p runs/algotune/fixed_three_models_2026-12-09
    for d in per_task_fixed test_fixed test_fixed_first report_best.json report_first.json; do cp -r runs/algotune/$d runs/algotune/fixed_three_models_2026-12-09/; done
    for S in $(seq 0 39); do sbatch --parsable --account=arora --partition=cpu --time=08:00:00 --job-name=atfix4_s11_${S}of40 --export=ALL,SEED=11,ARMS=$ARMS,SHARD_INDEX=$S,SHARD_COUNT=40 ot_agent/algotune_rescore.sbatch; done
    echo SUBMITTED; exit 0
  fi
  sleep 120
done
echo "GAVE UP after 12 hours"; exit 1
