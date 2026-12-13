#!/bin/bash
# Waits until AlgoTune generation is finished for all three checkpoints, then submits test scoring once.
set -u
cd /scratch/gpfs/ARORA/NETID/halo_creativity_OT
ARMS=nem-untouched:nem-v2-dapo:v5-rw-emb-ot-merged
for attempt in $(seq 1 240); do
  n=$(ls runs/algotune/per_task | grep -c json)
  echo "$(date +%T) AlgoTune records: $n of 120"
  if [ "$n" -ge 120 ]; then
    for S in $(seq 0 39); do sbatch --parsable --account=arora --partition=cpu --time=08:00:00 --job-name=attest_s11_${S}of40 --export=ALL,SEED=11,ARMS=$ARMS,SHARD_INDEX=$S,SHARD_COUNT=40 ot_agent/algotune_test.sbatch; done
    echo SUBMITTED; exit 0
  fi
  sleep 120
done
echo "GAVE UP after 8 hours"; exit 1
