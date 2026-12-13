#!/bin/bash
# Checks the official AlgoTune test path: the reference solver timed against itself should score about 1.0x.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/gpfs/ARORA/NETID/algotune/ref_test_%j.out
cd /scratch/gpfs/ARORA/NETID/algotune
S=$(date +%s)
ALGOTUNE_HF_DISABLE=1 OMP_NUM_THREADS=1 /scratch/gpfs/ARORA/NETID/envs/algotune-env/bin/python /scratch/gpfs/ARORA/NETID/halo_creativity_OT/ot_agent/algotune_score.py --repo AlgoTune --data-dir hf_subset/data --task water_filling --code-file work/ref_water_filling.py --split test --out work/ref_test.json > work/ref_test.log 2>&1
echo "exit $? wall $(( $(date +%s) - S )) s"
cat work/ref_test.json
