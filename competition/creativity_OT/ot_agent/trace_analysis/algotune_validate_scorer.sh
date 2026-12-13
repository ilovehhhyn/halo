#!/bin/bash
# Checks the two-phase scorer on water_filling with three solvers whose outcome is known:
# the reference (about 1.0x), a fast solver from the run (well above 1x) and a solver that returns wrong answers (no speedup).
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/gpfs/ARORA/NETID/algotune/validate_%j.out
set -u
ROOT=/scratch/gpfs/ARORA/NETID; A=$ROOT/algotune; P=$ROOT/envs/algotune-env/bin/python
SC=$ROOT/halo_creativity_OT/ot_agent/algotune_score.py
W=$A/work/validate_${SLURM_JOB_ID}; mkdir -p $W; cd $A
export ALGOTUNE_HF_DISABLE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$P - <<'PY' > $W/fast.py
import json
d = json.load(open("/scratch/gpfs/ARORA/NETID/halo_creativity_OT/runs/algotune/per_task/nem-untouched__s11__water_filling.json"))
print(next(s["code"] for s in d["steps"] if s["step"] == d["best_step"]))
PY
printf 'import numpy as np\n\nclass Solver:\n    def solve(self, problem, **kwargs):\n        n = len(problem["alpha"])\n        return {"x": [0.0] * n, "Capacity": 0.0}\n' > $W/wrong.py
cp work/ref_water_filling.py $W/reference.py
for SPLIT in dev test; do
  S=$(date +%s); $P $SC --repo AlgoTune --data-dir hf_subset/data --task water_filling --split $SPLIT --phase baseline --baseline-cache $W/base_$SPLIT.json > $W/base_$SPLIT.log 2>&1; echo "$SPLIT baseline exit $? $(( $(date +%s) - S )) s"
  for C in reference fast wrong; do
    S=$(date +%s); $P $SC --repo AlgoTune --data-dir hf_subset/data --task water_filling --split $SPLIT --phase candidate --baseline-cache $W/base_$SPLIT.json --code-file $W/$C.py --out $W/${SPLIT}_$C.json > $W/${SPLIT}_$C.log 2>&1
    echo "$SPLIT $C exit $? $(( $(date +%s) - S )) s: $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get('speedup'), d.get('valid'), d.get('evaluated'), str(d.get('error') or d.get('critical_error'))[:120])" $W/${SPLIT}_$C.json 2>&1)"
  done
done
