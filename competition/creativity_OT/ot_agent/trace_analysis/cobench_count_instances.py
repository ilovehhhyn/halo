"""Counts development and test instances per CO-Bench task and times the data load."""
import json, os, sys, time, io, contextlib
sys.path.insert(0, "/scratch/gpfs/ARORA/NETID/cobench/CO-Bench")
sys.path.insert(0, "/scratch/gpfs/ARORA/NETID/halo_creativity_OT/ot_agent")
from evaluation.controller import get_data
from cobench_score import select_instances
root = "/scratch/gpfs/ARORA/NETID/cobench/CO-Bench/data"
rows = {}
for task in sorted(os.listdir(root)):
    if not os.path.isfile(f"{root}/{task}/config.py"):
        continue
    start = time.monotonic()
    with contextlib.redirect_stdout(io.StringIO()):
        data = get_data(task, src_dir=root)
        sizes = {case: len(data.load_data(os.path.join(root, task, case))) for case in data.test_cases}
    dev = data.get_dev()
    rows[task] = {"files": len(sizes), "instances": sum(sizes.values()), "has_dev": dev is not None,
                  "dev": len(select_instances(sizes, dev, "dev", None)), "test": len(select_instances(sizes, dev, "test", None)),
                  "load_s": round(time.monotonic() - start, 1), "prompt_chars": len(data.problem_description)}
    print(task, rows[task], flush=True)
print("TOTAL dev", sum(r["dev"] for r in rows.values()), "test", sum(r["test"] for r in rows.values()), "tasks", len(rows))
json.dump(rows, open("/scratch/gpfs/ARORA/NETID/cobench/instance_counts.json", "w"), indent=1)
