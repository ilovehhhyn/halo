"""Adds Della sealed-eval arm summaries to a copy of the Modal baseline summary for analyze_sealed_v4.py."""
import json
import sys

base_path, out_path, *arm_paths = sys.argv[1:]
base = json.load(open(base_path))
reference = base["nem-untouched"]["per_problem"]
for path in arm_paths:
    arm = json.load(open(path))
    if arm["enable_self_fix"]:
        raise SystemExit(f"{path} used self-repair; the baseline rows did not")
    if sorted(arm["per_problem"]) != sorted(reference):
        raise SystemExit(f"{path} does not cover the nine sealed tasks")
    entry = {"name": arm["name"], "error_categories": arm["error_categories"], "per_problem": {}}
    for pid, record in arm["per_problem"].items():
        if abs(record["baseline_score"] - reference[pid]["baseline_score"]) > 1e-9:
            raise SystemExit(f"{pid}: the starter score differs between {path} and the baseline summary")
        for run in record["seed_runs"]:
            for step in run["iters"]:
                step.setdefault("err_cat", None)
        entry["per_problem"][pid] = record
    base[arm["name"]] = entry
json.dump(base, open(out_path, "w"))
print("arms:", list(base))
