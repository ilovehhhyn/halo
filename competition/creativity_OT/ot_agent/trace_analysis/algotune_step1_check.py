"""Summarizes feedback speedups by step: if step 1 shares a process with the reference timing, it reads about 1.0x."""
import collections, glob, json
by_step = collections.defaultdict(list)
for path in glob.glob("runs/algotune/per_task/*.json"):
    for step in json.load(open(path))["steps"]:
        by_step[step["step"]].append(step["dev_speedup"])
for step, values in sorted(by_step.items()):
    valid = [value for value in values if value is not None]
    near_one = sum(1 for value in valid if 0.97 <= value <= 1.03)
    print(f"step {step}: attempts {len(values)}, fully valid {len(valid)}, of which within 3% of 1.0x: {near_one}, above 1.1x: {sum(1 for v in valid if v > 1.1)}")
