"""Measures how far each checkpoint's AlgoTune attempts depart from the reference and from each other."""
import ast, glob, itertools, json, re, statistics, sys
from collections import defaultdict

root = sys.argv[1]
tasks = json.load(open(f"{root}/runs/algotune_setup/algotune_tasks.json"))["tasks"]
STD = {"typing", "math", "itertools", "collections", "functools", "heapq", "bisect", "random", "time", "logging", "sys", "os", "copy", "operator", "dataclasses", "__future__", "array", "struct", "numbers", "warnings", "enum", "abc"}

def tokens(code):
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", code))

def modules(code):
    found = set()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {re.sub(r"\..*", "", m) for m in re.findall(r"^\s*(?:from|import)\s+([\w.]+)", code, flags=re.M)} - STD
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    return found - STD

def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0

rows = defaultdict(lambda: defaultdict(list))
for path in sorted(glob.glob(f"{root}/runs/algotune/per_task_fixed/*.json")):
    record = json.load(open(path))
    arm, task = record["arm"], record["task"]
    reference = tasks[task]
    ref_tokens = tokens(reference["reference_solve"])
    ref_modules = {line.split()[1].split(".")[0] for line in reference["module_imports"] if line.split()[1].split(".")[0] not in STD}
    attempts = [step for step in record["steps"] if step["code"]]
    sims = [jaccard(tokens(step["code"]), ref_tokens) for step in attempts]
    copies = [s >= 0.6 for s in sims]
    left = [bool(ref_modules) and not (modules(step["code"]) & ref_modules) for step in attempts]
    signatures = {frozenset(modules(step["code"])) for step in attempts}
    pair = [1 - jaccard(tokens(a["code"]), tokens(b["code"])) for a, b in itertools.combinations(attempts, 2)]
    r = rows[arm]
    r["attempts"].append(len(attempts)); r["copies"].append(sum(copies)); r["left"].append(sum(left))
    r["signatures"].append(len(signatures)); r["pair_distance"].append(statistics.mean(pair) if pair else 0.0)
    r["sim_to_ref"].extend(sims)
    for step, is_copy in zip(attempts, copies):
        if not is_copy:
            r["novel"].append(1)
            r["novel_valid"].append(step["dev_speedup"] is not None)
            r["novel_fast"].append(step["dev_speedup"] is not None and step["dev_speedup"] >= 1.1)
for arm, r in sorted(rows.items()):
    n = sum(r["attempts"])
    print(f"{arm:22s} attempts={n} near-copies={sum(r['copies'])/n:.0%} left_reference_library={sum(r['left'])/n:.0%} "
          f"mean_similarity_to_reference={statistics.mean(r['sim_to_ref']):.2f} distinct_library_sets_per_task={statistics.mean(r['signatures']):.2f} "
          f"pairwise_distance_within_task={statistics.mean(r['pair_distance']):.2f} | non-copies={len(r['novel'])}: valid={statistics.mean(r['novel_valid']):.0%} faster>=1.1x={statistics.mean(r['novel_fast']):.0%}")
# Paired per task: distinct library sets and pairwise distance versus the base
base = rows["nem-untouched"]
for arm in rows:
    if arm == "nem-untouched": continue
    for key in ("signatures", "pair_distance", "copies"):
        diffs = [a - b for a, b in zip(rows[arm][key], base[key])]
        print(f"  {arm} vs base, {key}: mean diff {statistics.mean(diffs):+.3f}, tasks higher/lower/equal {sum(d > 0 for d in diffs)}/{sum(d < 0 for d in diffs)}/{sum(d == 0 for d in diffs)}")
