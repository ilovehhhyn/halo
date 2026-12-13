"""Compares development scores on the tasks that every checkpoint has finished for a seed."""
import collections, glob, json, sys
cells = collections.defaultdict(dict)
for path in sorted(glob.glob(sys.argv[1] + "/per_task/*.json")):
    r = json.load(open(path)); s = r["steps"]; limit = r["settings"]["max_new_tokens"]
    cells[(r["seed"], r["task"])][r["arm"]] = (s[0]["dev_score"], max(x["dev_score"] for x in s), sum(x["new_tokens"] for x in s) / len(s), sum(x["new_tokens"] >= limit for x in s))
arms = ["nem-untouched", "v4-final-merged", "v5-rw-grad-ot-merged"]
for seed in sorted({k[0] for k in cells}):
    common = sorted(task for (sd, task), by_arm in cells.items() if sd == seed and all(a in by_arm for a in arms))
    print(f"seed {seed}: finished per arm", {a: sum(1 for (sd, t), b in cells.items() if sd == seed and a in b) for a in arms}, "common", len(common))
    for task in common:
        row = cells[(seed, task)]
        print(f"  {task[:40]:40s} " + "  ".join(f"{row[a][0]:.3f}/{row[a][1]:.3f}" for a in arms))
    if common:
        for a in arms:
            n = len(common)
            first = sum(cells[(seed, t)][a][0] for t in common) / n; best = sum(cells[(seed, t)][a][1] for t in common) / n
            tok = sum(cells[(seed, t)][a][2] for t in common) / n; lim = sum(cells[(seed, t)][a][3] for t in common)
            wins = sum(cells[(seed, t)][a][1] > cells[(seed, t)][arms[0]][1] for t in common); losses = sum(cells[(seed, t)][a][1] < cells[(seed, t)][arms[0]][1] for t in common)
            print(f"  MEAN {a:24s} step1={first:.3f} best={best:.3f} tokens/step={tok:.0f} at_limit={lim}/{6 * n} best-vs-base W-L-T={wins}-{losses}-{n - wins - losses}")
