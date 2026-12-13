"""Prints one line per finished (checkpoint, seed, task) and per-checkpoint means of development scores."""
import collections, glob, json, sys
rows = collections.defaultdict(list)
for path in sorted(glob.glob(sys.argv[1] + "/per_task/*.json")):
    record = json.load(open(path)); steps = record["steps"]; limit = record["settings"]["max_new_tokens"]
    best = max(step["dev_score"] for step in steps)
    rows[(record["arm"], record["seed"])].append((record["task"], steps[0]["dev_score"], best, sum(s["new_tokens"] for s in steps) / len(steps), sum(s["new_tokens"] >= limit for s in steps), sum(s["code"] == "" for s in steps), sum(bool(s["scorer_failure"]) for s in steps), sum(s["generation_seconds"] for s in steps)))
    if len(sys.argv) > 2:
        print(f"{record['arm']:24s} s{record['seed']} {record['task'][:36]:36s} step1={steps[0]['dev_score']:.3f} best={best:.3f} tokens={rows[(record['arm'], record['seed'])][-1][3]:.0f} at_limit={rows[(record['arm'], record['seed'])][-1][4]} no_code={rows[(record['arm'], record['seed'])][-1][5]}")
for key, cells in sorted(rows.items()):
    count = len(cells)
    print(f"{key[0]:24s} s{key[1]} tasks={count:2d} dev_step1={sum(c[1] for c in cells) / count:.3f} dev_best={sum(c[2] for c in cells) / count:.3f} tokens/step={sum(c[3] for c in cells) / count:.0f} at_limit={sum(c[4] for c in cells)}/{6 * count} no_code={sum(c[5] for c in cells)} scorer_failures={sum(c[6] for c in cells)} gen_min/task={sum(c[7] for c in cells) / count / 60:.1f}")
