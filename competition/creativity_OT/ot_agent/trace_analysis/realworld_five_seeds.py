"""Combines the real-world suite's seeds 11, 23 (runs/realworld_eval_v5) with 37, 53, 71 (runs/realworld_eval_v5_extra_seeds).

For each (checkpoint, task) it averages the best score over five seeds and counts the seeds that beat the
task's reference. Comparisons with the untouched base are per task (sign test over tasks) and per (task, seed)
pair (sign test over pairs, which are not independent across seeds of one task). Held-out tasks are the two
`eval_` tasks that no checkpoint trained on.

    python3.12 realworld_five_seeds.py [baseline] [--no-repair]

The suite ran with one self-repair step per broken attempt. With --no-repair the script uses the scores the
runner kept before any repair (`raw_final_best`, `raw_beats_trivial`): the result without self-repair.
"""
import json, math, sys

ARMS = ("nem-untouched", "v5-rw-no-ot-merged", "v5-rw-emb-ot-merged", "v5-rw-grad-ot-merged")

def sign_p(wins, losses):
    n = wins + losses
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n)

NO_REPAIR = "--no-repair" in sys.argv
POSITIONAL = [argument for argument in sys.argv[1:] if not argument.startswith("--")]
BEST, BEATS = ("raw_final_best", "raw_beats_trivial") if NO_REPAIR else ("final_best", "beats_trivial")
runs = {}
for arm in ARMS:
    for folder in ("runs/realworld_eval_v5", "runs/realworld_eval_v5_extra_seeds"):
        for pid, record in json.load(open(f"{folder}/{arm}.json"))["per_problem"].items():
            entry = runs.setdefault((arm, pid), {"direction": record["direction"], "reference": record["trivial_baseline"], "seeds": {}})
            for run in record["seed_runs"]:
                entry["seeds"][run["seed"]] = run
tasks = sorted({pid for _, pid in runs})
better = lambda a, b, direction: a > b if direction == "higher" else a < b
print("Scores WITHOUT self-repair" if NO_REPAIR else "Scores WITH one self-repair step")
print(f"{'task':22s} " + " ".join(f"{arm[:18]:>20s}" for arm in ARMS) + "   (mean best over 5 seeds; beats reference k/5)")
for pid in tasks:
    cells = []
    for arm in ARMS:
        e = runs[(arm, pid)]; best = [e["seeds"][s][BEST] for s in sorted(e["seeds"])]
        beats = sum(bool(e["seeds"][s][BEATS]) for s in e["seeds"])
        cells.append(f"{sum(best) / len(best):>12.4f} ({beats}/{len(best)})")
    print(f"{pid:22s} " + " ".join(cells))
base = POSITIONAL[0] if POSITIONAL else "nem-untouched"
for arm in [arm for arm in ARMS if arm != base]:
    for scope, chosen in (("all 6 tasks", tasks), ("2 held-out tasks", [t for t in tasks if t.startswith("eval_")])):
        tw = tl = pw = pl = 0
        for pid in chosen:
            a, b = runs[(arm, pid)], runs[(base, pid)]
            seeds = sorted(set(a["seeds"]) & set(b["seeds"]))
            ma = sum(a["seeds"][s][BEST] for s in seeds) / len(seeds); mb = sum(b["seeds"][s][BEST] for s in seeds) / len(seeds)
            tw += better(ma, mb, a["direction"]); tl += better(mb, ma, a["direction"])
            for s in seeds:
                pw += better(a["seeds"][s][BEST], b["seeds"][s][BEST], a["direction"]); pl += better(b["seeds"][s][BEST], a["seeds"][s][BEST], a["direction"])
        beats = sum(bool(runs[(arm, t)]["seeds"][s][BEATS]) for t in chosen for s in runs[(arm, t)]["seeds"])
        base_beats = sum(bool(runs[(base, t)]["seeds"][s][BEATS]) for t in chosen for s in runs[(base, t)]["seeds"])
        n = sum(len(runs[(arm, t)]["seeds"]) for t in chosen)
        print(f"{arm} vs {base}, {scope}: tasks W-L {tw}-{tl} (p={sign_p(tw, tl):.2f}); task-seed pairs W-L {pw}-{pl} (p={sign_p(pw, pl):.3f}); runs beating the reference {beats}/{n} vs {base_beats}/{n}")
