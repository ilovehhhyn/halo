"""Aggregates CO-Bench test scores per checkpoint and compares each checkpoint with a baseline, task by task.

    python3.12 ot_agent/cobench_report.py --runs-dir runs/cobench --baseline nem-untouched --out runs/cobench/report.json

Definitions, for a checkpoint c, task t and seed s, with score(c, t, s) in [0, 1] from cobench_test_score.py:

    task score        m(c, t) = mean over seeds of score(c, t, s)
    average score     mean over tasks of m(c, t)                      (the benchmark's headline number)
    difference        d(t) = m(c, t) - m(baseline, t), averaged over tasks
    interval          percentile bootstrap over tasks, BOOTSTRAP_RESAMPLES resamples of d(t), 95%
    sign test         two-sided exact binomial test on the tasks with d(t) != 0

"first" is the step-1 reply (one attempt, no feedback); "best" is the step with the highest development score
among REFINEMENT steps (what the Greedy Refinement agent returns). Only tasks that every listed checkpoint
finished for every listed seed are compared; the rest are listed as missing.
"""

import argparse
import json
import math
import pathlib
import random
from collections import defaultdict

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
TRAINING_OVERLAP_PREFIX = "Packing unequal"  # circle packing was a training task of the earlier project stage


def sign_test_p(wins: int, losses: int) -> float:
    """Return the two-sided exact binomial p-value for `wins` against `losses` under probability 1/2."""
    total = wins + losses
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, count) for count in range(min(wins, losses) + 1)) / 2**total
    return min(1.0, 2 * tail)


def bootstrap_interval(differences: list[float]) -> tuple[float, float]:
    """Return the 95% percentile interval of the mean of `differences`, resampling tasks with replacement."""
    generator = random.Random(BOOTSTRAP_SEED)
    count = len(differences)
    means = sorted(sum(generator.choices(differences, k=count)) / count for _ in range(BOOTSTRAP_RESAMPLES))
    return means[int(0.025 * BOOTSTRAP_RESAMPLES)], means[int(0.975 * BOOTSTRAP_RESAMPLES) - 1]


def compare(task_scores: dict[str, float], baseline_scores: dict[str, float], tasks: list[str]) -> dict:
    """Return the mean difference to the baseline over `tasks`, its interval, and wins, losses and ties."""
    differences = [task_scores[task] - baseline_scores[task] for task in tasks]
    wins = sum(1 for value in differences if value > 0)
    losses = sum(1 for value in differences if value < 0)
    low, high = bootstrap_interval(differences)
    return {
        "mean_difference": sum(differences) / len(differences),
        "interval_95": [low, high],
        "wins": wins,
        "losses": losses,
        "ties": len(differences) - wins - losses,
        "sign_test_p": sign_test_p(wins, losses),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=pathlib.Path, required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--arms", default="", help="comma-separated; default: every checkpoint with test scores")
    parser.add_argument("--seeds", default="", help="comma-separated; default: every seed with test scores")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    arguments = parser.parse_args()

    scores: dict = defaultdict(dict)  # (arm, candidate) -> {(task, seed): report}
    for test_file in sorted((arguments.runs_dir / "test").glob("*.json")):
        result = json.loads(test_file.read_text())
        for candidate in ("first", "best"):
            scores[(result["arm"], candidate)][(result["task"], result["seed"])] = result[candidate]
    arms = [arm for arm in arguments.arms.split(",") if arm] or sorted({arm for arm, _ in scores})
    seeds = [int(seed) for seed in arguments.seeds.split(",") if seed] or sorted({seed for cells in scores.values() for _, seed in cells})
    steps: dict = defaultdict(list)  # arm -> every refinement step of every (task, seed) in `seeds`
    for record_file in sorted((arguments.runs_dir / "per_task").glob("*.json")):
        record = json.loads(record_file.read_text())
        if record["seed"] in seeds:
            steps[record["arm"]].extend(step | {"at_token_limit": step["new_tokens"] >= record["settings"]["max_new_tokens"]} for step in record["steps"])
    if arguments.baseline not in arms:
        raise SystemExit(f"baseline {arguments.baseline!r} has no test scores in {arguments.runs_dir}; checkpoints found: {arms}")
    every_task = sorted({task for cells in scores.values() for task, _ in cells})
    complete = [task for task in every_task if all((task, seed) in scores[(arm, "first")] for arm in arms for seed in seeds)]
    subsets = {"all": complete, "without_packing": [task for task in complete if not task.startswith(TRAINING_OVERLAP_PREFIX)]}

    report = {"arms": arms, "seeds": seeds, "tasks_compared": len(complete), "tasks_missing": [task for task in every_task if task not in complete], "by_arm": {}}
    task_means: dict = {}
    for arm in arms:
        for candidate in ("first", "best"):
            cells = scores[(arm, candidate)]
            task_means[(arm, candidate)] = {task: sum(cells[(task, seed)]["score"] for seed in seeds) / len(seeds) for task in complete}
    for arm in arms:
        entry: dict = {}
        for candidate in ("first", "best"):
            cells = [scores[(arm, candidate)][(task, seed)] for task in complete for seed in seeds]
            entry[candidate] = {
                "share_of_runs_with_positive_score": sum(1 for cell in cells if cell["score"] > 0) / len(cells),
                "share_of_runs_feasible_on_every_instance": sum(1 for cell in cells if cell["instances"] > 0 and cell["instances_feasible"] == cell["instances"]) / len(cells),
                "scorer_failures": sum(1 for cell in cells if "scorer_failure" in cell),
            }
            for subset_name, tasks in subsets.items():
                means = task_means[(arm, candidate)]
                entry[candidate][f"average_score_{subset_name}"] = sum(means[task] for task in tasks) / len(tasks)
                if arm != arguments.baseline:
                    entry[candidate][f"versus_baseline_{subset_name}"] = compare(means, task_means[(arguments.baseline, candidate)], tasks)
        arm_steps = steps[arm]
        entry["refinement_steps"] = {
            "count": len(arm_steps),
            "share_with_code": sum(1 for step in arm_steps if step["code"] != "") / len(arm_steps),
            "share_with_positive_dev_score": sum(1 for step in arm_steps if step["dev_score"] > 0) / len(arm_steps),
            "mean_new_tokens": sum(step["new_tokens"] for step in arm_steps) / len(arm_steps),
            "share_at_token_limit": sum(1 for step in arm_steps if step["at_token_limit"]) / len(arm_steps),
            "scorer_failures": sum(1 for step in arm_steps if step.get("scorer_failure")),
        }
        report["by_arm"][arm] = entry
    report["task_scores"] = {f"{arm}|{candidate}": means for (arm, candidate), means in task_means.items()}
    arguments.out.write_text(json.dumps(report, indent=1))

    print(f"tasks compared: {len(complete)} of {len(every_task)}; seeds {seeds}; missing: {report['tasks_missing']}")
    for arm in arms:
        entry = report["by_arm"][arm]
        for candidate in ("first", "best"):
            cell = entry[candidate]
            line = f"{arm:28s} {candidate:5s} avg={cell['average_score_all']:.4f} no_packing={cell['average_score_without_packing']:.4f} positive={cell['share_of_runs_with_positive_score']:.0%} all_feasible={cell['share_of_runs_feasible_on_every_instance']:.0%}"
            if arm != arguments.baseline:
                versus = cell["versus_baseline_all"]
                line += f" | vs base {versus['mean_difference']:+.4f} [{versus['interval_95'][0]:+.4f}, {versus['interval_95'][1]:+.4f}] W-L-T {versus['wins']}-{versus['losses']}-{versus['ties']} p={versus['sign_test_p']:.3f}"
            print(line)
        refinement = entry["refinement_steps"]
        print(f"{'':28s} steps={refinement['count']} with_code={refinement['share_with_code']:.0%} dev_positive={refinement['share_with_positive_dev_score']:.0%} tokens={refinement['mean_new_tokens']:.0f} at_limit={refinement['share_at_token_limit']:.0%} scorer_failures={refinement['scorer_failures']}")


if __name__ == "__main__":
    main()
