"""Aggregates AlgoTune test speedups per checkpoint and compares checkpoints with a baseline, task by task.

    python3.12 ot_agent/algotune_report.py --runs-dir runs/algotune --baseline nem-untouched \
        --published AlgoTune/reports/agent_summary.json --out runs/algotune/report.json

AlgoTune's score (Press et al., arXiv 2507.15887, section 2.3): a task's speedup counts only when every test
output is valid, and a missing or below-1 speedup counts as 1x, because the reference is always available.

    s(c, t)   = max(1, speedup)  if checkpoint c has a fully valid solver for task t, else 1
    score(c)  = harmonic mean over tasks of s(c, t)
    d(t)      = log s(c, t) - log s(baseline, t); the interval is a percentile bootstrap over tasks of mean d,
                BOOTSTRAP_RESAMPLES resamples, 95%, reported as a ratio exp(mean d)

Leaderboard rows use the per-task speedups the repository ships for the same tasks, under the official agent
protocol and hardware, so they are context, not a paired comparison.
"""

import argparse
import json
import math
import pathlib
import random
from collections import defaultdict

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
MEANINGFUL_SPEEDUP = 1.1  # a task counts as improved at 1.1x or more
TRAINING_OVERLAP = ("pde_burgers1d",)  # v5 trained on a Burgers equation task of our own


def floored(speedup: float | None) -> float:
    """Return AlgoTune's per-task score: the speedup, at least 1, and 1 when there is none."""
    return 1.0 if speedup is None else max(1.0, float(speedup))


def harmonic_mean(values: list[float]) -> float:
    """Return the harmonic mean of positive values."""
    return len(values) / sum(1.0 / value for value in values)


def compare(scores: dict[str, float], baseline: dict[str, float], tasks: list[str]) -> dict:
    """Return the geometric-mean ratio to the baseline over `tasks`, its bootstrap interval and wins/losses."""
    differences = [math.log(scores[task]) - math.log(baseline[task]) for task in tasks]
    generator = random.Random(BOOTSTRAP_SEED)
    means = sorted(sum(generator.choices(differences, k=len(differences))) / len(differences) for _ in range(BOOTSTRAP_RESAMPLES))
    wins = sum(1 for value in differences if value > 1e-9)
    losses = sum(1 for value in differences if value < -1e-9)
    tail = sum(math.comb(wins + losses, k) for k in range(min(wins, losses) + 1)) / 2 ** (wins + losses) if wins + losses > 0 else 0.5
    return {
        "ratio": math.exp(sum(differences) / len(differences)),
        "interval_95": [math.exp(means[int(0.025 * BOOTSTRAP_RESAMPLES)]), math.exp(means[int(0.975 * BOOTSTRAP_RESAMPLES) - 1])],
        "wins": wins, "losses": losses, "ties": len(differences) - wins - losses, "sign_test_p": min(1.0, 2 * tail),
    }  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=pathlib.Path, required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--published", type=pathlib.Path, required=True, help="AlgoTune's reports/agent_summary.json")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--test-subdir", default="test_fixed", help="test_fixed (best step) or test_fixed_first (step 1)")
    parser.add_argument("--per-task-subdir", default="per_task_fixed")
    arguments = parser.parse_args()

    results: dict = defaultdict(dict)
    for test_file in sorted((arguments.runs_dir / arguments.test_subdir).glob("*.json")):
        result = json.loads(test_file.read_text())
        results[result["arm"]][result["task"]] = result
    steps: dict = defaultdict(list)
    for record_file in sorted((arguments.runs_dir / arguments.per_task_subdir).glob("*.json")):
        record = json.loads(record_file.read_text())
        steps[record["arm"]].extend(step | {"limit": record["settings"]["max_new_tokens"]} for step in record["steps"])
    arms = sorted(results)
    if arguments.baseline not in arms:
        raise SystemExit(f"baseline {arguments.baseline!r} has no test results; found {arms}")
    tasks = sorted(set.intersection(*(set(results[arm]) for arm in arms)))
    subsets = {"all": tasks, "without_training_overlap": [task for task in tasks if task not in TRAINING_OVERLAP]}
    scores = {arm: {task: floored(results[arm][task].get("speedup")) for task in tasks} for arm in arms}
    report = {"tasks": tasks, "by_arm": {}, "published": {}}
    for arm in arms:
        entry = {
            "tasks_with_valid_solver": sum(1 for task in tasks if results[arm][task].get("speedup") is not None),
            "tasks_at_least_1_1x": sum(1 for task in tasks if scores[arm][task] >= MEANINGFUL_SPEEDUP),
            "scorer_failures": sum(1 for task in tasks if "scorer_failure" in str(results[arm][task].get("error"))),
        }
        for name, subset in subsets.items():
            entry[f"harmonic_mean_{name}"] = harmonic_mean([scores[arm][task] for task in subset])
            if arm != arguments.baseline:
                entry[f"versus_baseline_{name}"] = compare(scores[arm], scores[arguments.baseline], subset)
        arm_steps = steps[arm]
        entry["refinement_steps"] = {
            "count": len(arm_steps),
            "share_with_solver_class": sum(1 for step in arm_steps if step["code"] != "") / len(arm_steps),
            "share_fully_valid_on_feedback": sum(1 for step in arm_steps if step["dev_speedup"] is not None) / len(arm_steps),
            "mean_new_tokens": sum(step["new_tokens"] for step in arm_steps) / len(arm_steps),
            "share_at_token_limit": sum(1 for step in arm_steps if step["new_tokens"] >= step["limit"]) / len(arm_steps),
        }
        report["by_arm"][arm] = entry
    published = json.loads(arguments.published.read_text())
    for model in sorted({model for task in tasks for model in published.get(task, {})}):
        values = []
        for task in tasks:
            raw = published.get(task, {}).get(model, {}).get("final_speedup")
            values.append(floored(None if raw in (None, "N/A") else float(raw)))
        report["published"][model] = harmonic_mean(values)
    report["task_scores"] = scores
    arguments.out.write_text(json.dumps(report, indent=1))

    print(f"tasks compared: {len(tasks)}")
    for arm, entry in report["by_arm"].items():
        line = f"{arm:22s} score={entry['harmonic_mean_all']:.3f} (no overlap {entry['harmonic_mean_without_training_overlap']:.3f}) valid_solver={entry['tasks_with_valid_solver']}/{len(tasks)} >=1.1x={entry['tasks_at_least_1_1x']}"
        if arm != arguments.baseline:
            versus = entry["versus_baseline_all"]
            line += f" | vs base ratio {versus['ratio']:.3f} [{versus['interval_95'][0]:.3f}, {versus['interval_95'][1]:.3f}] W-L-T {versus['wins']}-{versus['losses']}-{versus['ties']} p={versus['sign_test_p']:.3f}"
        print(line)
        refinement = entry["refinement_steps"]
        print(f"{'':22s} steps={refinement['count']} solver_class={refinement['share_with_solver_class']:.0%} valid_feedback={refinement['share_fully_valid_on_feedback']:.0%} tokens={refinement['mean_new_tokens']:.0f} at_limit={refinement['share_at_token_limit']:.0%}")
    print("published (official agent, same tasks):", ", ".join(f"{model} {value:.2f}" for model, value in sorted(report["published"].items(), key=lambda item: -item[1])))


if __name__ == "__main__":
    main()
