"""Prints the mean normalized gain of one sealed-eval summary written by della_eval_runner.py.

Formula per task: gain = (score - starter) / |reference - starter|, with the sign flipped for a
task whose lower score is better, so 0 is the starter program and 1 is the reference score. The
printed number is the unweighted mean over the tasks in the file.
"""

# ruff: noqa: T201
import json
import sys

from ot_agent.analyze_sealed_v4 import _norm_gain


def mean_normalized_gain(summary: dict) -> float:
    """Return the unweighted mean over tasks of the normalized gain of each task's mean best score."""
    problems = summary["per_problem"]
    if not problems:
        raise ValueError("summary holds no task; rerun the evaluation")
    gains = [
        _norm_gain(record["mean_best"], record["baseline_score"], record["trivial_baseline"], record["direction"])
        for record in problems.values()
    ]
    return sum(gains) / len(gains)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python ot_agent/print_sealed_score.py SUMMARY.json", file=sys.stderr)
        return 2
    with open(sys.argv[1], encoding="utf-8") as handle:
        summary = json.load(handle)
    print(f"mean_normalized_gain={mean_normalized_gain(summary):.6f} tasks={len(summary['per_problem'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
