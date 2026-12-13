"""Scores saved CO-Bench candidates on test instances, on CPU, and writes one report per candidate.

    cobench-env/bin/python cobench_test_score.py --runs-dir runs/cobench --repo CO-Bench --work-dir work \
        --max-instances 48 --workers 28 --memory-limit-gib 16

For every (checkpoint, seed, task) file that cobench_runner.py wrote, two candidates are scored on the test
split: the reply of step 1 (one attempt, no feedback) and the step with the best development score (the
solution that the Greedy Refinement agent returns). A candidate without code scores 0 and is not run.

A solution's score depends on what it computes within the benchmark's 10-second limit, so shards split the
work by task: every checkpoint's candidates for one (task, seed) run in the same job on the same node. Pass
--seed and --arms so a job scores only a seed that every listed checkpoint has finished.

At most --max-instances test instances per task are run, taken round-robin over the task's files in sorted
order; the published benchmark runs all of them (3,505 over 36 tasks).
"""

import argparse
import json
import pathlib
import subprocess
import sys

SOLVE_TIMEOUT_SECONDS = 10  # the benchmark's limit per instance; cobench_score.py enforces the same value
STARTUP_SECONDS = 600  # one task's test files take minutes to load
HEAVY_TASK = "Maximal independent set"  # its test graphs take over 10 GB per process, so it runs with few workers
EXPECTED_ARMS_MINIMUM = 2  # a comparison needs a baseline and at least one other checkpoint


def candidates_of(record: dict) -> dict[str, dict | None]:
    """Return the step-1 reply and the best step of one (checkpoint, seed, task) record."""
    by_number = {step["step"]: step for step in record["steps"]}
    return {"first": by_number[1], "best": None if record["best_step"] is None else by_number[record["best_step"]]}


def score_on_test(code: str, task: str, tag: str, arguments: argparse.Namespace) -> dict:
    """Run cobench_score.py on the test split and return its report, or a zero score with `scorer_failure` set."""
    code_file = arguments.work_dir / f"{tag}.py"
    report_file = arguments.work_dir / f"{tag}.json"
    code_file.write_text(code)
    report_file.unlink(missing_ok=True)
    command = [
        sys.executable, str(pathlib.Path(__file__).with_name("cobench_score.py")),
        "--repo", str(arguments.repo), "--task", task, "--code-file", str(code_file), "--split", "test",
        "--max-instances", str(arguments.max_instances), "--workers", str(arguments.workers),
        "--memory-limit-gib", str(arguments.memory_limit_gib), "--out", str(report_file),
    ]  # fmt: skip
    limit_seconds = STARTUP_SECONDS + -(-arguments.max_instances // arguments.workers) * (SOLVE_TIMEOUT_SECONDS + 2)
    clean_environment = {"PATH": "/usr/bin:/bin", "HOME": str(arguments.work_dir), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    failure = None
    try:
        done = subprocess.run(command, cwd=arguments.work_dir, env=clean_environment, capture_output=True, text=True, timeout=limit_seconds, check=False)
        if done.returncode != 0 or not report_file.is_file():
            failure = f"exit {done.returncode}: {done.stderr.strip()[-300:]}"
    except subprocess.TimeoutExpired:
        failure = f"no report within {limit_seconds} s"
    if failure is not None:
        print(f"SCORER FAILURE task={task!r} tag={tag}: {failure}", flush=True)
        return {"score": 0.0, "instances": 0, "instances_with_a_number": 0, "instances_feasible": 0, "errors": [], "scorer_failure": failure}
    return json.loads(report_file.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=pathlib.Path, required=True, help="holds per_task/, receives test/")
    parser.add_argument("--repo", type=pathlib.Path, required=True)
    parser.add_argument("--work-dir", type=pathlib.Path, required=True)
    parser.add_argument("--max-instances", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--memory-limit-gib", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arms", required=True, help="checkpoints separated by ':'; each must have finished every task")
    parser.add_argument("--task-scope", choices=("all", "only-heavy", "except-heavy"), default="all", help=f"run, skip or isolate {HEAVY_TASK!r}")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    arguments = parser.parse_args()

    arguments.work_dir.mkdir(parents=True, exist_ok=True)
    test_dir = arguments.runs_dir / "test"
    test_dir.mkdir(exist_ok=True)
    arms = arguments.arms.split(":")
    if len(arms) < EXPECTED_ARMS_MINIMUM or "," in arguments.arms:
        raise SystemExit(f"--arms {arguments.arms!r} must list at least {EXPECTED_ARMS_MINIMUM} checkpoints separated by ':'")
    loaded = {
        record_file: record
        for record_file in sorted((arguments.runs_dir / "per_task").glob("*.json"))
        if (record := json.loads(record_file.read_text()))["seed"] == arguments.seed and record["arm"] in arms
    }
    finished = {arm: {record["task"] for record in loaded.values() if record["arm"] == arm} for arm in arms}
    every_task = set().union(*finished.values())
    unfinished = {arm: len(every_task - tasks) for arm, tasks in finished.items() if tasks != every_task}
    if unfinished:
        raise SystemExit(f"seed {arguments.seed} is not finished for every checkpoint (tasks missing: {unfinished}); wait for generation")
    scoped = sorted(
        task for task in {record["task"] for record in loaded.values()}
        if arguments.task_scope == "all" or (task == HEAVY_TASK) == (arguments.task_scope == "only-heavy")
    )
    my_tasks = set(scoped[arguments.shard_index :: arguments.shard_count])
    records = {record_file: record for record_file, record in loaded.items() if record["task"] in my_tasks}
    print(f"{len(records)} (checkpoint, seed, task) records over {len(my_tasks)} tasks in this shard", flush=True)
    for record_file, record in sorted(records.items(), key=lambda item: (item[1]["task"], item[0].name)):
        out_file = test_dir / record_file.name
        if out_file.is_file():
            continue
        chosen = candidates_of(record)
        reports = {}
        for name, step in chosen.items():
            same_as_first = name == "best" and step is not None and step["step"] == 1
            if same_as_first:
                reports[name] = reports["first"]
            elif step is None or step["code"] == "":
                reports[name] = {"score": 0.0, "instances": 0, "instances_with_a_number": 0, "instances_feasible": 0, "errors": ["no python code block"]}
            else:
                reports[name] = score_on_test(step["code"], record["task"], f"{record_file.stem}__{name}", arguments)
            reports[name] = {key: value for key, value in reports[name].items() if key != "feedback"} | {"step": None if step is None else step["step"]}
        result = {"task": record["task"], "arm": record["arm"], "seed": record["seed"], "max_instances": arguments.max_instances, **reports}
        temporary = out_file.with_name(out_file.name + ".tmp")
        temporary.write_text(json.dumps(result, indent=1))
        temporary.replace(out_file)
        print(f"{record_file.stem}: first={reports['first']['score']:.4f} best={reports['best']['score']:.4f} (step {reports['best']['step']})", flush=True)
    print("TEST_SCORING_DONE", flush=True)


if __name__ == "__main__":
    main()
