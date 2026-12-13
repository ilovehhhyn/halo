"""Times every checkpoint's best AlgoTune solver for one shard of tasks on the 100 test problems, on CPU.

    algotune-env/bin/python algotune_test_score.py --runs-dir runs/algotune --repo AlgoTune --data-dir hf_subset/data \
        --seed 11 --arms a:b:c --work-dir work --shard-index 0 --shard-count 8

For each task in the shard, the best solver of every listed checkpoint (the step with the highest feedback
speedup among fully valid attempts, see algotune_runner.py) goes through algotune_score.py --split test, which
calls the benchmark's AgentCompatibleEvaluator: reference and candidate are timed in the same job, one after
the other, on the same node. A checkpoint without a fully valid attempt is recorded as "no_valid_solver".
Shards split the work by task, so all checkpoints of one task share a node. The job refuses to start until
every listed checkpoint has finished every task for the seed.
"""

import argparse
import json
import pathlib
import subprocess
import sys

TEST_TIMEOUT_SECONDS = 3 * 3600  # the slowest published reference evaluation takes about 2 hours
EXPECTED_ARMS_MINIMUM = 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=pathlib.Path, required=True)
    parser.add_argument("--repo", type=pathlib.Path, required=True)
    parser.add_argument("--data-dir", type=pathlib.Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arms", required=True, help="checkpoints separated by ':'")
    parser.add_argument("--work-dir", type=pathlib.Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    arguments = parser.parse_args()

    arms = arguments.arms.split(":")
    if len(arms) < EXPECTED_ARMS_MINIMUM or "," in arguments.arms:
        raise SystemExit(f"--arms {arguments.arms!r} must list at least {EXPECTED_ARMS_MINIMUM} checkpoints separated by ':'")
    records = {}
    for record_file in sorted((arguments.runs_dir / "per_task").glob("*.json")):
        record = json.loads(record_file.read_text())
        if record["seed"] == arguments.seed and record["arm"] in arms:
            records[(record["arm"], record["task"])] = record
    every_task = sorted({task for _, task in records})
    missing = {arm: sum(1 for task in every_task if (arm, task) not in records) for arm in arms}
    if any(count > 0 for count in missing.values()) or len(every_task) == 0:
        raise SystemExit(f"seed {arguments.seed} is not finished for every checkpoint (tasks missing: {missing}); wait for generation")
    test_dir = arguments.runs_dir / "test"
    test_dir.mkdir(exist_ok=True)
    arguments.work_dir.mkdir(parents=True, exist_ok=True)
    my_tasks = every_task[arguments.shard_index :: arguments.shard_count]
    print(f"{len(my_tasks)} tasks x {len(arms)} checkpoints in this shard", flush=True)
    environment = {"PATH": "/usr/bin:/bin", "HOME": str(arguments.work_dir), "ALGOTUNE_HF_DISABLE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    for task in my_tasks:
        for arm in arms:
            out_file = test_dir / f"{arm}__s{arguments.seed}__{task}.json"
            if out_file.is_file():
                continue
            record = records[(arm, task)]
            result = {"task": task, "arm": arm, "seed": arguments.seed, "best_step": record["best_step"]}
            if record["best_step"] is None:
                result |= {"speedup": None, "error": "no_valid_solver"}
            else:
                code = next(step["code"] for step in record["steps"] if step["step"] == record["best_step"])
                code_file = arguments.work_dir / f"{arm}__{task}.py"
                report_file = arguments.work_dir / f"{arm}__{task}.json"
                code_file.write_text(code)
                report_file.unlink(missing_ok=True)
                command = [sys.executable, str(pathlib.Path(__file__).with_name("algotune_score.py")), "--repo", str(arguments.repo), "--data-dir", str(arguments.data_dir), "--task", task, "--code-file", str(code_file), "--split", "test", "--out", str(report_file)]
                try:
                    done = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=TEST_TIMEOUT_SECONDS, check=False)
                    if done.returncode == 0 and report_file.is_file():
                        result |= json.loads(report_file.read_text())
                    else:
                        result |= {"speedup": None, "error": f"scorer_failure exit {done.returncode}: {done.stderr.strip()[-300:]}"}
                except subprocess.TimeoutExpired:
                    result |= {"speedup": None, "error": f"scorer_failure: no report within {TEST_TIMEOUT_SECONDS} s"}
            temporary = out_file.with_name(out_file.name + ".tmp")
            temporary.write_text(json.dumps(result, indent=1))
            temporary.replace(out_file)
            print(f"{task} {arm}: speedup={result.get('speedup')} error={str(result.get('error'))[:120]}", flush=True)
    print("TEST_SCORING_DONE", flush=True)


if __name__ == "__main__":
    main()
