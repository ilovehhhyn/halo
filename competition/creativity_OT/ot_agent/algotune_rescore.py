"""Re-times every saved AlgoTune attempt of one shard of tasks with the two-phase scorer and scores the best on test.

    algotune-env/bin/python algotune_rescore.py --runs-dir runs/algotune --repo AlgoTune --data-dir hf_subset/data \
        --seed 11 --arms a:b:c --work-dir work --shard-index 0 --shard-count 40

The generation jobs timed step 1 of every task in the same process as the reference, so those feedback numbers
are the reference timed against itself (see algotune_score.py). This script repairs the record without new
generation: for each task it times the reference once per split, re-times every step of every listed
checkpoint on the 10 feedback problems, picks the best step again (highest fully valid feedback speedup, the
latest on a tie), and times that step and step 1 on the 100 test problems. All of one task runs in one job.

Outputs, per (checkpoint, task): per_task_fixed/ (the generation record with corrected feedback fields and
best_step), test_fixed/ (the best step on test) and test_fixed_first/ (step 1 on test).

The models still saw the wrong step-1 feedback while generating, so their later steps were conditioned on it;
this script cannot undo that.
"""

import argparse
import json
import pathlib
import subprocess
import sys

DEV_TIMEOUT_SECONDS = 1200
TEST_TIMEOUT_SECONDS = 3 * 3600


def run_scorer(arguments: argparse.Namespace, task: str, split: str, phase: str, cache: pathlib.Path, timeout: int, code: str | None = None, tag: str = "") -> dict | None:
    """Run algotune_score.py once; return the candidate report, {} for a finished baseline phase, or None on failure."""
    command = [sys.executable, str(pathlib.Path(__file__).with_name("algotune_score.py")), "--repo", str(arguments.repo), "--data-dir", str(arguments.data_dir), "--task", task, "--split", split, "--phase", phase, "--baseline-cache", str(cache)]
    out_file = None
    if code is not None:
        code_file = arguments.work_dir / f"{tag}.py"
        out_file = arguments.work_dir / f"{tag}.json"
        code_file.write_text(code)
        out_file.unlink(missing_ok=True)
        command += ["--code-file", str(code_file), "--out", str(out_file)]
    environment = {"PATH": "/usr/bin:/bin", "HOME": str(arguments.work_dir), "ALGOTUNE_HF_DISABLE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    try:
        done = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT {task} {split} {phase} {tag}", flush=True)
        return None
    if done.returncode != 0 or (out_file is not None and not out_file.is_file()):
        print(f"SCORER FAILURE {task} {split} {phase} {tag}: exit {done.returncode}: {done.stderr.strip()[-300:]}", flush=True)
        return None
    return {} if out_file is None else json.loads(out_file.read_text())


def write_json(path: pathlib.Path, value: dict) -> None:
    """Write through a temporary file in the same folder."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=1))
    temporary.replace(path)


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
    if len(arms) < 2 or "," in arguments.arms:
        raise SystemExit(f"--arms {arguments.arms!r} must list at least 2 checkpoints separated by ':'")
    records = {}
    for record_file in sorted((arguments.runs_dir / "per_task").glob("*.json")):
        record = json.loads(record_file.read_text())
        if record["seed"] == arguments.seed and record["arm"] in arms:
            records[(record["arm"], record["task"])] = (record_file.name, record)
    every_task = sorted({task for _, task in records})
    missing = {arm: sum(1 for task in every_task if (arm, task) not in records) for arm in arms}
    if any(count > 0 for count in missing.values()) or len(every_task) == 0:
        raise SystemExit(f"seed {arguments.seed} is not finished for every checkpoint (tasks missing: {missing})")
    outputs = {name: arguments.runs_dir / name for name in ("per_task_fixed", "test_fixed", "test_fixed_first")}
    for folder in outputs.values():
        folder.mkdir(exist_ok=True)
    arguments.work_dir.mkdir(parents=True, exist_ok=True)
    for task in every_task[arguments.shard_index :: arguments.shard_count]:
        if all((outputs["test_fixed_first"] / f"{arm}__s{arguments.seed}__{task}.json").is_file() for arm in arms):
            continue
        caches = {split: arguments.work_dir / f"reference_{split}_{task}.json" for split in ("dev", "test")}
        for split, cache in caches.items():
            if not cache.is_file() and run_scorer(arguments, task, split, "baseline", cache, TEST_TIMEOUT_SECONDS) is None:
                raise SystemExit(f"reference timing failed for {task} {split}; see the log above")
        for arm in arms:
            name, record = records[(arm, task)]
            for step in record["steps"]:
                if step["code"] == "":
                    continue
                report = run_scorer(arguments, task, "dev", "candidate", caches["dev"], DEV_TIMEOUT_SECONDS, step["code"], f"{arm}__{task}__dev{step['step']}") or {"speedup": None, "valid": 0, "evaluated": 0, "critical_error": "scorer_failure"}
                step["generation_feedback_speedup"] = step["dev_speedup"]
                step["dev_speedup"], step["dev_valid"], step["dev_evaluated"], step["dev_critical_error"] = report.get("speedup"), report.get("valid", 0), report.get("evaluated", 0), report.get("critical_error")
            valid_steps = [step for step in record["steps"] if step["code"] != "" and step["dev_speedup"] is not None]
            record["generation_best_step"] = record["best_step"]
            record["best_step"] = sorted(valid_steps, key=lambda step: step["dev_speedup"])[-1]["step"] if valid_steps else None
            write_json(outputs["per_task_fixed"] / name, record)
            for kind, step_number in (("test_fixed", record["best_step"]), ("test_fixed_first", 1)):
                step = next((step for step in record["steps"] if step["step"] == step_number), None)
                result = {"task": task, "arm": arm, "seed": arguments.seed, "step": step_number}
                if step is None or step["code"] == "" or (kind == "test_fixed" and step_number is None):
                    result |= {"speedup": None, "error": "no_valid_solver" if kind == "test_fixed" else "no_solver_class"}
                else:
                    report = run_scorer(arguments, task, "test", "candidate", caches["test"], TEST_TIMEOUT_SECONDS, step["code"], f"{arm}__{task}__{kind}")
                    result |= report if report is not None else {"speedup": None, "error": "scorer_failure"}
                write_json(outputs[kind] / f"{arm}__s{arguments.seed}__{task}.json", result)
                print(f"{task} {arm} {kind} step {step_number}: speedup={result.get('speedup')} error={str(result.get('error'))[:100]}", flush=True)
    print("RESCORE_DONE", flush=True)


if __name__ == "__main__":
    main()
