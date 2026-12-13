"""Scores one candidate `Solver` on one AlgoTune task with the benchmark's own evaluator, on CPU.

    algotune-env/bin/python algotune_score.py --repo AlgoTune --data-dir hf_subset/data --task svm \
        --code-file candidate.py --split dev --out score.json

AlgoTune (Press et al., arXiv 2507.15887) times a candidate against the reference solver on each problem:

    speedup_i  = reference_time_i / candidate_time_i      (minimum over timing runs)
    task score = mean_i speedup_i  if every problem is solved validly, otherwise no speedup ("N/A")

    split dev   the first 10 train problems (the evaluator's test_mode), as feedback for the next attempt
    split test  all 100 test problems through the evaluator's `AgentCompatibleEvaluator`, the path behind
                `./algotune.sh evaluate`; this is the reported number

Reference and candidate must be timed in separate processes. When the evaluator times the reference and then
a candidate in one process, its isolated timing workers keep running the reference code, and the candidate
scores about 1.0x whatever it does (measured on Della: the same water_filling solver scored 28x with a cached
reference and 1.00x without). So each (task, split) first runs --phase baseline, which writes the reference
times to --baseline-cache and times nothing else, then any number of --phase candidate calls, which read that
file and never time the reference. Both phases of one task must run in the same job, on the same node.

Run from the AlgoTune checkout with ALGOTUNE_HF_DISABLE=1 so nothing is downloaded.
"""

import argparse
import contextlib
import importlib.util
import io
import json
import os
import pathlib
import shutil
import statistics
import sys
import tempfile
import time

FEEDBACK_PROBLEMS = 10  # the evaluator's test_mode size
CRITICAL_ERRORS = ("benchmark_error", "solver_exception", "runtime_error", "import_error", "memory_error")


def load_evaluate_results(repo: pathlib.Path):
    """Import the benchmark's scripts/evaluate_results.py as a module."""
    spec = importlib.util.spec_from_file_location("algotune_evaluate_results", repo / "scripts" / "evaluate_results.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def summarize(results: list[dict]) -> dict:
    """Apply the evaluator's rule: a task speedup exists only when every problem is valid and none crashed."""
    speedups, lines = [], []
    critical = None
    for index, item in enumerate(results):
        if item.get("error_type") in CRITICAL_ERRORS and critical is None:
            critical = item.get("error_type")
        baseline_ms = item.get("baseline_time_ms")
        candidate_ms = item.get("solver_min_time_ms") or item.get("min_time_ms") or item.get("optimized_time_ms")
        valid = bool(item.get("success")) and bool(item.get("is_valid"))
        if valid and baseline_ms and candidate_ms and baseline_ms > 0 and candidate_ms > 0:
            speedups.append(baseline_ms / candidate_ms)
            lines.append(f"problem {index}: valid, reference {baseline_ms:.2f} ms, yours {candidate_ms:.2f} ms, speedup {baseline_ms / candidate_ms:.2f}x")
        else:
            reason = item.get("error") or item.get("error_type") or ("invalid solution" if item.get("success") else "failed")
            lines.append(f"problem {index}: NOT VALID ({str(reason).strip().splitlines()[-1][:200] if str(reason).strip() else 'unknown'})")
    complete = critical is None and len(results) > 0 and len(speedups) == len(results)
    return {
        "speedup": statistics.mean(speedups) if complete else None,
        "valid": len(speedups),
        "evaluated": len(results),
        "critical_error": critical,
        "mean_speedup_on_valid": statistics.mean(speedups) if speedups else None,
        "problem_lines": lines,
    }


def build_task(task: str, data_dir: pathlib.Path):
    """Return the benchmark's task object, reading data from `data_dir` and generating nothing."""
    from AlgoTuner.config.loader import load_config
    from AlgoTuneTasks.factory import TaskFactory

    oracle_time_limit = load_config().get("tasks", {}).get(task, {}).get("oracle_time_limit")
    os.environ["SKIP_DATASET_GEN"] = "1"
    return TaskFactory(task, oracle_time_limit=oracle_time_limit, data_dir=str(data_dir))


def time_reference(task: str, split: str, data_dir: pathlib.Path) -> dict[str, float]:
    """Time the reference solver with the evaluator's BaselineManager: 10 train problems for dev, all test problems for test."""
    from AlgoTuner.utils.evaluator.baseline_manager import BaselineManager

    if split == "dev":
        return BaselineManager(build_task(task, data_dir)).get_baseline_times(subset="train", force_regenerate=False, test_mode=True)
    return BaselineManager(build_task(task, data_dir)).get_baseline_times(subset="test", force_regenerate=False, test_mode=False)


def use_cached_reference(baseline_times: dict[str, float]) -> None:
    """Make every BaselineManager in this process return `baseline_times` instead of timing the reference."""
    from AlgoTuner.utils.evaluator.baseline_manager import BaselineManager

    BaselineManager.get_baseline_times = lambda self, *args, **kwargs: dict(baseline_times)


def score_dev(task: str, code_dir: pathlib.Path, data_dir: pathlib.Path, evaluate_results, baseline_times: dict[str, float]) -> dict:
    """Time the candidate on FEEDBACK_PROBLEMS train problems against reference times measured in another process."""
    from AlgoTuner.utils.evaluator.main import evaluate_code_on_dataset

    task_instance = build_task(task, data_dir)
    train_iter, _ = task_instance.load_dataset()
    problems = [problem for _, problem in zip(range(FEEDBACK_PROBLEMS), train_iter)]
    temporary = pathlib.Path(tempfile.mkdtemp(prefix=f"dev_{task}_"))
    try:
        shutil.copytree(code_dir, temporary, dirs_exist_ok=True)
        needs, _ = evaluate_results.needs_compilation(temporary)
        if needs:
            compiled, message = evaluate_results.compile_code_if_needed(temporary, task)
            if not compiled:
                return {"speedup": None, "valid": 0, "evaluated": 0, "critical_error": "compilation_failed", "problem_lines": [message[:400]]}
        os.environ.update(CODE_DIR=str(temporary), AGENT_MODE="1", ISOLATED_EVAL="1")
        results = evaluate_code_on_dataset(task_obj=task_instance, dataset_iterable=problems, baseline_times=baseline_times, data_subset="train", test_mode=True)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    if not isinstance(results, list):
        return {"speedup": None, "valid": 0, "evaluated": 0, "critical_error": "evaluator_returned_no_list", "problem_lines": [str(results)[:400]]}
    return summarize(results)


def score_test(task: str, code_dir: pathlib.Path, data_dir: pathlib.Path, evaluate_results) -> dict:
    """Run the benchmark's AgentCompatibleEvaluator on all test problems; call use_cached_reference first."""
    result = evaluate_results.AgentCompatibleEvaluator(data_dir).evaluate_task(task, "candidate", code_dir)
    return {
        "speedup": result.speedup if result.success else None,
        "baseline_time_ms": result.baseline_time_ms,
        "optimized_time_ms": result.optimized_time_ms,
        "error": result.error_message,
    }


def render_feedback(report: dict) -> str:
    """Return the text a model reads about its last attempt."""
    if report["speedup"] is not None:
        head = f"All {report['evaluated']} problems solved validly. Mean speedup over the reference: {report['speedup']:.3f}x."
    else:
        head = f"Valid on {report['valid']} of {report['evaluated']} problems, so this attempt scores no speedup (every problem must be valid)."
        if report.get("critical_error"):
            head += f" Error type: {report['critical_error']}."
    return "\n".join([head, *report["problem_lines"]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=pathlib.Path, required=True, help="the AlgoTune checkout; also the working directory")
    parser.add_argument("--data-dir", type=pathlib.Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--phase", choices=("baseline", "candidate"), required=True)
    parser.add_argument("--baseline-cache", type=pathlib.Path, required=True, help="a job-private file of reference times")
    parser.add_argument("--code-file", type=pathlib.Path, default=None, help="candidate phase: a solver.py that defines class Solver")
    parser.add_argument("--out", type=pathlib.Path, default=None, help="candidate phase: the report file")
    arguments = parser.parse_args()

    if os.environ.get("ALGOTUNE_HF_DISABLE") != "1":
        raise SystemExit("set ALGOTUNE_HF_DISABLE=1 so the evaluator reads --data-dir and downloads nothing")
    repo = arguments.repo.resolve()
    arguments.data_dir, arguments.baseline_cache = arguments.data_dir.resolve(), arguments.baseline_cache.resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    os.environ["DATA_DIR"] = str(arguments.data_dir)
    if arguments.phase == "baseline":
        with contextlib.redirect_stdout(io.StringIO()):
            baseline_times = time_reference(arguments.task, arguments.split, arguments.data_dir)
        if len(baseline_times) == 0:
            raise SystemExit(f"no reference times for {arguments.task!r} {arguments.split}")
        temporary = arguments.baseline_cache.with_name(arguments.baseline_cache.name + ".tmp")
        temporary.write_text(json.dumps(baseline_times))
        temporary.replace(arguments.baseline_cache)
        return
    if arguments.code_file is None or arguments.out is None:
        raise SystemExit("--phase candidate requires --code-file and --out")
    if not arguments.baseline_cache.is_file():
        raise SystemExit(f"{arguments.baseline_cache} does not exist; run --phase baseline for this task and split first")
    arguments.code_file, arguments.out = arguments.code_file.resolve(), arguments.out.resolve()
    baseline_times = json.loads(arguments.baseline_cache.read_text())
    code_dir = pathlib.Path(tempfile.mkdtemp(prefix="candidate_"))
    shutil.copy(arguments.code_file, code_dir / "solver.py")
    started = time.monotonic()
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            evaluate_results = load_evaluate_results(repo)
            use_cached_reference(baseline_times)
            if arguments.split == "dev":
                report = score_dev(arguments.task, code_dir, arguments.data_dir, evaluate_results, baseline_times)
                report["feedback"] = render_feedback(report)
            else:
                report = score_test(arguments.task, code_dir, arguments.data_dir, evaluate_results)
    finally:
        shutil.rmtree(code_dir, ignore_errors=True)
    report |= {"task": arguments.task, "split": arguments.split, "seconds": round(time.monotonic() - started, 1)}
    temporary = arguments.out.with_name(arguments.out.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=1))
    temporary.replace(arguments.out)


if __name__ == "__main__":
    main()
