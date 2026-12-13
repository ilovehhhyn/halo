"""Scores one candidate `solve` on a fixed subset of one CO-Bench task's instances, on CPU.

    cobench-env/bin/python cobench_score.py --repo CO-Bench --task "Aircraft landing" \
        --code-file candidate.py --split dev --max-instances 16 --workers 8 --out score.json

CO-Bench (Sun et al., arXiv 2504.04310) scores an instance as a ratio to the best-known value; an error, an
infeasible answer or a run over TIMEOUT_SECONDS scores 0. Its own `Evaluator` runs every instance of a task on
each call. This script runs only the selected instances and reuses the benchmark's per-instance runner,
score normalization and feedback text, so one refinement step costs seconds instead of minutes.

    split dev    the task's development instances (`get_dev`), at most --max-instances, taken round-robin
                 over the task's files in sorted order; a task without a development split uses all its
                 instances the same way, as the benchmark's own filter does
    split test   every instance that is not a development instance (all instances without a split)

Instances that are not run keep the placeholder NOT_RUN, which the benchmark's normalizers pass through
because it is a string, and are then removed before the average.

Each worker is a process that runs its instances one after another. The benchmark's own evaluator starts the
per-instance processes from threads; on Della (Python 3.12) that returned "Timeout (10s)" within 0.01 s for
about 1 in 8 instances of a solution that takes milliseconds. Each worker caps its address space at
--memory-limit-gib, which the solution's process inherits, so one solution cannot exhaust the job's memory.

Files whose name starts with "." are not instances (the dataset ships a .DS_Store in one task).
"""

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import pathlib
import resource
import sys
import time

TIMEOUT_SECONDS = 10  # the benchmark's limit per instance
NOT_RUN = "not run"


def select_instances(sizes: dict[str, int], dev: dict | None, split: str, limit: int | None) -> list[tuple[str, int]]:
    """Return the (file, index) pairs to run, round-robin over the files in sorted order."""
    per_case = {}
    for case in sorted(sizes):
        every = list(range(sizes[case]))
        if dev is None:
            chosen = every
        elif split == "dev":
            chosen = [index for index in every if index in (dev.get(case) or ([0] if case in dev else []))]
        else:
            held = dev.get(case) or ([0] if case in dev else [])
            chosen = [index for index in every if index not in held]
        per_case[case] = chosen
    selected, depth = [], 0
    while any(depth < len(indices) for indices in per_case.values()):
        for case, indices in per_case.items():
            if depth < len(indices):
                selected.append((case, indices[depth]))
        depth += 1
    return selected if limit is None else selected[:limit]


_shared: dict = {}  # set in the parent before the pool forks: runner, instances, code and config path


def _run_selected(key: tuple[str, int]):
    """Run one selected instance in this worker process and return the benchmark runner's raw result."""
    case, index = key
    return _shared["runner"].run_instance_with_timeout(
        _shared["instances"][case][index], _shared["code"], _shared["config_path"], TIMEOUT_SECONDS
    )


def _limit_address_space(limit_bytes: int) -> None:
    """Cap the address space of this worker and of every process it starts."""
    resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))


def load_task(repo: pathlib.Path, task: str, split: str | None):
    """Return the benchmark's task record and its instances per file, hidden files left out.

    With split "dev" and a development split, only files that hold a development instance are loaded: one task's
    test files take 8 GB and 30 s to load. With split None every file is loaded.
    """
    from evaluation.controller import get_data  # the benchmark's own loader; needs `repo` on sys.path

    data = get_data(task, src_dir=str(repo / "data"))
    dev = data.get_dev()
    data.test_cases = [
        case for case in data.test_cases if not case.startswith(".") and (split != "dev" or dev is None or case in dev)
    ]
    instances = {case: data.load_data(os.path.join(data.src_dir, data.task, case)) for case in data.test_cases}
    return data, instances


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=pathlib.Path, required=True, help="the CO-Bench checkout, with data/ inside")
    parser.add_argument("--task", required=True)
    parser.add_argument("--code-file", type=pathlib.Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--max-instances", type=int, default=None)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--memory-limit-gib", type=int, required=True, help="address-space cap per worker")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    arguments = parser.parse_args()

    repo = arguments.repo.resolve()
    sys.path.insert(0, str(repo))
    from evaluation.evaluate import Evaluator, evaluate_instance
    from evaluation.utils import ParallelRun, average_score

    code = arguments.code_file.read_text()
    data, instances = load_task(repo, arguments.task, arguments.split)
    selected = select_instances(
        {case: len(items) for case, items in instances.items()}, data.get_dev(), arguments.split, arguments.max_instances
    )
    if not selected:
        raise SystemExit(f"task {arguments.task!r} has no {arguments.split} instance")

    _shared.update(runner=ParallelRun(evaluate_instance), instances=instances, code=code, config_path=data.config_path)
    started = time.monotonic()
    raw = {case: [NOT_RUN] * len(items) for case, items in instances.items()}
    fork = multiprocessing.get_context("fork")  # workers inherit `_shared` without pickling the instances
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=arguments.workers,
        mp_context=fork,
        initializer=_limit_address_space,
        initargs=(arguments.memory_limit_gib * 1024**3,),
    ) as pool:
        for (case, index), result in zip(selected, pool.map(_run_selected, selected), strict=True):
            raw[case][index] = result

    normed = data.norm_score({case: (scores, None) for case, scores in raw.items()})
    kept = {}
    for case, index in selected:
        if case in normed:
            kept.setdefault(case, []).append(normed[case][0][index])
    results = {case: (scores, None) for case, scores in kept.items()}
    if not results:
        raise SystemExit(f"the normalizer of {arguments.task!r} kept none of the selected instances")
    values = [score for scores in kept.values() for score in scores]
    numeric = [score for score in values if not isinstance(score, str)]
    score = average_score(results, data.test_cases)  # mean over files of the mean instance score, errors as 0
    report = {
        "task": arguments.task,
        "split": arguments.split,
        "score": score,
        "feedback": Evaluator(data, timeout=TIMEOUT_SECONDS, cpu_num=arguments.workers).get_feedback(results, score),
        "instances": len(values),
        "instances_with_a_number": len(numeric),
        "instances_feasible": sum(1 for value in numeric if value > 0),
        "errors": sorted({value[:160] for value in values if isinstance(value, str)})[:8],
        "seconds": round(time.monotonic() - started, 1),
    }
    temporary = arguments.out.with_name(arguments.out.name + ".tmp")
    temporary.write_text(json.dumps(report))
    temporary.replace(arguments.out)


if __name__ == "__main__":
    main()
