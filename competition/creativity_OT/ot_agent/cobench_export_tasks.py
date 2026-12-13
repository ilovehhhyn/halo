"""Writes each CO-Bench task's prompt text and instance counts to one JSON file, for the GPU runner.

    cobench-env/bin/python cobench_export_tasks.py --repo CO-Bench --out tasks.json

The GPU environment does not hold the benchmark's dependencies, so it reads this file and never imports CO-Bench.
"""

import argparse
import contextlib
import io
import json
import pathlib
import sys

from cobench_score import load_task, select_instances

EXPECTED_TASKS = 36  # the benchmark's size (Sun et al., arXiv 2504.04310, Table 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    arguments = parser.parse_args()

    repo = arguments.repo.resolve()
    sys.path.insert(0, str(repo))
    tasks = {}
    for config in sorted((repo / "data").glob("*/config.py")):
        task = config.parent.name
        with contextlib.redirect_stdout(io.StringIO()):  # some loaders print each file name
            data, instances = load_task(repo, task, None)
        sizes = {case: len(items) for case, items in instances.items()}
        dev = data.get_dev()
        tasks[task] = {
            "problem_description": data.problem_description,
            "has_dev_split": dev is not None,
            "dev_instances": len(select_instances(sizes, dev, "dev", None)),
            "test_instances": len(select_instances(sizes, dev, "test", None)),
        }
    if len(tasks) != EXPECTED_TASKS:
        raise SystemExit(f"found {len(tasks)} tasks under {repo / 'data'}; CO-Bench has {EXPECTED_TASKS}")
    arguments.out.write_text(json.dumps(tasks, indent=1))
    print(f"wrote {len(tasks)} tasks to {arguments.out}")


if __name__ == "__main__":
    main()
