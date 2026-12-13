"""Writes each selected AlgoTune task's prompt material to one JSON file, for the GPU runner.

    algotune-env/bin/python algotune_export_tasks.py --repo AlgoTune --subset task_subset.json --out tasks.json

For each task it records what the benchmark's own agent shows the model in its first message
(AlgoTuner/interfaces/core/base_interface.py): description.txt, the reference `solve` method and the
`is_solution` checker, plus the list of extra packages from pyproject.toml. The GPU environment does not hold
AlgoTune's dependencies, so it reads this file and never imports AlgoTune.
"""

import argparse
import inspect
import json
import pathlib
import sys
import tomllib

EXCLUDED_PACKAGES = {"litellm", "google-generativeai", "pylint", "line_profiler", "pytest", "toml", "python", "orjson", "pyaml", "pillow"}  # as AlgoTuner excludes


def method_source(method) -> str:
    """Return a method's source, dedented, from its `def` line, without logging lines (as AlgoTuner shows it)."""
    lines = inspect.getsource(method).splitlines()
    start = next(index for index, line in enumerate(lines) if line.strip().startswith("def "))
    indent = len(lines[start]) - len(lines[start].lstrip())
    return "\n".join(line[indent:] for line in lines[start:] if "logging." not in line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=pathlib.Path, required=True)
    parser.add_argument("--subset", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    arguments = parser.parse_args()

    repo = arguments.repo.resolve()
    sys.path.insert(0, str(repo))
    from AlgoTuneTasks.factory import TaskFactory

    project = tomllib.loads((repo / "pyproject.toml").read_text())["project"]["dependencies"]
    names = sorted({dependency.split("[")[0].split(" ")[0].split("=")[0].split(">")[0].split("<")[0].strip() for dependency in project} - EXCLUDED_PACKAGES)
    tasks = {}
    for task in json.loads(arguments.subset.read_text())["tasks"]:
        instance = TaskFactory(task, oracle_time_limit=None, data_dir=None)
        tasks[task] = {
            "description": (repo / "AlgoTuneTasks" / task / "description.txt").read_text(),
            "reference_solve": method_source(instance.solve),
            "is_solution": method_source(instance.is_solution),
            "module_imports": [line.strip() for line in inspect.getsource(inspect.getmodule(instance)).splitlines() if line.startswith(("import ", "from ")) and "logging" not in line and "AlgoTuneTasks.base" not in line],
        }
    arguments.out.write_text(json.dumps({"packages": names, "tasks": tasks}, indent=1))
    print(f"wrote {len(tasks)} tasks and {len(names)} packages to {arguments.out}")


if __name__ == "__main__":
    main()
