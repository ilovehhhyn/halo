"""Runs a short refine loop on AlgoTune tasks with one local checkpoint and saves every candidate solver.

    python ot_agent/algotune_runner.py --arm-name nem-untouched --model-path CKPT --seed 11 --out-dir runs/algotune \
        --tasks-file tasks.json --algotune-repo AlgoTune --algotune-python algotune-env/bin/python \
        --data-dir hf_subset/data --work-dir work --shard-index 0 --shard-count 4

AlgoTune (Press et al., arXiv 2507.15887) asks for a `Solver` class whose `solve` returns the reference
solver's answer faster. Its own agent edits files and runs commands until a $1 budget is spent; a local model
has no dollar budget, so this runner uses a fixed loop instead, the same for every checkpoint:

    step 1      the task description, the reference `solve` and the `is_solution` checker (what AlgoTuner shows)
    steps 2..S  the best solver so far plus its feedback: per-problem validity and speedup on 10 train
                problems, timed by the benchmark's evaluator (algotune_score.py --split dev)
    best        the step with the highest feedback speedup among fully valid attempts, else none

CONCURRENT_TASKS task loops share the model in one job: one generates while another is being timed on CPU.
Each finished (task, seed) is one JSON file, so a job that ends at its time limit loses only unfinished tasks.
Test-set speedups are measured afterwards on CPU nodes (algotune_test_score.py).
"""

import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import subprocess
import threading
import time

from ot_agent.cobench_runner import require_same_settings, shard_of, task_slug

REFINEMENT_STEPS = 5  # one first attempt plus four refinements
MAX_NEW_TOKENS = 4096
GREEDY_SEED = 11
SAMPLING_TEMPERATURE = 0.75
SAMPLING_TOP_P = 0.95
CONCURRENT_TASKS = 2
SCORER_TIMEOUT_SECONDS = 1200  # 230 s measured for the reference plus its own baseline on one task
PREFLIGHT_TASK = "water_filling"

TASK_PROMPT = """You are an expert programmer. Your task is to write a Python class `Solver` whose method `solve(self, problem, **kwargs)` returns the same output as the reference implementation below, for the same input, but runs as fast as possible.

For each problem instance your function may run at most 10x the reference runtime. You are scored by the speedup of your solve over the reference, measured on many instances, and only if every output passes the validation function below. Time spent in __init__ does not count towards your runtime.
Apart from the Python standard library, you have access to these packages: {packages}.

TASK DESCRIPTION:
{description}

REFERENCE IMPLEMENTATION (a method of the task class; its module imports {imports}):
```python
{reference}
```

VALIDATION FUNCTION (your output must pass it):
```python
{validation}
```
"""

FIRST_INSTRUCTION = """Write your complete solution now. First give a short plan in plain words, then ONE complete Python code block that starts with its imports and defines `class Solver` with the method `solve(self, problem, **kwargs)`. Do not include an `if __name__ == "__main__":` block."""

REFINE_INSTRUCTION = """Below is your best solution so far and its evaluation on 10 problems.

```python
{code}
```

EVALUATION:
{feedback}

Improve the solution: fix every invalid output first, then make it faster. You may replace the method entirely if you have a better idea. First give a short plan in plain words, then ONE complete Python code block that starts with its imports and defines `class Solver` with the method `solve(self, problem, **kwargs)`."""


def build_prompt(material: dict, packages: list[str], parent: dict | None) -> str:
    """Return the prompt for one step: the task material, then the first or the refinement instruction."""
    head = TASK_PROMPT.format(
        packages=", ".join(packages),
        description=material["description"].strip(),
        imports="; ".join(material["module_imports"]) or "nothing",
        reference=material["reference_solve"].strip(),
        validation=material["is_solution"].strip(),
    )
    tail = FIRST_INSTRUCTION if parent is None else REFINE_INSTRUCTION.format(code=parent["code"], feedback=parent["feedback"])
    return f"{head}\n{tail}\n"


def extract_solver(reply: str) -> str:
    """Return the last fenced block that defines `class Solver`, or "" when there is none.

    A final block that the token limit left unclosed counts up to the end of the reply.
    """
    visible = reply.split("</think>", 1)[1] if "</think>" in reply else reply
    pieces = re.split(r"```[A-Za-z0-9_+-]*[ \t]*\n?", visible)[1:]
    solvers = [piece for piece in pieces if re.search(r"^class Solver\b", piece, flags=re.MULTILINE) is not None]
    return solvers[-1].strip() + "\n" if len(solvers) > 0 else ""


def ranking_score(step: dict) -> float:
    """Return the feedback speedup of a fully valid attempt, else 0."""
    return step["dev_speedup"] if step["dev_speedup"] is not None else 0.0


def best_step(steps: list[dict]) -> dict | None:
    """Return the step with code and the highest ranking score, the latest on a tie; None if no step has code."""
    with_code = [step for step in steps if step["code"] != ""]
    if len(with_code) == 0:
        return None
    return sorted(with_code, key=ranking_score)[-1]


def score_on_dev(code: str, task: str, tag: str, arguments: argparse.Namespace) -> dict:
    """Time `code` on the task's feedback problems in the AlgoTune environment and return the scorer's report.

    The reference is timed once per task in its own scorer process (--phase baseline) and cached in the
    job-private work folder; every candidate is then timed in a separate process (--phase candidate). Timing
    both in one process makes the evaluator time the reference twice (see algotune_score.py).
    """
    code_file = arguments.work_dir / f"{tag}.py"
    report_file = arguments.work_dir / f"{tag}.json"
    cache = arguments.work_dir / f"reference_dev_{task}.json"
    code_file.write_text(code)
    report_file.unlink(missing_ok=True)
    scorer = [
        str(arguments.algotune_python), str(pathlib.Path(__file__).with_name("algotune_score.py")),
        "--repo", str(arguments.algotune_repo), "--data-dir", str(arguments.data_dir), "--task", task,
        "--split", "dev", "--baseline-cache", str(cache),
    ]  # fmt: skip
    environment = {"PATH": "/usr/bin:/bin", "HOME": str(arguments.work_dir), "ALGOTUNE_HF_DISABLE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    failure = None
    try:
        if not cache.is_file():
            done = subprocess.run([*scorer, "--phase", "baseline"], env=environment, capture_output=True, text=True, timeout=SCORER_TIMEOUT_SECONDS, check=False)
            if done.returncode != 0 or not cache.is_file():
                failure = f"reference timing exit {done.returncode}: {done.stderr.strip()[-300:]}"
        if failure is None:
            done = subprocess.run([*scorer, "--phase", "candidate", "--code-file", str(code_file), "--out", str(report_file)], env=environment, capture_output=True, text=True, timeout=SCORER_TIMEOUT_SECONDS, check=False)
            if done.returncode != 0 or not report_file.is_file():
                failure = f"exit {done.returncode}: {done.stderr.strip()[-300:]}"
    except subprocess.TimeoutExpired:
        failure = f"no report within {SCORER_TIMEOUT_SECONDS} s"
    if failure is not None:
        print(f"    SCORER FAILURE task={task!r} tag={tag}: {failure}", flush=True)
        return {"speedup": None, "valid": 0, "evaluated": 0, "critical_error": "scorer_failure", "feedback": f"The evaluation did not finish: {failure}", "scorer_failure": failure}
    return json.loads(report_file.read_text())


def require_working_scorer(arguments: argparse.Namespace) -> None:
    """Raise unless the reference solver scores between 0.8x and 1.25x against itself on the preflight task.

    The solver file is the reference module with its task class exposed as `Solver`, the same file that passed
    the scorer validation (1.00x on dev and test). Building it from the exported `reference_solve` does not
    work: the export drops logging lines, which can leave a block without a body.
    """
    reference_file = arguments.algotune_repo.parent / "work" / f"ref_{PREFLIGHT_TASK}.py"
    if not reference_file.is_file():
        raise SystemExit(f"{reference_file} is missing; it holds the {PREFLIGHT_TASK} reference module with `Solver = <task class>` appended")
    report = score_on_dev(reference_file.read_text(), PREFLIGHT_TASK, f"preflight_{os.environ.get('SLURM_JOB_ID', os.getpid())}", arguments)
    working = report.get("speedup") is not None and 0.8 <= report["speedup"] <= 1.25
    if not working:
        raise SystemExit(f"scorer preflight failed on {PREFLIGHT_TASK!r}: {json.dumps(report)[:600]}")
    print(f"[ALGOTUNE] scorer preflight ok: reference scores {report['speedup']:.3f}x against itself", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--model-path", type=pathlib.Path, required=True)
    parser.add_argument("--adapter-path", type=pathlib.Path, default=None)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--tasks-file", type=pathlib.Path, required=True, help="written by algotune_export_tasks.py")
    parser.add_argument("--algotune-repo", type=pathlib.Path, required=True)
    parser.add_argument("--algotune-python", type=pathlib.Path, required=True)
    parser.add_argument("--data-dir", type=pathlib.Path, required=True)
    parser.add_argument("--work-dir", type=pathlib.Path, required=True, help="job-private folder for candidates and reference times")
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    arguments = parser.parse_args()

    if arguments.adapter_path is not None and not (arguments.adapter_path / "adapter_config.json").is_file():
        raise SystemExit(f"--adapter-path {arguments.adapter_path} holds no adapter_config.json; pass the checkpoint folder")
    arguments.tasks = json.loads(arguments.tasks_file.read_text())
    arguments.work_dir.mkdir(parents=True, exist_ok=True)
    per_task = arguments.out_dir / "per_task"
    per_task.mkdir(parents=True, exist_ok=True)
    settings = {
        "refinement_steps": REFINEMENT_STEPS, "max_new_tokens": MAX_NEW_TOKENS, "greedy_seed": GREEDY_SEED,
        "temperature": SAMPLING_TEMPERATURE, "top_p": SAMPLING_TOP_P, "feedback_problems": 10, "concurrent_tasks": CONCURRENT_TASKS,
    }  # fmt: skip
    require_same_settings(arguments.out_dir, settings)
    mine = shard_of(list(arguments.tasks["tasks"]), arguments.shard_index, arguments.shard_count)
    run_name = f"{arguments.arm_name}__s{arguments.seed}"
    pending = [task for task in mine if not (per_task / f"{run_name}__{task_slug(task)}.json").is_file()]
    print(f"[ALGOTUNE] run={run_name} shard={arguments.shard_index}/{arguments.shard_count} tasks={len(mine)} pending={len(pending)}", flush=True)
    if len(pending) == 0:
        return
    require_working_scorer(arguments)
    if arguments.preflight_only:
        return

    # Heavy imports stay below the checks above, so a finished shard or a broken scorer costs seconds.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ot_agent.della_eval_runner import _apply_nemotron_patches, _chat_ids, _hold_arm_lock, _write_json_atomic

    _hold_arm_lock(arguments.out_dir, f"{run_name}__shard{arguments.shard_index}of{arguments.shard_count}")
    _apply_nemotron_patches()
    tokenizer = AutoTokenizer.from_pretrained(arguments.model_path)
    model = AutoModelForCausalLM.from_pretrained(arguments.model_path, dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()
    if arguments.adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, arguments.adapter_path).eval()
    generation_lock = threading.Lock()  # one generate at a time on the shared model

    def generate(prompt: str, greedy: bool, call_seed: int) -> dict:
        prompt_ids = _chat_ids(tokenizer, prompt)
        with generation_lock:
            torch.manual_seed(call_seed)  # inside the lock, so a call's sampling does not depend on the other loop
            inputs = torch.tensor([prompt_ids], dtype=torch.long, device="cuda:0")  # [1, prompt_tokens]
            started = time.monotonic()
            with torch.no_grad():
                new_ids = model.generate(
                    input_ids=inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=not greedy, temperature=None if greedy else SAMPLING_TEMPERATURE, top_p=None if greedy else SAMPLING_TOP_P,
                )[0, len(prompt_ids) :].tolist()  # fmt: skip
            seconds = round(time.monotonic() - started, 1)
        return {"response": tokenizer.decode(new_ids, skip_special_tokens=True).strip(), "prompt_tokens": len(prompt_ids), "new_tokens": len(new_ids), "generation_seconds": seconds}

    def run_task(task: str) -> None:
        material = arguments.tasks["tasks"][task]
        task_index = sorted(arguments.tasks["tasks"]).index(task)
        steps: list[dict] = []
        for step_number in range(1, REFINEMENT_STEPS + 1):
            parent = best_step(steps)
            step = generate(build_prompt(material, arguments.tasks["packages"], parent), greedy=(step_number == 1 and arguments.seed == GREEDY_SEED), call_seed=arguments.seed * 100_000 + task_index * 100 + step_number)
            step["step"] = step_number
            step["parent_step"] = None if parent is None else parent["step"]
            step["code"] = extract_solver(step["response"])
            if step["code"] == "":
                report = {"speedup": None, "valid": 0, "evaluated": 0, "critical_error": "no_solver_class", "feedback": "Your reply contained no code block that defines `class Solver`."}
            else:
                report = score_on_dev(step["code"], task, f"{run_name}__{task_slug(task)}__step{step_number}", arguments)
            step["dev_speedup"] = report.get("speedup")
            step["dev_valid"] = report.get("valid", 0)
            step["dev_evaluated"] = report.get("evaluated", 0)
            step["dev_critical_error"] = report.get("critical_error")
            step["feedback"] = report.get("feedback", "")
            step["scorer_failure"] = report.get("scorer_failure")
            steps.append(step)
            print(f"  [{run_name}] {task} step {step_number}: dev_speedup={step['dev_speedup']} valid={step['dev_valid']}/{step['dev_evaluated']} new_tokens={step['new_tokens']} gen_s={step['generation_seconds']} error={step['dev_critical_error']}", flush=True)
        chosen = best_step(steps)
        has_valid = chosen is not None and chosen["dev_speedup"] is not None
        _write_json_atomic(per_task / f"{run_name}__{task_slug(task)}.json", {
            "task": task, "arm": arguments.arm_name, "seed": arguments.seed, "model_path": str(arguments.model_path),
            "adapter_path": None if arguments.adapter_path is None else str(arguments.adapter_path), "settings": settings,
            "best_step": chosen["step"] if has_valid else None, "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "node": os.uname().nodename, "steps": steps,
        })  # fmt: skip

    with concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENT_TASKS) as pool:
        for future in concurrent.futures.as_completed([pool.submit(run_task, task) for task in pending]):
            future.result()  # re-raise the first failure
    print(f"[ALGOTUNE] run={run_name} shard={arguments.shard_index}/{arguments.shard_count} complete", flush=True)


if __name__ == "__main__":
    main()
