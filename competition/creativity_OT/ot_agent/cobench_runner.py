"""Runs CO-Bench's Greedy Refinement loop with one local checkpoint and saves every candidate solution.

    python ot_agent/cobench_runner.py --arm-name nem-untouched --model-path CKPT --seed 11 --out-dir runs/cobench \
        --tasks-file tasks.json --cobench-repo CO-Bench --cobench-python cobench-env/bin/python --work-dir work \
        --shard-index 0 --shard-count 1

CO-Bench (Sun et al., arXiv 2504.04310) asks a model to write `solve(**kwargs)` for 36 combinatorial
optimization problems. Its Greedy Refinement agent (agents/greedy_refine.py) writes one solution, then rewrites
its best solution after reading that solution's scores on development instances. This runner keeps the agent's
two prompts word for word. It differs from the agent in four ways, each the same for every checkpoint:

    steps       --steps (default REFINEMENT_STEPS, 6) per task, not 64
    feedback    at most DEV_INSTANCES (16) development instances per step, not all of them
    extraction  the last fenced block that defines `solve` (see extract_solution); the agent takes the first block
    no code     a reply without code scores 0 and is never the solution that a later step refines

Decoding: step 1 of GREEDY_SEED is greedy, every other step samples at SAMPLING_TEMPERATURE and SAMPLING_TOP_P,
thinking is off, and a reply has at most --max-new-tokens tokens (default MAX_NEW_TOKENS). The untouched base
model filled a 2,560-token limit in 8 of its first 9 replies, so the default is higher than in the project's
other evaluations. One output folder holds one group of settings: a second run with other settings is refused.

Each finished (task, seed) is one JSON file, so a job that ends at its time limit loses at most one task. Test
scores are computed afterwards on CPU from the saved candidates (cobench_test_score.py).
"""

import argparse
import json
import os
import pathlib
import re
import subprocess
import time

REFINEMENT_STEPS = 6
MAX_NEW_TOKENS = 4096
DEV_INSTANCES = 16
SOLVE_TIMEOUT_SECONDS = 10  # the benchmark's limit per instance; cobench_score.py enforces the same value
GREEDY_SEED = 11
SAMPLING_TEMPERATURE = 0.75
SAMPLING_TOP_P = 0.95
SCORER_WORKERS = 8
SCORER_MEMORY_LIMIT_GIB = 24  # one task's development files alone take 11 GiB in the scorer
SCORER_STARTUP_SECONDS = 420  # data load and process start, above the per-instance limits; 165 s measured on the slowest task
PREFLIGHT_TASK = "Common due date scheduling"  # its starter solution is feasible, so a working scorer returns > 0


def task_slug(task: str) -> str:
    """Return a file-name form of a task name."""
    return "".join(character if character.isalnum() else "_" for character in task)


def first_prompt(problem_description: str) -> str:
    """Return the agent's first prompt, word for word."""
    return (
        f"You are an expert in Operation Research problem. "
        f"Solve the following problem:\n\n{problem_description}\n\n"
        f"Ensure your algorithm is as effective as possible. You may use any Python package. "
        f"Enclose all your code within a code block: ```python ... ``` and name the main function `def solve(**kwargs)`. "
        f"Your function has a {SOLVE_TIMEOUT_SECONDS}-second timeout; aim to return the best possible results within this limit."
        "\n"
    )


def refinement_prompt(problem_description: str, code: str, feedback: str) -> str:
    """Return the agent's refinement prompt, word for word."""
    return (
        f"You are an expert in Operations Research."
        f" You are tasked with solving the following problem:\n\n{problem_description}\n\n"
        f"Below is a previously developed solution. Your goal is to enhance this solution to further improve its test-time performance:\n\n"
        f"{code}\n\n"
        f"Here are the evaluation scores of the existing solution for each test case and example:\n\n"
        f"{feedback}\n\n"
        f"These scores are normalized relative to a reference solution, with higher values indicating better performance. "
        f"Analyze these evaluation results carefully to identify areas for improvement.\n\n"
        f"First, outline a concise, clear plan in natural language describing how you intend to improve the solution."
        f" Then, implement your proposed improvements in Python based on the previous solution provided. "
        f"You are encouraged to propose significant, innovative improvements—your solution should be distinctly different and clearly superior. "
        f"If you have a completely new and more effective approach, feel free to abandon the previous method and adopt your new approach. "
        f"Enclose all your code within a Python code block using: ```python ... ``` and ensure the main function is named `def solve(**kwargs)`. "
        f"Do not use separator lines (e.g., '-----'). "
        f"Ensure your code is as effective as possible. You may use any Python package. "
        f"Your function has a {SOLVE_TIMEOUT_SECONDS}-second timeout; aim to return the best possible results within this limit."
        "\n"
    )


def extract_solution(reply: str) -> str:
    """Return the last fenced block that defines `solve` at the start of a line, or "" when there is none.

    The reply is cut at every code fence. A final block that the token limit left unclosed counts up to the end
    of the reply, and an empty block (the base model sometimes writes the opening fence twice) is passed over.
    """
    visible = reply.split("</think>", 1)[1] if "</think>" in reply else reply
    pieces = re.split(r"```[A-Za-z0-9_+-]*[ \t]*\n?", visible)[1:]
    solutions = [piece for piece in pieces if re.search(r"^def solve\(", piece, flags=re.MULTILINE) is not None]
    return solutions[-1].strip() if len(solutions) > 0 else ""


def require_same_settings(out_dir: pathlib.Path, settings: dict) -> None:
    """Record the settings of `out_dir` on first use and raise if a later run brings different ones."""
    settings_file = out_dir / "settings.json"
    try:
        with settings_file.open("x") as handle:
            json.dump(settings, handle, indent=1)
    except FileExistsError:
        recorded = json.loads(settings_file.read_text())
        if recorded != settings:
            raise SystemExit(f"{settings_file} holds {recorded}, this run has {settings}; use another --out-dir") from None


def best_step(steps: list[dict]) -> dict | None:
    """Return the step with the highest development score among replies with code, the latest on a tie."""
    with_code = [step for step in steps if step["code"] != ""]
    if len(with_code) == 0:
        return None
    return sorted(with_code, key=lambda step: step["dev_score"])[-1]  # stable sort: the agent's own rule


def shard_of(tasks: list[str], shard_index: int, shard_count: int) -> list[str]:
    """Return every `shard_count`-th task starting at `shard_index`."""
    if not 0 <= shard_index < shard_count:
        raise SystemExit(f"--shard-index {shard_index} must lie in [0, {shard_count}); pass a smaller index")
    return sorted(tasks)[shard_index::shard_count]


def score_on_dev(code: str, task: str, tag: str, arguments: argparse.Namespace) -> dict:
    """Score `code` on the task's development subset in the CPU environment and return the scorer's report.

    A scorer that fails or exceeds its time limit yields score 0 with `scorer_failure` set, so one bad candidate
    cannot stop a job; the start-of-job preflight shows that the scorer itself works.
    """
    code_file = arguments.work_dir / f"{tag}.py"
    report_file = arguments.work_dir / f"{tag}.json"
    code_file.write_text(code)
    report_file.unlink(missing_ok=True)
    command = [
        str(arguments.cobench_python), str(pathlib.Path(__file__).with_name("cobench_score.py")),
        "--repo", str(arguments.cobench_repo), "--task", task, "--code-file", str(code_file), "--split", "dev",
        "--max-instances", str(DEV_INSTANCES), "--workers", str(SCORER_WORKERS),
        "--memory-limit-gib", str(SCORER_MEMORY_LIMIT_GIB), "--out", str(report_file),
    ]  # fmt: skip
    # Each of ceil(DEV_INSTANCES / SCORER_WORKERS) rounds may wait out the limit plus the scorer's two grace seconds.
    limit_seconds = SCORER_STARTUP_SECONDS + -(-DEV_INSTANCES // SCORER_WORKERS) * (SOLVE_TIMEOUT_SECONDS + 2)
    clean_environment = {"PATH": "/usr/bin:/bin", "HOME": str(arguments.work_dir), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    failure = None
    try:
        done = subprocess.run(command, cwd=arguments.work_dir, env=clean_environment, capture_output=True, text=True, timeout=limit_seconds, check=False)
        if done.returncode != 0 or not report_file.is_file():
            failure = f"exit {done.returncode}: {done.stderr.strip()[-300:]}"
    except subprocess.TimeoutExpired:
        failure = f"no report within {limit_seconds} s"
    if failure is not None:
        print(f"    SCORER FAILURE task={task!r} tag={tag}: {failure}", flush=True)
        return {"score": 0.0, "feedback": f"The evaluator did not finish: {failure}", "instances": 0, "instances_feasible": 0, "errors": [], "scorer_failure": failure}
    return json.loads(report_file.read_text())


def require_working_scorer(arguments: argparse.Namespace) -> None:
    """Raise unless the scorer gives the preflight task's starter solution a positive score on DEV_INSTANCES instances."""
    starter = arguments.tasks[PREFLIGHT_TASK]["problem_description"].split("# Implement in Solve Function\n\n", 1)[1]
    report = score_on_dev(starter, PREFLIGHT_TASK, f"preflight_{os.environ.get('SLURM_JOB_ID', os.getpid())}", arguments)
    working = "scorer_failure" not in report and report["instances"] == DEV_INSTANCES and report["score"] > 0
    if not working:
        raise SystemExit(f"scorer preflight failed on {PREFLIGHT_TASK!r}: {report}; check --cobench-repo, --cobench-python and --work-dir")
    print(f"[COBENCH] scorer preflight ok: score {report['score']:.4f} on {report['instances']} instances", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--model-path", type=pathlib.Path, required=True)
    parser.add_argument("--adapter-path", type=pathlib.Path, default=None, help="a LoRA adapter applied to the model, unmerged")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--tasks-file", type=pathlib.Path, required=True, help="written by cobench_export_tasks.py")
    parser.add_argument("--cobench-repo", type=pathlib.Path, required=True)
    parser.add_argument("--cobench-python", type=pathlib.Path, required=True)
    parser.add_argument("--work-dir", type=pathlib.Path, required=True, help="scratch folder in which candidates run")
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--steps", type=int, default=REFINEMENT_STEPS)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--preflight-only", action="store_true", help="stop before the model loads")
    arguments = parser.parse_args()

    if arguments.adapter_path is not None and not (arguments.adapter_path / "adapter_config.json").is_file():
        raise SystemExit(f"--adapter-path {arguments.adapter_path} holds no adapter_config.json; pass the checkpoint folder")
    arguments.tasks = json.loads(arguments.tasks_file.read_text())
    arguments.work_dir.mkdir(parents=True, exist_ok=True)
    per_task = arguments.out_dir / "per_task"
    per_task.mkdir(parents=True, exist_ok=True)
    settings = {
        "refinement_steps": arguments.steps, "dev_instances": DEV_INSTANCES, "max_new_tokens": arguments.max_new_tokens,
        "greedy_seed": GREEDY_SEED, "temperature": SAMPLING_TEMPERATURE, "top_p": SAMPLING_TOP_P,
        "scorer_workers": SCORER_WORKERS, "scorer_memory_limit_gib": SCORER_MEMORY_LIMIT_GIB,
    }  # fmt: skip
    require_same_settings(arguments.out_dir, settings)
    mine = shard_of(list(arguments.tasks), arguments.shard_index, arguments.shard_count)
    run_name = f"{arguments.arm_name}__s{arguments.seed}"
    pending = [task for task in mine if not (per_task / f"{run_name}__{task_slug(task)}.json").is_file()]
    print(f"[COBENCH] run={run_name} shard={arguments.shard_index}/{arguments.shard_count} tasks={len(mine)} pending={len(pending)}", flush=True)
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

    def generate(prompt: str, greedy: bool) -> dict:
        prompt_ids = _chat_ids(tokenizer, prompt)
        inputs = torch.tensor([prompt_ids], dtype=torch.long, device="cuda:0")  # [1, prompt_tokens]
        started = time.monotonic()
        with torch.no_grad():
            new_ids = model.generate(
                input_ids=inputs,
                attention_mask=torch.ones_like(inputs),
                max_new_tokens=arguments.max_new_tokens,
                do_sample=not greedy,
                temperature=None if greedy else SAMPLING_TEMPERATURE,
                top_p=None if greedy else SAMPLING_TOP_P,
            )[0, len(prompt_ids) :].tolist()
        return {
            "response": tokenizer.decode(new_ids, skip_special_tokens=True).strip(),
            "prompt_tokens": len(prompt_ids),
            "new_tokens": len(new_ids),
            "generation_seconds": round(time.monotonic() - started, 1),
        }

    for task in pending:
        description = arguments.tasks[task]["problem_description"]
        torch.manual_seed(arguments.seed)
        steps: list[dict] = []
        for step_number in range(1, arguments.steps + 1):
            parent = best_step(steps)
            prompt = first_prompt(description) if parent is None else refinement_prompt(description, parent["code"], parent["feedback"])
            step = generate(prompt, greedy=(step_number == 1 and arguments.seed == GREEDY_SEED))
            step["step"] = step_number
            step["parent_step"] = None if parent is None else parent["step"]
            step["code"] = extract_solution(step["response"])
            if step["code"] == "":
                report = {"score": 0.0, "feedback": "", "instances": 0, "instances_feasible": 0, "errors": ["no python code block"]}
            else:
                report = score_on_dev(step["code"], task, f"{run_name}__{task_slug(task)}__step{step_number}", arguments)
            step["dev_score"] = report["score"]
            step["feedback"] = report["feedback"]
            step["dev_instances"] = report["instances"]
            step["dev_instances_feasible"] = report["instances_feasible"]
            step["dev_errors"] = report["errors"]
            step["scorer_failure"] = report.get("scorer_failure")
            steps.append(step)
            print(
                f"  [{run_name}] {task} step {step_number}: dev={step['dev_score']:.4f} feasible={step['dev_instances_feasible']}/{step['dev_instances']} "
                f"new_tokens={step['new_tokens']} gen_s={step['generation_seconds']} errors={step['dev_errors'][:1]}",
                flush=True,
            )
        chosen = best_step(steps)
        _write_json_atomic(
            per_task / f"{run_name}__{task_slug(task)}.json",
            {
                "task": task,
                "arm": arguments.arm_name,
                "seed": arguments.seed,
                "model_path": str(arguments.model_path),
                "adapter_path": None if arguments.adapter_path is None else str(arguments.adapter_path),
                "settings": settings,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "node": os.uname().nodename,
                "best_step": None if chosen is None else chosen["step"],
                "steps": steps,
            },
        )
    print(f"[COBENCH] run={run_name} shard={arguments.shard_index}/{arguments.shard_count} complete", flush=True)


if __name__ == "__main__":
    main()
