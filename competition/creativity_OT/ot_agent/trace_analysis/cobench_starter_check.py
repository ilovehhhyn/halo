"""Scores each CO-Bench task's starter `solve` on its development subset; a pipeline check, not a result."""
import ast
import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path("/scratch/gpfs/ARORA/NETID")
REPO = ROOT / "cobench" / "CO-Bench"
OUT = ROOT / "cobench" / "starter"
WORK = ROOT / "cobench" / "work"
PYTHON = str(ROOT / "envs" / "cobench-env" / "bin" / "python")
SCORER = str(ROOT / "halo_creativity_OT" / "ot_agent" / "cobench_score.py")
ENV = {"PATH": "/usr/bin:/bin", "HOME": str(WORK), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

OUT.mkdir(exist_ok=True)
WORK.mkdir(exist_ok=True)
for config in sorted((REPO / "data").glob("*/config.py")):
    task = config.parent.name
    slug = "".join(ch if ch.isalnum() else "_" for ch in task)
    source = config.read_text()
    node = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == "solve")
    code_file = OUT / f"{slug}.py"
    code_file.write_text("\n".join(source.splitlines()[node.lineno - 1 : node.end_lineno]) + "\n")
    out_file = OUT / f"{slug}.json"
    started = time.monotonic()
    done = subprocess.run(
        [PYTHON, SCORER, "--repo", str(REPO), "--task", task, "--code-file", str(code_file), "--split", "dev",
         "--max-instances", "16", "--workers", "8", "--memory-limit-gib", "8", "--out", str(out_file)],
        cwd=WORK, env=ENV, capture_output=True, text=True, check=False,
    )
    if done.returncode != 0:
        print(f"{task} | FAILED {done.returncode} | {done.stderr.strip().splitlines()[-1][:220] if done.stderr.strip() else ''}", flush=True)
        continue
    report = json.loads(out_file.read_text())
    print(f"{task} | score {report['score']:.4f} | instances {report['instances']} feasible {report['instances_feasible']} | run {report['seconds']} s wall {time.monotonic() - started:.1f} s | {report['errors'][:1]}", flush=True)
print("STARTER_DONE", flush=True)
