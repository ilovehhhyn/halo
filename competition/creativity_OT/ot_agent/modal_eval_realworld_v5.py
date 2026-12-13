"""Modal H100 Evaluation Runner for v5 Real-World Autonomous Research Suite (`realworld_research_bench_v5.py`).

Evaluates ANY checkpoint (`nem-untouched`, `nem-stage1-sft`, `nem-v2-dapo`, `v4-r1-shuffled`,
`v4-r1-no-ot`, `v4-final-merged`, or future `v5-*`) across 6 non-toy real-world autonomous
research tasks (ADRS-EPLB, Cache Eviction, ADRS-Cloudcast, CodePDE Burgers, ADRS-LLM-SQL,
LLM-SRBench OOD Extrapolation):
  - Multi-Seed K=6 iterative discovery (`seeds=[11, 23]`, 12 independent trajectories/task/arm)
  - Uniform 1-Step Same-Model Self-Fix ON by default (ZERO external agent — separates algorithmic
    idea quality from minor coding slips without any confounder; logs BOTH raw 1-shot & post-fix)
  - Strict Air-Gapped Sandbox: `sandboxed_verify_realworld_v5` runs with `block_network=True`,
    zero secrets, zero volumes, AST security pre-filter, `single_use_containers=True`.
  - Concurrency Cap: `max_containers=6` (strictly respects 10-GPU Modal limit).
"""

# ruff: noqa: T201, PLC0415
import json
import pathlib
import re
import time

import modal

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
MOUNT = "/mnt/halo"
NEM_V1_ROOT = f"{MOUNT}/creativity/ot_agent_nemotron"
NEM_V2_ROOT = f"{MOUNT}/creativity/ot_agent_nemotron_v2"
NEM_V3_ROOT = f"{MOUNT}/creativity/ot_agent_nemotron_v3"
NEM_V4_ROOT = f"{MOUNT}/creativity/ot_agent_nemotron_v4"
NEM_V5_ROOT = f"{MOUNT}/creativity/ot_agent_nemotron_v5"
EVAL_V5_ROOT = f"{MOUNT}/creativity/realworld_eval_v5"
CODE = "/creativity"
MAX_NEW_TOKENS = 2560

app = modal.App("halo-realworld-eval-v5")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' 'scipy'"
    )
    .env(
        {
            "PYTHONPATH": f"/workspace:{CODE}",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{MOUNT}/hf",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TMPDIR": f"{MOUNT}/tmp",
            "PYTHONUNBUFFERED": "1",
        }
    )
)

sandbox_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy", "scipy")
    .env({"PYTHONPATH": "/sandbox", "PYTHONUNBUFFERED": "1"})
)

if modal.is_local():
    HERE = pathlib.Path(__file__).resolve().parent
    image = image.add_local_dir(HERE, f"{CODE}/ot_agent", ignore=["__pycache__"])
    sandbox_image = sandbox_image.add_local_file(
        HERE / "realworld_research_bench_v5.py", "/sandbox/realworld_research_bench_v5.py"
    )

volume = modal.Volume.from_name("halo-creativity-ot", create_if_missing=True, version=2)


@app.function(
    image=sandbox_image,
    cpu=1.0,
    memory=1024,
    block_network=True,
    timeout=180,
    retries=0,
    single_use_containers=True,
)
def sandboxed_verify_realworld_v5(items: list[tuple[str, str]]) -> list[dict]:
    from realworld_research_bench_v5 import verify_realworld_v5

    return [
        {"valid": False, "score": None, "error": "no_python_block", "wall_s": 0.0}
        if not code
        else verify_realworld_v5(pid, code, timeout_s=15.0)
        for pid, code in items
    ]


def _strip_think(text: str) -> str:
    if not text:
        return ""
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def _extract_python_block(text: str, fn_hint: str = "") -> str | None:
    visible = _strip_think(text)
    for src in (visible, text or ""):
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", src, flags=re.DOTALL | re.IGNORECASE)
        if fn_hint:
            for b in reversed(blocks):
                if fn_hint in b:
                    return b.strip()
        if blocks:
            return blocks[-1].strip()
    if fn_hint and fn_hint in visible:
        return visible[visible.index(fn_hint) :].strip()
    return None


def _chat_ids(tok, prompt: str) -> list[int]:
    msgs = [{"role": "user", "content": prompt}]
    try:
        out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    ids = out.input_ids if hasattr(out, "input_ids") else (out["input_ids"] if isinstance(out, dict) else out)
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def _resolve_checkpoint(spec: str) -> str:
    if spec == "base":
        return MODEL_ID
    if spec.startswith("v1:"):
        path = f"{NEM_V1_ROOT}/checkpoints/{spec.removeprefix('v1:')}"
    elif spec.startswith("v2:"):
        path = f"{NEM_V2_ROOT}/checkpoints/{spec.removeprefix('v2:')}"
    elif spec.startswith("v3:"):
        path = f"{NEM_V3_ROOT}/checkpoints/{spec.removeprefix('v3:')}"
    elif spec.startswith("v4:"):
        path = f"{NEM_V4_ROOT}/checkpoints/{spec.removeprefix('v4:')}"
    elif spec.startswith("v5:"):
        path = f"{NEM_V5_ROOT}/checkpoints/{spec.removeprefix('v5:')}"
    else:
        path = spec
    if path.endswith("/latest"):
        parent = pathlib.Path(path).parent
        ckpts = sorted(
            parent.glob("checkpoint-*/adapter_config.json"),
            key=lambda p: int(p.parent.name.split("-")[-1]),
        )
        if ckpts:
            return str(ckpts[-1].parent)
    return path


def build_realworld_prompt_v5(prob, history: list[dict]) -> str:
    lines = [
        f"Real-world autonomous systems/scientific research problem: {prob.title} (domain: {prob.domain}).",
        f"Objective: {prob.statement}",
        f"Optimization direction: {prob.direction} score is better.",
        f"Required Python interface:\n{prob.function_signature}",
        "Environment: Python 3.12 with `math`, `random`, `time`, `collections`, `heapq`, `numpy as np`, and `scipy` pre-imported. "
        "Do NOT import `os`, `sys`, `subprocess`, or `inspect`. Keep runtime fast (<2.5s per workload) and satisfy all constraints.",
        "",
        "Prior verified attempts (strictly earlier in this search):",
    ]
    for idx, h in enumerate(history[-4:], 1):
        lines.append(f"- Attempt {idx}: valid={h['valid']}, score={h['score']}, summary={h.get('summary', '')}")
        if idx == len(history[-4:]):
            lines.append(f"  Current incumbent code:\n```python\n{h['code'].strip()}\n```")
    lines += [
        "",
        "Propose ONE bold, mechanistically distinct algorithmic breakthrough that beats the incumbent and generalizes to unseen OOD workloads—do NOT play it safe with trivial tweaks. "
        "Use exactly four concise sections:\n"
        "1. Bottleneck Analysis (2-3 sentences)\n"
        "2. Why Naive Heuristics Fail (2-3 sentences)\n"
        "3. Algorithmic Breakthrough (ONE complete, self-contained ```python ... ``` block, <=140 lines)\n"
        "4. Expected Gain & Generalization (1-2 sentences)",
    ]
    return "\n".join(lines)


def _fn_hint_for(pid: str) -> str:
    return {
        "sys_moe_eplb": "def plan_placement",
        "sys_cache_eviction": "class CachePolicy",
        "sys_cloudcast": "def schedule_transfers",
        "sci_pde_burgers": "def solve_pde",
        "eval_llm_sql_reorder": "def reorder_table",
        "eval_sr_transform": "def fit_and_predict",
    }.get(pid, "def ")


@app.function(
    image=image,
    gpu="H100",
    memory=131072,
    volumes={MOUNT: volume},
    timeout=90 * 60,
    retries=0,
    single_use_containers=True,
    max_containers=6,
)
def eval_arm_shard_realworld_v5(
    name: str,
    base_spec: str,
    adapter_spec: str,
    problem_ids: list[str],
    seeds: list[int],
    k_steps: int = 6,
    enable_self_fix: bool = True,
) -> dict:
    """Run K=6 iterative discovery with uniform 1-step same-model self-fix across a shard of v5 real-world tasks."""
    import hashlib
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from halo.models.families.nemotron_h import apply_nemotron_h_patches
    from ot_agent.realworld_research_bench_v5 import REALWORLD_PROBLEMS_V5

    shard_dir = pathlib.Path(EVAL_V5_ROOT) / "per_problem"
    shard_dir.mkdir(parents=True, exist_ok=True)
    apply_nemotron_h_patches()
    started = time.monotonic()
    print(f"REALWORLD_V5_START {name} pids={problem_ids} seeds={seeds} self_fix={enable_self_fix}", flush=True)

    full_base = _resolve_checkpoint(base_spec)
    tok = AutoTokenizer.from_pretrained(full_base)
    net = AutoModelForCausalLM.from_pretrained(full_base, dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()
    if adapter_spec:
        net = PeftModel.from_pretrained(net, _resolve_checkpoint(adapter_spec)).eval()

    def gen_one(prompt_text: str, temp: float) -> tuple[str, int]:
        p_ids = _chat_ids(tok, prompt_text)
        inp = torch.tensor([p_ids], dtype=torch.long, device="cuda:0")
        with torch.no_grad():
            out = net.generate(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=(temp > 0.0),
                temperature=(temp if temp > 0.0 else None),
                top_p=(0.95 if temp > 0.0 else None),
            )[0, len(p_ids) :].tolist()
        return tok.decode(out, skip_special_tokens=True).strip(), len(out)

    starter_vers = sandboxed_verify_realworld_v5.remote([(pid, REALWORLD_PROBLEMS_V5[pid].starter_code) for pid in problem_ids])
    starter_map = {pid: sv["score"] for pid, sv in zip(problem_ids, starter_vers, strict=True)}

    per_problem = {}
    for pid in problem_ids:
        prob = REALWORLD_PROBLEMS_V5[pid]
        base_sc = starter_map[pid]
        hint = _fn_hint_for(pid)
        seed_runs = []
        for sd in seeds:
            torch.manual_seed(sd)
            best_sc = base_sc
            raw_best_sc = base_sc
            history = [{"valid": True, "score": base_sc, "summary": "Starter baseline", "code": prob.starter_code}]
            iters = []
            for step in range(1, k_steps + 1):
                prompt = build_realworld_prompt_v5(prob, history)
                rep, n_toks = gen_one(prompt, temp=(0.0 if (step == 1 and sd == seeds[0]) else 0.75))
                code = _extract_python_block(rep, hint) or ""
                raw_v = sandboxed_verify_realworld_v5.remote([(pid, code)])[0]
                if raw_v["valid"] and raw_v["score"] is not None:
                    if (raw_v["score"] > raw_best_sc) if prob.direction == "higher" else (raw_v["score"] < raw_best_sc):
                        raw_best_sc = raw_v["score"]

                v = raw_v
                repaired = False
                final_code = code
                if enable_self_fix and (not raw_v["valid"]) and code:
                    fix_prompt = (
                        f"{prompt}\n\nYour previous Python code failed with error: `{raw_v.get('error')}`.\n"
                        f"Previous code:\n```python\n{code}\n```\n"
                        "Fix ONLY the bug (syntax/types/constraints/timeout) while preserving your exact algorithmic idea. "
                        "Return ONE complete self-contained ```python ... ``` block."
                    )
                    fix_rep, _ = gen_one(fix_prompt, temp=0.25)
                    fix_code = _extract_python_block(fix_rep, hint) or ""
                    if fix_code:
                        fix_v = sandboxed_verify_realworld_v5.remote([(pid, fix_code)])[0]
                        if fix_v["valid"] and fix_v["score"] is not None:
                            v = fix_v
                            repaired = True
                            final_code = fix_code

                improved = False
                if v["valid"] and v["score"] is not None:
                    improved = (v["score"] > best_sc) if prob.direction == "higher" else (v["score"] < best_sc)
                    if improved:
                        best_sc = v["score"]
                        history.append({"valid": True, "score": best_sc, "summary": f"Iter {step} improvement", "code": final_code})
                    else:
                        history.append({"valid": True, "score": v["score"], "summary": f"Iter {step} valid (no improvement)", "code": history[-1]["code"]})
                else:
                    history.append({"valid": False, "score": None, "summary": f"Iter {step} error: {v.get('error')}", "code": history[-1]["code"]})

                code_hash = hashlib.sha1(final_code.encode("utf-8", errors="ignore")).hexdigest()[:12] if final_code else ""
                iters.append({
                    "step": step,
                    "raw_valid": raw_v["valid"],
                    "raw_score": raw_v["score"],
                    "repaired": repaired,
                    "valid": v["valid"],
                    "score": v["score"],
                    "best_so_far": best_sc,
                    "improved": improved,
                    "error": v.get("error"),
                    "tokens": n_toks,
                    "code_hash": code_hash,
                    "idea_preview": _strip_think(rep)[:480],
                })
            net_gain = (best_sc - base_sc) if prob.direction == "higher" else (base_sc - best_sc)
            beats_ref = (best_sc > prob.reference_score) if prob.direction == "higher" else (best_sc < prob.reference_score)
            raw_beats_ref = (raw_best_sc > prob.reference_score) if prob.direction == "higher" else (raw_best_sc < prob.reference_score)
            seed_runs.append({
                "seed": sd,
                "final_best": best_sc,
                "raw_final_best": raw_best_sc,
                "net_gain": net_gain,
                "beats_ref": beats_ref,
                "raw_beats_ref": raw_beats_ref,
                "valid_rate": sum(1 for x in iters if x["valid"]) / len(iters),
                "raw_valid_rate": sum(1 for x in iters if x["raw_valid"]) / len(iters),
                "repair_saves": sum(1 for x in iters if x["repaired"]),
                "iters": iters,
            })

        bests = [r["final_best"] for r in seed_runs]
        rec = {
            "split": prob.split,
            "domain": prob.domain,
            "direction": prob.direction,
            "baseline_score": base_sc,
            "reference_score": prob.reference_score,
            "mean_best": float(np.mean(bests)),
            "best_of_seeds": float(max(bests) if prob.direction == "higher" else min(bests)),
            "mean_gain": float(np.mean([r["net_gain"] for r in seed_runs])),
            "mean_valid_rate": float(np.mean([r["valid_rate"] for r in seed_runs])),
            "raw_mean_valid_rate": float(np.mean([r["raw_valid_rate"] for r in seed_runs])),
            "beats_ref_rate": float(np.mean([1.0 if r["beats_ref"] else 0.0 for r in seed_runs])),
            "raw_beats_ref_rate": float(np.mean([1.0 if r["raw_beats_ref"] else 0.0 for r in seed_runs])),
            "total_repair_saves": int(sum(r["repair_saves"] for r in seed_runs)),
            "seed_runs": seed_runs,
        }
        per_problem[pid] = rec
        (shard_dir / f"{name}__{pid}.json").write_text(json.dumps(rec, indent=2))
        volume.commit()
        print(
            f"  [{name}] {pid:22s}: mean_best={rec['mean_best']:.4f} (ref={prob.reference_score}, "
            f"val={rec['raw_mean_valid_rate']:.0%}->{rec['mean_valid_rate']:.0%}, beats_ref={rec['beats_ref_rate']:.0%})",
            flush=True,
        )

    return {"per_problem": per_problem, "elapsed_seconds": time.monotonic() - started}


@app.function(
    image=image,
    cpu=1.0,
    memory=2048,
    volumes={MOUNT: volume},
    timeout=4 * 3600,
    retries=0,
)
def orchestrate_realworld_eval_v5_remote(arms: list[dict], seeds: list[int], enable_self_fix: bool = True) -> dict:
    """Shard the 6 v5 real-world tasks across 2 parallel H100s per arm (3 tasks/container, <=6 GPUs)."""
    import numpy as np
    from ot_agent.realworld_research_bench_v5 import REALWORLD_PROBLEMS_V5

    all_pids = list(REALWORLD_PROBLEMS_V5.keys())
    shards = [all_pids[0:3], all_pids[3:6]]
    pathlib.Path(EVAL_V5_ROOT).mkdir(parents=True, exist_ok=True)

    handles = {
        a["name"]: [
            eval_arm_shard_realworld_v5.spawn(a["name"], a["base_spec"], a.get("adapter_spec", ""), sh, seeds, 6, enable_self_fix)
            for sh in shards
        ]
        for a in arms
    }

    results = {}
    for a in arms:
        nm = a["name"]
        per_problem = {}
        elapsed = 0.0
        for h in handles[nm]:
            part = h.get()
            per_problem.update(part["per_problem"])
            elapsed = max(elapsed, part["elapsed_seconds"])
        summary = {
            "name": nm,
            "base_spec": a["base_spec"],
            "adapter_spec": a.get("adapter_spec", ""),
            "seeds": seeds,
            "enable_self_fix": enable_self_fix,
            "wall_seconds": elapsed,
            "mean_valid_rate": float(np.mean([m["mean_valid_rate"] for m in per_problem.values()])),
            "raw_mean_valid_rate": float(np.mean([m["raw_mean_valid_rate"] for m in per_problem.values()])),
            "beats_ref_rate": float(np.mean([m["beats_ref_rate"] for m in per_problem.values()])),
            "raw_beats_ref_rate": float(np.mean([m["raw_beats_ref_rate"] for m in per_problem.values()])),
            "total_repair_saves": int(sum(m["total_repair_saves"] for m in per_problem.values())),
            "per_problem": per_problem,
        }
        (pathlib.Path(EVAL_V5_ROOT) / f"{nm}.json").write_text(json.dumps(summary, indent=2))
        results[nm] = summary
        print(
            f"REALWORLD_V5_DONE {nm}: val={summary['raw_mean_valid_rate']:.0%}->{summary['mean_valid_rate']:.0%} "
            f"beats_ref={summary['raw_beats_ref_rate']:.0%}->{summary['beats_ref_rate']:.0%}",
            flush=True,
        )

    (pathlib.Path(EVAL_V5_ROOT) / "summary.json").write_text(json.dumps(results, indent=2))
    volume.commit()
    return results


@app.local_entrypoint()
def run_realworld_eval_v5(
    arms_json: str = "",
    out_path: str = "runs/realworld_eval_v5/summary.json",
    enable_self_fix: bool = True,
):
    """Evaluate baseline + v1/v2 + v4/v5 arms on the 6-task real-world autonomous research suite."""
    if arms_json:
        arms = json.loads(arms_json)
    else:
        arms = [
            {"name": "nem-untouched", "base_spec": "base", "adapter_spec": ""},
            {"name": "nem-stage1-sft", "base_spec": "v1:nem-stage1-sft-merged", "adapter_spec": ""},
            {"name": "nem-v2-dapo", "base_spec": "v2:v2-stage2-merged", "adapter_spec": "v2:v2-grpo-dapo-kl015/checkpoint-33"},
            {"name": "v4-final-merged", "base_spec": "v4:v4-final-merged", "adapter_spec": ""},
        ]
    res = orchestrate_realworld_eval_v5_remote.remote(arms, [11, 23], enable_self_fix)
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print("REALWORLD EVAL V5 COMPLETE! Saved to", out)
