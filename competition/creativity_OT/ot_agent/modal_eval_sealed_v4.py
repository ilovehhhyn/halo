"""Multi-Seed Expanded Sealed Evaluation Runner (v4) on Modal H100 — with Uniform 1-Step Same-Model Self-Fix.

Evaluates ANY checkpoint (`nem-untouched`, `nem-stage1-sft`, `nem-v2-dapo`, `v4-r1-shuffled`,
`v4-r1-no-ot`, `v4-final-merged`) across:
  - Part A: 3 Legacy Sealed Discovery Tasks (`heilbronn_triangle_11`, `erdos_min_overlap`, `sidon_set_200`)
  - Part B: 6 Brand-New ZERO-OVERLAP Unseen Discovery Families (`labs_merit_factor_25`,
    `tammes_sphere_14`, `ramsey_r44_avoid_17`, `hadamard_det_10`, `tsp_tour_30`, `kissing_4d_16`)
  - Multi-Seed Statistical Rigor: 3 independent seeds (11, 23, 37) x K=6 iterations per task
    = 27 independent discovery trajectories per arm!
  - Uniform 1-Step Same-Model Self-Fix (Default ON, ZERO External Agent):
    Whenever a candidate fails sandbox execution, the EXACT SAME model receives its own
    code + traceback for 1 deterministic repair (`temp=0.25`) to separate mathematical/algorithmic
    idea quality from minor coding slips without any external-agent confounder.
    Records BOTH raw 1-shot (`raw_*`) AND post-self-fix metrics side-by-side!
  - Strict Air-Gapped Security: ALL candidate code executes exclusively in
    `sandboxed_verify_sealed_v4` (`block_network=True`, zero secrets, zero volumes, decoupled scoring).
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
EVAL_V4_ROOT = f"{MOUNT}/creativity/sealed_eval_v4_selffix"
CODE = "/creativity"
MAX_NEW_TOKENS = 2560

app = modal.App("halo-sealed-eval-v4")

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
        HERE / "sealed_eval_bench_v4.py", "/sandbox/sealed_eval_bench_v4.py"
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
def sandboxed_verify_sealed_v4(items: list[tuple[str, str]]) -> list[dict]:
    from sealed_eval_bench_v4 import verify_sealed_v4

    return [
        {"valid": False, "score": None, "error": "no_python_block", "err_cat": "no_python_block"}
        if not code
        else verify_sealed_v4(pid, code, timeout_s=15.0)
        for pid, code in items
    ]


def _strip_think(text: str) -> str:
    if not text:
        return ""
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def _extract_python_block(text: str) -> str | None:
    visible = _strip_think(text)
    for src in (visible, text or ""):
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", src, flags=re.DOTALL | re.IGNORECASE)
        for b in reversed(blocks):
            if "def solve" in b:
                return b.strip()
        if blocks:
            return blocks[-1].strip()
    if "def solve" in visible:
        return visible[visible.index("def solve") :].strip()
    return None


def _chat_ids(tok, prompt: str) -> list[int]:
    msgs = [{"role": "user", "content": prompt}]
    try:
        out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    if hasattr(out, "input_ids"):
        ids = out.input_ids
    elif isinstance(out, dict):
        ids = out["input_ids"]
    else:
        ids = out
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
def eval_arm_shard_sealed_v4(
    name: str,
    base_spec: str,
    adapter_spec: str,
    problem_ids: list[str],
    seeds: list[int],
    k_steps: int = 6,
    enable_self_fix: bool = True,
) -> dict:
    """Run K=6 iterative discovery with uniform 1-step same-model self-fix (default) & granular telemetry."""
    from collections import Counter
    import hashlib
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from halo.models.families.nemotron_h import apply_nemotron_h_patches
    from ot_agent.sealed_eval_bench_v4 import SEALED_PROBLEMS_V4, build_sealed_prompt_v4

    shard_dir = pathlib.Path(EVAL_V4_ROOT) / "per_problem"
    shard_dir.mkdir(parents=True, exist_ok=True)
    apply_nemotron_h_patches()
    started = time.monotonic()
    print(f"SEALED_V4_SHARD_START {name} pids={problem_ids} seeds={seeds} self_fix={enable_self_fix}", flush=True)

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

    starter_vers = sandboxed_verify_sealed_v4.remote([(pid, SEALED_PROBLEMS_V4[pid].starter_code) for pid in problem_ids])
    starter_map = {pid: sv["score"] for pid, sv in zip(problem_ids, starter_vers, strict=True)}

    per_problem = {}
    err_counter = Counter()

    for pid in problem_ids:
        prob = SEALED_PROBLEMS_V4[pid]
        base_sc = starter_map[pid]
        seed_runs = []
        for sd in seeds:
            torch.manual_seed(sd)
            best_sc = base_sc
            raw_best_sc = base_sc
            history = [{"valid": True, "score": base_sc, "summary": "Starter baseline", "code": prob.starter_code}]
            iters = []
            for step in range(1, k_steps + 1):
                prompt = build_sealed_prompt_v4(pid, history)
                rep, n_toks = gen_one(prompt, temp=(0.0 if (step == 1 and sd == seeds[0]) else 0.75))
                code = _extract_python_block(rep) or ""
                raw_v = sandboxed_verify_sealed_v4.remote([(pid, code)])[0]
                if raw_v["valid"] and raw_v["score"] is not None:
                    if (raw_v["score"] > raw_best_sc) if prob.direction == "higher" else (raw_v["score"] < raw_best_sc):
                        raw_best_sc = raw_v["score"]

                v = raw_v
                repaired = False
                repair_toks = 0
                final_code = code
                if enable_self_fix and (not raw_v["valid"]) and code:
                    fix_prompt = (
                        f"{prompt}\n\nYour previous Python code failed with traceback/error: `{raw_v.get('error')}`.\n"
                        f"Previous code:\n```python\n{code}\n```\n"
                        "Fix ONLY the bug (syntax/types/timeout/constraint projection) while preserving your exact mathematical/algorithmic idea. "
                        "Return ONE complete self-contained ```python ... ``` block implementing `solve()`."
                    )
                    fix_rep, repair_toks = gen_one(fix_prompt, temp=0.25)
                    fix_code = _extract_python_block(fix_rep) or ""
                    if fix_code:
                        fix_v = sandboxed_verify_sealed_v4.remote([(pid, fix_code)])[0]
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
                    err_counter[v.get("err_cat") or "unknown"] += 1
                    history.append({"valid": False, "score": None, "summary": f"Iter {step} error: {v.get('error')}", "code": history[-1]["code"]})

                code_hash = hashlib.sha1(final_code.encode("utf-8", errors="ignore")).hexdigest()[:12] if final_code else ""
                iters.append({
                    "step": step,
                    "raw_valid": raw_v["valid"],
                    "raw_score": raw_v["score"],
                    "raw_err_cat": raw_v.get("err_cat"),
                    "repaired": repaired,
                    "valid": v["valid"],
                    "score": v["score"],
                    "best_so_far": best_sc,
                    "raw_best_so_far": raw_best_sc,
                    "improved": improved,
                    "err_cat": v.get("err_cat"),
                    "error": v.get("error"),
                    "tokens": n_toks,
                    "repair_tokens": repair_toks,
                    "code_hash": code_hash,
                    "idea_preview": _strip_think(rep)[:480],
                })
            net_gain = (best_sc - base_sc) if prob.direction == "higher" else (base_sc - best_sc)
            raw_net_gain = (raw_best_sc - base_sc) if prob.direction == "higher" else (base_sc - raw_best_sc)
            beats_triv = (best_sc > prob.trivial_baseline_score) if prob.direction == "higher" else (best_sc < prob.trivial_baseline_score)
            raw_beats_triv = (raw_best_sc > prob.trivial_baseline_score) if prob.direction == "higher" else (raw_best_sc < prob.trivial_baseline_score)
            seed_runs.append({
                "seed": sd,
                "final_best": best_sc,
                "raw_final_best": raw_best_sc,
                "net_gain": net_gain,
                "raw_net_gain": raw_net_gain,
                "beats_trivial": beats_triv,
                "raw_beats_trivial": raw_beats_triv,
                "valid_rate": sum(1 for x in iters if x["valid"]) / len(iters),
                "raw_valid_rate": sum(1 for x in iters if x["raw_valid"]) / len(iters),
                "repair_saves": sum(1 for x in iters if x["repaired"]),
                "iters": iters,
            })

        bests = [r["final_best"] for r in seed_runs]
        raw_bests = [r["raw_final_best"] for r in seed_runs]
        gains = [r["net_gain"] for r in seed_runs]
        raw_gains = [r["raw_net_gain"] for r in seed_runs]
        rec = {
            "suite": prob.suite,
            "domain": prob.domain,
            "direction": prob.direction,
            "baseline_score": base_sc,
            "trivial_baseline": prob.trivial_baseline_score,
            "sota_reference": prob.sota_reference,
            "mean_best": float(np.mean(bests)),
            "raw_mean_best": float(np.mean(raw_bests)),
            "std_best": float(np.std(bests)),
            "best_of_seeds": float(max(bests) if prob.direction == "higher" else min(bests)),
            "mean_gain": float(np.mean(gains)),
            "raw_mean_gain": float(np.mean(raw_gains)),
            "mean_valid_rate": float(np.mean([r["valid_rate"] for r in seed_runs])),
            "raw_mean_valid_rate": float(np.mean([r["raw_valid_rate"] for r in seed_runs])),
            "total_repair_saves": int(sum(r["repair_saves"] for r in seed_runs)),
            "beats_trivial_rate": float(np.mean([1.0 if r["beats_trivial"] else 0.0 for r in seed_runs])),
            "raw_beats_trivial_rate": float(np.mean([1.0 if r["raw_beats_trivial"] else 0.0 for r in seed_runs])),
            "seed_runs": seed_runs,
        }
        per_problem[pid] = rec
        (shard_dir / f"{name}__{pid}.json").write_text(json.dumps(rec, indent=2))
        volume.commit()
        print(
            f"  [{name}] {pid:22s} ({prob.suite[:6]}): mean_best={rec['mean_best']:.4f} "
            f"(raw_val={rec['raw_mean_valid_rate']:.0%} -> fix_val={rec['mean_valid_rate']:.0%}, "
            f"saves={rec['total_repair_saves']}, triv={rec['beats_trivial_rate']:.0%})",
            flush=True,
        )

    return {"per_problem": per_problem, "error_categories": dict(err_counter), "elapsed_seconds": time.monotonic() - started}


@app.function(
    image=image,
    cpu=1.0,
    memory=2048,
    volumes={MOUNT: volume},
    timeout=4 * 3600,
    retries=0,
)
def orchestrate_sealed_eval_v4_remote(arms: list[dict], seeds: list[int], enable_self_fix: bool = True) -> dict:
    """Shard the 9 sealed v4 problems across 3 parallel H100s per arm (3 tasks/container, <=6 GPUs)."""
    from collections import Counter
    import numpy as np
    from ot_agent.sealed_eval_bench_v4 import SEALED_PROBLEMS_V4

    all_pids = list(SEALED_PROBLEMS_V4.keys())
    shards = [all_pids[0:3], all_pids[3:6], all_pids[6:9]]
    pathlib.Path(EVAL_V4_ROOT).mkdir(parents=True, exist_ok=True)

    handles = {}
    for a in arms:
        nm = a["name"]
        handles[nm] = [
            eval_arm_shard_sealed_v4.spawn(nm, a["base_spec"], a.get("adapter_spec", ""), sh, seeds, 6, enable_self_fix)
            for sh in shards
        ]

    results = {}
    for a in arms:
        nm = a["name"]
        per_problem = {}
        err_counter = Counter()
        total_elapsed = 0.0
        for h in handles[nm]:
            part = h.get()
            per_problem.update(part["per_problem"])
            err_counter.update(part["error_categories"])
            total_elapsed = max(total_elapsed, part["elapsed_seconds"])

        legacy_ids = [p for p, m in per_problem.items() if m["suite"] == "legacy_sealed"]
        unseen_ids = [p for p, m in per_problem.items() if m["suite"] == "unseen_zero_overlap"]
        summary = {
            "name": nm,
            "base_spec": a["base_spec"],
            "adapter_spec": a.get("adapter_spec", ""),
            "seeds": seeds,
            "enable_self_fix": enable_self_fix,
            "wall_seconds": total_elapsed,
            "legacy_mean_valid_rate": float(np.mean([per_problem[p]["mean_valid_rate"] for p in legacy_ids])),
            "unseen_mean_valid_rate": float(np.mean([per_problem[p]["mean_valid_rate"] for p in unseen_ids])),
            "legacy_raw_valid_rate": float(np.mean([per_problem[p]["raw_mean_valid_rate"] for p in legacy_ids])),
            "unseen_raw_valid_rate": float(np.mean([per_problem[p]["raw_mean_valid_rate"] for p in unseen_ids])),
            "legacy_beats_trivial_rate": float(np.mean([per_problem[p]["beats_trivial_rate"] for p in legacy_ids])),
            "unseen_beats_trivial_rate": float(np.mean([per_problem[p]["beats_trivial_rate"] for p in unseen_ids])),
            "legacy_raw_beats_trivial_rate": float(np.mean([per_problem[p]["raw_beats_trivial_rate"] for p in legacy_ids])),
            "unseen_raw_beats_trivial_rate": float(np.mean([per_problem[p]["raw_beats_trivial_rate"] for p in unseen_ids])),
            "total_repair_saves": int(sum(per_problem[p]["total_repair_saves"] for p in per_problem)),
            "error_categories": dict(err_counter),
            "per_problem": per_problem,
        }
        (pathlib.Path(EVAL_V4_ROOT) / f"{nm}.json").write_text(json.dumps(summary, indent=2))
        results[nm] = summary
        print(
            f"SEALED_V4_DONE {nm}: unseen_val={summary['unseen_raw_valid_rate']:.0%}->{summary['unseen_mean_valid_rate']:.0%} "
            f"unseen_triv={summary['unseen_raw_beats_trivial_rate']:.0%}->{summary['unseen_beats_trivial_rate']:.0%} "
            f"saves={summary['total_repair_saves']}",
            flush=True,
        )

    (pathlib.Path(EVAL_V4_ROOT) / "sealed_eval_v4_summary.json").write_text(json.dumps(results, indent=2))
    volume.commit()
    return results


@app.local_entrypoint()
def run_sealed_eval_v4(
    arms_json: str = "",
    out_path: str = "runs/sealed_eval_v4_selffix/summary.json",
    enable_self_fix: bool = True,
):
    """Benchmark baseline + v1/v2 + v4 causal arms on 9-task x 3-seed sealed suite with 1-step self-fix."""
    if arms_json:
        arms = json.loads(arms_json)
    else:
        arms = [
            {"name": "nem-untouched", "base_spec": "base", "adapter_spec": ""},
            {"name": "nem-stage1-sft", "base_spec": "v1:nem-stage1-sft-merged", "adapter_spec": ""},
            {"name": "nem-v2-dapo", "base_spec": "v2:v2-stage2-merged", "adapter_spec": "v2:v2-grpo-dapo-kl015/checkpoint-33"},
            {"name": "v4-r1-shuffled", "base_spec": "v4:v4-micro-rft-merged", "adapter_spec": "v4:v4-r1-shuffled/latest"},
            {"name": "v4-r1-no-ot", "base_spec": "v4:v4-micro-rft-merged", "adapter_spec": "v4:v4-r1-no-ot/latest"},
            {"name": "v4-final-merged", "base_spec": "v4:v4-final-merged", "adapter_spec": ""},
        ]
    res = orchestrate_sealed_eval_v4_remote.remote(arms, [11, 23, 37], enable_self_fix)
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print("SEALED EVAL V4 (SELF-FIX) COMPLETE! Saved to", out)
