"""Standalone Princeton Della GPU Evaluator for `sealed_eval_v4` (9 tasks) and `realworld_eval_v5` (6 tasks).

Zero Modal dependency at runtime — runs directly on a single 80GB H100/A100 GPU node on Della
(`--gres=gpu:1 --constraint=gpu80`) with:
  - Uniform 1-step same-model self-fix ON by default (logs BOTH raw 1-shot & post-fix metrics)
  - Exact same air-gapped/AST-filtered subprocess verifiers (`sealed_eval_bench_v4.py` & `realworld_research_bench_v5.py`)
  - Immediate per-problem JSON checkpointing & automatic resume (skips completed `{arm}__{pid}.json`)

Usage on Della:
  python3 ot_agent/della_eval_runner.py \
      --suite sealed_v4 \
      --arm-name v4-final-merged \
      --model-path /scratch/gpfs/$USER/halo_ckpts/v4-final-merged \
      --out-dir runs/sealed_eval_v4_selffix
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MAX_NEW_TOKENS = 2560


def _strip_think(text: str) -> str:
    if not text:
        return ""
    return text.split("</think>", 1)[1].strip() if "</think>" in text else text.strip()


def _extract_python_block(text: str, fn_hint: str = "def solve") -> str | None:
    vis = _strip_think(text)
    for src in (vis, text or ""):
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", src, flags=re.DOTALL | re.IGNORECASE)
        if fn_hint:
            for b in reversed(blocks):
                if fn_hint in b:
                    return b.strip()
        if blocks:
            return blocks[-1].strip()
    if fn_hint and fn_hint in vis:
        return vis[vis.index(fn_hint) :].strip()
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


def _apply_nemotron_patches() -> None:
    """Apply Halo's Nemotron-H patches, as training and the Modal evaluators did; a missing `halo` is an error."""
    from halo.models.families.nemotron_h import apply_nemotron_h_patches

    apply_nemotron_h_patches()


def _write_json_atomic(path: pathlib.Path, value) -> None:
    """Write through a temporary file in the same folder, so a job killed mid-write leaves no torn record."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def _hold_arm_lock(out_dir: pathlib.Path, arm_name: str) -> None:
    """Exit when another live Slurm job evaluates this arm into `out_dir`; otherwise record this job as its owner.

    Several queued jobs may target one arm (a batch job and a chain of 59-minute links). Two at once would compute
    the same problems twice. A lock whose job has left the queue is stale and is taken over.
    """
    lock = out_dir / f"{arm_name}.lock"
    job_id = os.environ.get("SLURM_JOB_ID", f"pid{os.getpid()}")
    if lock.is_file():
        owner = lock.read_text().strip()
        alive = owner.isdigit() and bool(
            subprocess.run(["squeue", "-h", "-j", owner, "-t", "RUNNING", "-o", "%i"], capture_output=True, text=True).stdout.strip()
        )
        if alive and owner != job_id:
            print(f"[DELLA_EVAL] arm {arm_name} is being evaluated by job {owner}; this job exits", flush=True)
            sys.exit(0)
    lock.write_text(job_id)
    atexit.register(lambda: lock.unlink(missing_ok=True) if lock.is_file() and lock.read_text().strip() == job_id else None)


def _v5_prompt(prob, history: list[dict]) -> str:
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
        "Propose ONE bold, mechanistically distinct algorithmic breakthrough that beats the incumbent and generalizes to unseen OOD workloads—do NOT play it safe with tiny tweaks. "
        "Use exactly four concise sections:\n"
        "1. Bottleneck Analysis (2-3 sentences)\n"
        "2. Why Naive Heuristics Fail (2-3 sentences)\n"
        "3. Algorithmic Breakthrough (ONE complete, self-contained ```python ... ``` block, <=140 lines)\n"
        "4. Expected Gain & Generalization (1-2 sentences)",
    ]
    return "\n".join(lines)


def _v5_hint(pid: str) -> str:
    return {
        "sys_moe_eplb": "def plan_placement",
        "sys_cache_eviction": "class CachePolicy",
        "sys_cloudcast": "def schedule_transfers",
        "sci_pde_burgers": "def solve_pde",
        "eval_llm_sql_reorder": "def reorder_table",
        "eval_sr_transform": "def fit_and_predict",
    }.get(pid, "def ")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["sealed_v4", "realworld_v5"], required=True)
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seeds", default="")
    parser.add_argument("--greedy-seed", type=int, default=None, help="the seed whose first step decodes greedily; default the first of --seeds")
    parser.add_argument("--k-steps", type=int, default=6)
    parser.add_argument("--no-self-fix", action="store_true")
    args = parser.parse_args()

    enable_self_fix = not args.no_self_fix
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else ([11, 23, 37] if args.suite == "sealed_v4" else [11, 23])
    # Extra seeds run later (for example 37,53,71 after 11,23) must all sample, so their greedy seed stays the
    # original first seed; otherwise their first step would repeat that seed's greedy reply.
    greedy_seed = args.greedy_seed if args.greedy_seed is not None else seeds[0]

    out_dir = pathlib.Path(args.out_dir)
    per_dir = out_dir / "per_problem"
    per_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / f"{args.arm_name}.json").is_file():
        print(f"[DELLA_EVAL] {args.arm_name} already has a summary in {out_dir}; nothing to do", flush=True)
        return
    _hold_arm_lock(out_dir, args.arm_name)

    _apply_nemotron_patches()
    t0 = time.monotonic()
    print(f"[DELLA_EVAL] suite={args.suite} arm={args.arm_name} model={args.model_path} seeds={seeds} greedy_seed={greedy_seed} self_fix={enable_self_fix}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_path)
    # device_map loads each shard straight onto the GPU, as the Modal evaluators did; it requires `accelerate`.
    net = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()
    if args.adapter_path:
        from peft import PeftModel

        net = PeftModel.from_pretrained(net, args.adapter_path).eval()

    def gen_one(prompt_text: str, temp: float) -> tuple[str, int]:
        p_ids = _chat_ids(tok, prompt_text)
        inp = torch.tensor([p_ids], dtype=torch.long, device="cuda:0")
        started = time.monotonic()
        with torch.no_grad():
            out = net.generate(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=(temp > 0.0),
                temperature=(temp if temp > 0.0 else None),
                top_p=(0.95 if temp > 0.0 else None),
            )[0, len(p_ids) :].tolist()
        seconds = time.monotonic() - started
        print(f"    gen prompt_tokens={len(p_ids)} new_tokens={len(out)} seconds={seconds:.1f} tokens_per_second={len(out) / seconds:.1f}", flush=True)
        return tok.decode(out, skip_special_tokens=True).strip(), len(out)

    if args.suite == "sealed_v4":
        from ot_agent.sealed_eval_bench_v4 import SEALED_PROBLEMS_V4, build_sealed_prompt_v4, verify_sealed_v4

        problems = SEALED_PROBLEMS_V4
        verify_fn = lambda pid, code: verify_sealed_v4(pid, code, timeout_s=15.0)
        prompt_fn = lambda pid, prob, hist: build_sealed_prompt_v4(pid, hist)
        hint_fn = lambda pid: "def solve"
        ref_attr = "trivial_baseline_score"
    else:
        from ot_agent.realworld_research_bench_v5 import REALWORLD_PROBLEMS_V5, verify_realworld_v5

        problems = REALWORLD_PROBLEMS_V5
        verify_fn = lambda pid, code: verify_realworld_v5(pid, code, timeout_s=15.0)
        prompt_fn = lambda pid, prob, hist: _v5_prompt(prob, hist)
        hint_fn = _v5_hint
        ref_attr = "reference_score"

    per_problem = {}
    err_counter = Counter()

    for pid, prob in problems.items():
        cached_p = per_dir / f"{args.arm_name}__{pid}.json"
        if cached_p.is_file():
            rec = json.loads(cached_p.read_text())
            per_problem[pid] = rec
            print(f"  [{args.arm_name}] {pid:22s}: REUSED cached result (mean_best={rec['mean_best']:.4f})", flush=True)
            continue

        sv = verify_fn(pid, prob.starter_code)
        base_sc = sv["score"]
        ref_sc = getattr(prob, ref_attr)
        hint = hint_fn(pid)
        # Finished seeds of an unfinished problem, so a job that ends at its time limit loses at most one seed.
        partial_p = per_dir / f"{args.arm_name}__{pid}.seeds.json"
        seed_runs = json.loads(partial_p.read_text()) if partial_p.is_file() else []
        done_seeds = {run["seed"] for run in seed_runs}

        for sd in seeds:
            if sd in done_seeds:
                print(f"  [{args.arm_name}] {pid} seed {sd}: REUSED", flush=True)
                continue
            torch.manual_seed(sd)
            best_sc, raw_best_sc = base_sc, base_sc
            history = [{"valid": True, "score": base_sc, "summary": "Starter baseline", "code": prob.starter_code}]
            iters = []
            for step in range(1, args.k_steps + 1):
                prompt = prompt_fn(pid, prob, history)
                rep, n_toks = gen_one(prompt, temp=(0.0 if (step == 1 and sd == greedy_seed) else 0.75))
                code = _extract_python_block(rep, hint) or ""
                raw_v = verify_fn(pid, code) if code else {"valid": False, "score": None, "error": "no_python_block", "err_cat": "no_python_block"}
                if raw_v["valid"] and raw_v["score"] is not None:
                    if (raw_v["score"] > raw_best_sc) if prob.direction == "higher" else (raw_v["score"] < raw_best_sc):
                        raw_best_sc = raw_v["score"]

                v, repaired, repair_toks, final_code = raw_v, False, 0, code
                if enable_self_fix and (not raw_v["valid"]) and code:
                    fix_p = (
                        f"{prompt}\n\nYour previous Python code failed with error: `{raw_v.get('error')}`.\n"
                        f"Previous code:\n```python\n{code}\n```\n"
                        "Fix ONLY the bug while preserving your exact mathematical/algorithmic idea. Return ONE complete ```python ... ``` block."
                    )
                    fix_rep, repair_toks = gen_one(fix_p, temp=0.25)
                    fix_c = _extract_python_block(fix_rep, hint) or ""
                    if fix_c:
                        fix_v = verify_fn(pid, fix_c)
                        if fix_v["valid"] and fix_v["score"] is not None:
                            v, repaired, final_code = fix_v, True, fix_c

                improved = False
                if v["valid"] and v["score"] is not None:
                    improved = (v["score"] > best_sc) if prob.direction == "higher" else (v["score"] < best_sc)
                    if improved:
                        best_sc = v["score"]
                        history.append({"valid": True, "score": best_sc, "summary": f"Iter {step} improvement", "code": final_code})
                    else:
                        history.append({"valid": True, "score": v["score"], "summary": f"Iter {step} valid", "code": history[-1]["code"]})
                else:
                    err_counter[v.get("err_cat") or "runtime"] += 1
                    history.append({"valid": False, "score": None, "summary": f"Iter {step} error: {v.get('error')}", "code": history[-1]["code"]})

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
                    "repair_tokens": repair_toks,
                    "code_hash": hashlib.sha1(final_code.encode("utf-8", errors="ignore")).hexdigest()[:12] if final_code else "",
                    "idea_preview": _strip_think(rep)[:480],
                })

            net_gain = (best_sc - base_sc) if prob.direction == "higher" else (base_sc - best_sc)
            raw_net_gain = (raw_best_sc - base_sc) if prob.direction == "higher" else (base_sc - raw_best_sc)
            beats_ref = (best_sc > ref_sc) if prob.direction == "higher" else (best_sc < ref_sc)
            raw_beats_ref = (raw_best_sc > ref_sc) if prob.direction == "higher" else (raw_best_sc < ref_sc)
            seed_runs.append({
                "seed": sd,
                "final_best": best_sc,
                "raw_final_best": raw_best_sc,
                "net_gain": net_gain,
                "raw_net_gain": raw_net_gain,
                "beats_trivial": beats_ref,
                "raw_beats_trivial": raw_beats_ref,
                "valid_rate": sum(1 for x in iters if x["valid"]) / len(iters),
                "raw_valid_rate": sum(1 for x in iters if x["raw_valid"]) / len(iters),
                "repair_saves": sum(1 for x in iters if x["repaired"]),
                "iters": iters,
            })
            _write_json_atomic(partial_p, seed_runs)

        rec = {
            "suite": getattr(prob, "suite", getattr(prob, "split", "")),
            "domain": prob.domain,
            "direction": prob.direction,
            "baseline_score": base_sc,
            "trivial_baseline": ref_sc,
            "mean_best": float(np.mean([r["final_best"] for r in seed_runs])),
            "raw_mean_best": float(np.mean([r["raw_final_best"] for r in seed_runs])),
            "mean_gain": float(np.mean([r["net_gain"] for r in seed_runs])),
            "raw_mean_gain": float(np.mean([r["raw_net_gain"] for r in seed_runs])),
            "mean_valid_rate": float(np.mean([r["valid_rate"] for r in seed_runs])),
            "raw_mean_valid_rate": float(np.mean([r["raw_valid_rate"] for r in seed_runs])),
            "total_repair_saves": int(sum(r["repair_saves"] for r in seed_runs)),
            "beats_trivial_rate": float(np.mean([1.0 if r["beats_trivial"] else 0.0 for r in seed_runs])),
            "raw_beats_trivial_rate": float(np.mean([1.0 if r["raw_beats_trivial"] else 0.0 for r in seed_runs])),
            "seed_runs": seed_runs,
        }
        per_problem[pid] = rec
        seed_runs.sort(key=lambda run: seeds.index(run["seed"]))
        _write_json_atomic(cached_p, rec)
        partial_p.unlink(missing_ok=True)
        print(
            f"  [{args.arm_name}] {pid:22s}: mean_best={rec['mean_best']:.4f} (ref={ref_sc}, "
            f"val={rec['raw_mean_valid_rate']:.0%}->{rec['mean_valid_rate']:.0%}, beats_ref={rec['beats_trivial_rate']:.0%})",
            flush=True,
        )

    summary = {
        "name": args.arm_name,
        "suite": args.suite,
        "model_path": args.model_path,
        "seeds": seeds,
        "greedy_seed": greedy_seed,
        "enable_self_fix": enable_self_fix,
        "wall_seconds": round(time.monotonic() - t0, 1),
        "mean_valid_rate": float(np.mean([m["mean_valid_rate"] for m in per_problem.values()])),
        "raw_mean_valid_rate": float(np.mean([m["raw_mean_valid_rate"] for m in per_problem.values()])),
        "beats_trivial_rate": float(np.mean([m["beats_trivial_rate"] for m in per_problem.values()])),
        "raw_beats_trivial_rate": float(np.mean([m["raw_beats_trivial_rate"] for m in per_problem.values()])),
        "error_categories": dict(err_counter),
        "per_problem": per_problem,
    }
    _write_json_atomic(out_dir / f"{args.arm_name}.json", summary)
    print(f"[DELLA_EVAL_DONE] {args.arm_name} ({args.suite}): beats_ref={summary['beats_trivial_rate']:.1%}, val={summary['raw_mean_valid_rate']:.1%}->{summary['mean_valid_rate']:.1%}", flush=True)


if __name__ == "__main__":
    main()
