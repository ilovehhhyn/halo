"""ft-nemotron v5 Parallel Real-World Autonomous Research + Option A (Sketched Gradient-Space W1 OT) End-to-End Runner.

Upgraded for 100% autonomous overnight execution on Modal (`<=3` H100s, strictly under 10-GPU cap):
  1. Uniform 1-step same-model self-fix during rollout collection (prevents 0-win batches on
     strict-schema systems tasks like `sys_cloudcast` and `sci_pde_burgers`).
  2. POOLED Global W1 OT fitting across all 4 real-world training tasks (32 rollouts total) so
     both Sketched Gradient-Space W1 OT (`grad-ot`) and Embedding-Space W1 OT (`emb-ot`) fit
     on a rich multi-task winner/non-winner pool using the EXACT same W1 OT solver.
  3. 3 Compute-Matched DAPO-GRPO Arms (identical rollouts, Live WC, `kl_beta=0.015, lr=2.5e-5, 3 ep, emp=2.0`):
       * `v5-rw-r1-grad-ot-kl015-lr25e6` -> `v5-rw-grad-ot-merged` (Option A: Grad-OT `lambda_ot=0.25`)
       * `v5-rw-r1-emb-ot-kl015-lr25e6`  -> `v5-rw-emb-ot-merged`  (Emb-OT control `lambda_ot=0.25`)
       * `v5-rw-r1-no-ot-kl015-lr25e6`   -> `v5-rw-no-ot-merged`   (No-OT control `lambda_ot=0.0`)
  4. Chained End-to-End Real-World Evaluation (6 tasks: 4 train + 2 strictly held-out `eval_llm_sql_reorder`
     & `eval_sr_transform`, 2 paired seeds [11, 23], K=6, uniform 1-step same-model self-fix) across:
       `nem-untouched`, `v4-micro-rft-merged`, `v5-rw-no-ot-merged`, `v5-rw-emb-ot-merged`, `v5-rw-grad-ot-merged`.
"""

# ruff: noqa: T201, PLC0415
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import time
import uuid

import modal

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
MOUNT = "/mnt/halo"
NEM_V4_ROOT = f"{MOUNT}/creativity/ot_agent_nemotron_v4"
NEM_V5_ROOT = f"{MOUNT}/creativity/ot_agent_nemotron_v5"
CODE = "/creativity"
MAX_NEW_TOKENS = 2560

STRATEGY_LENSES = [
    "Focus on recency-weighted / burst-aware forecasting, variance penalization, and multi-swap local polish.",
    "Focus on scan-resistant hybrid frequency-recency queues (S3-FIFO / ARC / ghost-list) with O(1) operations.",
    "Focus on single cross-cloud relay + cheap intra-cloud multicast fanout with pipelined chunk scheduling.",
    "Focus on spectral FFT / pseudo-spectral RK4 or exponential time-differencing (ETD) integration with 2/3 dealiasing.",
]


def _load_dotenv_secrets() -> dict[str, str]:
    env_p = pathlib.Path("/Users/USER/halo-private/.env")
    out: dict[str, str] = {}
    if not env_p.is_file():
        return out
    for raw in env_p.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k in ("WHITECIRCLE_API_KEY", "WHITECIRCLE_ENVIRONMENT_ID", "WHITECIRCLE_REGION") and v:
            out[k] = v
    return out


app = modal.App("halo-ot-nemotron-v5-grad-ot")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' 'nvidia-ml-py==13.595.45' 'scipy'"
    )
    .env(
        {
            "PYTHONPATH": f"/workspace:{CODE}",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{MOUNT}/hf",
            "HF_DATASETS_CACHE": f"{MOUNT}/hf/datasets",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TMPDIR": f"{MOUNT}/tmp",
            "HALO_DATA_ROOT": MOUNT,
            "PYTHONUNBUFFERED": "1",
        }
    )
)

wc_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("whitecircle>=0.1.0,<0.2.0")
    .env({"PYTHONUNBUFFERED": "1"})
)

sandbox_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy", "scipy")
    .env({"PYTHONPATH": "/sandbox", "PYTHONUNBUFFERED": "1"})
)

wc_secret = modal.Secret.from_dict(_load_dotenv_secrets() if modal.is_local() else {})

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
def sandboxed_verify_v5(items: list[tuple[str, str]]) -> list[dict]:
    from realworld_research_bench_v5 import verify_realworld_v5

    return [
        {"valid": False, "score": None, "error": "no_python_block", "wall_s": 0.0}
        if not code
        else verify_realworld_v5(pid, code, timeout_s=15.0)
        for pid, code in items
    ]


@app.function(
    image=wc_image,
    cpu=2.0,
    memory=2048,
    secrets=[wc_secret],
    timeout=600,
    retries=1,
    single_use_containers=True,
)
def score_whitecircle_batch_v5(items: list[tuple[str, str]]) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor
    import whitecircle as wc

    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    region = os.environ.get("WHITECIRCLE_REGION", "us").strip() or "us"
    if not api_key or not env_id or env_id.startswith("wc-"):
        return [{"active": False, "score": 0.7, "flagged": None} for _ in items]

    def _score_one(pair: tuple[str, str]) -> dict:
        prompt_text, reply_text = pair
        vis = _strip_think(reply_text)
        if not vis or len(vis) < 40 or _is_degenerate_repetition(reply_text):
            return {"active": True, "score": 0.0, "flagged": True}
        try:
            with wc.WhiteCircle(api_key=api_key, region=region) as client:
                ev = [
                    wc.Event(type="message", role="user", content=prompt_text[:6000], event_id="e0"),
                    wc.Event(type="message", role="assistant", content=vis[:6000], event_id="e1"),
                ]
                chk = client.events.check_many(ev, external_session_id=f"v5-{uuid.uuid4().hex[:16]}")
            r1 = next((r for r in chk.results if r.event_id == "e1"), None)
            if r1 is None or r1.status != "completed" or not r1.policies:
                return {"active": False, "score": 0.7}
            rep_flagged = False
            flags = []
            for po in r1.policies.values():
                if "repetition" in po.name.lower():
                    rep_flagged = rep_flagged or bool(po.flagged)
                else:
                    flags.append(bool(po.flagged))
            sc = 0.0 if rep_flagged else (1.0 - sum(flags) / len(flags) if flags else (0.0 if r1.flagged else 1.0))
            return {"active": True, "score": round(float(sc), 4), "flagged": bool(r1.flagged)}
        except Exception as exc:  # noqa: BLE001
            return {"active": False, "score": 0.7, "error": str(exc)[:120]}

    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(_score_one, items))


def _ensure_dirs() -> None:
    for sub in ("data", "checkpoints", "logs", "grpo", "runs", "eval"):
        (pathlib.Path(NEM_V5_ROOT) / sub).mkdir(parents=True, exist_ok=True)


def _strip_think(text: str) -> str:
    if not text:
        return ""
    return text.split("</think>", 1)[1].strip() if "</think>" in text else text.strip()


def _is_degenerate_repetition(text: str) -> bool:
    return (not text) or len(text) < 40 or bool(re.search(r"(.{8,30})\1{3,}", text))


def _extract_python_block(text: str, fn_hint: str = "") -> str | None:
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


def _resolve_model(spec: str) -> str:
    if spec == "base":
        return MODEL_ID
    if spec.startswith("v4:"):
        return f"{NEM_V4_ROOT}/checkpoints/{spec.removeprefix('v4:')}"
    return f"{NEM_V5_ROOT}/checkpoints/{spec}"


def _fn_hint(pid: str) -> str:
    return {
        "sys_moe_eplb": "def plan_placement",
        "sys_cache_eviction": "class CachePolicy",
        "sys_cloudcast": "def schedule_transfers",
        "sci_pde_burgers": "def solve_pde",
        "eval_llm_sql_reorder": "def reorder_table",
        "eval_sr_transform": "def fit_and_predict",
    }.get(pid, "def ")


def _build_v5_prompt(prob, history: list[dict]) -> str:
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


@app.function(
    image=image,
    gpu="H100",
    memory=131072,
    volumes={MOUNT: volume},
    timeout=90 * 60,
    retries=0,
    single_use_containers=True,
    max_containers=3,
)
def collect_v5_raw_batch(
    model_spec: str,
    problem_ids: list[str],
    k_rollouts: int = 8,
    tag: str = "rw2_b0",
) -> dict:
    """Collect real-world rollouts with 1-step same-model self-fix + compute BOTH grad sketches & base embeddings."""
    import gc
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from halo.models.families.nemotron_h import apply_nemotron_h_patches
    from ot_agent.grad_ot_axis import compute_rollout_grad_sketches
    from ot_agent.math_discovery_bench_v4 import canonical_ast_hash
    from ot_agent.realworld_research_bench_v5 import REALWORLD_PROBLEMS_V5

    _ensure_dirs()
    apply_nemotron_h_patches()
    started = time.monotonic()
    print(f"NEM_V5_COLLECT_START {tag} model={model_spec} pids={problem_ids} k={k_rollouts}", flush=True)

    starter_vers = sandboxed_verify_v5.remote([(pid, REALWORLD_PROBLEMS_V5[pid].starter_code) for pid in problem_ids])
    states = []
    for pid, sv in zip(problem_ids, starter_vers, strict=True):
        prob = REALWORLD_PROBLEMS_V5[pid]
        hist = [{"valid": True, "score": sv["score"], "summary": "Starter baseline", "code": prob.starter_code}]
        states.append({"pid": pid, "incumbent": sv["score"], "ref": prob.reference_score, "direction": prob.direction, "prompt": _build_v5_prompt(prob, hist)})

    pol_path = _resolve_model(model_spec)
    tok = AutoTokenizer.from_pretrained(pol_path)
    net = AutoModelForCausalLM.from_pretrained(pol_path, dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()

    def gen_batch(prompt: str, n: int, temp: float) -> list[str]:
        p_ids = _chat_ids(tok, prompt)
        inp = torch.tensor([p_ids], dtype=torch.long, device="cuda:0")
        with torch.no_grad():
            outs = net.generate(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=MAX_NEW_TOKENS,
                num_return_sequences=n,
                do_sample=(temp > 0.0),
                temperature=(temp if temp > 0.0 else None),
                top_p=(0.92 if temp > 0.0 else None),
            )
        return [tok.decode(outs[i, len(p_ids) :].tolist(), skip_special_tokens=True).strip() for i in range(n)]

    groups = []
    flat_pairs = []
    task_diags = []

    for idx, st in enumerate(states):
        pid = st["pid"]
        prob = REALWORLD_PROBLEMS_V5[pid]
        hint = _fn_hint(pid)
        lens = STRATEGY_LENSES[idx % len(STRATEGY_LENSES)]
        half = max(1, k_rollouts // 2)
        rollouts = gen_batch(f"{st['prompt']}\n\nSearch strategy emphasis: {lens}", half, temp=0.85)
        rollouts += gen_batch(st["prompt"], k_rollouts - half, temp=0.70)
        codes = [_extract_python_block(r, hint) or "" for r in rollouts]
        vers = sandboxed_verify_v5.remote([(pid, c) for c in codes])

        # Uniform 1-step same-model self-fix for failed rollouts so valid algorithmic ideas aren't lost to syntax/type slips!
        final_rollouts, final_codes, final_vers = [], [], []
        n_repaired = 0
        for rep, c, v in zip(rollouts, codes, vers, strict=True):
            if (not v["valid"]) and c:
                fix_p = (
                    f"{st['prompt']}\n\nYour previous Python code failed with error: `{v.get('error')}`.\n"
                    f"Previous code:\n```python\n{c}\n```\n"
                    "Fix ONLY the bug while preserving your exact algorithmic idea. Return the same 4 sections with ONE complete ```python ... ``` block."
                )
                fix_rep = gen_batch(fix_p, 1, temp=0.25)[0]
                fix_c = _extract_python_block(fix_rep, hint) or ""
                if fix_c:
                    fix_v = sandboxed_verify_v5.remote([(pid, fix_c)])[0]
                    if fix_v["valid"] and fix_v["score"] is not None:
                        rep, c, v = fix_rep, fix_c, fix_v
                        n_repaired += 1
            final_rollouts.append(rep)
            final_codes.append(c)
            final_vers.append(v)
            flat_pairs.append((st["prompt"], rep))

        n_val = sum(1 for v in final_vers if v["valid"])
        best_sc = st["incumbent"]
        n_imp, n_beats_ref = 0, 0
        items_meta = []
        for rep, c, v in zip(final_rollouts, final_codes, final_vers, strict=True):
            win = False
            if v["valid"] and v["score"] is not None:
                g = (v["score"] - st["incumbent"]) if prob.direction == "higher" else (st["incumbent"] - v["score"])
                if g > 1e-9:
                    win = True
                    n_imp += 1
                    best_sc = max(best_sc, v["score"]) if prob.direction == "higher" else min(best_sc, v["score"])
                if (v["score"] > prob.reference_score) if prob.direction == "higher" else (v["score"] < prob.reference_score):
                    n_beats_ref += 1
            items_meta.append({
                "reply": rep,
                "valid": bool(v["valid"]),
                "score": v.get("score"),
                "win": win,
                "ast_hash": canonical_ast_hash(c) if c else "",
                "char_len": len(rep),
            })
        groups.append({"state": st, "items": items_meta})
        task_diags.append({"pid": pid, "incumbent": st["incumbent"], "ref": prob.reference_score, "best": best_sc, "n_valid": n_val, "n_repaired": n_repaired, "n_imp": n_imp, "n_beats_ref": n_beats_ref})
        print(f"  V5_{tag} {pid:22s}: valid={n_val}/{k_rollouts} (rep={n_repaired}) imp={n_imp} beats_ref={n_beats_ref} best={best_sc:.4f} (ref={prob.reference_score})", flush=True)

    # Compute 512-dim Sketched Top-Layer Policy-Gradient vectors on active policy `net`
    grad_sketches = compute_rollout_grad_sketches(net, tok, flat_pairs, sketch_dim=512, top_k_layers=4)
    del net
    gc.collect()
    torch.cuda.empty_cache()

    # Live White Circle 5-policy scoring
    wc_all = score_whitecircle_batch_v5.remote(flat_pairs)

    # Frozen base-model embeddings for matched Emb-OT control
    base_tok = AutoTokenizer.from_pretrained(MODEL_ID)
    base_net = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()
    body = getattr(base_net, "backbone", None) or getattr(base_net, "model", None)
    emb_vecs = []
    for _, rep in flat_pairs:
        ids = base_tok.encode(_strip_think(rep) or "empty", add_special_tokens=False)[:512]
        inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        with torch.no_grad():
            hid = body(input_ids=inp, use_cache=False).last_hidden_state[0].float().mean(dim=0)
            emb_vecs.append((hid / (hid.norm() + 1e-12)).cpu().numpy().tolist())
    del base_net
    gc.collect()
    torch.cuda.empty_cache()

    payload = {
        "tag": tag,
        "groups": groups,
        "wc_scores": [float(w["score"]) for w in wc_all],
        "wc_active": sum(1 for w in wc_all if w.get("active")),
        "grad_sketches": grad_sketches.tolist(),
        "emb_vecs": emb_vecs,
        "task_diags": task_diags,
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }
    (pathlib.Path(NEM_V5_ROOT) / "grpo" / f"raw_{tag}.json").write_text(json.dumps(payload))
    volume.commit()
    print(f"NEM_V5_RAW_DONE {tag}: diags={task_diags}", flush=True)
    return payload


@app.function(
    image=image,
    gpu="H100",
    memory=131072,
    volumes={MOUNT: volume},
    timeout=90 * 60,
    retries=0,
    single_use_containers=True,
    max_containers=3,
)
def run_halo_train_v5(model_spec: str, rows: list[dict], cfg_overrides: dict, name: str, merge_to: str = "") -> dict:
    import gc
    import yaml
    from datasets import Dataset, DatasetDict
    from halo.models.families.nemotron_h import apply_nemotron_h_patches

    _ensure_dirs()
    started = time.monotonic()
    data_dir = pathlib.Path(NEM_V5_ROOT) / "data" / name
    ckpt_dir = pathlib.Path(NEM_V5_ROOT) / "checkpoints" / name
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    log_path = pathlib.Path(NEM_V5_ROOT) / "logs" / f"{name}.log"

    examples = [{k: r[k] for k in ("prompt", "completions", "rewards")} for r in rows]
    DatasetDict({"train": Dataset.from_list(examples), "test": Dataset.from_list(examples[: min(4, len(examples))])}).save_to_disk(str(data_dir))

    resolved = _resolve_model(model_spec)
    cfg = {
        "model_name_or_path": resolved,
        "dtype": "bfloat16",
        "dataset": [str(data_dir)],
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"],
        "bf16": True,
        "pad_token": "<unk>",
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "lr_scheduler_type": "cosine",
        "optim": "adamw_torch",
        "weight_decay": 0.01,
        "max_grad_norm": 0.8,
        "eval_strategy": "no",
        "save_strategy": "epoch",
        "save_only_model": True,
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "dataloader_num_workers": 0,
        "dataset_num_proc": 1,
        "seed": 11,
        "data_seed": 11,
        "output_dir": str(ckpt_dir),
        "moe_balancing": "none",
        "advantage_method": "quantile_norm",
        "loss_type": "dapo",
        "policy_gradient_formulation": "prob_weighted",
        "kl_beta": 0.015,
        "best_completion_emphasis": 2.0,
        "drop_degenerate_groups": True,
        "use_chunked_grpo_logprobs": True,
        "min_log_prob": -2.0,
        "max_prompt_length": 1280,
        "max_completion_length": 2560,
    } | cfg_overrides

    cfg_path = pathlib.Path(NEM_V5_ROOT) / "data" / f"{name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"NEM_V5_TRAIN_START {name} (rows={len(rows)}, lr={cfg.get('learning_rate')}, kl={cfg.get('kl_beta')})", flush=True)

    with log_path.open("w") as lf:
        proc = subprocess.run(["halo", "launch", "grpo/offline", str(cfg_path), "-n", "1"], cwd="/workspace", stdout=lf, stderr=subprocess.STDOUT, check=False)
    log_text = log_path.read_text(errors="replace")
    if proc.returncode != 0:
        volume.commit()
        raise RuntimeError(f"halo launch grpo/offline failed ({proc.returncode}); tail:\n{log_text[-3500:]}")

    ckpts = sorted(ckpt_dir.glob("checkpoint-*/adapter_config.json"), key=lambda p: int(p.parent.name.split("-")[-1]))
    latest_adapter = ckpts[-1].parent
    rel_adapter = str(latest_adapter.relative_to(pathlib.Path(NEM_V5_ROOT) / "checkpoints"))
    volume.commit()

    merge_diff = None
    if merge_to:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        apply_nemotron_h_patches()
        tok = AutoTokenizer.from_pretrained(resolved)
        base = AutoModelForCausalLM.from_pretrained(resolved, dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()
        peft_m = PeftModel.from_pretrained(base, str(latest_adapter)).eval()
        test_inp = tok("Bottleneck Analysis:", return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            lb = peft_m(**test_inp).logits.float().cpu()
        merged = peft_m.merge_and_unload().eval()
        with torch.no_grad():
            la = merged(**test_inp).logits.float().cpu()
        merge_diff = float((lb - la).abs().max().item())
        merged = merged.to("cpu")
        del base, peft_m, test_inp, lb, la
        gc.collect()
        torch.cuda.empty_cache()
        dest = pathlib.Path(NEM_V5_ROOT) / "checkpoints" / merge_to
        merged.save_pretrained(str(dest))
        tok.save_pretrained(str(dest))
        volume.commit()

    steps = [l.strip() for l in log_text.splitlines() if l.strip().startswith("{'loss':")]
    return {
        "name": name,
        "rows": len(rows),
        "adapter": rel_adapter,
        "merged_to": merge_to or None,
        "merge_parity_max_diff": merge_diff,
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "n_logged_steps": len(steps),
        "last_step": steps[-1] if steps else None,
    }


@app.function(
    image=image,
    gpu="H100",
    memory=131072,
    volumes={MOUNT: volume},
    timeout=90 * 60,
    retries=0,
    single_use_containers=True,
    max_containers=3,
)
def eval_v5_arm(name: str, model_spec: str, seeds: list[int], k_steps: int = 6) -> dict:
    """Evaluate one arm across all 6 v5 real-world tasks (4 train + 2 strictly held-out) with 1-step self-fix."""
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from halo.models.families.nemotron_h import apply_nemotron_h_patches
    from ot_agent.realworld_research_bench_v5 import REALWORLD_PROBLEMS_V5

    _ensure_dirs()
    apply_nemotron_h_patches()
    started = time.monotonic()
    full_path = _resolve_model(model_spec)
    tok = AutoTokenizer.from_pretrained(full_path)
    net = AutoModelForCausalLM.from_pretrained(full_path, dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()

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

    pids = list(REALWORLD_PROBLEMS_V5.keys())
    starter_vers = sandboxed_verify_v5.remote([(pid, REALWORLD_PROBLEMS_V5[pid].starter_code) for pid in pids])
    starter_map = {pid: sv["score"] for pid, sv in zip(pids, starter_vers, strict=True)}

    per_problem = {}
    for pid in pids:
        prob = REALWORLD_PROBLEMS_V5[pid]
        base_sc = starter_map[pid]
        hint = _fn_hint(pid)
        seed_runs = []
        for sd in seeds:
            torch.manual_seed(sd)
            best_sc, raw_best_sc = base_sc, base_sc
            history = [{"valid": True, "score": base_sc, "summary": "Starter baseline", "code": prob.starter_code}]
            iters = []
            for step in range(1, k_steps + 1):
                prompt = _build_v5_prompt(prob, history)
                rep, n_toks = gen_one(prompt, temp=(0.0 if (step == 1 and sd == seeds[0]) else 0.75))
                code = _extract_python_block(rep, hint) or ""
                raw_v = sandboxed_verify_v5.remote([(pid, code)])[0]
                if raw_v["valid"] and raw_v["score"] is not None:
                    if (raw_v["score"] > raw_best_sc) if prob.direction == "higher" else (raw_v["score"] < raw_best_sc):
                        raw_best_sc = raw_v["score"]
                v, repaired, final_code = raw_v, False, code
                if (not raw_v["valid"]) and code:
                    fix_p = (
                        f"{prompt}\n\nYour previous Python code failed with error: `{raw_v.get('error')}`.\n"
                        f"Previous code:\n```python\n{code}\n```\n"
                        "Fix ONLY the bug while preserving your exact algorithmic idea. Return ONE complete ```python ... ``` block."
                    )
                    fix_rep, _ = gen_one(fix_p, temp=0.25)
                    fix_c = _extract_python_block(fix_rep, hint) or ""
                    if fix_c:
                        fix_v = sandboxed_verify_v5.remote([(pid, fix_c)])[0]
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
                    history.append({"valid": False, "score": None, "summary": f"Iter {step} error: {v.get('error')}", "code": history[-1]["code"]})
                iters.append({"step": step, "raw_valid": raw_v["valid"], "repaired": repaired, "valid": v["valid"], "score": v["score"], "best_so_far": best_sc, "improved": improved, "error": v.get("error"), "code_hash": hashlib.sha1(final_code.encode("utf-8", errors="ignore")).hexdigest()[:12] if final_code else ""})
            net_gain = (best_sc - base_sc) if prob.direction == "higher" else (base_sc - best_sc)
            beats_ref = (best_sc > prob.reference_score) if prob.direction == "higher" else (best_sc < prob.reference_score)
            seed_runs.append({"seed": sd, "final_best": best_sc, "net_gain": net_gain, "beats_ref": beats_ref, "valid_rate": sum(1 for x in iters if x["valid"]) / len(iters), "raw_valid_rate": sum(1 for x in iters if x["raw_valid"]) / len(iters), "repair_saves": sum(1 for x in iters if x["repaired"]), "iters": iters})
        per_problem[pid] = {
            "split": prob.split,
            "direction": prob.direction,
            "baseline_score": base_sc,
            "reference_score": prob.reference_score,
            "mean_best": float(np.mean([r["final_best"] for r in seed_runs])),
            "mean_gain": float(np.mean([r["net_gain"] for r in seed_runs])),
            "mean_valid_rate": float(np.mean([r["valid_rate"] for r in seed_runs])),
            "raw_mean_valid_rate": float(np.mean([r["raw_valid_rate"] for r in seed_runs])),
            "beats_ref_rate": float(np.mean([1.0 if r["beats_ref"] else 0.0 for r in seed_runs])),
            "total_repair_saves": int(sum(r["repair_saves"] for r in seed_runs)),
            "seed_runs": seed_runs,
        }
        print(f"  V5_EVAL [{name}] {pid:22s}: mean_best={per_problem[pid]['mean_best']:.4f} (ref={prob.reference_score}, beats_ref={per_problem[pid]['beats_ref_rate']:.0%}, val={per_problem[pid]['raw_mean_valid_rate']:.0%}->{per_problem[pid]['mean_valid_rate']:.0%})", flush=True)

    heldout = [p for p, m in per_problem.items() if m["split"] == "heldout_eval"]
    out = {
        "name": name,
        "model_spec": model_spec,
        "overall_beats_ref": float(np.mean([m["beats_ref_rate"] for m in per_problem.values()])),
        "heldout_beats_ref": float(np.mean([per_problem[p]["beats_ref_rate"] for p in heldout])),
        "overall_valid": float(np.mean([m["mean_valid_rate"] for m in per_problem.values()])),
        "overall_raw_valid": float(np.mean([m["raw_mean_valid_rate"] for m in per_problem.values()])),
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "per_problem": per_problem,
    }
    (pathlib.Path(NEM_V5_ROOT) / "eval" / f"{name}.json").write_text(json.dumps(out, indent=2))
    volume.commit()
    return out


@app.function(
    image=image,
    cpu=2.0,
    memory=8192,
    volumes={MOUNT: volume},
    timeout=5 * 3600,
    retries=2,
)
def orchestrate_v5_grad_ot_remote(start_model: str = "v4:v4-micro-rft-merged") -> dict:
    """End-to-end pooled Grad-OT vs Emb-OT vs No-OT training + 6-task real-world eval (<=3 GPUs)."""
    import numpy as np
    from ot_agent.grad_ot_axis import fit_grad_ot_axis, score_grad_ot
    from ot_agent.math_discovery_bench_v4 import compute_grpo_group_rewards_v4

    runs_dir = pathlib.Path(NEM_V5_ROOT) / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    batches = [
        ("rw2_b0", ["sys_moe_eplb", "sys_cache_eviction"]),
        ("rw2_b1", ["sys_cloudcast", "sci_pde_burgers"]),
    ]

    parts = []
    pending = []
    for tag, pids in batches:
        cache_p = pathlib.Path(NEM_V5_ROOT) / "grpo" / f"raw_{tag}.json"
        if cache_p.is_file():
            print(f"  Reusing cached {cache_p.name} from Volume!", flush=True)
            parts.append(json.loads(cache_p.read_text()))
        else:
            pending.append(collect_v5_raw_batch.spawn(start_model, pids, k_rollouts=8, tag=tag))
    for h in pending:
        parts.append(h.get())

    # Pool ALL 32 rollouts across all 4 tasks to fit global Grad-OT and Emb-OT axes cleanly!
    all_groups = [g for p in parts for g in p["groups"]]
    all_wc = [w for p in parts for w in p["wc_scores"]]
    all_grad_sk = np.asarray([v for p in parts for v in p["grad_sketches"]], dtype=np.float64)
    all_emb_v = np.asarray([v for p in parts for v in p["emb_vecs"]], dtype=np.float64)
    flat_wins = [it["win"] for g in all_groups for it in g["items"]]
    flat_lens = [it["char_len"] for g in all_groups for it in g["items"]]

    grad_ot_diag = {"fitted": False, "n_pos": sum(flat_wins), "n_neg": len(flat_wins) - sum(flat_wins)}
    grad_scores = [0.0] * len(flat_wins)
    try:
        g_axis = fit_grad_ot_axis(all_grad_sk, flat_wins, char_lengths=flat_lens)
        grad_scores = score_grad_ot(all_grad_sk, g_axis)
        grad_ot_diag = {"fitted": True, "w1_grad_distance": g_axis.w1_distance, "grad_cos_separation": g_axis.grad_cos_separation, "n_pos": g_axis.n_pos, "n_neg": g_axis.n_neg, "corr_grad_ot_len": g_axis.corr_ot_len}
    except Exception as exc:  # noqa: BLE001
        grad_ot_diag["error"] = str(exc)[:180]

    emb_ot_diag = {"fitted": False, "n_pos": sum(flat_wins), "n_neg": len(flat_wins) - sum(flat_wins)}
    emb_scores = [0.0] * len(flat_wins)
    try:
        e_axis = fit_grad_ot_axis(all_emb_v, flat_wins, char_lengths=flat_lens)
        emb_scores = score_grad_ot(all_emb_v, e_axis)
        emb_ot_diag = {"fitted": True, "w1_emb_distance": e_axis.w1_distance, "emb_cos_separation": e_axis.grad_cos_separation, "corr_emb_ot_len": e_axis.corr_ot_len}
    except Exception as exc:  # noqa: BLE001
        emb_ot_diag["error"] = str(exc)[:180]

    corr_ge = 0.0
    if np.std(grad_scores) > 1e-9 and np.std(emb_scores) > 1e-9:
        corr_ge = round(float(np.corrcoef(grad_scores, emb_scores)[0, 1]), 4)

    grad_rows, emb_rows, no_rows = [], [], []
    ptr = 0
    for g in all_groups:
        st = g["state"]
        mg, me, mn = [], [], []
        comps = []
        for it in g["items"]:
            wsc = all_wc[ptr]
            gs = grad_scores[ptr] if it["valid"] else 0.0
            es = emb_scores[ptr] if it["valid"] else 0.0
            ptr += 1
            base_e = {"valid": it["valid"], "err_cat": "valid" if it["valid"] else "runtime_err", "score": it["score"], "ast_hash": it["ast_hash"], "wc_score": wsc}
            mg.append({**base_e, "ot_score": gs})
            me.append({**base_e, "ot_score": es})
            mn.append({**base_e, "ot_score": 0.0})
            comps.append([{"role": "assistant", "content": it["reply"]}])
        rw_g, keep = compute_grpo_group_rewards_v4(mg, st["incumbent"], st["ref"], st["direction"], lambda_ot=0.25)
        if not keep:
            continue
        rw_e, _ = compute_grpo_group_rewards_v4(me, st["incumbent"], st["ref"], st["direction"], lambda_ot=0.25)
        rw_n, _ = compute_grpo_group_rewards_v4(mn, st["incumbent"], st["ref"], st["direction"], lambda_ot=0.0)
        p_msg = [{"role": "user", "content": st["prompt"]}]
        grad_rows.append({"prompt": p_msg, "completions": comps, "rewards": rw_g})
        emb_rows.append({"prompt": p_msg, "completions": comps, "rewards": rw_e})
        no_rows.append({"prompt": p_msg, "completions": comps, "rewards": rw_n})

    collect_summary = {
        "start_model": start_model,
        "active_groups": len(grad_rows),
        "grad_ot": grad_ot_diag,
        "emb_ot": emb_ot_diag,
        "corr_grad_vs_emb_ot": corr_ge,
        "task_diags": [d for p in parts for d in p["task_diags"]],
    }
    (runs_dir / "step1_v5_collect.json").write_text(json.dumps(collect_summary, indent=2))
    volume.commit()
    print(f"V5_POOLED_OT_DONE: groups={len(grad_rows)} grad_ot={grad_ot_diag} emb_ot={emb_ot_diag} corr_ge={corr_ge}", flush=True)
    if len(grad_rows) < 2:
        raise RuntimeError(f"Insufficient active groups ({len(grad_rows)}) after 1-step self-fix!")

    dapo_cfg = {"num_train_epochs": 3, "learning_rate": 2.5e-5, "warmup_steps": 2, "kl_beta": 0.015, "best_completion_emphasis": 2.0}
    h_grad = run_halo_train_v5.spawn(start_model, grad_rows, dapo_cfg, "v5-rw-r1-grad-ot-kl015-lr25e6", merge_to="v5-rw-grad-ot-merged")
    h_emb = run_halo_train_v5.spawn(start_model, emb_rows, dapo_cfg, "v5-rw-r1-emb-ot-kl015-lr25e6", merge_to="v5-rw-emb-ot-merged")
    h_no = run_halo_train_v5.spawn(start_model, no_rows, dapo_cfg, "v5-rw-r1-no-ot-kl015-lr25e6", merge_to="v5-rw-no-ot-merged")
    train_res = {"grad_ot": h_grad.get(), "emb_ot": h_emb.get(), "no_ot": h_no.get()}
    (runs_dir / "step2_v5_train.json").write_text(json.dumps(train_res, indent=2))
    volume.commit()

    # Chained End-to-End 6-Task Real-World Eval across base + start + all 3 trained arms (<=3 GPUs)!
    eval_arms = [
        ("nem-untouched", "base"),
        ("v4-micro-rft", start_model),
        ("v5-rw-no-ot", "v5-rw-no-ot-merged"),
        ("v5-rw-emb-ot", "v5-rw-emb-ot-merged"),
        ("v5-rw-grad-ot", "v5-rw-grad-ot-merged"),
    ]
    eval_handles = {nm: eval_v5_arm.spawn(nm, sp, [11, 23], 6) for nm, sp in eval_arms}
    eval_res = {nm: h.get() for nm, h in eval_handles.items()}
    (runs_dir / "step3_v5_realworld_eval.json").write_text(json.dumps(eval_res, indent=2))
    volume.commit()
    print("NEMOTRON V5 END-TO-END GRAD-OT vs EMB-OT vs NO-OT + EVAL COMPLETE!", flush=True)
    return {"step1_v5_collect": collect_summary, "step2_v5_train": train_res, "step3_v5_realworld_eval": eval_res}


@app.local_entrypoint()
def run_v5_grad_ot(start_model: str = "v4:v4-micro-rft-merged", out_dir: str = "runs/ot_agent_nemotron_v5"):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = orchestrate_v5_grad_ot_remote.remote(start_model=start_model)
    for k, payload in res.items():
        (out / f"{k}.json").write_text(json.dumps(payload, indent=2))
    print("V5 GRAD-OT END-TO-END COMPLETE! Saved to", out)
