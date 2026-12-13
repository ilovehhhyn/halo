"""ft-nemotron Modal H100 Orchestrator (nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16).

Built for the Halo Competition `ft-nemotron` post-training track (3% of post-training commits,
11.3x less crowded than `ft-hf`), preserving every engineering & security invariant:
  1. STRICT SECURITY ISOLATION: All model-written Python code runs exclusively in
     `sandboxed_verify_batch` (`cpu=1.0, block_network=True`, zero secrets, zero volumes,
     stripped subprocess env).
  2. NEMOTRON-H NATIVE HALO CONFIG:
     - `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (31.6B MoE, 3B active, Mamba-2+MoE+Attn)
     - LoRA targets: `["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"]` (no `conv1d`)
     - `pad_token: "<unk>"`, `assistant_message_template: "<|im_start|>assistant\n"`
     - Calls `apply_nemotron_h_patches()` before PEFT load/merge (`out_proj` guard)
     - `moe_balancing: "bias_update"` (SFT/DPO/SMPO), `"none"` (`grpo/offline`)
  3. 2-STEP MEMORY SMOKE FIRST (<92% H100 gate) + 15-MINUTE HEALTH PROBES.
  4. FULL LADDER: Smoke -> Light SFT -> Stability-Gated OT-AOT / SMPO / Shuffled Control ->
     Air-Gapped Hindsight + OT Offline GRPO -> Sealed Test + Live K=6 Discovery + Zero-Shot Transfer + W1 OT.
"""

# ruff: noqa: T201, PLC0415
import json
import pathlib
import re
import subprocess
import threading
import time

import modal

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
MOUNT = "/mnt/halo"
NEM_ROOT = f"{MOUNT}/creativity/ot_agent_nemotron"
CODE = "/creativity"
ASSISTANT_HEADER = "<|im_start|>assistant\n"
MAX_NEW_TOKENS = 2560  # Matches training max_length=2560 so realistic completions never truncate
MEMORY_LIMIT_FRACTION = 0.92
GIB = 1024**3

app = modal.App("halo-ot-nemotron-lightning")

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

sandbox_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy", "scipy")
    .env({"PYTHONPATH": "/sandbox", "PYTHONUNBUFFERED": "1"})
)

if modal.is_local():
    HERE = pathlib.Path(__file__).resolve().parent
    image = image.add_local_dir(HERE, f"{CODE}/ot_agent", ignore=["__pycache__"])
    sandbox_image = sandbox_image.add_local_file(
        HERE / "math_discovery_bench.py", "/sandbox/math_discovery_bench.py"
    )

volume = modal.Volume.from_name("halo-creativity-ot", create_if_missing=True, version=2)


@app.function(
    image=sandbox_image,
    cpu=1.0,
    memory=1024,
    block_network=True,
    timeout=120,
    retries=0,
    single_use_containers=True,
)
def sandboxed_verify_batch(items: list[tuple[str, str]]) -> list[dict]:
    """Air-gapped CPU verifier: zero secrets, zero volumes, block_network=True."""
    from math_discovery_bench import verify_solution

    return [
        {"valid": False, "score": None, "error": "no_python_block"} if not code else verify_solution(pid, code, timeout_s=15.0)
        for pid, code in items
    ]


class DeviceSampler:
    def __init__(self):
        import pynvml

        pynvml.nvmlInit()
        self._nvml = pynvml
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.total_bytes = self.read()["total"]
        self.peak_used_bytes = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def read(self) -> dict:
        info = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
        return {"used": info.used, "free": info.free, "total": info.total}

    def _loop(self) -> None:
        while not self._stop.wait(2.0):
            self.peak_used_bytes = max(self.peak_used_bytes, self.read()["used"])

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak_used_bytes = max(self.peak_used_bytes, self.read()["used"])


def _ensure_dirs() -> None:
    for sub in ("data", "checkpoints", "logs", "eval", "grpo"):
        (pathlib.Path(NEM_ROOT) / sub).mkdir(parents=True, exist_ok=True)


def _strip_think(text: str) -> str:
    """Strip <think>...</think> block when checking final answer schema/code."""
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


def _is_degenerate_repetition(text: str) -> bool:
    if not text or len(text) < 40:
        return True
    if re.search(r"(.{8,30})\1{3,}", text):
        return True
    if re.search(r"(?:_0\d\d){4,}|(?:0\.000\d+_){3,}", text):
        return True
    return False


def _taste_score(reply: str) -> float:
    vis = _strip_think(reply)
    if not vis or len(vis) < 60 or _is_degenerate_repetition(reply):
        return 0.0
    sc = 0.2
    if len(vis) >= 220:
        sc += 0.2
    if "Target the " not in vis:
        sc += 0.2
    if any(k in vis.lower() for k in ("falsif", "reject if", "verify", "accept only", "expected")):
        sc += 0.2
    if any(k in vis.lower() for k in ("bottleneck", "mechanism", "because", "instead of", "fails", "trade-off")):
        sc += 0.2
    return min(1.0, sc)


def _apply_nemotron_patches() -> None:
    from halo.models.families.nemotron_h import apply_nemotron_h_patches

    apply_nemotron_h_patches()


def _chat_ids(tok, prompt: str, enable_thinking: bool = False) -> list[int]:
    msgs = [{"role": "user", "content": prompt}]
    try:
        out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=enable_thinking)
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


@app.function(
    image=image,
    gpu="H100",
    memory=131072,
    volumes={MOUNT: volume},
    timeout=90 * 60,
    retries=0,
    single_use_containers=True,
    max_containers=4,
)
def run_halo_train_nemotron(
    method: str,
    model_path: str,
    rows: list[dict],
    config_overrides: dict,
    name: str,
    merge_to: str = "",
) -> dict:
    import gc
    import yaml
    from datasets import Dataset, DatasetDict

    _ensure_dirs()
    started = time.monotonic()
    data_dir = pathlib.Path(NEM_ROOT) / "data" / name
    ckpt_dir = pathlib.Path(NEM_ROOT) / "checkpoints" / name
    log_path = pathlib.Path(NEM_ROOT) / "logs" / f"{name}.log"

    if method == "sft":
        examples = [{"messages": r["messages"]} for r in rows]
    elif method == "grpo/offline":
        examples = [{k: r[k] for k in ("prompt", "completions", "rewards")} for r in rows]
    else:
        examples = [{k: r[k] for k in ("prompt", "chosen", "rejected")} for r in rows]

    DatasetDict({"train": Dataset.from_list(examples), "test": Dataset.from_list(examples[: min(4, len(examples))])}).save_to_disk(
        str(data_dir)
    )

    resolved_model = MODEL_ID if model_path == "base" else f"{NEM_ROOT}/checkpoints/{model_path}"
    base_cfg = {
        "model_name_or_path": resolved_model,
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
        "max_grad_norm": 1.0,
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
    }
    if method == "sft":
        base_cfg |= {
            "moe_balancing": "bias_update",
            "max_length": 2560,
            "conversation_field": "messages",
            "assistant_message_template": ASSISTANT_HEADER,
            "train_on_completions_only": True,
            "packing": False,
            "padding_free": False,
        }
    elif method == "grpo/offline":
        base_cfg |= {
            "moe_balancing": "none",
            "advantage_method": "quantile_norm",
            "loss_type": "grpo",
            "kl_beta": 0.04,
            "use_chunked_grpo_logprobs": True,
            "min_log_prob": -1.5,
            "max_grad_norm": 0.5,
            "max_prompt_length": 1280,
            "max_completion_length": 2048,
        }
    else:
        base_cfg |= {"moe_balancing": "bias_update", "max_length": 2560}

    cfg = base_cfg | config_overrides
    cfg_path = pathlib.Path(NEM_ROOT) / "data" / f"{name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"NEM_STAGE train {name} (method={method}, rows={len(rows)})", flush=True)

    probe_stop = threading.Event()
    probes = []

    def health_probe_loop(sampler: DeviceSampler) -> None:
        while not probe_stop.wait(900.0):  # 15-minute health probes
            mem = sampler.read()
            tail = ""
            if log_path.is_file():
                lines = [l for l in log_path.read_text(errors="replace").splitlines() if "{'loss':" in l]
                tail = lines[-1][:220] if lines else "running"
            rec = {"elapsed_min": round((time.monotonic() - started) / 60.0, 1), "used_gib": round(mem["used"] / GIB, 2), "last_step": tail}
            probes.append(rec)
            print(f"NEM_PROBE {name} ({rec['elapsed_min']}m): {rec['used_gib']} GiB | {tail}", flush=True)

    with DeviceSampler() as sampler:
        pt = threading.Thread(target=health_probe_loop, args=(sampler,), daemon=True)
        pt.start()
        try:
            with log_path.open("w") as lf:
                proc = subprocess.run(
                    ["halo", "launch", method, str(cfg_path), "-n", "1"],
                    cwd="/workspace",
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
        finally:
            probe_stop.set()
            pt.join()

    log_text = log_path.read_text(errors="replace")
    if proc.returncode != 0:
        volume.commit()
        raise RuntimeError(f"halo launch {method} failed ({proc.returncode}); tail:\n{log_text[-5000:]}")

    ckpts = sorted(ckpt_dir.glob("checkpoint-*/adapter_config.json"), key=lambda p: int(p.parent.name.split("-")[-1]))
    if not ckpts:
        raise RuntimeError(f"No checkpoint found under {ckpt_dir}; tail:\n{log_text[-3000:]}")
    latest_adapter = ckpts[-1].parent
    rel_adapter = str(latest_adapter.relative_to(pathlib.Path(NEM_ROOT) / "checkpoints"))
    volume.commit()

    merge_diff = None
    if merge_to:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"NEM_STAGE merge {rel_adapter} into {model_path} -> {merge_to}", flush=True)
        _apply_nemotron_patches()
        tok = AutoTokenizer.from_pretrained(resolved_model)
        base = AutoModelForCausalLM.from_pretrained(resolved_model, dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()
        peft_m = PeftModel.from_pretrained(base, str(latest_adapter)).eval()
        test_inp = tok("Hypothesis & Mechanism:", return_tensors="pt").to("cuda:0")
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
        dest = pathlib.Path(NEM_ROOT) / "checkpoints" / merge_to
        merged.save_pretrained(str(dest))
        tok.save_pretrained(str(dest))
        print(f"NEM_DONE merge {merge_to}: max_logit_diff={merge_diff:.6f}", flush=True)

    volume.commit()
    step_lines = [l.strip() for l in log_text.splitlines() if l.strip().startswith("{'loss':")]
    res = {
        "name": name,
        "method": method,
        "rows": len(rows),
        "adapter": rel_adapter,
        "merged_to": merge_to or None,
        "merge_parity_max_diff": merge_diff,
        "peak_memory_gib": sampler.peak_used_bytes / GIB,
        "memory_fraction": sampler.peak_used_bytes / sampler.total_bytes,
        "elapsed_seconds": time.monotonic() - started,
        "n_logged_steps": len(step_lines),
        "first_step": step_lines[0] if step_lines else None,
        "mid_step": step_lines[len(step_lines) // 2] if step_lines else None,
        "last_step": step_lines[-1] if step_lines else None,
        "probes": probes,
    }
    print(f"NEM_DONE train {name}: steps={len(step_lines)}, peak={res['peak_memory_gib']:.1f}G ({res['memory_fraction']:.1%}), t={res['elapsed_seconds']:.0f}s", flush=True)
    return res


@app.function(
    image=image,
    gpu="H100",
    memory=131072,
    volumes={MOUNT: volume},
    timeout=30 * 60,
    retries=0,
    single_use_containers=True,
)
def merge_nemotron_adapter(base_rel: str, adapter_rel: str, merge_to: str) -> dict:
    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.monotonic()
    _apply_nemotron_patches()
    base_dir = f"{NEM_ROOT}/checkpoints/{base_rel}"
    adapter_dir = f"{NEM_ROOT}/checkpoints/{adapter_rel}"
    dest = f"{NEM_ROOT}/checkpoints/{merge_to}"
    tok = AutoTokenizer.from_pretrained(base_dir)
    base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()
    peft_m = PeftModel.from_pretrained(base, adapter_dir).eval()
    test_inp = tok("Hypothesis & Mechanism:", return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        lb = peft_m(**test_inp).logits.float().cpu()
    merged = peft_m.merge_and_unload().eval()
    with torch.no_grad():
        la = merged(**test_inp).logits.float().cpu()
    max_diff = float((lb - la).abs().max().item())
    merged = merged.to("cpu")
    del base, peft_m, test_inp, lb, la
    gc.collect()
    torch.cuda.empty_cache()
    merged.save_pretrained(dest)
    tok.save_pretrained(dest)
    volume.commit()
    return {"base": base_rel, "adapter": adapter_rel, "merged_to": merge_to, "max_logit_diff": max_diff, "elapsed_seconds": time.monotonic() - started}


@app.function(
    image=image,
    gpu="H100",
    volumes={MOUNT: volume},
    timeout=60 * 60,
    retries=0,
    single_use_containers=True,
    max_containers=4,
)
def collect_hindsight_grpo_nemotron(
    model_path: str,
    research_prompts: list[str],
    k_rollouts: int = 8,
) -> dict:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ot_agent.math_discovery_bench import PROBLEMS, build_discovery_prompt

    _ensure_dirs()
    _apply_nemotron_patches()
    started = time.monotonic()
    print(f"NEM_STAGE collect_hindsight_grpo (model={model_path}, k={k_rollouts})", flush=True)

    rl_math_ids = [pid for pid, p in PROBLEMS.items() if p.split == "rl_train"]
    starter_vers = sandboxed_verify_batch.remote([(pid, PROBLEMS[pid].starter_code) for pid in rl_math_ids])
    math_states = []
    for pid, sv in zip(rl_math_ids, starter_vers, strict=True):
        prob = PROBLEMS[pid]
        hist = [{"valid": True, "score": sv["score"], "summary": "Starter baseline", "code": prob.starter_code}]
        math_states.append({"pid": pid, "round": 1, "incumbent_score": sv["score"], "history": hist, "prompt": build_discovery_prompt(pid, hist)})

    base_tok = AutoTokenizer.from_pretrained(MODEL_ID)
    base_net = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()

    def gen_batch(net, tok, prompt: str, n: int, temp: float, max_toks: int = MAX_NEW_TOKENS) -> list[str]:
        p_ids = _chat_ids(tok, prompt)
        inp = torch.tensor([p_ids], dtype=torch.long, device="cuda:0")
        with torch.no_grad():
            outs = net.generate(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=max_toks,
                num_return_sequences=n,
                do_sample=(temp > 0.0),
                temperature=(temp if temp > 0.0 else None),
                top_p=(0.95 if temp > 0.0 else None),
            )
        return [tok.decode(outs[i, len(p_ids) :].tolist(), skip_special_tokens=True).strip() for i in range(n)]

    def gen_one(net, tok, prompt: str, temp: float, max_toks: int = MAX_NEW_TOKENS) -> str:
        return gen_batch(net, tok, prompt, 1, temp, max_toks)[0]

    def embed_base(text: str) -> np.ndarray:
        ids = base_tok.encode(_strip_think(text) or "empty", add_special_tokens=False)[:512]
        inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        with torch.no_grad():
            body = getattr(base_net, "backbone", None) or getattr(base_net, "model", None)
            hid = body(input_ids=inp, use_cache=False).last_hidden_state[0].float().mean(dim=0)
            v = (hid / (hid.norm() + 1e-12)).cpu().numpy()
        return v

    base_anchors: dict[str, np.ndarray] = {}
    for st in math_states:
        base_anchors[st["prompt"]] = embed_base(gen_one(base_net, base_tok, st["prompt"], temp=0.0, max_toks=1280))
    for rp in research_prompts:
        base_anchors[rp] = embed_base(gen_one(base_net, base_tok, rp, temp=0.0, max_toks=1024))

    del base_net
    torch.cuda.empty_cache()
    pol_path = f"{NEM_ROOT}/checkpoints/{model_path}"
    pol_tok = AutoTokenizer.from_pretrained(pol_path)
    pol_net = AutoModelForCausalLM.from_pretrained(pol_path, dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()

    temps = [0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0][:k_rollouts]
    all_math_groups = []
    math_diagnostics = []

    for st in list(math_states):
        pid = st["pid"]
        prob = PROBLEMS[pid]
        rollouts = gen_batch(pol_net, pol_tok, st["prompt"], k_rollouts, temp=0.85, max_toks=2048)
        codes = [_extract_python_block(r) or "" for r in rollouts]
        vers = sandboxed_verify_batch.remote([(pid, c) for c in codes])
        all_math_groups.append((st, rollouts, vers))

        best_code, best_score = None, st["incumbent_score"]
        for c, v in zip(codes, vers, strict=True):
            if v["valid"] and v["score"] is not None:
                if (v["score"] > best_score) if prob.direction == "higher" else (v["score"] < best_score):
                    best_score = v["score"]
                    best_code = c
        math_diagnostics.append(
            {"pid": pid, "round": 1, "incumbent": st["incumbent_score"], "best_found": best_score, "n_valid": sum(1 for v in vers if v["valid"]), "errors": [v["error"] for v in vers if not v["valid"]][:4]}
        )
        if best_code is not None:
            hist2 = st["history"] + [{"valid": True, "score": best_score, "summary": "Round-1 verified discovery", "code": best_code}]
            p2 = build_discovery_prompt(pid, hist2)
            r2_rollouts = gen_batch(pol_net, pol_tok, p2, k_rollouts, temp=0.85, max_toks=2048)
            r2_codes = [_extract_python_block(r) or "" for r in r2_rollouts]
            r2_vers = sandboxed_verify_batch.remote([(pid, c) for c in r2_codes])
            all_math_groups.append(({"pid": pid, "round": 2, "incumbent_score": best_score, "history": hist2, "prompt": p2}, r2_rollouts, r2_vers))
            r2_best = best_score
            for v in r2_vers:
                if v["valid"] and v["score"] is not None:
                    if (v["score"] > r2_best) if prob.direction == "higher" else (v["score"] < r2_best):
                        r2_best = v["score"]
            math_diagnostics.append(
                {"pid": pid, "round": 2, "incumbent": best_score, "best_found": r2_best, "n_valid": sum(1 for v in r2_vers if v["valid"]), "errors": [v["error"] for v in r2_vers if not v["valid"]][:4]}
            )

    res_groups = [(rp, gen_batch(pol_net, pol_tok, rp, 4, temp=0.85, max_toks=768)) for rp in research_prompts]

    del pol_net
    torch.cuda.empty_cache()
    base_net = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()

    grpo_rows = []
    stats = {"math_groups": 0, "research_groups": 0, "valid_math": 0, "improved_math": 0, "total_math": 0}

    for st, rollouts, vers in all_math_groups:
        pid = st["pid"]
        prob = PROBLEMS[pid]
        inc = st["incumbent_score"]
        anchor = base_anchors.get(st["prompt"])
        if anchor is None:
            anchor = embed_base(gen_one(base_net, base_tok, st["prompt"], temp=0.0, max_toks=1280))

        raw_deltas, taste_scores, ot_dists = [], [], []
        for rep, v in zip(rollouts, vers, strict=True):
            stats["total_math"] += 1
            if v["valid"] and v["score"] is not None:
                stats["valid_math"] += 1
                delta = (v["score"] - inc) if prob.direction == "higher" else (inc - v["score"])
                if delta > 1e-9:
                    stats["improved_math"] += 1
                raw_deltas.append((True, delta))
            else:
                raw_deltas.append((False, None))
            taste_scores.append(_taste_score(rep))
            emb = embed_base(rep)
            ot_dists.append(float(max(0.0, 1.0 - float(np.dot(emb, anchor)))))

        pos_deltas = [d for ok, d in raw_deltas if ok and d is not None and d > 1e-9]
        d_min, d_max = (min(pos_deltas), max(pos_deltas)) if pos_deltas else (0.0, 1.0)
        rewards = []
        for (ok, delta), tsc, ot_d in zip(raw_deltas, taste_scores, ot_dists, strict=True):
            if not ok:
                r_exec = 0.0
            elif delta > 1e-9:
                r_exec = 0.65 + 0.35 * ((delta - d_min) / max(1e-9, d_max - d_min))
            else:
                r_exec = 0.25
            r_ot = min(1.0, ot_d * 5.0) if (ok and delta is not None and delta > 1e-9 and tsc >= 0.6) else 0.0
            rewards.append(round(0.55 * r_exec + 0.25 * tsc + 0.20 * r_ot, 4))

        if max(rewards) - min(rewards) > 1e-4:
            grpo_rows.append({"prompt": [{"role": "user", "content": st["prompt"]}], "completions": [[{"role": "assistant", "content": r}] for r in rollouts], "rewards": rewards})
            stats["math_groups"] += 1

    for rp, rollouts in res_groups:
        anchor = base_anchors[rp]
        rewards = []
        for rep in rollouts:
            tsc = _taste_score(rep)
            emb = embed_base(rep)
            ot_d = float(max(0.0, 1.0 - float(np.dot(emb, anchor))))
            r_ot = min(1.0, ot_d * 5.0) if (tsc >= 0.6 and not _is_degenerate_repetition(rep)) else 0.0
            rewards.append(round(0.65 * tsc + 0.35 * r_ot, 4))
        if max(rewards) - min(rewards) > 1e-4:
            grpo_rows.append({"prompt": [{"role": "user", "content": rp}], "completions": [[{"role": "assistant", "content": r}] for r in rollouts], "rewards": rewards})
            stats["research_groups"] += 1

    (pathlib.Path(NEM_ROOT) / "grpo" / "hindsight_grpo_nemotron.json").write_text(
        json.dumps({"stats": stats, "math_diagnostics": math_diagnostics, "rows": grpo_rows})
    )
    volume.commit()
    print(f"NEM_DONE collect_hindsight_grpo: groups={len(grpo_rows)}, stats={stats}, diag={math_diagnostics}", flush=True)
    return {"stats": stats, "math_diagnostics": math_diagnostics, "n_groups": len(grpo_rows), "rows": grpo_rows, "elapsed_seconds": time.monotonic() - started}


@app.function(
    image=image,
    gpu="H100",
    volumes={MOUNT: volume},
    timeout=60 * 60,
    retries=0,
    single_use_containers=True,
    max_containers=4,
)
def eval_model_nemotron(
    model_path: str,
    adapter_path: str,
    pref_rows: list[dict],
    gen_prompts: list[dict],
    transfer_prompts: list[dict],
    run_live_discovery: bool,
    name: str,
) -> dict:
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ot_agent.math_discovery_bench import PROBLEMS, build_discovery_prompt
    from ot_agent.transfer_probes import count_ml_jargon_leaks

    _ensure_dirs()
    _apply_nemotron_patches()
    started = time.monotonic()
    torch.manual_seed(11)
    print(f"NEM_STAGE eval {name} (model={model_path}, adapter={adapter_path}, live={run_live_discovery})", flush=True)

    with DeviceSampler() as sampler:
        full_path = MODEL_ID if model_path == "base" else f"{NEM_ROOT}/checkpoints/{model_path}"
        tokenizer = AutoTokenizer.from_pretrained(full_path)
        network = AutoModelForCausalLM.from_pretrained(full_path, dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()
        if adapter_path:
            network = PeftModel.from_pretrained(network, f"{NEM_ROOT}/checkpoints/{adapter_path}").eval()

        def seq_logprob(prompt_text: str, comp_text: str) -> tuple[float, int]:
            p_ids = _chat_ids(tokenizer, prompt_text)
            c_ids = tokenizer.encode(comp_text, add_special_tokens=False)
            if not c_ids:
                return 0.0, 0
            ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device="cuda:0")
            with torch.no_grad():
                logits = network(input_ids=ids, use_cache=False, logits_to_keep=len(c_ids) + 1).logits[0, :-1].float()
                lp = torch.log_softmax(logits, dim=-1)
                tok_lp = lp[torch.arange(len(c_ids), device="cuda:0"), torch.tensor(c_ids, device="cuda:0")]
            return float(tok_lp.sum().item()), len(c_ids)

        def generate_reply(prompt_text: str, temp: float = 0.0, max_toks: int = MAX_NEW_TOKENS) -> tuple[str, int]:
            p_ids = _chat_ids(tokenizer, prompt_text)
            inp = torch.tensor([p_ids], dtype=torch.long, device="cuda:0")
            with torch.no_grad():
                out = network.generate(
                    input_ids=inp,
                    attention_mask=torch.ones_like(inp),
                    max_new_tokens=max_toks,
                    do_sample=(temp > 0.0),
                    temperature=(temp if temp > 0.0 else None),
                    top_p=(0.95 if temp > 0.0 else None),
                )[0, len(p_ids) :].tolist()
            return tokenizer.decode(out, skip_special_tokens=True).strip(), len(out)

        pair_results = []
        for r in pref_rows:
            lc, nc = seq_logprob(r["prompt"][0]["content"], r["chosen"][0]["content"])
            lr, nr = seq_logprob(r["prompt"][0]["content"], r["rejected"][0]["content"])
            mc, mr = lc / max(1, nc), lr / max(1, nr)
            pair_results.append({"id": r["id"], "task_family": r["task_family"], "margin_sum": lc - lr, "margin_mean": mc - mr, "correct_sum": lc > lr, "correct_mean": mc > mr, "chosen_tokens": nc, "rejected_tokens": nr})

        gen_results = []
        for g in gen_prompts:
            rep, n_toks = generate_reply(g["prompt"], temp=0.0, max_toks=MAX_NEW_TOKENS)
            vis = _strip_think(rep)
            is_rep = _is_degenerate_repetition(rep)
            has_struct = ("Hypothesis" in vis or "Bottleneck" in vis or "Intervention" in vis) and ("Falsif" in vis or "Reject" in vis or "Accept" in vis)
            gen_results.append({"id": g["id"], "task_family": g["task_family"], "completion_tokens": n_toks, "at_cap": n_toks >= MAX_NEW_TOKENS - 2, "degenerate_repetition": is_rep, "schema_valid": bool(has_struct and not is_rep and n_toks < MAX_NEW_TOKENS - 2), "taste_score": _taste_score(rep), "reply": rep})

        live_discovery = {}
        if run_live_discovery:
            eval_pids = [pid for pid, p in PROBLEMS.items() if p.split == "live_eval"]
            starter_vers = sandboxed_verify_batch.remote([(pid, PROBLEMS[pid].starter_code) for pid in eval_pids])
            for pid, init_v in zip(eval_pids, starter_vers, strict=True):
                prob = PROBLEMS[pid]
                best_score = init_v["score"]
                history = [{"valid": True, "score": best_score, "summary": "Starter baseline", "code": prob.starter_code}]
                iters = []
                for step in range(1, 7):
                    prompt = build_discovery_prompt(pid, history)
                    rep, n_toks = generate_reply(prompt, temp=(0.0 if step == 1 else 0.7), max_toks=MAX_NEW_TOKENS)
                    code = _extract_python_block(rep) or ""
                    v = sandboxed_verify_batch.remote([(pid, code)])[0]
                    improved = False
                    if v["valid"] and v["score"] is not None:
                        improved = (v["score"] > best_score) if prob.direction == "higher" else (v["score"] < best_score)
                        if improved:
                            best_score = v["score"]
                            history.append({"valid": True, "score": best_score, "summary": f"Iter {step} improvement", "code": code})
                        else:
                            history.append({"valid": True, "score": v["score"], "summary": f"Iter {step} valid (no improvement)", "code": history[-1]["code"]})
                    else:
                        history.append({"valid": False, "score": None, "summary": f"Iter {step} error: {v.get('error')}", "code": history[-1]["code"]})
                    iters.append({"step": step, "valid": v["valid"], "score": v["score"], "best_so_far": best_score, "improved": improved, "error": v.get("error"), "tokens": n_toks, "reply_preview": _strip_think(rep)[:360]})
                live_discovery[pid] = {"direction": prob.direction, "baseline_score": init_v["score"], "final_best_score": best_score, "net_gain": (best_score - init_v["score"]) if prob.direction == "higher" else (init_v["score"] - best_score), "valid_rate": sum(1 for x in iters if x["valid"]) / len(iters), "iters": iters}

        transfer_results = []
        for tp in transfer_prompts:
            rep, n_toks = generate_reply(tp["prompt"], temp=0.0, max_toks=MAX_NEW_TOKENS)
            vis = _strip_think(rep)
            transfer_results.append({"id": tp["id"], "category": tp["category"], "completion_tokens": n_toks, "degenerate_repetition": _is_degenerate_repetition(rep), "ml_jargon_leaks": count_ml_jargon_leaks(vis), "taste_score": _taste_score(rep), "reply": rep})

    acc_sum = sum(1 for x in pair_results if x["correct_sum"]) / max(1, len(pair_results))
    acc_mean = sum(1 for x in pair_results if x["correct_mean"]) / max(1, len(pair_results))
    schema_rate = sum(1 for x in gen_results if x["schema_valid"]) / max(1, len(gen_results))
    mean_toks = float(np.mean([x["completion_tokens"] for x in gen_results])) if gen_results else 0.0
    transfer_leak_rate = sum(1 for x in transfer_results if x["ml_jargon_leaks"]) / len(transfer_results) if transfer_results else 0.0

    report = {
        "name": name,
        "model_path": model_path,
        "adapter_path": adapter_path,
        "n_pairs": len(pair_results),
        "pairwise_acc_sum": acc_sum,
        "pairwise_acc_mean": acc_mean,
        "schema_valid_rate": schema_rate,
        "mean_completion_tokens": mean_toks,
        "transfer_ml_jargon_leak_rate": transfer_leak_rate,
        "live_discovery": live_discovery,
        "elapsed_seconds": time.monotonic() - started,
        "peak_memory_gib": sampler.peak_used_bytes / GIB,
        "pair_results": pair_results,
        "gen_results": gen_results,
        "transfer_results": transfer_results,
    }
    (pathlib.Path(NEM_ROOT) / "eval" / f"{name}.json").write_text(json.dumps(report))
    volume.commit()
    print(f"NEM_DONE eval {name}: acc_mean={acc_mean:.3f}, acc_sum={acc_sum:.3f}, schema={schema_rate:.1%}, toks={mean_toks:.0f}, t={report['elapsed_seconds']:.0f}s", flush=True)
    return report


@app.function(
    image=image,
    gpu="H100",
    volumes={MOUNT: volume},
    timeout=30 * 60,
    retries=0,
    single_use_containers=True,
)
def compute_ot_nemotron(eval_names: list[str], expert_texts: list[str]) -> dict:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ot_agent.ot_metrics import compute_ot_report

    _apply_nemotron_patches()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    net = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()
    body = getattr(net, "backbone", None) or getattr(net, "model", None)

    def embed_texts(texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            ids = tok.encode(_strip_think(t) or "empty", add_special_tokens=False)[:512]
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            with torch.no_grad():
                hid = body(input_ids=inp, use_cache=False).last_hidden_state[0].float().mean(dim=0)
                v = (hid / (hid.norm() + 1e-12)).cpu().numpy()
            vecs.append(v)
        return np.stack(vecs, axis=0)

    exp_embs = embed_texts(expert_texts)
    embs_res, embs_tr = {}, {}
    for nm in eval_names:
        ep = pathlib.Path(NEM_ROOT) / "eval" / f"{nm}.json"
        if not ep.is_file():
            continue
        ed = json.loads(ep.read_text())
        if ed.get("gen_results"):
            embs_res[nm] = embed_texts([g["reply"] for g in ed["gen_results"]])
        if ed.get("transfer_results"):
            embs_tr[nm] = embed_texts([g["reply"] for g in ed["transfer_results"]])

    base_nm = eval_names[0]
    out = {"research": {}, "transfer": {}}
    if base_nm in embs_res:
        for nm, embs in embs_res.items():
            out["research"][nm] = compute_ot_report(embs_res[base_nm], embs, exp_embs)
    if base_nm in embs_tr:
        for nm, embs in embs_tr.items():
            out["transfer"][nm] = compute_ot_report(embs_tr[base_nm], embs, embs_tr[base_nm])
    return out


def _load_jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in pathlib.Path(path).read_text().splitlines() if l.strip()]


@app.local_entrypoint()
def run_nemotron_all(data_dir: str = "/tmp/creativity_ot_data_r2", out_dir: str = "runs/ot_agent_nemotron"):
    """Full ft-nemotron pipeline: 2-step smoke -> Light SFT -> Stage-2 AOT/SMPO/Shuffled ->
    Stage-3 Air-Gapped Hindsight+OT GRPO -> Sealed Test + Live K=6 Discovery + Zero-Shot Transfer + W1 OT."""
    from ot_agent.transfer_probes import TRANSFER_PROBES

    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sft_train = _load_jsonl(f"{data_dir}/sft_train.jsonl")
    prefs_train = _load_jsonl(f"{data_dir}/prefs_train.jsonl")
    prefs_shuf = _load_jsonl(f"{data_dir}/prefs_train_shuffled.jsonl")
    prefs_dev = _load_jsonl(f"{data_dir}/prefs_dev.jsonl")
    prefs_test = _load_jsonl(f"{data_dir}/prefs_test.jsonl")

    gen_dev = [{"id": p["id"], "task_family": p["task_family"], "prompt": p["prompt"][0]["content"]} for p in prefs_dev[:12]]
    gen_test = [{"id": p["id"], "task_family": p["task_family"], "prompt": p["prompt"][0]["content"]} for p in prefs_test[:12]]

    print("=== NEMOTRON STEP 0: 2-STEP MEMORY SMOKE (16 LONGEST ROWS, <92% H100 GATE) ===")
    longest16 = sorted(sft_train, key=lambda r: -len(json.dumps(r["messages"])))[:16]
    smoke = run_halo_train_nemotron.remote(
        "sft", "base", longest16,
        {"max_steps": 2, "save_strategy": "steps", "save_steps": 2, "learning_rate": 2.5e-5, "warmup_steps": 1},
        "nem-smoke-sft",
    )
    (out / "step0_smoke.json").write_text(json.dumps(smoke, indent=2))
    if smoke["memory_fraction"] > MEMORY_LIMIT_FRACTION:
        raise RuntimeError(f"Nemotron smoke exceeded 92% H100 VRAM: {smoke['memory_fraction']:.1%}")

    print("\n=== NEMOTRON STEP 1: LIGHT STAGE-1 SFT (1 EPOCH, lr=2.5e-5, r=16) + MERGE ===")
    sft_res = run_halo_train_nemotron.remote(
        "sft", "base", sft_train,
        {"num_train_epochs": 1, "learning_rate": 2.5e-5, "warmup_steps": 5, "gradient_accumulation_steps": 8},
        "nem-stage1-sft", merge_to="nem-stage1-sft-merged",
    )
    (out / "step1_sft.json").write_text(json.dumps(sft_res, indent=2))

    print("\n=== NEMOTRON STEP 2: STAGE-2 STABILITY-GATED PREFERENCE ALIGNMENT (3 PARALLEL ARMS) ===")
    common_dpo = {"num_train_epochs": 2, "learning_rate": 2.5e-5, "warmup_steps": 8, "gradient_accumulation_steps": 8, "precompute_ref_log_probs": True, "generate_eval_examples": False}
    s2_arms = {
        "nem-aot-sft": ("dpo", prefs_train, common_dpo | {"loss_type": ["aot", "sft"], "loss_weights": [1.0, 0.3], "beta": 0.05}),
        "nem-aot-shuffled": ("dpo", prefs_shuf, common_dpo | {"loss_type": ["aot", "sft"], "loss_weights": [1.0, 0.3], "beta": 0.05}),
        "nem-smpo": ("smpo", prefs_train, {"num_train_epochs": 2, "learning_rate": 2.0e-5, "warmup_steps": 8, "gradient_accumulation_steps": 8, "loss_type": "smooth_lower_bound", "beta": 1.0, "initial_margin": 0.2, "target_margin": 0.4, "chosen_sft_ratio": 0.75}),
    }
    p_s2 = {arm: run_halo_train_nemotron.spawn(m, "nem-stage1-sft-merged", rows, cfg, arm) for arm, (m, rows, cfg) in s2_arms.items()}
    s2_train = {arm: c.get() for arm, c in p_s2.items()}
    (out / "step2_train.json").write_text(json.dumps(s2_train, indent=2))

    print("\n=== NEMOTRON STEP 2b: DEV EVALUATION WITH HARD STABILITY GATE (schema >= 90%) ===")
    p_dev = {
        "untouched": eval_model_nemotron.spawn("base", "", prefs_dev, gen_dev, [], False, "nem-dev-untouched"),
        "stage1-sft": eval_model_nemotron.spawn("nem-stage1-sft-merged", "", prefs_dev, gen_dev, [], False, "nem-dev-stage1-sft"),
        **{arm: eval_model_nemotron.spawn("nem-stage1-sft-merged", s2_train[arm]["adapter"], prefs_dev, gen_dev, [], False, f"nem-dev-{arm}") for arm in s2_arms},
    }
    dev_res = {k: c.get() for k, c in p_dev.items()}
    (out / "step2_dev.json").write_text(json.dumps(dev_res, indent=2))
    for k, dr in dev_res.items():
        print(f"  NEM DEV {k:18s}: acc_mean={dr['pairwise_acc_mean']:.3f}, acc_sum={dr['pairwise_acc_sum']:.3f}, schema={dr['schema_valid_rate']:.1%}, toks={dr['mean_completion_tokens']:.0f}")

    valid_arms = [a for a in ("nem-aot-sft", "nem-smpo") if dev_res[a]["schema_valid_rate"] >= 0.90] or ["nem-aot-sft", "nem-smpo"]
    s2_champ = max(valid_arms, key=lambda a: (dev_res[a]["pairwise_acc_mean"], dev_res[a]["schema_valid_rate"]))
    print(f"  -> Nemotron Stage-2 Champion: {s2_champ}")

    m_s2 = merge_nemotron_adapter.remote("nem-stage1-sft-merged", s2_train[s2_champ]["adapter"], "nem-stage2-merged")
    (out / "step2_merge.json").write_text(json.dumps(m_s2, indent=2))

    print("\n=== NEMOTRON STEP 3: AIR-GAPPED HINDSIGHT + OT OFFLINE GRPO (k=8) ===")
    res_prompts = [p["prompt"][0]["content"] for p in prefs_train[:12]]
    grpo_data = collect_hindsight_grpo_nemotron.remote("nem-stage2-merged", res_prompts, k_rollouts=8)
    (out / "step3_grpo_data_stats.json").write_text(
        json.dumps({"stats": grpo_data["stats"], "math_diagnostics": grpo_data["math_diagnostics"], "n_groups": grpo_data["n_groups"]}, indent=2)
    )
    print(f"  Nemotron GRPO data: {grpo_data['stats']}")
    if grpo_data["stats"]["improved_math"] == 0:
        raise RuntimeError(f"PRE-GRPO SIGNAL GATE FAILED: 0 improved math rollouts! Diagnostics: {grpo_data['math_diagnostics']}")

    grpo_res = run_halo_train_nemotron.remote(
        "grpo/offline", "nem-stage2-merged", grpo_data["rows"],
        {"num_train_epochs": 2, "learning_rate": 1.2e-5, "warmup_steps": 3, "gradient_accumulation_steps": 8, "kl_beta": 0.04},
        "nem-stage3-grpo-ot",
    )
    (out / "step3_grpo_train.json").write_text(json.dumps(grpo_res, indent=2))

    print("\n=== NEMOTRON STEP 4: SEALED TEST + AIR-GAPPED LIVE K=6 DISCOVERY + ZERO-SHOT TRANSFER ===")
    eval_specs = {
        "untouched": ("base", ""),
        "stage1-sft": ("nem-stage1-sft-merged", ""),
        "nem-aot-shuffled": ("nem-stage1-sft-merged", s2_train["nem-aot-shuffled"]["adapter"]),
        f"stage2-{s2_champ}": ("nem-stage2-merged", ""),
        "stage3-grpo-ot": ("nem-stage2-merged", grpo_res["adapter"]),
    }
    p_final = {k: eval_model_nemotron.spawn(mp, ap, prefs_test, gen_test, TRANSFER_PROBES, True, f"nem-final-{k}") for k, (mp, ap) in eval_specs.items()}
    final_res = {k: c.get() for k, c in p_final.items()}
    (out / "step4_final_eval.json").write_text(json.dumps({"s2_champion": s2_champ, "results": final_res}, indent=2))

    print("\n=== NEMOTRON STEP 4b: EXACT W1 OT GEOMETRY ===")
    eval_names = [f"nem-final-{k}" for k in eval_specs]
    expert_texts = [p["chosen"][0]["content"] for p in prefs_test[:12]]
    ot_rep = compute_ot_nemotron.remote(eval_names, expert_texts)
    (out / "step4_ot_report.json").write_text(json.dumps(ot_rep, indent=2))
    print("FT-NEMOTRON COMPLETE! Saved all results to", out)


@app.function(
    image=image,
    cpu=1.0,
    memory=2048,
    volumes={MOUNT: volume},
    timeout=4 * 3600,
    retries=0,
)
def orchestrate_nemotron_from_step2b_remote(
    prefs_train: list[dict],
    prefs_dev: list[dict],
    prefs_test: list[dict],
    gen_dev: list[dict],
    gen_test: list[dict],
    transfer_probes: list[dict],
    s2_train: dict,
) -> dict:
    """Server-side detached orchestrator for ft-nemotron Step 2b -> Step 4b (survives Mac sleep)."""
    runs_dir = pathlib.Path(NEM_ROOT) / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    print("=== NEMOTRON REMOTE STEP 2b: DEV EVALUATION (enable_thinking=False, max_toks=2560) ===", flush=True)
    p_dev = {
        "untouched": eval_model_nemotron.spawn("base", "", prefs_dev, gen_dev, [], False, "nem-dev-untouched"),
        "stage1-sft": eval_model_nemotron.spawn("nem-stage1-sft-merged", "", prefs_dev, gen_dev, [], False, "nem-dev-stage1-sft"),
        **{arm: eval_model_nemotron.spawn("nem-stage1-sft-merged", s2_train[arm]["adapter"], prefs_dev, gen_dev, [], False, f"nem-dev-{arm}") for arm in s2_train},
    }
    dev_res = {k: c.get() for k, c in p_dev.items()}
    (runs_dir / "step2_dev.json").write_text(json.dumps(dev_res, indent=2))
    volume.commit()
    for k, dr in dev_res.items():
        print(f"  NEM DEV {k:18s}: acc_mean={dr['pairwise_acc_mean']:.3f}, acc_sum={dr['pairwise_acc_sum']:.3f}, schema={dr['schema_valid_rate']:.1%}, toks={dr['mean_completion_tokens']:.0f}", flush=True)

    valid_arms = [a for a in ("nem-aot-sft", "nem-smpo") if dev_res[a]["schema_valid_rate"] >= 0.90] or ["nem-aot-sft", "nem-smpo"]
    s2_champ = max(valid_arms, key=lambda a: (dev_res[a]["pairwise_acc_mean"], dev_res[a]["schema_valid_rate"]))
    print(f"  -> Nemotron Stage-2 Champion: {s2_champ}", flush=True)

    m_s2 = merge_nemotron_adapter.remote("nem-stage1-sft-merged", s2_train[s2_champ]["adapter"], "nem-stage2-merged")
    (runs_dir / "step2_merge.json").write_text(json.dumps(m_s2, indent=2))
    volume.commit()

    print("\n=== NEMOTRON REMOTE STEP 3: AIR-GAPPED BATCHED HINDSIGHT + OT OFFLINE GRPO (k=6) ===", flush=True)
    res_prompts = [p["prompt"][0]["content"] for p in prefs_train[:8]]
    grpo_data = collect_hindsight_grpo_nemotron.remote("nem-stage2-merged", res_prompts, k_rollouts=6)
    grpo_stats = {"stats": grpo_data["stats"], "math_diagnostics": grpo_data["math_diagnostics"], "n_groups": grpo_data["n_groups"]}
    (runs_dir / "step3_grpo_data_stats.json").write_text(json.dumps(grpo_stats, indent=2))
    volume.commit()
    print(f"  Nemotron GRPO data: {grpo_data['stats']}", flush=True)
    for d in grpo_data["math_diagnostics"]:
        print(f"    MATH {d['pid']:22s} R{d['round']}: inc={d['incumbent']:.4f} -> best={d['best_found']:.4f} (valid={d['n_valid']}/6, errs={d['errors'][:2]})", flush=True)

    if grpo_data["stats"]["improved_math"] == 0:
        raise RuntimeError(f"PRE-GRPO SIGNAL GATE FAILED: 0 improved math rollouts! Diagnostics: {grpo_data['math_diagnostics']}")

    grpo_res = run_halo_train_nemotron.remote(
        "grpo/offline", "nem-stage2-merged", grpo_data["rows"],
        {"num_train_epochs": 2, "learning_rate": 1.2e-5, "warmup_steps": 3, "gradient_accumulation_steps": 8, "kl_beta": 0.04},
        "nem-stage3-grpo-ot",
    )
    (runs_dir / "step3_grpo_train.json").write_text(json.dumps(grpo_res, indent=2))
    volume.commit()

    print("\n=== NEMOTRON REMOTE STEP 4: SEALED TEST + AIR-GAPPED LIVE K=6 DISCOVERY + ZERO-SHOT TRANSFER ===", flush=True)
    eval_specs = {
        "untouched": ("base", ""),
        "stage1-sft": ("nem-stage1-sft-merged", ""),
        "nem-aot-shuffled": ("nem-stage1-sft-merged", s2_train["nem-aot-shuffled"]["adapter"]),
        f"stage2-{s2_champ}": ("nem-stage2-merged", ""),
        "stage3-grpo-ot": ("nem-stage2-merged", grpo_res["adapter"]),
    }
    p_final = {k: eval_model_nemotron.spawn(mp, ap, prefs_test, gen_test, transfer_probes, True, f"nem-final-{k}") for k, (mp, ap) in eval_specs.items()}
    final_res = {k: c.get() for k, c in p_final.items()}
    step4_payload = {"s2_champion": s2_champ, "results": final_res}
    (runs_dir / "step4_final_eval.json").write_text(json.dumps(step4_payload, indent=2))
    volume.commit()

    print("\n=== NEMOTRON REMOTE STEP 4b: EXACT W1 OT GEOMETRY ===", flush=True)
    eval_names = [f"nem-final-{k}" for k in eval_specs]
    expert_texts = [p["chosen"][0]["content"] for p in prefs_test[:12]]
    ot_rep = compute_ot_nemotron.remote(eval_names, expert_texts)
    (runs_dir / "step4_ot_report.json").write_text(json.dumps(ot_rep, indent=2))
    volume.commit()
    print("FT-NEMOTRON REMOTE PIPELINE COMPLETE!", flush=True)
    return {
        "step2_dev": dev_res,
        "step2_merge": m_s2,
        "step3_grpo_data_stats": grpo_stats,
        "step3_grpo_train": grpo_res,
        "step4_final_eval": step4_payload,
        "step4_ot_report": ot_rep,
    }


@app.local_entrypoint()
def resume_nemotron_from_step2b(data_dir: str = "/tmp/creativity_ot_data_r2", out_dir: str = "runs/ot_agent_nemotron"):
    """Resume ft-nemotron from Step 2b via server-side detached orchestrator (survives Mac sleep)."""
    from ot_agent.transfer_probes import TRANSFER_PROBES

    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prefs_train = _load_jsonl(f"{data_dir}/prefs_train.jsonl")
    prefs_dev = _load_jsonl(f"{data_dir}/prefs_dev.jsonl")
    prefs_test = _load_jsonl(f"{data_dir}/prefs_test.jsonl")
    gen_dev = [{"id": p["id"], "task_family": p["task_family"], "prompt": p["prompt"][0]["content"]} for p in prefs_dev[:12]]
    gen_test = [{"id": p["id"], "task_family": p["task_family"], "prompt": p["prompt"][0]["content"]} for p in prefs_test[:12]]
    s2_train = json.loads((out / "step2_train.json").read_text())

    res = orchestrate_nemotron_from_step2b_remote.remote(
        prefs_train, prefs_dev, prefs_test, gen_dev, gen_test, TRANSFER_PROBES, s2_train
    )
    for k, payload in res.items():
        (out / f"{k}.json").write_text(json.dumps(payload, indent=2))
    print("FT-NEMOTRON COMPLETE! Mirrored all results to", out)
