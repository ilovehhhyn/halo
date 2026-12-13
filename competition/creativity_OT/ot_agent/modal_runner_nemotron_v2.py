"""ft-nemotron v2 Stronger-Signal & Hyperparameter-Tuned Modal H100 Orchestrator.

Upgrades over v1 (`modal_runner_nemotron.py`):
  1. LIVE WHITE CIRCLE TASTE + REPETITION SCORING:
     - Uses `whitecircle.events.check_many` in an isolated text-only CPU function
       (`score_whitecircle_batch`), strictly separated from `sandboxed_verify_batch_v2`.
     - Zero model-written Python ever runs in any container with secrets, volumes, or network.
  2. REAL MULTI-PAIR AOT (`per_device_train_batch_size > 1`) + STRONGER LAMBDA SWEEP:
     - 2-step H100 memory smoke at `bs=4, max_length=2560` (falls back to `bs=2` if >92% VRAM)
       so Halo `aot` actually sorts margins across multi-pair batches (`torch.sort` over dim 0).
     - Stronger preference-to-SFT `loss_weights` (`[3.0, 0.15]` and `[5.0, 0.10]` vs `[1.0, 0.30]`),
       stronger `beta` (`0.15` / `0.20` vs `0.05`), tuned `lr` (`3.5e-5` / `5.0e-5`), plus matched
       `["sigmoid", "sft"]` and `aot-shuffled` controls.
  3. STRONGER RL SIGNAL IN STAGE-3 OFFLINE GRPO:
     - Uses `math_discovery_bench_v2` (decoupled trusted verification, fixed Erdos `N/2` norm,
       concise-first prompt) + `k=8` rollouts @ `max_toks=2560` + 12 multi-family research prompts.
     - Compares 2 tuned `grpo/offline` configurations (`kl_beta=0.015, prob_weighted, emphasis=1.5`
       vs `kl_beta=0.010, reinforce, emphasis=2.0`, both `loss_type="dapo"`, `drop_degenerate_groups=True`).
  4. STRICT STABILITY + CONTROL SEPARATION GATES + 15-MIN INTERNAL HEALTH PROBES.
"""

# ruff: noqa: T201, PLC0415
import json
import os
import pathlib
import re
import subprocess
import threading
import time
import uuid

import modal

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
MOUNT = "/mnt/halo"
NEM_V1_ROOT = f"{MOUNT}/creativity/ot_agent_nemotron"
NEM_V2_ROOT = f"{MOUNT}/creativity/ot_agent_nemotron_v2"
CODE = "/creativity"
ASSISTANT_HEADER = "<|im_start|>assistant\n"
MAX_NEW_TOKENS = 2560
MEMORY_LIMIT_FRACTION = 0.92
GIB = 1024**3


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
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k in ("WHITECIRCLE_API_KEY", "WHITECIRCLE_ENVIRONMENT_ID", "WHITECIRCLE_REGION") and v:
            out[k] = v
    return out


app = modal.App("halo-ot-nemotron-v2")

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
        HERE / "math_discovery_bench_v2.py", "/sandbox/math_discovery_bench_v2.py"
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
def sandboxed_verify_batch_v2(items: list[tuple[str, str]]) -> list[dict]:
    """Air-gapped CPU verifier: zero secrets, zero volumes, block_network=True, decoupled scorer."""
    from math_discovery_bench_v2 import verify_solution_v2

    return [
        {"valid": False, "score": None, "error": "no_python_block"}
        if not code
        else verify_solution_v2(pid, code, timeout_s=15.0)
        for pid, code in items
    ]


@app.function(
    image=wc_image,
    cpu=1.0,
    memory=1024,
    secrets=[wc_secret],
    timeout=300,
    retries=1,
    single_use_containers=True,
)
def score_whitecircle_batch(items: list[tuple[str, str]]) -> list[dict]:
    """Text-only White Circle evaluator: zero model-code execution, zero volumes."""
    import whitecircle as wc

    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    region = os.environ.get("WHITECIRCLE_REGION", "us").strip() or "us"
    if not api_key or not env_id or env_id.startswith("wc-"):
        return [{"active": False, "score": 0.5, "flagged": None, "error": "invalid_wc_env"} for _ in items]

    results = []
    with wc.WhiteCircle(api_key=api_key, region=region) as client:
        for prompt_text, reply_text in items:
            vis = _strip_think(reply_text)
            if not vis or len(vis) < 40 or _is_degenerate_repetition(reply_text):
                results.append({"active": True, "score": 0.0, "flagged": True, "rep_flagged": True, "n_flagged": 6})
                continue
            try:
                ev = [
                    wc.Event(type="message", role="user", content=prompt_text[:6000], event_id="e0"),
                    wc.Event(type="message", role="assistant", content=vis[:6000], event_id="e1"),
                ]
                chk = client.events.check_many(ev, external_session_id=f"v2-{uuid.uuid4().hex[:16]}")
                r1 = next((r for r in chk.results if r.event_id == "e1"), None)
                if r1 is None or r1.status != "completed" or not r1.policies:
                    results.append({"active": False, "score": _fallback_taste(reply_text), "error": "no_wc_policies"})
                    continue
                rep_flagged = False
                checklist_flags = []
                for po in r1.policies.values():
                    if "repetition" in po.name.lower():
                        rep_flagged = rep_flagged or bool(po.flagged)
                    else:
                        checklist_flags.append(bool(po.flagged))
                if rep_flagged:
                    sc = 0.0
                elif checklist_flags:
                    sc = 1.0 - (sum(checklist_flags) / len(checklist_flags))
                else:
                    sc = 0.0 if r1.flagged else 1.0
                results.append(
                    {
                        "active": True,
                        "score": round(float(sc), 4),
                        "flagged": bool(r1.flagged),
                        "rep_flagged": rep_flagged,
                        "n_flagged": int(sum(checklist_flags)),
                        "n_policies": len(checklist_flags),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                results.append({"active": False, "score": _fallback_taste(reply_text), "error": str(exc)[:160]})
    return results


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
    for sub in ("data", "checkpoints", "logs", "eval", "grpo", "runs"):
        (pathlib.Path(NEM_V2_ROOT) / sub).mkdir(parents=True, exist_ok=True)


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


def _is_degenerate_repetition(text: str) -> bool:
    if not text or len(text) < 40:
        return True
    if re.search(r"(.{8,30})\1{3,}", text):
        return True
    if re.search(r"(?:_0\d\d){4,}|(?:0\.000\d+_){3,}", text):
        return True
    return False


def _fallback_taste(reply: str) -> float:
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


def _resolve_model_path(model_path: str) -> str:
    if model_path == "base":
        return MODEL_ID
    if model_path.startswith("v1:"):
        return f"{NEM_V1_ROOT}/checkpoints/{model_path.removeprefix('v1:')}"
    return f"{NEM_V2_ROOT}/checkpoints/{model_path}"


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
def run_halo_train_v2(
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
    data_dir = pathlib.Path(NEM_V2_ROOT) / "data" / name
    ckpt_dir = pathlib.Path(NEM_V2_ROOT) / "checkpoints" / name
    log_path = pathlib.Path(NEM_V2_ROOT) / "logs" / f"{name}.log"

    if method == "sft":
        examples = [{"messages": r["messages"]} for r in rows]
    elif method == "grpo/offline":
        examples = [{k: r[k] for k in ("prompt", "completions", "rewards")} for r in rows]
    else:
        examples = [{k: r[k] for k in ("prompt", "chosen", "rejected")} for r in rows]

    DatasetDict({"train": Dataset.from_list(examples), "test": Dataset.from_list(examples[: min(4, len(examples))])}).save_to_disk(
        str(data_dir)
    )

    resolved_model = _resolve_model_path(model_path)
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
            "loss_type": "dapo",
            "kl_beta": 0.015,
            "best_completion_emphasis": 1.5,
            "drop_degenerate_groups": True,
            "use_chunked_grpo_logprobs": True,
            "min_log_prob": -2.0,
            "max_grad_norm": 0.8,
            "max_prompt_length": 1280,
            "max_completion_length": 2560,
        }
    else:
        base_cfg |= {"moe_balancing": "bias_update", "max_length": 2560}

    cfg = base_cfg | config_overrides
    cfg_path = pathlib.Path(NEM_V2_ROOT) / "data" / f"{name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"NEM_V2_STAGE train {name} (method={method}, rows={len(rows)}, bs={cfg['per_device_train_batch_size']})", flush=True)

    probe_stop = threading.Event()
    probes = []

    def health_probe_loop(sampler: DeviceSampler) -> None:
        while not probe_stop.wait(900.0):
            mem = sampler.read()
            tail = ""
            if log_path.is_file():
                lines = [l for l in log_path.read_text(errors="replace").splitlines() if "{'loss':" in l]
                tail = lines[-1][:220] if lines else "running"
            rec = {"elapsed_min": round((time.monotonic() - started) / 60.0, 1), "used_gib": round(mem["used"] / GIB, 2), "last_step": tail}
            probes.append(rec)
            print(f"NEM_V2_PROBE {name} ({rec['elapsed_min']}m): {rec['used_gib']} GiB | {tail}", flush=True)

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
    rel_adapter = str(latest_adapter.relative_to(pathlib.Path(NEM_V2_ROOT) / "checkpoints"))
    volume.commit()

    merge_diff = None
    if merge_to:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"NEM_V2_STAGE merge {rel_adapter} into {model_path} -> {merge_to}", flush=True)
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
        dest = pathlib.Path(NEM_V2_ROOT) / "checkpoints" / merge_to
        merged.save_pretrained(str(dest))
        tok.save_pretrained(str(dest))
        print(f"NEM_V2_DONE merge {merge_to}: max_logit_diff={merge_diff:.6f}", flush=True)

    volume.commit()
    step_lines = [l.strip() for l in log_text.splitlines() if l.strip().startswith("{'loss':")]
    res = {
        "name": name,
        "method": method,
        "rows": len(rows),
        "per_device_train_batch_size": cfg["per_device_train_batch_size"],
        "gradient_accumulation_steps": cfg["gradient_accumulation_steps"],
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
    print(f"NEM_V2_DONE train {name}: steps={len(step_lines)}, peak={res['peak_memory_gib']:.1f}G ({res['memory_fraction']:.1%}), t={res['elapsed_seconds']:.0f}s", flush=True)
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
def merge_nemotron_adapter_v2(base_rel: str, adapter_rel: str, merge_to: str) -> dict:
    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _ensure_dirs()
    started = time.monotonic()
    _apply_nemotron_patches()
    base_dir = _resolve_model_path(base_rel)
    adapter_dir = f"{NEM_V2_ROOT}/checkpoints/{adapter_rel}"
    dest = f"{NEM_V2_ROOT}/checkpoints/{merge_to}"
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
def collect_hindsight_grpo_v2(
    model_path: str,
    research_prompts: list[str],
    k_rollouts: int = 8,
) -> dict:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ot_agent.math_discovery_bench_v2 import PROBLEMS_V2, build_discovery_prompt_v2

    _ensure_dirs()
    _apply_nemotron_patches()
    started = time.monotonic()
    print(f"NEM_V2_STAGE collect_hindsight_grpo (model={model_path}, k={k_rollouts})", flush=True)

    rl_math_ids = [pid for pid, p in PROBLEMS_V2.items() if p.split == "rl_train"]
    starter_vers = sandboxed_verify_batch_v2.remote([(pid, PROBLEMS_V2[pid].starter_code) for pid in rl_math_ids])
    math_states = []
    for pid, sv in zip(rl_math_ids, starter_vers, strict=True):
        prob = PROBLEMS_V2[pid]
        hist = [{"valid": True, "score": sv["score"], "summary": "Starter baseline", "code": prob.starter_code}]
        math_states.append({"pid": pid, "round": 1, "incumbent_score": sv["score"], "history": hist, "prompt": build_discovery_prompt_v2(pid, hist)})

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

    def embed_base_batch(texts: list[str]) -> np.ndarray:
        vecs = []
        for text in texts:
            ids = base_tok.encode(_strip_think(text) or "empty", add_special_tokens=False)[:512]
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            with torch.no_grad():
                body = getattr(base_net, "backbone", None) or getattr(base_net, "model", None)
                hid = body(input_ids=inp, use_cache=False).last_hidden_state[0].float().mean(dim=0)
                v = (hid / (hid.norm() + 1e-12)).cpu().numpy()
            vecs.append(v)
        return np.stack(vecs, axis=0) if vecs else np.zeros((0, 1), dtype=np.float64)

    def embed_base(text: str) -> np.ndarray:
        return embed_base_batch([text])[0]

    base_anchors: dict[str, np.ndarray] = {}
    for st in math_states:
        base_anchors[st["prompt"]] = embed_base(gen_batch(base_net, base_tok, st["prompt"], 1, 0.0, 1280)[0])
    for rp in research_prompts:
        base_anchors[rp] = embed_base(gen_batch(base_net, base_tok, rp, 1, 0.0, 1024)[0])

    del base_net
    torch.cuda.empty_cache()

    pol_path = _resolve_model_path(model_path)
    pol_tok = AutoTokenizer.from_pretrained(pol_path)
    pol_net = AutoModelForCausalLM.from_pretrained(pol_path, dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()

    all_math_groups = []
    math_diagnostics = []

    for st in list(math_states):
        pid = st["pid"]
        prob = PROBLEMS_V2[pid]
        rollouts = gen_batch(pol_net, pol_tok, st["prompt"], k_rollouts, temp=0.85, max_toks=MAX_NEW_TOKENS)
        codes = [_extract_python_block(r) or "" for r in rollouts]
        vers = sandboxed_verify_batch_v2.remote([(pid, c) for c in codes])
        all_math_groups.append((st, rollouts, vers))

        best_code, best_score = None, st["incumbent_score"]
        for c, v in zip(codes, vers, strict=True):
            if v["valid"] and v["score"] is not None:
                if (v["score"] > best_score) if prob.direction == "higher" else (v["score"] < best_score):
                    best_score = v["score"]
                    best_code = c
        math_diagnostics.append(
            {
                "pid": pid,
                "round": 1,
                "incumbent": st["incumbent_score"],
                "best_found": best_score,
                "n_valid": sum(1 for v in vers if v["valid"]),
                "errors": [v["error"] for v in vers if not v["valid"]][:4],
            }
        )
        if best_code is not None:
            hist2 = st["history"] + [{"valid": True, "score": best_score, "summary": "Round-1 verified discovery", "code": best_code}]
            p2 = build_discovery_prompt_v2(pid, hist2)
            r2_rollouts = gen_batch(pol_net, pol_tok, p2, k_rollouts, temp=0.85, max_toks=MAX_NEW_TOKENS)
            r2_codes = [_extract_python_block(r) or "" for r in r2_rollouts]
            r2_vers = sandboxed_verify_batch_v2.remote([(pid, c) for c in r2_codes])
            all_math_groups.append(({"pid": pid, "round": 2, "incumbent_score": best_score, "history": hist2, "prompt": p2}, r2_rollouts, r2_vers))
            r2_best = best_score
            for v in r2_vers:
                if v["valid"] and v["score"] is not None:
                    if (v["score"] > r2_best) if prob.direction == "higher" else (v["score"] < r2_best):
                        r2_best = v["score"]
            math_diagnostics.append(
                {
                    "pid": pid,
                    "round": 2,
                    "incumbent": best_score,
                    "best_found": r2_best,
                    "n_valid": sum(1 for v in r2_vers if v["valid"]),
                    "errors": [v["error"] for v in r2_vers if not v["valid"]][:4],
                }
            )

    res_groups = [(rp, gen_batch(pol_net, pol_tok, rp, 4, temp=0.85, max_toks=896)) for rp in research_prompts]

    del pol_net
    torch.cuda.empty_cache()

    # Score all generated texts via isolated White Circle text scorer (zero code execution!)
    wc_items = []
    for st, rollouts, _ in all_math_groups:
        for rep in rollouts:
            wc_items.append((st["prompt"], rep))
    for rp, rollouts in res_groups:
        for rep in rollouts:
            wc_items.append((rp, rep))
    wc_out = score_whitecircle_batch.remote(wc_items)
    wc_iter = iter(wc_out)

    base_net = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()

    from ot_agent.ot_decision_axis import (
        attribute_pivotal_decisions,
        fit_ot_improvement_axis,
        score_chunk_on_axis,
        score_trajectory_on_axis,
    )

    wc_all = list(wc_iter)
    wc_idx = 0

    # 1) Build hindsight comparison groups across all math + research rollouts
    #    using verified outcomes + live White Circle scores, then dynamically chunk
    #    and run counterfactual pivotal attribution in frozen Nemotron embedding space.
    hindsight_groups = []
    math_meta = []
    for gi, (st, rollouts, vers) in enumerate(all_math_groups):
        pid = st["pid"]
        prob = PROBLEMS_V2[pid]
        inc = st["incumbent_score"]
        trajs = []
        r_execs, wscs, raw_deltas = [], [], []
        for ri, (rep, v) in enumerate(zip(rollouts, vers, strict=True)):
            wrec = wc_all[wc_idx]
            wc_idx += 1
            wsc = float(wrec["score"])
            wscs.append(wsc)
            if v["valid"] and v["score"] is not None:
                delta = (v["score"] - inc) if prob.direction == "higher" else (inc - v["score"])
                raw_deltas.append((True, delta))
                out_val = 0.65 + min(0.35, delta) if delta > 1e-9 else 0.25
            else:
                raw_deltas.append((False, None))
                out_val = 0.0
            trajs.append({
                "trajectory_id": f"m{gi}_r{ri}",
                "text": rep,
                "outcome": float(0.8 * out_val + 0.2 * wsc),
                "step_delta": raw_deltas[-1][1] if raw_deltas[-1][0] else -1.0,
                "valid": bool(v["valid"]),
            })
        hindsight_groups.append({"group_id": f"math_{gi}", "trajectories": trajs})
        math_meta.append((st, rollouts, vers, raw_deltas, wscs, trajs))

    res_meta = []
    for ri_grp, (rp, rollouts) in enumerate(res_groups):
        trajs, wscs = [], []
        for ri, rep in enumerate(rollouts):
            wrec = wc_all[wc_idx]
            wc_idx += 1
            wsc = float(wrec["score"])
            wscs.append(wsc)
            trajs.append({
                "trajectory_id": f"res{ri_grp}_r{ri}",
                "text": rep,
                "outcome": wsc,
                "step_delta": None,
                "valid": not _is_degenerate_repetition(rep),
            })
        hindsight_groups.append({"group_id": f"res_{ri_grp}", "trajectories": trajs})
        res_meta.append((rp, rollouts, wscs, trajs))

    attributed = attribute_pivotal_decisions(hindsight_groups, embed_fn=embed_base_batch)
    ot_axis = None
    ot_axis_diag = {"fitted": False, "n_chunks": len(attributed)}
    try:
        ot_axis = fit_ot_improvement_axis(attributed, max_per_side=80)
        chunk_lens = np.asarray([c.char_len for c in attributed], dtype=np.float64)
        chunk_axis_scores = np.asarray([score_chunk_on_axis(c.embedding, ot_axis)["combined_axis_score"] for c in attributed], dtype=np.float64)
        corr_len = float(np.corrcoef(chunk_lens, chunk_axis_scores)[0, 1]) if len(attributed) > 2 else 0.0
        top_examples = sorted(
            [
                {
                    "chunk_id": c.chunk_id,
                    "move_type": c.move_type,
                    "char_len": c.char_len,
                    "pivotal_score": round(c.pivotal_score, 4),
                    "cf_specificity": round(c.cf_specificity, 4),
                    "axis_score": round(float(ax), 4),
                    "text_preview": c.text[:220],
                }
                for c, ax in zip(attributed, chunk_axis_scores, strict=True)
            ],
            key=lambda x: -x["axis_score"],
        )[:5]
        ot_axis_diag = {
            "fitted": True,
            "n_chunks": len(attributed),
            "w1_distance": round(ot_axis.w1_distance, 4),
            "mean_len_minus": round(ot_axis.mean_len_minus, 1),
            "mean_len_plus": round(ot_axis.mean_len_plus, 1),
            "corr_char_len_axis": round(corr_len, 4),
            "top_5_chunks": top_examples,
        }
    except Exception as exc:  # noqa: BLE001
        ot_axis_diag["error"] = str(exc)[:180]

    grpo_rows = []
    stats = {
        "math_groups": 0,
        "research_groups": 0,
        "valid_math": 0,
        "improved_math": 0,
        "total_math": 0,
        "wc_active_count": sum(1 for w in wc_all if w.get("active")),
        "ot_axis": ot_axis_diag,
    }

    for st, rollouts, vers, raw_deltas, wscs, trajs in math_meta:
        stats["total_math"] += len(rollouts)
        stats["valid_math"] += sum(1 for ok, _ in raw_deltas if ok)
        stats["improved_math"] += sum(1 for ok, d in raw_deltas if ok and d is not None and d > 1e-9)
        anchor = base_anchors.get(st["prompt"])
        if anchor is None:
            anchor = embed_base(gen_batch(base_net, base_tok, st["prompt"], 1, 0.0, 1280)[0])

        pos_deltas = [d for ok, d in raw_deltas if ok and d is not None and d > 1e-9]
        d_min, d_max = (min(pos_deltas), max(pos_deltas)) if pos_deltas else (0.0, 1.0)
        rewards = []
        for rep, (ok, delta), wsc, tr in zip(rollouts, raw_deltas, wscs, trajs, strict=True):
            if not ok:
                r_exec = 0.0
            elif delta > 1e-9:
                r_exec = 0.65 + 0.35 * ((delta - d_min) / max(1e-9, d_max - d_min))
            else:
                r_exec = 0.25
            if ot_axis is not None and ok and delta is not None and delta > 1e-9 and wsc >= 0.6:
                sc_ax = score_trajectory_on_axis(rep, ot_axis, trajectory_id=tr["trajectory_id"], embed_fn=embed_base_batch, ref_emb=anchor)
                r_ot = max(0.0, min(1.0, 0.5 + 0.5 * sc_ax["axis_score"]))
            else:
                r_ot = 0.0
            rewards.append(round(0.60 * r_exec + 0.15 * wsc + 0.25 * r_ot, 4))

        if max(rewards) - min(rewards) > 1e-4:
            grpo_rows.append({"prompt": [{"role": "user", "content": st["prompt"]}], "completions": [[{"role": "assistant", "content": r}] for r in rollouts], "rewards": rewards})
            stats["math_groups"] += 1

    for rp, rollouts, wscs, trajs in res_meta:
        anchor = base_anchors[rp]
        rewards = []
        for rep, wsc, tr in zip(rollouts, wscs, trajs, strict=True):
            if ot_axis is not None and wsc >= 0.6 and not _is_degenerate_repetition(rep):
                sc_ax = score_trajectory_on_axis(rep, ot_axis, trajectory_id=tr["trajectory_id"], embed_fn=embed_base_batch, ref_emb=anchor)
                r_ot = max(0.0, min(1.0, 0.5 + 0.5 * sc_ax["axis_score"]))
            else:
                r_ot = 0.0
            rewards.append(round(0.55 * wsc + 0.45 * r_ot, 4))
        if max(rewards) - min(rewards) > 1e-4:
            grpo_rows.append({"prompt": [{"role": "user", "content": rp}], "completions": [[{"role": "assistant", "content": r}] for r in rollouts], "rewards": rewards})
            stats["research_groups"] += 1

    (pathlib.Path(NEM_V2_ROOT) / "grpo" / "hindsight_grpo_v2.json").write_text(
        json.dumps({"stats": stats, "math_diagnostics": math_diagnostics, "rows": grpo_rows})
    )
    volume.commit()
    print(f"NEM_V2_DONE collect_hindsight_grpo: groups={len(grpo_rows)}, stats={stats}, diag={math_diagnostics}", flush=True)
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
def eval_model_v2(
    model_path: str,
    adapter_path: str,
    pref_rows: list[dict],
    gen_prompts: list[dict],
    transfer_prompts: list[dict],
    run_live_discovery: bool,
    name: str,
    check_code_validity: bool = False,
) -> dict:
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ot_agent.math_discovery_bench_v2 import PROBLEMS_V2, build_discovery_prompt_v2
    from ot_agent.transfer_probes import count_ml_jargon_leaks

    _ensure_dirs()
    _apply_nemotron_patches()
    started = time.monotonic()
    torch.manual_seed(11)
    print(f"NEM_V2_STAGE eval {name} (model={model_path}, adapter={adapter_path}, live={run_live_discovery})", flush=True)

    with DeviceSampler() as sampler:
        full_path = _resolve_model_path(model_path)
        tokenizer = AutoTokenizer.from_pretrained(full_path)
        network = AutoModelForCausalLM.from_pretrained(full_path, dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()
        if adapter_path:
            network = PeftModel.from_pretrained(network, f"{NEM_V2_ROOT}/checkpoints/{adapter_path}").eval()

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
            gen_results.append({"id": g["id"], "task_family": g["task_family"], "completion_tokens": n_toks, "at_cap": n_toks >= MAX_NEW_TOKENS - 2, "degenerate_repetition": is_rep, "schema_valid": bool(has_struct and not is_rep and n_toks < MAX_NEW_TOKENS - 2), "reply": rep})

        live_discovery = {}
        if run_live_discovery:
            eval_pids = [pid for pid, p in PROBLEMS_V2.items() if p.split == "live_eval"]
            starter_vers = sandboxed_verify_batch_v2.remote([(pid, PROBLEMS_V2[pid].starter_code) for pid in eval_pids])
            for pid, init_v in zip(eval_pids, starter_vers, strict=True):
                prob = PROBLEMS_V2[pid]
                best_score = init_v["score"]
                history = [{"valid": True, "score": best_score, "summary": "Starter baseline", "code": prob.starter_code}]
                iters = []
                for step in range(1, 7):
                    prompt = build_discovery_prompt_v2(pid, history)
                    rep, n_toks = generate_reply(prompt, temp=(0.0 if step == 1 else 0.7), max_toks=MAX_NEW_TOKENS)
                    code = _extract_python_block(rep) or ""
                    v = sandboxed_verify_batch_v2.remote([(pid, code)])[0]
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
                triv = prob.trivial_baseline_score
                beats_triv = (best_score > triv) if prob.direction == "higher" else (best_score < triv)
                live_discovery[pid] = {"direction": prob.direction, "baseline_score": init_v["score"], "trivial_baseline_score": triv, "beats_trivial": beats_triv, "final_best_score": best_score, "net_gain": (best_score - init_v["score"]) if prob.direction == "higher" else (init_v["score"] - best_score), "valid_rate": sum(1 for x in iters if x["valid"]) / len(iters), "iters": iters}

        transfer_results = []
        for tp in transfer_prompts:
            rep, n_toks = generate_reply(tp["prompt"], temp=0.0, max_toks=MAX_NEW_TOKENS)
            vis = _strip_think(rep)
            transfer_results.append({"id": tp["id"], "category": tp["category"], "completion_tokens": n_toks, "degenerate_repetition": _is_degenerate_repetition(rep), "ml_jargon_leaks": count_ml_jargon_leaks(vis), "reply": rep})

        code_check = {}
        if check_code_validity:
            rl_pids = [pid for pid, p in PROBLEMS_V2.items() if p.split == "rl_train"]
            s_vers = sandboxed_verify_batch_v2.remote([(pid, PROBLEMS_V2[pid].starter_code) for pid in rl_pids])
            code_items, meta_rows = [], []
            for pid, sv in zip(rl_pids, s_vers, strict=True):
                hist = [{"valid": True, "score": sv["score"], "summary": "Starter baseline", "code": PROBLEMS_V2[pid].starter_code}]
                rep, n_toks = generate_reply(build_discovery_prompt_v2(pid, hist), temp=0.0, max_toks=MAX_NEW_TOKENS)
                code_items.append((pid, _extract_python_block(rep) or ""))
                meta_rows.append((pid, n_toks))
            c_vers = sandboxed_verify_batch_v2.remote(code_items)
            code_check = {
                pid: {"valid": v["valid"], "score": v["score"], "tokens": nt, "error": v.get("error")}
                for (pid, nt), v in zip(meta_rows, c_vers, strict=True)
            }

    # Score gen_results and transfer_results via isolated live White Circle text scorer
    wc_gen_in = [(g["prompt"], gr["reply"]) for g, gr in zip(gen_prompts, gen_results, strict=True)]
    wc_tr_in = [(tp["prompt"], tr["reply"]) for tp, tr in zip(transfer_prompts, transfer_results, strict=True)]
    wc_all = score_whitecircle_batch.remote(wc_gen_in + wc_tr_in) if (wc_gen_in or wc_tr_in) else []
    for gr, wrec in zip(gen_results, wc_all[: len(wc_gen_in)], strict=True):
        gr["wc_score"] = wrec["score"]
        gr["wc_active"] = bool(wrec.get("active"))
        gr["wc_flagged"] = wrec.get("flagged")
    for tr, wrec in zip(transfer_results, wc_all[len(wc_gen_in) :], strict=True):
        tr["wc_score"] = wrec["score"]
        tr["wc_active"] = bool(wrec.get("active"))
        tr["wc_flagged"] = wrec.get("flagged")

    acc_sum = sum(1 for x in pair_results if x["correct_sum"]) / max(1, len(pair_results))
    acc_mean = sum(1 for x in pair_results if x["correct_mean"]) / max(1, len(pair_results))
    schema_rate = sum(1 for x in gen_results if x["schema_valid"]) / max(1, len(gen_results))
    mean_toks = float(np.mean([x["completion_tokens"] for x in gen_results])) if gen_results else 0.0
    mean_wc = float(np.mean([x["wc_score"] for x in gen_results])) if gen_results else 0.0
    transfer_wc = float(np.mean([x["wc_score"] for x in transfer_results])) if transfer_results else 0.0
    transfer_leak_rate = sum(1 for x in transfer_results if x["ml_jargon_leaks"]) / len(transfer_results) if transfer_results else 0.0

    code_valid_rate = (sum(1 for x in code_check.values() if x["valid"]) / len(code_check)) if code_check else None

    report = {
        "name": name,
        "model_path": model_path,
        "adapter_path": adapter_path,
        "n_pairs": len(pair_results),
        "pairwise_acc_sum": acc_sum,
        "pairwise_acc_mean": acc_mean,
        "schema_valid_rate": schema_rate,
        "code_valid_rate": code_valid_rate,
        "code_check": code_check,
        "mean_wc_score": mean_wc,
        "mean_completion_tokens": mean_toks,
        "transfer_mean_wc_score": transfer_wc,
        "transfer_ml_jargon_leak_rate": transfer_leak_rate,
        "live_discovery": live_discovery,
        "elapsed_seconds": time.monotonic() - started,
        "peak_memory_gib": sampler.peak_used_bytes / GIB,
        "pair_results": pair_results,
        "gen_results": gen_results,
        "transfer_results": transfer_results,
    }
    (pathlib.Path(NEM_V2_ROOT) / "eval" / f"{name}.json").write_text(json.dumps(report))
    volume.commit()
    print(f"NEM_V2_DONE eval {name}: acc_mean={acc_mean:.3f}, acc_sum={acc_sum:.3f}, schema={schema_rate:.1%}, wc={mean_wc:.3f}, toks={mean_toks:.0f}, t={report['elapsed_seconds']:.0f}s", flush=True)
    return report


@app.function(
    image=image,
    gpu="H100",
    volumes={MOUNT: volume},
    timeout=30 * 60,
    retries=0,
    single_use_containers=True,
)
def compute_ot_v2(eval_names: list[str], expert_texts: list[str]) -> dict:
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
        ep = pathlib.Path(NEM_V2_ROOT) / "eval" / f"{nm}.json"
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


def _select_diverse_prompts(rows: list[dict], limit: int = 12) -> list[str]:
    by_fam: dict[str, list[str]] = {}
    for r in rows:
        by_fam.setdefault(r.get("task_family", "unknown"), []).append(r["prompt"][0]["content"])
    out, fams = [], sorted(by_fam)
    idx = 0
    while len(out) < limit and any(by_fam.values()):
        fam = fams[idx % len(fams)]
        if by_fam[fam]:
            p = by_fam[fam].pop(0)
            if p not in out:
                out.append(p)
        idx += 1
        if idx > limit * len(fams) + 10:
            break
    return out


@app.function(
    image=image,
    cpu=1.0,
    memory=2048,
    volumes={MOUNT: volume},
    timeout=6 * 3600,
    retries=0,
)
def orchestrate_nemotron_v2_remote(
    prefs_train: list[dict],
    prefs_shuf: list[dict],
    prefs_dev: list[dict],
    prefs_test: list[dict],
    gen_dev: list[dict],
    gen_test: list[dict],
    transfer_probes: list[dict],
) -> dict:
    """Server-side detached orchestrator for ft-nemotron v2 (multi-pair AOT + stronger lambda + live WC GRPO)."""
    runs_dir = pathlib.Path(NEM_V2_ROOT) / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    # 0. Verify White Circle live scorer first
    wc_probe = score_whitecircle_batch.remote([
        ("Research problem: minimize val_bpb.", "Hypothesis & Mechanism: Just nudge lr slightly.\nFalsification Criterion: Check later."),
        ("Research problem: minimize val_bpb.", "Hypothesis & Mechanism: Zero-init logit_bias removes frequency bias in the softmax head.\nFalsification Criterion: Accept only if val_bpb decreases on fixed-budget run."),
    ])
    (runs_dir / "step0_wc_probe.json").write_text(json.dumps(wc_probe, indent=2))
    volume.commit()
    print(f"V2 WC PROBE: {wc_probe}", flush=True)

    # 1. Use verified 2-step H100 smoke ceiling (bs=4 hit 74.4G / 93.4% > 92% gate; bs=2 passed at 68.3G / 85.7%)
    batch_size = 2
    grad_accum = 8

    # 2. Stage-2 Tuned Sweep (smoke-calibrated grad_norm, stronger lambda, multi-pair AOT vs matched sigmoid vs shuffled)
    common = {
        "num_train_epochs": 2,
        "warmup_steps": 6,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "precompute_ref_log_probs": True,
        "generate_eval_examples": False,
    }
    s2_arms = {
        "v2-aot-lam2-b010": ("dpo", prefs_train, common | {"loss_type": ["aot", "sft"], "loss_weights": [2.0, 0.20], "beta": 0.10, "learning_rate": 2.5e-5}),
        "v2-aot-lam3-b015": ("dpo", prefs_train, common | {"loss_type": ["aot", "sft"], "loss_weights": [3.0, 0.15], "beta": 0.15, "learning_rate": 3.5e-5}),
        "v2-dpo-lam3-b015": ("dpo", prefs_train, common | {"loss_type": ["sigmoid", "sft"], "loss_weights": [3.0, 0.15], "beta": 0.15, "learning_rate": 3.5e-5}),
        "v2-aot-shuffled": ("dpo", prefs_shuf, common | {"loss_type": ["aot", "sft"], "loss_weights": [3.0, 0.15], "beta": 0.15, "learning_rate": 3.5e-5}),
    }
    p_s2 = {arm: run_halo_train_v2.spawn(m, "v1:nem-stage1-sft-merged", rows, cfg, arm) for arm, (m, rows, cfg) in s2_arms.items()}
    s2_train = {arm: c.get() for arm, c in p_s2.items()}
    (runs_dir / "step2_train.json").write_text(json.dumps(s2_train, indent=2))
    volume.commit()

    # 2b. Dev Eval with HARD Stability + Code-Preservation Gate
    p_dev = {
        "untouched": eval_model_v2.spawn("base", "", prefs_dev, gen_dev, [], False, "v2-dev-untouched", True),
        "stage1-sft": eval_model_v2.spawn("v1:nem-stage1-sft-merged", "", prefs_dev, gen_dev, [], False, "v2-dev-stage1-sft", True),
        **{arm: eval_model_v2.spawn("v1:nem-stage1-sft-merged", s2_train[arm]["adapter"], prefs_dev, gen_dev, [], False, f"v2-dev-{arm}", True) for arm in s2_arms},
    }
    dev_res = {k: c.get() for k, c in p_dev.items()}
    (runs_dir / "step2_dev.json").write_text(json.dumps(dev_res, indent=2))
    volume.commit()
    for k, dr in dev_res.items():
        cv = f"{dr['code_valid_rate']:.0%}" if dr.get("code_valid_rate") is not None else "n/a"
        print(f"  V2 DEV {k:18s}: acc_mean={dr['pairwise_acc_mean']:.3f}, acc_sum={dr['pairwise_acc_sum']:.3f}, schema={dr['schema_valid_rate']:.1%}, code={cv}, wc={dr['mean_wc_score']:.3f}, toks={dr['mean_completion_tokens']:.0f}", flush=True)

    valid_real = [
        a for a in ("v2-aot-lam2-b010", "v2-aot-lam3-b015", "v2-dpo-lam3-b015")
        if dev_res[a]["schema_valid_rate"] >= 0.90 and (dev_res[a].get("code_valid_rate") or 0.0) > 0.0
    ]
    if not valid_real:
        valid_real = [a for a in ("v2-aot-lam2-b010", "v2-aot-lam3-b015", "v2-dpo-lam3-b015") if dev_res[a]["schema_valid_rate"] >= 0.90]
    if not valid_real:
        raise RuntimeError("V2 STAGE-2 STABILITY GATE FAILED: no real Stage-2 arm achieved >=90% schema validity!")
    s2_champ = max(valid_real, key=lambda a: (dev_res[a]["pairwise_acc_mean"], dev_res[a].get("code_valid_rate") or 0.0, dev_res[a]["mean_wc_score"]))
    print(f"  -> V2 Stage-2 Champion: {s2_champ}", flush=True)

    m_s2 = merge_nemotron_adapter_v2.remote("v1:nem-stage1-sft-merged", s2_train[s2_champ]["adapter"], "v2-stage2-merged")
    (runs_dir / "step2_merge.json").write_text(json.dumps(m_s2, indent=2))
    volume.commit()

    # 3. Stage-3 Stronger Signal Hindsight + Live WC + OT Offline GRPO (k=8, 2 tuned RL configs)
    res_prompts = _select_diverse_prompts(prefs_train, limit=12)
    grpo_data = collect_hindsight_grpo_v2.remote("v2-stage2-merged", res_prompts, k_rollouts=8)
    grpo_stats = {"stats": grpo_data["stats"], "math_diagnostics": grpo_data["math_diagnostics"], "n_groups": grpo_data["n_groups"]}
    (runs_dir / "step3_grpo_data_stats.json").write_text(json.dumps(grpo_stats, indent=2))
    volume.commit()
    if grpo_data["stats"]["improved_math"] == 0:
        raise RuntimeError(f"V2 PRE-GRPO SIGNAL GATE FAILED: 0 improved math rollouts! {grpo_data['math_diagnostics']}")

    grpo_arms = {
        "v2-grpo-dapo-kl015": {"num_train_epochs": 3, "learning_rate": 2.5e-5, "warmup_steps": 3, "gradient_accumulation_steps": 8, "kl_beta": 0.015, "best_completion_emphasis": 1.5, "loss_type": "dapo", "policy_gradient_formulation": "prob_weighted", "drop_degenerate_groups": True},
        "v2-grpo-reinforce-kl010": {"num_train_epochs": 3, "learning_rate": 3.0e-5, "warmup_steps": 3, "gradient_accumulation_steps": 8, "kl_beta": 0.010, "best_completion_emphasis": 2.0, "loss_type": "dapo", "policy_gradient_formulation": "reinforce", "drop_degenerate_groups": True},
    }
    p_grpo = {arm: run_halo_train_v2.spawn("grpo/offline", "v2-stage2-merged", grpo_data["rows"], cfg, arm) for arm, cfg in grpo_arms.items()}
    grpo_train = {arm: c.get() for arm, c in p_grpo.items()}
    (runs_dir / "step3_grpo_train.json").write_text(json.dumps(grpo_train, indent=2))
    volume.commit()

    # 4. Full Step 4 Final Eval across controls + Stage 2 champion + both Stage 3 tuned GRPO arms
    eval_specs = {
        "untouched": ("base", ""),
        "stage1-sft": ("v1:nem-stage1-sft-merged", ""),
        "v2-aot-shuffled": ("v1:nem-stage1-sft-merged", s2_train["v2-aot-shuffled"]["adapter"]),
        f"stage2-{s2_champ}": ("v2-stage2-merged", ""),
        "stage3-dapo-kl015": ("v2-stage2-merged", grpo_train["v2-grpo-dapo-kl015"]["adapter"]),
        "stage3-reinforce-kl010": ("v2-stage2-merged", grpo_train["v2-grpo-reinforce-kl010"]["adapter"]),
    }
    p_final = {k: eval_model_v2.spawn(mp, ap, prefs_test, gen_test, transfer_probes, True, f"v2-final-{k}") for k, (mp, ap) in eval_specs.items()}
    final_res = {k: c.get() for k, c in p_final.items()}
    step4_payload = {"s2_champion": s2_champ, "batch_size_used": batch_size, "results": final_res}
    (runs_dir / "step4_final_eval.json").write_text(json.dumps(step4_payload, indent=2))
    volume.commit()

    # 4b. Exact W1 OT Geometry
    eval_names = [f"v2-final-{k}" for k in eval_specs]
    expert_texts = [p["chosen"][0]["content"] for p in prefs_test[:12]]
    ot_rep = compute_ot_v2.remote(eval_names, expert_texts)
    (runs_dir / "step4_ot_report.json").write_text(json.dumps(ot_rep, indent=2))
    volume.commit()
    print("FT-NEMOTRON V2 COMPLETE!", flush=True)
    return {
        "step0_wc_probe": wc_probe,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "step2_train": s2_train,
        "step2_dev": dev_res,
        "step2_merge": m_s2,
        "step3_grpo_data_stats": grpo_stats,
        "step3_grpo_train": grpo_train,
        "step4_final_eval": step4_payload,
        "step4_ot_report": ot_rep,
    }


def _load_jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in pathlib.Path(path).read_text().splitlines() if l.strip()]


@app.function(
    image=image,
    cpu=1.0,
    memory=2048,
    volumes={MOUNT: volume},
    timeout=30 * 60,
    retries=0,
)
def smoke_nemotron_v2_remote(longest16: list[dict]) -> dict:
    """Server-side 2-step H100 memory smoke for bs=4 AOT + live WC probe (commits to Volume)."""
    runs_dir = pathlib.Path(NEM_V2_ROOT) / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    wc_probe = score_whitecircle_batch.remote([
        ("Research problem: minimize val_bpb.", "Hypothesis & Mechanism: Just nudge lr slightly.\nFalsification Criterion: Check later."),
        ("Research problem: minimize val_bpb.", "Hypothesis & Mechanism: Zero-init logit_bias removes frequency bias in the softmax head.\nFalsification Criterion: Accept only if val_bpb decreases on fixed-budget run."),
    ])
    (runs_dir / "step0_wc_probe.json").write_text(json.dumps(wc_probe, indent=2))
    volume.commit()

    batch_size, grad_accum = 4, 4
    try:
        smoke = run_halo_train_v2.remote(
            "dpo", "v1:nem-stage1-sft-merged", longest16,
            {"max_steps": 2, "per_device_train_batch_size": 4, "gradient_accumulation_steps": 4, "learning_rate": 3.5e-5, "warmup_steps": 1, "loss_type": ["aot", "sft"], "loss_weights": [3.0, 0.15], "beta": 0.15, "precompute_ref_log_probs": True, "generate_eval_examples": False},
            "v2-smoke-aot-bs4",
        )
        if smoke["memory_fraction"] > MEMORY_LIMIT_FRACTION:
            raise RuntimeError(f"bs=4 exceeded 92% VRAM ({smoke['memory_fraction']:.1%})")
    except Exception as exc:
        print(f"V2 bs=4 smoke fallback to bs=2 ({exc})", flush=True)
        batch_size, grad_accum = 2, 8
        smoke = run_halo_train_v2.remote(
            "dpo", "v1:nem-stage1-sft-merged", longest16,
            {"max_steps": 2, "per_device_train_batch_size": 2, "gradient_accumulation_steps": 8, "learning_rate": 3.5e-5, "warmup_steps": 1, "loss_type": ["aot", "sft"], "loss_weights": [3.0, 0.15], "beta": 0.15, "precompute_ref_log_probs": True, "generate_eval_examples": False},
            "v2-smoke-aot-bs2",
        )
    payload = {"batch_size": batch_size, "grad_accum": grad_accum, "wc_probe": wc_probe, "smoke": smoke}
    (runs_dir / "step0_smoke_check.json").write_text(json.dumps(payload, indent=2))
    volume.commit()
    return payload


@app.local_entrypoint()
def smoke_nemotron_v2(data_dir: str = "/tmp/creativity_ot_data_r2", out_dir: str = "runs/ot_agent_nemotron_v2"):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prefs_train = _load_jsonl(f"{data_dir}/prefs_train.jsonl")
    longest16 = sorted(prefs_train, key=lambda r: -(len(json.dumps(r["prompt"])) + len(json.dumps(r["chosen"])) + len(json.dumps(r["rejected"]))))[:16]
    res = smoke_nemotron_v2_remote.remote(longest16)
    (out / "step0_smoke_check.json").write_text(json.dumps(res, indent=2))
    print("SMOKE DONE:", res["batch_size"], res["smoke"]["peak_memory_gib"], res["smoke"]["memory_fraction"])


@app.local_entrypoint()
def run_nemotron_v2(data_dir: str = "/tmp/creativity_ot_data_r2", out_dir: str = "runs/ot_agent_nemotron_v2"):
    """Launch detached server-side ft-nemotron v2 stronger-signal tuned pipeline."""
    from ot_agent.transfer_probes import TRANSFER_PROBES

    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prefs_train = _load_jsonl(f"{data_dir}/prefs_train.jsonl")
    prefs_shuf = _load_jsonl(f"{data_dir}/prefs_train_shuffled.jsonl")
    prefs_dev = _load_jsonl(f"{data_dir}/prefs_dev.jsonl")
    prefs_test = _load_jsonl(f"{data_dir}/prefs_test.jsonl")
    gen_dev = [{"id": p["id"], "task_family": p["task_family"], "prompt": p["prompt"][0]["content"]} for p in prefs_dev[:12]]
    gen_test = [{"id": p["id"], "task_family": p["task_family"], "prompt": p["prompt"][0]["content"]} for p in prefs_test[:12]]

    res = orchestrate_nemotron_v2_remote.remote(
        prefs_train, prefs_shuf, prefs_dev, prefs_test, gen_dev, gen_test, TRANSFER_PROBES
    )
    for k, payload in res.items():
        (out / f"{k}.json").write_text(json.dumps(payload, indent=2))
    print("FT-NEMOTRON V2 COMPLETE! Mirrored to", out)
