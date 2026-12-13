"""Phase 1 Extractor for S2 (PrentisAI/AutoResearchEval, CC BY 4.0).

Fixes applied after post-distillation sanity check:
1. Filters out agent meta-chatter ("Let me evaluate", "check time remaining", "run and evaluate")
   and extracts substantive technical interventions only.
2. Enforces STRICT matched-state pairing: S2 preference pairs only compare two steps on the SAME
   task whose prior incumbent scores are within +/-0.05 of each other (so the Falsifier never leaks
   different starting states!).
"""

# ruff: noqa: T201
import glob
import hashlib
import json
import pathlib
import re
from collections import defaultdict

RAW_S2 = pathlib.Path("/tmp/creativity_ot_raw/s2/optimization")

CHATTER_PATTERNS = re.compile(
    r"^(let me (evaluate|run|check|test|submit|verify)|now let'?s (evaluate|run|test)|"
    r"i'?ll (run|evaluate|check|submit)|checking (time|status|the)|evaluating attempt)",
    re.IGNORECASE,
)

TECH_KEYWORDS = (
    "model", "loss", "feature", "layer", "train", "lr", "learning rate", "epoch", "batch",
    "regulariz", "dropout", "ensemble", "weight", "normaliz", "embed", "gnn", "mlp", "cnn",
    "transformer", "xgboost", "lightgbm", "ridge", "kernel", "hyperparam", "optimizer",
    "adam", "scheduler", "augment", "pca", "svd", "fft", "solver", "iter", "alpha", "lambda",
    "gradient", "architecture", "attention", "residual", "nonlinear", "baseline", "cross-val",
)


def _clean_text(s: str, max_chars: int = 340) -> str:
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    s = re.sub(r"/Users/[A-Za-z0-9_.-]+", "/workspace", s)
    s = re.sub(r"/home/[A-Za-z0-9_.-]+", "/workspace", s)
    if len(s) > max_chars:
        s = s[: max_chars - 3].rsplit(" ", 1)[0] + "..."
    return s


def _is_substantive(text: str) -> bool:
    t = text.strip()
    if len(t) < 45:
        return False
    if CHATTER_PATTERNS.search(t):
        return False
    tl = t.lower()
    return any(kw in tl for kw in TECH_KEYWORDS)


def _extract_eval_score(text: str) -> float | None:
    if not text or len(text) < 10:
        return None
    for m in re.finditer(r"\{[^{}]{10,1200}\}", text):
        try:
            obj = json.loads(m.group(0))
        except Exception:
            continue
        if isinstance(obj, dict):
            for key in ("aggregate_improvement", "overall_score", "score", "primary_metric", "mean_improvement", "improvement"):
                val = obj.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    return float(val)
    for key in ("aggregate_improvement", "overall_score", "mean_improvement", "primary_score"):
        m = re.search(rf'"{key}"\s*:\s*(-?\d+(?:\.\d+)?)', text)
        if m:
            return float(m.group(1))
    return None


def _normalize_events(raw_lines: list[dict]) -> list[dict]:
    out = []
    for ev in raw_lines:
        t = ev.get("type")
        if t == "item.completed":
            item = ev.get("item", {})
            it = item.get("type")
            if it in ("reasoning", "agent_message") and item.get("text"):
                out.append({"kind": "think", "text": str(item["text"])})
            elif it == "command_execution":
                cmd = str(item.get("command", ""))
                res = str(item.get("aggregated_output", ""))
                if cmd:
                    out.append({"kind": "cmd", "text": cmd})
                if res:
                    out.append({"kind": "result", "text": res})
        elif t == "assistant":
            msg = ev.get("message", {})
            content = msg.get("content", [])
            if isinstance(content, str) and content.strip():
                out.append({"kind": "think", "text": content})
            elif isinstance(content, list):
                for c in content:
                    if not isinstance(c, dict):
                        continue
                    ct = c.get("type")
                    if ct in ("text", "thinking") and (c.get("text") or c.get("thinking")):
                        out.append({"kind": "think", "text": str(c.get("text") or c.get("thinking"))})
                    elif ct == "tool_use":
                        name = str(c.get("name", ""))
                        inp = c.get("input", {})
                        cmd = inp.get("command") or inp.get("file_path") or json.dumps(inp)[:300]
                        out.append({"kind": "cmd", "text": f"{name}: {cmd}"})
        elif t == "user":
            msg = ev.get("message", {})
            content = msg.get("content", [])
            if isinstance(content, list):
                for c in content:
                    if isinstance(c, dict) and c.get("type") == "tool_result":
                        rc = c.get("content", "")
                        if isinstance(rc, list):
                            rc = "\n".join(x.get("text", "") for x in rc if isinstance(x, dict))
                        if rc:
                            out.append({"kind": "result", "text": str(rc)})
        elif t == "message" and ev.get("role") == "assistant" and ev.get("content"):
            out.append({"kind": "think", "text": str(ev["content"])})
        elif t == "tool_use":
            params = ev.get("parameters", {})
            cmd = params.get("command") or params.get("file_path") or json.dumps(params)[:300]
            out.append({"kind": "cmd", "text": f"{ev.get('tool_name', '')}: {cmd}"})
        elif t == "tool_result":
            out.append({"kind": "result", "text": str(ev.get("output") or ev.get("content") or "")})
    return out


def _assign_task_split(task_id: str) -> str:
    h = hashlib.sha256(f"s2-split-v1:{task_id}".encode()).digest()[0] % 6
    if h == 0:
        return "dev"
    if h == 1:
        return "test"
    return "train"


def _strip_numbers_matching(text: str, forbidden: float | None) -> str:
    if forbidden is None:
        return text
    for fmt in ("{:.4f}", "{:.3f}", "{:.5f}"):
        s = fmt.format(forbidden)
        if s not in ("0.000", "0.0000", "1.000", "1.0000"):
            text = text.replace(s, "[redacted]")
    return text


def _pick_substantive_intervention(thinks: list[str]) -> tuple[str, str] | None:
    """Pick a substantive technical diagnosis + intervention, rejecting meta-chatter."""
    good = [_clean_text(t, 320) for t in thinks if _is_substantive(t)]
    if not good:
        return None
    # Prefer the most technical reasoning block for the intervention
    scored = sorted(
        good,
        key=lambda t: sum(1 for kw in TECH_KEYWORDS if kw in t.lower()),
        reverse=True,
    )
    interv = scored[0]
    diag = good[0] if good[0] != interv else f"Current evaluation indicates headroom in {interv[:110].rsplit(' ', 1)[0]}."
    return _clean_text(diag, 170), _clean_text(interv, 280)


def extract_s2() -> tuple[list[dict], list[dict]]:
    tasks_by_id = {}
    for line in (RAW_S2 / "tasks.jsonl").read_text().splitlines():
        if line.strip():
            t = json.loads(line)
            tasks_by_id[t["task_id"]] = t

    audit_records = []
    steps_by_task: dict[str, list[dict]] = defaultdict(list)

    traj_files = sorted(glob.glob(str(RAW_S2 / "trajectories/*/*.jsonl")))
    for tp_str in traj_files:
        tp = pathlib.Path(tp_str)
        harness = tp.parent.name
        task_id = tp.stem
        task_meta = tasks_by_id.get(task_id, {})
        domain = str(task_meta.get("domain_canonical7") or task_meta.get("domain") or "scientific_computing")
        split = _assign_task_split(task_id)

        raw_lines = []
        for line in tp.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                raw_lines.append(json.loads(line))
            except Exception:
                continue
        events = _normalize_events(raw_lines)
        if not events:
            continue

        eval_points = []
        for idx, ev in enumerate(events):
            if ev["kind"] != "result":
                continue
            prev_cmd = events[idx - 1]["text"] if idx > 0 and events[idx - 1]["kind"] == "cmd" else ""
            if "/evaluate" in prev_cmd or "aggregate_improvement" in ev["text"]:
                score = _extract_eval_score(ev["text"])
                if score is not None and -1e6 < score < 1e6:
                    eval_points.append((idx, score))

        if len(eval_points) < 2:
            continue

        for k in range(len(eval_points) - 1):
            idx_prev, score_prev = eval_points[k]
            idx_next, score_next = eval_points[k + 1]
            span = events[idx_prev + 1 : idx_next]
            if not (1 <= len(span) <= 40):
                continue

            thinks = [e["text"] for e in span if e["kind"] == "think"]
            picked = _pick_substantive_intervention(thinks)
            if picked is None:
                continue
            diag_raw, interv_raw = picked
            diag = _strip_numbers_matching(diag_raw, score_next)
            interv = _strip_numbers_matching(interv_raw, score_next)
            delta = score_next - score_prev

            prior_hist = [{"step": j + 1, "metric": eval_points[j][1]} for j in range(max(0, k - 4), k + 1)]
            hist_lines = [f"- Eval {h['step']}: aggregate_improvement={h['metric']:.4f}" for h in prior_hist]
            prompt_str = (
                f"Research task: Scientific ML optimization for `{task_id}` (domain: {domain}).\n"
                f"Primary metric: aggregate_improvement (higher is better).\n\n"
                f"Earlier executed evaluations (strictly prior to this decision):\n"
                + "\n".join(hist_lines)
                + "\n\nPropose ONE bounded, high-leverage next experiment within the same compute budget. "
                "Reply concisely (<=160 tokens) using exactly three lines: Diagnosis, Intervention, Falsifier."
            )
            # Falsifier uses neutral state-agnostic wording so paired completions cannot leak different parent scores
            comp_str = (
                f"Diagnosis: {diag}\n"
                f"Intervention: {interv}\n"
                f"Falsifier: Accept only if aggregate_improvement increases on the next host evaluation within the fixed budget."
            )

            rec = {
                "id": f"s2-{task_id}-{harness}-step{k+1}",
                "source": "s2_autoresearcheval",
                "task_family": f"s2_{task_id}",
                "domain": domain,
                "harness": harness,
                "split": split,
                "source_pointers": {"task_id": task_id, "harness": harness, "trial_id": f"eval_{k+1}_to_{k+2}"},
                "input": {
                    "objective": f"Optimize aggregate_improvement for {task_id} ({domain})",
                    "parent_metric": score_prev,
                    "prior_history": prior_hist,
                },
                "target": {"diagnosis": diag, "intervention": interv},
                "verifier": {
                    "status": "improved" if delta > 0.005 else ("regressed" if delta < -0.005 else "flat"),
                    "outcome_metric": score_next,
                    "delta_vs_parent": delta,
                },
                "rendered_prompt": prompt_str,
                "rendered_completion": comp_str,
                "is_sft_eligible": delta > 0.005,
            }
            audit_records.append(rec)
            steps_by_task[task_id].append(rec)

    # Strictly matched-state preference pairs: same task AND |parent_metric_w - parent_metric_l| <= 0.05
    pref_pairs = []
    for task_id, steps in sorted(steps_by_task.items()):
        winners = [r for r in steps if r["verifier"]["delta_vs_parent"] > 0.01]
        losers = [r for r in steps if r["verifier"]["delta_vs_parent"] <= 0.0]
        if not winners or not losers:
            continue
        winners.sort(key=lambda r: -r["verifier"]["delta_vs_parent"])
        losers.sort(key=lambda r: r["verifier"]["delta_vs_parent"])

        count = 0
        for w in winners:
            for l in losers:
                if count >= 20:
                    break
                if abs(w["input"]["parent_metric"] - l["input"]["parent_metric"]) > 0.05:
                    continue
                wc, lc = w["rendered_completion"], l["rendered_completion"]
                ratio = len(wc) / max(1, len(lc))
                if not (0.75 <= ratio <= 1.33):
                    continue
                mean_inc = 0.5 * (w["input"]["parent_metric"] + l["input"]["parent_metric"])
                shared_prompt = (
                    f"Research task: Scientific ML optimization for `{task_id}` (domain: {w['domain']}).\n"
                    f"Primary metric: aggregate_improvement (higher is better).\n"
                    f"Current incumbent score before this iteration: {mean_inc:.4f}.\n\n"
                    "Propose ONE bounded, high-leverage next experiment within the same compute budget. "
                    "Reply concisely (<=160 tokens) using exactly three lines: Diagnosis, Intervention, Falsifier."
                )
                pair_id = f"s2pair-{task_id}-{w['id'].split('-')[-1]}-vs-{l['id'].split('-')[-1]}-{count}"
                a_is_chosen = hashlib.sha256(pair_id.encode()).digest()[0] % 2 == 0
                pref_pairs.append(
                    {
                        "id": pair_id,
                        "source": "s2_autoresearcheval",
                        "task_family": w["task_family"],
                        "split": w["split"],
                        "chosen_id": "A" if a_is_chosen else "B",
                        "chosen_record_id": w["id"],
                        "rejected_record_id": l["id"],
                        "verified_gap": w["verifier"]["delta_vs_parent"] - l["verifier"]["delta_vs_parent"],
                        "chosen_status": w["verifier"]["status"],
                        "rejected_status": l["verifier"]["status"],
                        "prompt": [{"role": "user", "content": shared_prompt}],
                        "chosen": [{"role": "assistant", "content": wc}],
                        "rejected": [{"role": "assistant", "content": lc}],
                    }
                )
                count += 1

    return audit_records, pref_pairs
