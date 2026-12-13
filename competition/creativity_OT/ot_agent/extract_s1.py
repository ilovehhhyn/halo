"""Phase 1 Extractor for S1 (cxcscmu/Auto-Research-Recipes, Apache-2.0).

Fixes applied after post-distillation sanity check:
1. NanoChat-d12 primary metric is `core_metric` (higher is better), matching its `expected_delta` sign.
2. Generic specialist slot IDs (`gena`..`genj`, `single`) are stripped from Diagnosis text so the model
   never sees meaningless agent-slot strings; Diagnosis is inferred from the actual technical mechanism.
3. Same-parent preference pairs strictly share `parent_exp` and require non-trivial intervention text.
"""

# ruff: noqa: T201
import hashlib
import pathlib
import re
from collections import defaultdict

from ot_agent.ingest import S1_CAMPAIGNS, parse_s1_results

RAW_S1 = pathlib.Path("/tmp/creativity_ot_raw/s1")

CAMPAIGN_META = {
    "cifar": {
        "task_family": "s1_cifar_airbench96",
        "split": "dev",  # Distinct held-out Dev family
        "metric_col": "train_s",
        "direction": "lower",
        "noise_floor": 0.25,
        "objective": "Minimize CIFAR-10 wall-clock training time (train_s) to reach >=96.0% test accuracy (airbench96).",
    },
    "nanochat_d12": {
        "task_family": "s1_nanochat_d12",
        "split": "test",  # Entire task family held out for sealed Test
        "metric_col": "core_metric",
        "direction": "higher",
        "noise_floor": 0.0020,
        "objective": "Maximize CORE benchmark score (core_metric) on NanoChat-d12 language model training under a fixed GPU time budget.",
    },
}
for _pg in (
    "pg_main",
    "pg_ablation_lineage_off",
    "pg_ablation_lineage_on",
    "pg_variant_generic_multi",
    "pg_variant_single_agent",
):
    CAMPAIGN_META[_pg] = {
        "task_family": "s1_parameter_golf",
        "split": "train",
        "metric_col": "val_bpb",
        "direction": "lower",
        "noise_floor": 0.0015,
        "objective": "Minimize validation bits-per-byte (val_bpb) on Parameter Golf LM training under strict eval-time and artifact-size budgets.",
    }

CLEAN_DOMAIN_MAP = {
    "arch": "model architecture",
    "opt": "optimizer and learning-rate dynamics",
    "optim": "optimizer and learning-rate dynamics",
    "sched": "training and weight-decay schedule",
    "data": "data pipeline and token packing",
    "reg": "regularization and generalization",
    "quant": "quantization and artifact compression",
    "eval": "test-time evaluation and inference efficiency",
    "ttt": "test-time training and evaluation budget",
    "sys": "systems and throughput efficiency",
}


def _to_float(val: str | None) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("none", "nan", "null", "-", "na", "n/a"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _norm_exp_id(eid: str) -> str:
    s = str(eid or "").strip()
    if s.startswith("exp_"):
        s = s[4:]
    return s


def _clean_text(s: str, max_chars: int = 420) -> str:
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    if len(s) > max_chars:
        s = s[: max_chars - 3].rsplit(" ", 1)[0] + "..."
    return s


def _jaccard(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9_]+", a.lower()))
    tb = set(re.findall(r"[a-z0-9_]+", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _infer_mechanism_label(raw_domain: str, hyp: str) -> str:
    d = str(raw_domain or "").strip().lower()
    if d in CLEAN_DOMAIN_MAP:
        return CLEAN_DOMAIN_MAP[d]
    # Ignore generic slot names like gena..genj or single; infer from hypothesis keywords
    hl = hyp.lower()
    if any(k in hl for k in ("quant", "gptq", "int8", "int4", "fp8", "compress", "artifact", "size")):
        return "quantization and artifact compression"
    if any(k in hl for k in ("ttt", "eval", "sliding", "stride", "calibration batch")):
        return "evaluation efficiency and test-time compute"
    if any(k in hl for k in ("muon", "adam", "lr", "learning rate", "momentum", "wd", "weight decay", "schedule")):
        return "optimizer and schedule dynamics"
    if any(k in hl for k in ("norm", "mlp", "swiglu", "attn", "attention", "head", "layer", "embed", "logit", "width")):
        return "model architecture"
    if any(k in hl for k in ("mixup", "dropout", "label smooth", "augment", "batch", "packing", "bos", "data")):
        return "data pipeline and regularization"
    return "training recipe"


def format_completion(row: dict, meta: dict) -> str:
    hyp = _clean_text(row.get("hypothesis", ""), max_chars=360)
    mech = _infer_mechanism_label(row.get("domain") or row.get("specialist") or "", hyp)
    exp_d = str(row.get("expected_delta", "")).strip()
    direction_word = "increase" if meta["direction"] == "higher" else "decrease"
    if exp_d and exp_d.lower() not in ("none", "nan", "-", ""):
        falsifier = (
            f"Expected {meta['metric_col']} change {exp_d}; reject if {meta['metric_col']} fails to "
            f"{direction_word} or exceeds the fixed time/size budget."
        )
    else:
        falsifier = (
            f"Accept only if {meta['metric_col']} improves ({meta['direction']} is better) within the fixed "
            f"time and artifact-size budget."
        )
    return (
        f"Diagnosis: Target the {mech} bottleneck relative to the current incumbent.\n"
        f"Intervention: {hyp}\n"
        f"Falsifier: {falsifier}"
    )


def format_prompt(meta: dict, parent: dict | None, prior_rows: list[dict]) -> str:
    lines = [
        f"Research task: {meta['objective']}",
        f"Primary metric: {meta['metric_col']} ({meta['direction']} is better).",
        "",
    ]
    if parent:
        pm = _to_float(parent.get(meta["metric_col"]))
        pm_str = f"{pm:.4f}" if pm is not None else "unknown"
        phyp = _clean_text(parent.get("hypothesis", "baseline"), max_chars=180)
        lines.append(f"Current incumbent (parent {parent.get('exp_id')}): {meta['metric_col']}={pm_str} | {phyp}")
    if prior_rows:
        lines.append("")
        lines.append("Earlier executed trials (strictly prior to this decision):")
        for pr in prior_rows[-5:]:
            m = _to_float(pr.get(meta["metric_col"]))
            m_str = f"{m:.4f}" if m is not None else "N/A"
            st = pr.get("status", "unknown")
            hyp = _clean_text(pr.get("hypothesis", ""), max_chars=140)
            lines.append(f"- [{st}] {meta['metric_col']}={m_str} | {hyp}")
    lines += [
        "",
        "Propose ONE bounded, high-leverage next experiment within the same compute budget. "
        "Reply concisely (<=160 tokens) using exactly three lines: Diagnosis, Intervention, Falsifier.",
    ]
    return "\n".join(lines)


def is_better(a_val: float | None, b_val: float | None, direction: str) -> float | None:
    if a_val is None or b_val is None:
        return None
    return (a_val - b_val) if direction == "higher" else (b_val - a_val)


def extract_s1() -> tuple[list[dict], list[dict]]:
    audit_records = []
    pref_pairs = []

    for camp in S1_CAMPAIGNS:
        meta = CAMPAIGN_META[camp]
        cdir = RAW_S1 / camp
        rows, _ = parse_s1_results(cdir / "results.tsv", cdir / "tree.tsv")
        by_id = {_norm_exp_id(r.get("exp_id", "")): r for r in rows}

        indexed = list(enumerate(rows))
        indexed.sort(key=lambda x: (str(x[1].get("timestamp", "")), x[0]))

        by_parent: dict[str, list[dict]] = defaultdict(list)
        prior_executed: list[dict] = []

        for _, row in indexed:
            status = str(row.get("status", "")).strip().lower()
            hyp = str(row.get("hypothesis", "")).strip()
            eid = _norm_exp_id(row.get("exp_id", ""))
            pid = _norm_exp_id(row.get("parent_exp", ""))
            if status == "baseline" or not hyp or len(hyp) < 25:
                prior_executed.append(row)
                continue

            parent = by_id.get(pid)
            parent_metric = _to_float(parent.get(meta["metric_col"])) if parent else None
            outcome_metric = _to_float(row.get(meta["metric_col"]))
            delta = is_better(outcome_metric, parent_metric, meta["direction"])

            ts = str(row.get("timestamp", ""))
            visible_prior = [
                p
                for p in prior_executed
                if _norm_exp_id(p.get("exp_id", "")) != eid and (not ts or str(p.get("timestamp", "")) < ts)
            ]

            prompt_str = format_prompt(meta, parent, visible_prior)
            comp_str = format_completion(row, meta)

            rec = {
                "id": f"s1-{camp}-{eid}",
                "source": "s1_auto_research_recipes",
                "campaign": camp,
                "task_family": meta["task_family"],
                "split": meta["split"],
                "source_pointers": {"campaign": camp, "trial_id": row.get("exp_id", eid), "parent_id": pid},
                "input": {
                    "objective": meta["objective"],
                    "metric_col": meta["metric_col"],
                    "direction": meta["direction"],
                    "parent_id": pid,
                    "parent_metric": parent_metric,
                    "prior_history": [
                        {
                            "exp_id": p.get("exp_id"),
                            "status": p.get("status"),
                            "metric": _to_float(p.get(meta["metric_col"])),
                        }
                        for p in visible_prior[-5:]
                    ],
                },
                "target": {
                    "mechanism": _infer_mechanism_label(row.get("domain") or row.get("specialist") or "", hyp),
                    "intervention": _clean_text(hyp, 360),
                    "expected_delta": str(row.get("expected_delta", "")),
                },
                "verifier": {
                    "status": status,
                    "outcome_metric": outcome_metric,
                    "delta_vs_parent": delta,
                    "train_s": _to_float(row.get("train_s")),
                    "artifact_bytes": _to_float(row.get("artifact_bytes")),
                },
                "rendered_prompt": prompt_str,
                "rendered_completion": comp_str,
                "is_sft_eligible": status == "keep"
                or (delta is not None and delta > 0.0 and status not in ("crash", "preflight_crash", "harness_abort")),
            }
            audit_records.append(rec)
            by_parent[pid].append(rec)
            prior_executed.append(row)

        bad_statuses = {
            "crash",
            "preflight_crash",
            "disqualified",
            "eval_budget_overrun",
            "size_blocked",
            "harness_abort",
        }
        noise = meta["noise_floor"]
        for pid, siblings in by_parent.items():
            if len(siblings) < 2:
                continue
            siblings.sort(key=lambda r: r["id"])
            winners = [
                r
                for r in siblings
                if r["verifier"]["status"] == "keep"
                or (r["verifier"]["status"] == "discard" and (r["verifier"]["delta_vs_parent"] or -999) > 0)
            ]
            losers = [
                r
                for r in siblings
                if r["verifier"]["status"] in bad_statuses
                or (r["verifier"]["status"] == "discard" and (r["verifier"]["delta_vs_parent"] or 0) <= 0)
            ]

            parent_row = by_id.get(pid)
            shared_prompt = format_prompt(meta, parent_row, [])
            candidates = []
            for w in winners:
                for l in losers:
                    if w["id"] == l["id"]:
                        continue
                    w_st, l_st = w["verifier"]["status"], l["verifier"]["status"]
                    w_m, l_m = w["verifier"]["outcome_metric"], l["verifier"]["outcome_metric"]
                    gap = is_better(w_m, l_m, meta["direction"])
                    qualifies = False
                    if w_st == "keep" and l_st in bad_statuses:
                        qualifies = True
                    elif w_st == "keep" and l_st == "discard" and (gap is None or gap >= noise):
                        qualifies = True
                    elif w_st == "discard" and l_st in bad_statuses and (w["verifier"]["delta_vs_parent"] or -999) > 0:
                        qualifies = True
                    elif gap is not None and gap >= 3.0 * noise and w_st not in bad_statuses:
                        qualifies = True
                    if not qualifies:
                        continue
                    wc, lc = w["rendered_completion"], l["rendered_completion"]
                    if _jaccard(w["target"]["intervention"], l["target"]["intervention"]) > 0.65:
                        continue
                    ratio = len(wc) / max(1, len(lc))
                    if not (0.75 <= ratio <= 1.33):
                        continue
                    candidates.append((gap if gap is not None else 0.01, w, l))

            candidates.sort(key=lambda x: (-x[0], hashlib.sha256(f"{x[1]['id']}:{x[2]['id']}".encode()).hexdigest()))
            for gap_val, w, l in candidates[:40]:
                pair_id = (
                    f"s1pair-{camp}-p{pid}-{w['source_pointers']['trial_id']}-vs-{l['source_pointers']['trial_id']}"
                )
                a_is_chosen = hashlib.sha256(pair_id.encode()).digest()[0] % 2 == 0
                pref_pairs.append(
                    {
                        "id": pair_id,
                        "source": "s1_auto_research_recipes",
                        "campaign": camp,
                        "task_family": meta["task_family"],
                        "split": meta["split"],
                        "parent_id": pid,
                        "chosen_id": "A" if a_is_chosen else "B",
                        "chosen_record_id": w["id"],
                        "rejected_record_id": l["id"],
                        "verified_gap": gap_val,
                        "chosen_status": w["verifier"]["status"],
                        "rejected_status": l["verifier"]["status"],
                        "prompt": [{"role": "user", "content": shared_prompt}],
                        "chosen": [{"role": "assistant", "content": w["rendered_completion"]}],
                        "rejected": [{"role": "assistant", "content": l["rendered_completion"]}],
                    }
                )

    return audit_records, pref_pairs
