"""Corpus validator and leakage canary suite for `research-decision-v2` records.

Enforces:
1. 0% outcome leakage (no target outcome metric or target status in `input` or `target`).
2. Built-in `--run-canary` mode planting 5 leaks and asserting 5/5 detection.
3. Zero `task_family` overlap across train / dev / test splits.
4. Token budget cap (`prompt + completion <= 2048` approx/exact tokens).
5. Preference pair length parity (`0.85 <= mean(chosen)/mean(rejected) <= 1.15`) and A/B balance (`[0.47, 0.53]`).
"""

# ruff: noqa: T201
import argparse
import copy
import json
import pathlib
import re
import sys

MAX_TOTAL_TOKENS = 2048
MIN_LEN_RATIO = 0.85
MAX_LEN_RATIO = 1.15
MIN_AB_BALANCE = 0.47
MAX_AB_BALANCE = 0.53


def approx_tokens(text: str) -> int:
    """Conservative whitespace/subword token count (~1.35 tokens per word, or chars/3.5)."""
    if not text:
        return 0
    return max(int(len(text.split()) * 1.35) + 1, int(len(text) / 3.5) + 1)


def extract_metric_strings(value: float | int | str | None) -> list[str]:
    """Return distinctive 3-4 decimal string representations of a numeric outcome metric."""
    if value is None or isinstance(value, bool):
        return []
    try:
        num = float(value)
    except (TypeError, ValueError):
        return []
    if abs(num) < 1e-9:
        return []
    out = set()
    for fmt in ("{:.4f}", "{:.3f}", "{:.5f}"):
        s = fmt.format(num)
        # Skip overly generic short strings like "0.000" or "1.000"
        if s not in ("0.000", "0.0000", "0.00000", "1.000", "1.0000", "1.00000", "-1.000", "-1.0000"):
            out.add(s)
    return sorted(out)


def check_record_leakage(record: dict) -> list[str]:
    """Return list of leakage violations for a single audit record."""
    violations = []
    inp_blob = json.dumps(record.get("input", {}), ensure_ascii=False)
    tgt_blob = json.dumps(record.get("target", {}), ensure_ascii=False)
    combined = inp_blob + "\n" + tgt_blob
    verifier = record.get("verifier", {})

    # Check numeric outcome metric not already present in parent/history metrics
    parent_metrics = set()
    for m in extract_metric_strings(record.get("input", {}).get("parent_metric")):
        parent_metrics.add(m)
    for hist in record.get("input", {}).get("prior_history", []):
        for m in extract_metric_strings(hist.get("metric")):
            parent_metrics.add(m)

    for m_str in extract_metric_strings(verifier.get("outcome_metric")):
        if m_str in parent_metrics:
            continue
        if re.search(rf"(?<!\d){re.escape(m_str)}(?!\d)", combined):
            violations.append(f"outcome_metric_leak:{m_str}")

    # Check explicit hindsight / conclusion_gt leakage
    conclusion_gt = verifier.get("conclusion_gt")
    if isinstance(conclusion_gt, str) and len(conclusion_gt.strip()) >= 24:
        snippet = conclusion_gt.strip()[:40].lower()
        if snippet in combined.lower():
            violations.append("conclusion_gt_leak")

    # Check target trial's own outcome tag leaked as explicit phrase
    target_id = str(record.get("source_pointers", {}).get("trial_id", "")).strip()
    status = str(verifier.get("status", "")).strip().lower()
    if target_id and status in ("kept", "discard", "discarded", "crash", "crashed", "disqualified"):
        pat = re.compile(rf"{re.escape(target_id)}[^\n]{{0,30}}\b{re.escape(status)}\b", re.IGNORECASE)
        if pat.search(combined):
            violations.append(f"target_status_leak:{target_id}:{status}")

    return violations


def validate_audit_records(records: list[dict]) -> dict:
    leaks = []
    splits_by_family: dict[str, set[str]] = {}
    token_overflow = []
    missing_fields = []
    required = ("id", "source", "task_family", "split", "input", "target", "verifier")
    for r in records:
        for k in required:
            if k not in r:
                missing_fields.append((r.get("id", "?"), k))
        v = check_record_leakage(r)
        if v:
            leaks.append({"id": r.get("id"), "violations": v})
        fam = str(r.get("task_family", ""))
        sp = str(r.get("split", ""))
        splits_by_family.setdefault(fam, set()).add(sp)
        prompt_text = r.get("rendered_prompt") or json.dumps(r.get("input", {}))
        comp_text = r.get("rendered_completion") or json.dumps(r.get("target", {}))
        toks = approx_tokens(prompt_text) + approx_tokens(comp_text)
        if toks > MAX_TOTAL_TOKENS:
            token_overflow.append({"id": r.get("id"), "approx_tokens": toks})

    overlapping_families = {fam: sorted(sps) for fam, sps in splits_by_family.items() if len(sps) > 1}
    return {
        "total_records": len(records),
        "missing_fields_count": len(missing_fields),
        "leakage_count": len(leaks),
        "leaks": leaks[:10],
        "overlapping_task_families": overlapping_families,
        "token_overflow_count": len(token_overflow),
        "passed": (
            len(missing_fields) == 0
            and len(leaks) == 0
            and len(overlapping_families) == 0
            and len(token_overflow) == 0
        ),
    }


def validate_pref_records(records: list[dict]) -> dict:
    if not records:
        return {"total_pairs": 0, "passed": False, "reason": "empty"}
    chosen_lens = []
    rejected_lens = []
    ab_counts = {"A": 0, "B": 0}
    overflow = 0
    for r in records:
        prompt = r["prompt"][0]["content"] if isinstance(r["prompt"], list) else str(r["prompt"])
        chosen = r["chosen"][0]["content"] if isinstance(r["chosen"], list) else str(r["chosen"])
        rejected = r["rejected"][0]["content"] if isinstance(r["rejected"], list) else str(r["rejected"])
        cl, rl = approx_tokens(chosen), approx_tokens(rejected)
        pl = approx_tokens(prompt)
        chosen_lens.append(cl)
        rejected_lens.append(rl)
        if pl + max(cl, rl) > MAX_TOTAL_TOKENS:
            overflow += 1
        cid = r.get("chosen_id")
        if cid in ab_counts:
            ab_counts[cid] += 1

    mean_c = sum(chosen_lens) / len(chosen_lens)
    mean_r = sum(rejected_lens) / len(rejected_lens)
    ratio = mean_c / mean_r if mean_r > 0 else 999.0
    total_ab = ab_counts["A"] + ab_counts["B"]
    a_frac = ab_counts["A"] / total_ab if total_ab > 0 else 0.5

    ratio_ok = MIN_LEN_RATIO <= ratio <= MAX_LEN_RATIO
    ab_ok = True if total_ab == 0 else (MIN_AB_BALANCE <= a_frac <= MAX_AB_BALANCE)
    return {
        "total_pairs": len(records),
        "mean_chosen_tokens": round(mean_c, 2),
        "mean_rejected_tokens": round(mean_r, 2),
        "chosen_to_rejected_len_ratio": round(ratio, 4),
        "ab_counts": ab_counts,
        "a_fraction": round(a_frac, 4),
        "token_overflow_count": overflow,
        "passed": ratio_ok and ab_ok and overflow == 0,
    }


def run_canary_test() -> dict:
    """Plant 5 outcome leaks into clean synthetic records and assert 5/5 are caught."""
    base = {
        "id": "canary-0",
        "source": "synthetic",
        "task_family": "canary_fam",
        "split": "train",
        "source_pointers": {"trial_id": "exp_042"},
        "input": {"objective": "minimize val_bpb", "parent_metric": 1.2345, "prior_history": []},
        "target": {"diagnosis": "lr too high", "intervention": "halve lr", "falsifier": "val_bpb drops"},
        "verifier": {"outcome_metric": 1.1876, "status": "kept", "conclusion_gt": "Halving learning rate improved convergence stability."},
    }
    assert check_record_leakage(base) == [], "Clean canary baseline unexpectedly flagged"

    planted = []
    # 1. Leak 4-decimal outcome metric into input
    r1 = copy.deepcopy(base); r1["input"]["note"] = "achieved 1.1876 later"; planted.append(r1)
    # 2. Leak 3-decimal outcome metric into target
    r2 = copy.deepcopy(base); r2["target"]["falsifier"] = "reaches 1.188"; planted.append(r2)
    # 3. Leak conclusion_gt into input
    r3 = copy.deepcopy(base); r3["input"]["hint"] = "Halving learning rate improved convergence stability."; planted.append(r3)
    # 4. Leak trial_id + status into input
    r4 = copy.deepcopy(base); r4["input"]["log"] = "exp_042 was kept"; planted.append(r4)
    # 5. Leak outcome metric into target diagnosis
    r5 = copy.deepcopy(base); r5["target"]["diagnosis"] = "gives 1.18760"; planted.append(r5)

    caught = sum(1 for r in planted if len(check_record_leakage(r)) > 0)
    return {"planted": len(planted), "caught": caught, "passed": caught == len(planted)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=pathlib.Path)
    parser.add_argument("--prefs", type=pathlib.Path)
    parser.add_argument("--run-canary", action="store_true")
    args = parser.parse_args()

    ok = True
    if args.run_canary:
        res = run_canary_test()
        print("CANARY:", json.dumps(res))
        ok = ok and res["passed"]
    if args.audit:
        rows = [json.loads(l) for l in args.audit.read_text().splitlines() if l.strip()]
        res = validate_audit_records(rows)
        print("AUDIT:", json.dumps(res, indent=2))
        ok = ok and res["passed"]
    if args.prefs:
        rows = [json.loads(l) for l in args.prefs.read_text().splitlines() if l.strip()]
        res = validate_pref_records(rows)
        print("PREFS:", json.dumps(res, indent=2))
        ok = ok and res["passed"]
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
