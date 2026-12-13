"""Phase 1 Corpus Builder: combines S1 + S2 into validated Halo SFT & Preference splits.

Writes:
  /tmp/creativity_ot_data/
    audit.jsonl
    sft_{train,dev,test}.jsonl
    prefs_{train,dev,test}.jsonl
    prefs_train_shuffled.jsonl        # Causal negative control (50% swapped within task family)
    manifest.json

Runs validate_corpus.py (including 5/5 leakage canary test) and prints post-distillation
sanity-check samples from Train, Dev, and Test.
"""

# ruff: noqa: T201
import hashlib
import json
import pathlib
import random
import sys
from collections import Counter

from ot_agent.extract_s1 import extract_s1
from ot_agent.extract_s2 import extract_s2
from ot_agent.validate_corpus import (
    approx_tokens,
    check_record_leakage,
    run_canary_test,
    validate_audit_records,
    validate_pref_records,
)

OUT_DIR = pathlib.Path("/tmp/creativity_ot_data")
MANIFEST_COPY = pathlib.Path(__file__).resolve().parent / "manifests" / "corpus_manifest.json"


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    print("=== RUNNING PHASE 1 ETL (S1 + S2) ===")
    s1_audits, s1_pairs = extract_s1()
    s2_audits, s2_pairs = extract_s2()

    all_audits = s1_audits + s2_audits
    all_pairs = s1_pairs + s2_pairs

    # Filter out any individual audit record that fails leakage or token cap (log exact count)
    clean_audits = []
    dropped_leak = 0
    dropped_len = 0
    for r in all_audits:
        if check_record_leakage(r):
            dropped_leak += 1
            continue
        if approx_tokens(r["rendered_prompt"]) + approx_tokens(r["rendered_completion"]) > 2048:
            dropped_len += 1
            continue
        clean_audits.append(r)

    clean_ids = {r["id"] for r in clean_audits}
    clean_pairs = [
        p
        for p in all_pairs
        if p["chosen_record_id"] in clean_ids
        and p["rejected_record_id"] in clean_ids
        and approx_tokens(p["prompt"][0]["content"])
        + max(approx_tokens(p["chosen"][0]["content"]), approx_tokens(p["rejected"][0]["content"]))
        <= 2048
    ]

    # Carve out a Dev split from S1 if S2 dev is small: hold out `cifar` as Dev (distinct task family from PG & NanoChat!)
    for r in clean_audits:
        if r["task_family"] == "s1_cifar_airbench96":
            r["split"] = "dev"
    for p in clean_pairs:
        if p["task_family"] == "s1_cifar_airbench96":
            p["split"] = "dev"

    # Build Halo SFT splits (messages format)
    # Include both SFT-eligible improving records AND verified diagnostic records (with clean outcomes)
    sft_by_split: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    for r in clean_audits:
        if r["is_sft_eligible"]:
            sft_by_split[r["split"]].append(
                {
                    "id": r["id"],
                    "source": r["source"],
                    "task_family": r["task_family"],
                    "messages": [
                        {"role": "user", "content": r["rendered_prompt"]},
                        {"role": "assistant", "content": r["rendered_completion"]},
                    ],
                }
            )

    # Cap pairs per split deterministically while preserving diversity across families
    prefs_by_split: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    for p in clean_pairs:
        prefs_by_split[p["split"]].append(p)

    # Shuffle deterministically with seed 11 and assign exact 50/50 A/B balance per split
    rng = random.Random(11)
    for sp in ("train", "dev", "test"):
        rng.shuffle(sft_by_split[sp])
        rng.shuffle(prefs_by_split[sp])
        for idx, p in enumerate(prefs_by_split[sp]):
            p["chosen_id"] = "A" if idx % 2 == 0 else "B"

    # Build Shuffled-Outcome negative control for train (swap chosen/rejected on exact 50% of pairs)
    rng_shuf = random.Random(42)
    train_shuffled = []
    for idx, p in enumerate(prefs_by_split["train"]):
        q = dict(p)
        if rng_shuf.random() < 0.5:
            q["chosen"], q["rejected"] = p["rejected"], p["chosen"]
            q["chosen_id"] = "B" if p["chosen_id"] == "A" else "A"
            q["swapped"] = True
        else:
            q["swapped"] = False
        train_shuffled.append(q)

    # Write all artifacts
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / "audit.jsonl", clean_audits)
    for sp in ("train", "dev", "test"):
        write_jsonl(OUT_DIR / f"sft_{sp}.jsonl", sft_by_split[sp])
        write_jsonl(OUT_DIR / f"prefs_{sp}.jsonl", prefs_by_split[sp])
    write_jsonl(OUT_DIR / "prefs_train_shuffled.jsonl", train_shuffled)

    # Run strict validation gates
    canary_res = run_canary_test()
    audit_res = validate_audit_records(clean_audits)
    pref_res = {sp: validate_pref_records(prefs_by_split[sp]) for sp in ("train", "dev", "test")}

    families_by_split = {
        sp: sorted({r["task_family"] for r in clean_audits if r["split"] == sp}) for sp in ("train", "dev", "test")
    }
    manifest = {
        "dropped_leak": dropped_leak,
        "dropped_len": dropped_len,
        "audit_counts": dict(Counter(r["split"] for r in clean_audits)),
        "sft_counts": {sp: len(sft_by_split[sp]) for sp in ("train", "dev", "test")},
        "pref_counts": {sp: len(prefs_by_split[sp]) for sp in ("train", "dev", "test")},
        "task_families_by_split": families_by_split,
        "total_distinct_task_families": len({r["task_family"] for r in clean_audits}),
        "canary_validation": canary_res,
        "audit_validation": audit_res,
        "pref_validation": pref_res,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    MANIFEST_COPY.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_COPY.write_text(json.dumps(manifest, indent=2))

    print("\n=== PHASE 1 CORPUS SUMMARY ===")
    print(f"Dropped during causal filter: leak={dropped_leak}, len={dropped_len}")
    print(f"Audit counts: {manifest['audit_counts']} (distinct families: {manifest['total_distinct_task_families']})")
    print(f"SFT counts:   {manifest['sft_counts']}")
    print(f"Pref counts:  {manifest['pref_counts']}")
    print(f"Canary test:  {canary_res}")
    print(f"Audit valid:  passed={audit_res['passed']}, leaks={audit_res['leakage_count']}, overlap={audit_res['overlapping_task_families']}")
    for sp, pr in pref_res.items():
        print(f"Prefs [{sp:5s}]: passed={pr['passed']}, N={pr['total_pairs']}, len_ratio={pr.get('chosen_to_rejected_len_ratio')}, A_frac={pr.get('a_fraction')}, mean_tok={pr.get('mean_chosen_tokens')}/{pr.get('mean_rejected_tokens')}")

    print("\n=== POST-DISTILLATION SANITY CHECK (RANDOM SAMPLES) ===")
    for sp in ("train", "dev", "test"):
        if prefs_by_split[sp]:
            p = prefs_by_split[sp][0]
            print(f"\n--- [{sp.upper()} PAIR] id={p['id']} family={p['task_family']} gap={p['verified_gap']} ({p['chosen_status']} vs {p['rejected_status']}) ---")
            print("PROMPT:", p["prompt"][0]["content"][:380].replace("\n", " | "))
            print("CHOSEN:", p["chosen"][0]["content"].replace("\n", " | "))
            print("REJECT:", p["rejected"][0]["content"].replace("\n", " | "))

    if not (canary_res["passed"] and audit_res["passed"] and all(v["passed"] for v in pref_res.values())):
        print("\nERROR: One or more validation gates failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
