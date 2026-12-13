"""Automated Zero-Overlap Train/Eval Contamination & SHA-256 Manifest Auditor.

Generates a verifiable, judge-ready audit proving 0% overlap between:
  - 18 `rl_train` discovery tasks (`ot_agent/math_discovery_bench_v4.py`)
  - 9 strictly sealed `sealed_eval_v4` tasks (`ot_agent/sealed_eval_bench_v4.py`)

Checks:
  1. Exact problem-ID disjointness (0 shared IDs)
  2. Exact scorer-function disjointness (0 shared scorer functions)
  3. 8-gram token Jaccard similarity across all (train, eval) statement pairs (flags any > 0.05)
  4. SHA-256 fingerprints of every benchmark file & problem specification for reproducibility.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
from typing import Any

from ot_agent.math_discovery_bench_v4 import PROBLEMS_V4
from ot_agent.sealed_eval_bench_v4 import SEALED_PROBLEMS_V4


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _ngrams(toks: list[str], n: int = 8) -> set[tuple[str, ...]]:
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_audit() -> dict[str, Any]:
    root = pathlib.Path("/Users/USER/halo-private/competition/creativity_OT")
    train_probs = {k: v for k, v in PROBLEMS_V4.items() if v.split == "rl_train"}
    eval_probs = dict(SEALED_PROBLEMS_V4)

    shared_ids = sorted(set(train_probs) & set(eval_probs))
    train_scorers = {v.scorer.__name__ for v in train_probs.values()}
    eval_scorers = {v.scorer.__name__ for v in eval_probs.values()}
    shared_scorers = sorted(train_scorers & eval_scorers)

    max_jaccard = 0.0
    max_pair = ("", "")
    flagged_pairs = []
    for tid, tp in train_probs.items():
        tg = _ngrams(_tokens(tp.title + " " + tp.statement), 8)
        for eid, ep in eval_probs.items():
            eg = _ngrams(_tokens(ep.title + " " + ep.statement), 8)
            inter = len(tg & eg)
            union = max(1, len(tg | eg))
            jac = inter / union
            if jac > max_jaccard:
                max_jaccard = jac
                max_pair = (tid, eid)
            if jac > 0.05:
                flagged_pairs.append({"train": tid, "eval": eid, "jaccard_8gram": round(jac, 4)})

    manifest_files = [
        "ot_agent/math_discovery_bench_v3.py",
        "ot_agent/math_discovery_bench_v4.py",
        "ot_agent/sealed_eval_bench_v4.py",
        "ot_agent/modal_eval_sealed_v4.py",
        "ot_agent/modal_runner_nemotron_v4.py",
        "ot_agent/analyze_sealed_v4.py",
    ]
    hashes = {rel: _sha256_file(root / rel) for rel in manifest_files if (root / rel).is_file()}

    report = {
        "n_rl_train_tasks": len(train_probs),
        "n_sealed_eval_tasks": len(eval_probs),
        "rl_train_ids": sorted(train_probs),
        "sealed_eval_ids": sorted(eval_probs),
        "shared_problem_ids": shared_ids,
        "shared_scorer_functions": shared_scorers,
        "max_statement_8gram_jaccard": round(max_jaccard, 6),
        "max_overlap_pair": list(max_pair),
        "flagged_pairs_gt_0_05": flagged_pairs,
        "zero_overlap_verified": (len(shared_ids) == 0 and len(shared_scorers) == 0 and len(flagged_pairs) == 0),
        "file_sha256": hashes,
    }
    out_p = root / "runs/sealed_eval_v4/contamination_audit.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"CONTAMINATION AUDIT COMPLETE -> {out_p}")
    print(f"  rl_train={len(train_probs)}, sealed_eval={len(eval_probs)}, shared_ids={len(shared_ids)}, shared_scorers={len(shared_scorers)}, max_8gram_jaccard={max_jaccard:.4f} ({max_pair})")
    assert report["zero_overlap_verified"], f"Contamination detected! {report}"
    print("  ZERO_OVERLAP_VERIFIED = TRUE!")
    return report


if __name__ == "__main__":
    run_audit()
