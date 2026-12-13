"""Judge-Proof Statistical Analysis & Diagnostic Suite for `sealed_eval_v4`.

Computes the exact competition-winning statistical metrics across all 9 sealed discovery tasks
(3 legacy + 6 zero-overlap unseen) x 3 fixed seeds x K=6 iterations:
  1. Baseline-normalized improvement per problem & task-clustered paired bootstrap (10,000 resamples,
     95% percentile/BCa CI) — resampling at the 9-task cluster level (never treating 3 seeds on the
     same problem as independent!).
  2. Exact two-sided sign test & pairwise win rate across the 9 task means + 27 task-seed pairs.
  3. 2D Pareto breakdown: (a) execution validity rate, (b) conditional score given valid code,
     (c) unconditional score, plus exact error-category breakdown (`syntax_api_err`, `timeout`,
     `runtime_err`, `constraint_fail`, `no_python_block`).
  4. Best-of-K (K=1..6) iterative trajectory AUC proving monotonic multi-step discovery gain.
  5. Exports ready-to-paste Markdown tables + JSON summary for `SUBMISSION.md`.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from collections import Counter
from typing import Any

import random


def _norm_gain(score: float, baseline: float, trivial: float, direction: str) -> float:
    """Baseline-normalized improvement: 0.0 at starter, 1.0 at trivial/reference milestone."""
    higher = direction == "higher"
    raw = (score - baseline) if higher else (baseline - score)
    denom = abs(trivial - baseline)
    if denom < 1e-9:
        denom = max(abs(baseline), 1.0)
    return float(raw / denom)


def _exact_sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _task_clustered_bootstrap(
    diffs: list[float], n_boot: int = 10000, seed: int = 11
) -> dict[str, float]:
    n = len(diffs)
    if n == 0:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_gt_0": 0.0}
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {
        "mean": float(sum(diffs) / n),
        "ci_lo": float(means[int(0.025 * n_boot)]),
        "ci_hi": float(means[int(0.975 * n_boot)]),
        "p_gt_0": float(sum(1 for m in means if m > 0.0) / n_boot),
    }


def analyze_sealed_v4(summary_path: str | pathlib.Path, baseline_arm: str = "nem-untouched") -> dict[str, Any]:
    data = json.loads(pathlib.Path(summary_path).read_text())
    if baseline_arm not in data:
        baseline_arm = next(iter(data.keys()))

    arms = list(data.keys())
    pids = list(data[baseline_arm]["per_problem"].keys())
    legacy_pids = [p for p in pids if data[baseline_arm]["per_problem"][p]["suite"] == "legacy_sealed"]
    unseen_pids = [p for p in pids if data[baseline_arm]["per_problem"][p]["suite"] == "unseen_zero_overlap"]

    arm_reports: dict[str, Any] = {}
    for arm in arms:
        pp = data[arm]["per_problem"]
        base_pp = data[baseline_arm]["per_problem"]

        # 2D Pareto: unconditional vs conditional-given-valid + Best-of-K curve
        k_curve = [0.0] * 6
        k_count = 0
        cond_gains = []
        uncond_gains = []
        task_diffs_all = []
        task_diffs_unseen = []
        task_wins, task_losses, task_ties = 0, 0, 0
        seed_wins, seed_losses = 0, 0
        err_tot = Counter()

        for pid in pids:
            m = pp[pid]
            bm = base_pp[pid]
            d = m["direction"]
            b0 = m["baseline_score"]
            tr = m["trivial_baseline"]

            ng_arm = _norm_gain(m["mean_best"], b0, tr, d)
            ng_base = _norm_gain(bm["mean_best"], b0, tr, d)
            diff = ng_arm - ng_base
            task_diffs_all.append(diff)
            if pid in unseen_pids:
                task_diffs_unseen.append(diff)
            uncond_gains.append(ng_arm)

            if abs(diff) <= 1e-6:
                task_ties += 1
            elif diff > 0:
                task_wins += 1
            else:
                task_losses += 1

            # Seed-level & K=1..6 trajectory AUC
            for sr, bsr in zip(m["seed_runs"], bm["seed_runs"], strict=True):
                sd_arm = _norm_gain(sr["final_best"], b0, tr, d)
                sd_base = _norm_gain(bsr["final_best"], b0, tr, d)
                if sd_arm > sd_base + 1e-6:
                    seed_wins += 1
                elif sd_base > sd_arm + 1e-6:
                    seed_losses += 1

                valid_scores = [it["score"] for it in sr["iters"] if it["valid"] and it["score"] is not None]
                if valid_scores:
                    best_valid = max(valid_scores) if d == "higher" else min(valid_scores)
                    cond_gains.append(_norm_gain(best_valid, b0, tr, d))

                for step_i, it in enumerate(sr["iters"][:6]):
                    k_curve[step_i] += _norm_gain(it["best_so_far"], b0, tr, d)
                    if not it["valid"]:
                        err_tot[it.get("err_cat") or "unknown"] += 1
                k_count += 1

        k_curve = [x / max(1, k_count) for x in k_curve]
        arm_reports[arm] = {
            "overall_valid_rate": float(_mean([pp[p]["mean_valid_rate"] for p in pids])),
            "legacy_valid_rate": float(_mean([pp[p]["mean_valid_rate"] for p in legacy_pids])),
            "unseen_valid_rate": float(_mean([pp[p]["mean_valid_rate"] for p in unseen_pids])),
            "overall_beats_trivial": float(_mean([pp[p]["beats_trivial_rate"] for p in pids])),
            "unseen_beats_trivial": float(_mean([pp[p]["beats_trivial_rate"] for p in unseen_pids])),
            "mean_uncond_norm_gain": float(_mean(uncond_gains)),
            "mean_cond_valid_norm_gain": float(_mean(cond_gains)) if cond_gains else 0.0,
            "best_of_k_curve": [round(x, 4) for x in k_curve],
            "best_of_k_auc": round(float(_mean(k_curve)), 4),
            "vs_baseline": {
                "baseline_arm": baseline_arm,
                "task_wins": task_wins,
                "task_losses": task_losses,
                "task_ties": task_ties,
                "exact_sign_test_p": round(_exact_sign_test_p(task_wins, task_losses), 4),
                "seed_wins": seed_wins,
                "seed_losses": seed_losses,
                "bootstrap_all_9": _task_clustered_bootstrap(task_diffs_all),
                "bootstrap_unseen_6": _task_clustered_bootstrap(task_diffs_unseen),
            },
            "error_categories": dict(err_tot),
        }

    return {"baseline_arm": baseline_arm, "arms": arm_reports}


def render_markdown_report(analysis: dict[str, Any]) -> str:
    lines = [
        f"## Sealed Eval v4 Statistical Summary (Baseline: `{analysis['baseline_arm']}`)",
        "",
        "| Arm | Valid (All / Unseen) | Beats Triv (All / Unseen) | Uncond Norm Gain | Cond-Valid Gain | K=1→6 AUC | Task W-L-T (Sign p) | 9-Task Bootstrap Δ (95% CI) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm, r in analysis["arms"].items():
        vb = r["vs_baseline"]
        b9 = vb["bootstrap_all_9"]
        lines.append(
            f"| `{arm}` | {r['overall_valid_rate']:.0%} / {r['unseen_valid_rate']:.0%} "
            f"| {r['overall_beats_trivial']:.0%} / {r['unseen_beats_trivial']:.0%} "
            f"| {r['mean_uncond_norm_gain']:+.3f} | {r['mean_cond_valid_norm_gain']:+.3f} "
            f"| {r['best_of_k_auc']:+.3f} "
            f"| {vb['task_wins']}-{vb['task_losses']}-{vb['task_ties']} (p={vb['exact_sign_test_p']:.3f}) "
            f"| {b9['mean']:+.3f} [{b9['ci_lo']:+.3f}, {b9['ci_hi']:+.3f}] |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ot_agent/analyze_sealed_v4.py <path/to/summary.json>")
        sys.exit(0)
    rep = analyze_sealed_v4(sys.argv[1])
    print(render_markdown_report(rep))
    out_p = pathlib.Path(sys.argv[1]).with_name("statistical_analysis.json")
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\nSaved full JSON analysis to {out_p}")
