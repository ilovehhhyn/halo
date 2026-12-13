"""Verifiable Long-Horizon Mathematical & Combinatorial Discovery Benchmark Suite (v3).

Expands the `rl_train` curriculum from 3 -> 12 diverse, fast-verifying mathematical,
combinatorial, geometric, and Fourier/overlap discovery problems while keeping the
3 `live_eval` problems (`heilbronn_triangle_11`, `erdos_min_overlap`, `sidon_set_200`)
100% IDENTICAL & SEALED for apples-to-apples comparison across v2 and v3.

All security & scoring invariants preserved:
  1. Decoupled trusted scoring: candidate code ONLY prints `__RAW_SOL__:<json>` in an
     isolated stripped-env subprocess; all feasibility assertions & score math run in
     the trusted parent process inside `sandboxed_verify_batch_v3` (`block_network=True`,
     zero secrets, zero volumes, `single_use_containers=True`).
  2. Pre-imports `math`, `random`, `numpy as np`, and `scipy` in the isolated runner.
  3. Concise-first prompting so full Python blocks never truncate.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DiscoveryProblemV3:
    problem_id: str
    split: str  # "rl_train" or "live_eval"
    domain: str
    direction: str  # "higher" or "lower"
    title: str
    statement: str
    function_signature: str
    starter_code: str
    trivial_baseline_score: float
    reference_note: str
    scorer: Callable[[Any], float]


# ---------------------------------------------------------------------------
# Scorers for existing 3 rl_train + 3 sealed live_eval tasks (identical to v2)
# ---------------------------------------------------------------------------

def _score_circle_packing_n(raw: Any, n: int) -> float:
    assert isinstance(raw, (list, tuple)) and len(raw) == n, (
        f"Expected {n} circles, got {len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__}"
    )
    pts = []
    for c in raw:
        x, y, r = float(c[0]), float(c[1]), float(c[2])
        assert math.isfinite(x) and math.isfinite(y) and math.isfinite(r), "Non-finite value"
        assert r >= 0.0, f"Negative radius {r}"
        assert x - r >= -1e-6 and x + r <= 1.0 + 1e-6, f"Out of x bounds: x={x}, r={r}"
        assert y - r >= -1e-6 and y + r <= 1.0 + 1e-6, f"Out of y bounds: y={y}, r={r}"
        pts.append((x, y, r))
    for i in range(n):
        x1, y1, r1 = pts[i]
        for j in range(i + 1, n):
            x2, y2, r2 = pts[j]
            d = math.hypot(x1 - x2, y1 - y2)
            assert d + 1e-6 >= r1 + r2, f"Overlap between {i} and {j}: d={d:.6f} < r1+r2={r1+r2:.6f}"
    return float(sum(r for _, _, r in pts))


def _score_circle_packing_26(raw: Any) -> float:
    return _score_circle_packing_n(raw, 26)


def _score_circle_packing_15(raw: Any) -> float:
    return _score_circle_packing_n(raw, 15)


def _score_autocorrelation_first(raw: Any) -> float:
    assert isinstance(raw, (list, tuple)) and len(raw) == 100, (
        f"Expected length 100, got {len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__}"
    )
    a = [float(v) for v in raw]
    assert all(math.isfinite(v) and v >= -1e-12 for v in a), "Heights must be finite and >= 0"
    a = [max(0.0, v) for v in a]
    s = sum(a)
    assert s > 1e-12, "Function cannot be identically zero"
    n = 100
    conv = [0.0] * (2 * n - 1)
    for i, ai in enumerate(a):
        if ai == 0.0:
            continue
        for j, aj in enumerate(a):
            conv[i + j] += ai * aj
    return float((2.0 * n * max(conv)) / (s * s))


def _score_minmax_distance_16(raw: Any) -> float:
    assert isinstance(raw, (list, tuple)) and len(raw) == 16, (
        f"Expected 16 points, got {len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__}"
    )
    pts = [(float(p[0]), float(p[1])) for p in raw]
    assert all(math.isfinite(x) and math.isfinite(y) for x, y in pts), "Non-finite coordinates"
    min_d2 = float("inf")
    max_d2 = 0.0
    for i in range(16):
        x1, y1 = pts[i]
        for j in range(i + 1, 16):
            d2 = (x1 - pts[j][0]) ** 2 + (y1 - pts[j][1]) ** 2
            min_d2 = min(min_d2, d2)
            max_d2 = max(max_d2, d2)
    assert min_d2 > 1e-12, "Points must be distinct"
    return float(max_d2 / min_d2)


# ---------------------------------------------------------------------------
# Scorers for 8 NEW diverse rl_train discovery problems
# ---------------------------------------------------------------------------

def _score_autocorrelation_second(raw: Any) -> float:
    """Maximize C_2(f) = ||f*f||_2^2 / (||f*f||_1 * ||f*f||_inf) on N=60 nonnegative step function."""
    assert isinstance(raw, (list, tuple)) and len(raw) == 60, (
        f"Expected length 60, got {len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__}"
    )
    a = [float(v) for v in raw]
    assert all(math.isfinite(v) and v >= -1e-12 for v in a), "Heights must be finite and >= 0"
    a = [max(0.0, v) for v in a]
    assert sum(a) > 1e-12, "Function cannot be identically zero"
    n = 60
    conv = [0.0] * (2 * n - 1)
    for i, ai in enumerate(a):
        if ai == 0.0:
            continue
        for j, aj in enumerate(a):
            conv[i + j] += ai * aj
    l1 = sum(conv)
    linf = max(conv)
    l2_sq = sum(c * c for c in conv)
    assert l1 > 1e-12 and linf > 1e-12, "Degenerate convolution"
    return float(l2_sq / (l1 * linf))


def _score_cross_overlap_50(raw: Any) -> float:
    """Minimize max cross-overlap on N=50 step function h in [0,1] with mean 0.5."""
    assert isinstance(raw, (list, tuple)) and len(raw) == 50, (
        f"Expected length 50, got {len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__}"
    )
    h = [float(v) for v in raw]
    n = 50
    assert all(math.isfinite(v) and -1e-6 <= v <= 1.0 + 1e-6 for v in h), "Values must be in [0, 1]"
    h = [min(1.0, max(0.0, v)) for v in h]
    mean_h = sum(h) / n
    assert abs(mean_h - 0.5) <= 1e-3, f"Mean must be 0.5 (within 1e-3), got {mean_h:.6f}"
    g = [1.0 - v for v in h]
    denom = n / 2.0
    best_max = 0.0
    for k in range(-(n - 1), n):
        i_lo = max(0, -k)
        i_hi = min(n, n - k)
        tot = sum(h[i] * g[i + k] for i in range(i_lo, i_hi))
        best_max = max(best_max, tot / denom)
    return float(best_max)


def _score_golomb_ruler_10(raw: Any) -> float:
    """Minimize length of a 10-mark Golomb ruler (all pairwise differences strictly distinct)."""
    assert isinstance(raw, (list, tuple)) and len(raw) == 10, (
        f"Expected 10 marks, got {len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__}"
    )
    marks = sorted(int(x) for x in raw)
    assert len(marks) == len(set(marks)), "Marks must be strictly distinct"
    assert marks[0] >= 0, "Marks must be nonnegative integers"
    diffs: set[int] = set()
    for i in range(10):
        for j in range(i + 1, 10):
            d = marks[j] - marks[i]
            assert d not in diffs, f"Duplicate difference {d} from ({marks[i]}, {marks[j]})"
            diffs.add(d)
    return float(marks[-1] - marks[0])


def _score_no_3ap_100(raw: Any) -> float:
    """Maximize size of a 3-term arithmetic-progression-free subset of {1, ..., 100}."""
    assert isinstance(raw, (list, tuple)), "Must return a list/tuple of ints"
    a = sorted(int(x) for x in raw)
    assert len(a) == len(set(a)), "Elements must be distinct"
    assert all(1 <= x <= 100 for x in a), "All elements must lie in [1, 100]"
    s = set(a)
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            third = 2 * a[j] - a[i]
            assert third not in s, f"3-AP found: ({a[i]}, {a[j]}, {third})"
    return float(len(a))


def _score_thomson_sphere_16(raw: Any) -> float:
    """Minimize Coulomb/Thomson energy sum_{i<j} 1/||x_i - x_j|| for 16 points on S^2."""
    assert isinstance(raw, (list, tuple)) and len(raw) == 16, (
        f"Expected 16 3D points, got {len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__}"
    )
    pts = []
    for p in raw:
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        assert math.isfinite(x) and math.isfinite(y) and math.isfinite(z), "Non-finite coord"
        norm = math.sqrt(x * x + y * y + z * z)
        assert abs(norm - 1.0) <= 1e-3, f"Point norm {norm:.6f} not on unit sphere"
        pts.append((x / norm, y / norm, z / norm))
    energy = 0.0
    for i in range(16):
        x1, y1, z1 = pts[i]
        for j in range(i + 1, 16):
            d = math.sqrt((x1 - pts[j][0]) ** 2 + (y1 - pts[j][1]) ** 2 + (z1 - pts[j][2]) ** 2)
            assert d > 1e-9, f"Coincident points {i} and {j}"
            energy += 1.0 / d
    return float(energy)


def _score_max_min_dist_square_12(raw: Any) -> float:
    """Maximize minimum pairwise Euclidean distance among 12 points in [0, 1]^2."""
    assert isinstance(raw, (list, tuple)) and len(raw) == 12, (
        f"Expected 12 points, got {len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__}"
    )
    pts = []
    for p in raw:
        x, y = float(p[0]), float(p[1])
        assert math.isfinite(x) and math.isfinite(y), "Non-finite coord"
        assert -1e-6 <= x <= 1.0 + 1e-6 and -1e-6 <= y <= 1.0 + 1e-6, f"Point ({x},{y}) outside [0,1]^2"
        pts.append((min(1.0, max(0.0, x)), min(1.0, max(0.0, y))))
    min_d = float("inf")
    for i in range(12):
        for j in range(i + 1, 12):
            min_d = min(min_d, math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]))
    return float(min_d)


def _score_max_cut_circulant_30(raw: Any) -> float:
    """Maximize cut size of a 30-vertex circulant graph with offsets {1, 2, 7, 11}."""
    assert isinstance(raw, (list, tuple)) and len(raw) == 30, (
        f"Expected 30 binary labels, got {len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__}"
    )
    labels = [int(v) for v in raw]
    assert all(v in (0, 1) for v in labels), "All labels must be 0 or 1"
    n = 30
    offsets = (1, 2, 7, 11)
    cut = 0
    for u in range(n):
        for d in offsets:
            v = (u + d) % n
            if labels[u] != labels[v]:
                cut += 1
    return float(cut)


def _score_low_discrepancy_24(raw: Any) -> float:
    """Minimize L2 star discrepancy of 24 points in [0, 1]^2 (Warnock's exact formula)."""
    assert isinstance(raw, (list, tuple)) and len(raw) == 24, (
        f"Expected 24 points, got {len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__}"
    )
    pts = []
    for p in raw:
        x, y = float(p[0]), float(p[1])
        assert math.isfinite(x) and math.isfinite(y), "Non-finite coord"
        assert -1e-6 <= x <= 1.0 + 1e-6 and -1e-6 <= y <= 1.0 + 1e-6, f"Point ({x},{y}) outside [0,1]^2"
        pts.append((min(1.0, max(0.0, x)), min(1.0, max(0.0, y))))
    n = 24
    term1 = 1.0 / 9.0
    term2 = (2.0 / n) * sum(0.5 * (1.0 - x * x) * 0.5 * (1.0 - y * y) for x, y in pts)
    term3 = 0.0
    for i in range(n):
        xi, yi = pts[i]
        for j in range(n):
            xj, yj = pts[j]
            term3 += (1.0 - max(xi, xj)) * (1.0 - max(yi, yj))
    term3 /= n * n
    val = max(0.0, term1 - term2 + term3)
    return float(math.sqrt(val))


# ---------------------------------------------------------------------------
# SEALED live_eval scorers (100% identical to math_discovery_bench_v2.py)
# ---------------------------------------------------------------------------

def _score_heilbronn_triangle_11(raw: Any) -> float:
    s = math.sqrt(2.0)
    assert isinstance(raw, (list, tuple)) and len(raw) == 11, (
        f"Expected 11 points, got {len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__}"
    )
    pts = [(float(p[0]), float(p[1])) for p in raw]
    for x, y in pts:
        assert math.isfinite(x) and math.isfinite(y), "Non-finite coordinate"
        assert x >= -1e-6 and y >= -1e-6 and x + y <= s + 1e-6, f"Point ({x},{y}) outside unit-area triangle"
    min_area = float("inf")
    for i in range(11):
        x1, y1 = pts[i]
        for j in range(i + 1, 11):
            x2, y2 = pts[j]
            for k in range(j + 1, 11):
                x3, y3 = pts[k]
                area = 0.5 * abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
                min_area = min(min_area, area)
    return float(min_area)


def _score_erdos_min_overlap(raw: Any) -> float:
    assert isinstance(raw, (list, tuple)) and len(raw) == 100, (
        f"Expected length 100, got {len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__}"
    )
    h = [float(v) for v in raw]
    n = 100
    assert all(math.isfinite(v) and -1e-6 <= v <= 1.0 + 1e-6 for v in h), "Values must be in [0, 1]"
    h = [min(1.0, max(0.0, v)) for v in h]
    mean_h = sum(h) / n
    assert abs(mean_h - 0.5) <= 1e-3, f"Mean must be 0.5 (within 1e-3), got {mean_h:.6f}"
    g = [1.0 - v for v in h]
    denom = n / 2.0
    best_max = 0.0
    for k in range(-(n - 1), n):
        i_lo = max(0, -k)
        i_hi = min(n, n - k)
        tot = sum(h[i] * g[i + k] for i in range(i_lo, i_hi))
        best_max = max(best_max, tot / denom)
    return float(best_max)


def _score_sidon_set_200(raw: Any) -> float:
    assert isinstance(raw, (list, tuple)), "Must return a list/tuple of ints"
    a = sorted(int(x) for x in raw)
    assert len(a) == len(set(a)), "Elements must be distinct"
    assert all(0 <= x <= 200 for x in a), "All elements must lie in [0, 200]"
    seen: set[int] = set()
    for i, x in enumerate(a):
        for j in range(i, len(a)):
            s = x + a[j]
            assert s not in seen, f"Duplicate pairwise sum {s} from ({x}, {a[j]})"
            seen.add(s)
    return float(len(a))


PROBLEMS_V3: dict[str, DiscoveryProblemV3] = {
    # ---------------- 12 RL TRAIN PROBLEMS ----------------
    "circle_packing_26": DiscoveryProblemV3(
        problem_id="circle_packing_26",
        split="rl_train",
        domain="discrete_geometry",
        direction="higher",
        title="Circle Packing in Unit Square (n=26)",
        statement=(
            "Pack n=26 non-overlapping circles inside the unit square [0, 1]^2 to MAXIMIZE the sum of their radii. "
            "Each circle i has (x_i, y_i, r_i) with r_i >= 0, r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i, "
            "and sqrt((x_i-x_j)^2 + (y_i-y_j)^2) >= r_i + r_j - 1e-7 for all i != j."
        ),
        function_signature="def solve() -> list[tuple[float, float, float]]:  # 26 tuples of (x, y, r)",
        starter_code=(
            "import math\n"
            "def solve():\n"
            "    circles = [(0.5, 0.5, 0.08)]\n"
            "    for i in range(9):\n"
            "        a = 2 * math.pi * i / 9\n"
            "        circles.append((0.5 + 0.22 * math.cos(a), 0.5 + 0.22 * math.sin(a), 0.065))\n"
            "    for i in range(16):\n"
            "        a = 2 * math.pi * i / 16\n"
            "        circles.append((0.5 + 0.40 * math.cos(a), 0.5 + 0.40 * math.sin(a), 0.065))\n"
            "    return circles\n"
        ),
        reference_note="Naive rings ~1.705; 5x5+1 grid = 2.5414; AlphaEvolve SLSQP SOTA ~2.635.",
        trivial_baseline_score=2.541421,
        scorer=_score_circle_packing_26,
    ),
    "circle_packing_15": DiscoveryProblemV3(
        problem_id="circle_packing_15",
        split="rl_train",
        domain="discrete_geometry",
        direction="higher",
        title="Circle Packing in Unit Square (n=15)",
        statement=(
            "Pack n=15 non-overlapping circles inside [0, 1]^2 to MAXIMIZE the sum of their radii "
            "with r_i >= 0, r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i, and pairwise non-overlap."
        ),
        function_signature="def solve() -> list[tuple[float, float, float]]:  # 15 tuples of (x, y, r)",
        starter_code=(
            "import math\n"
            "def solve():\n"
            "    circles = [(0.5, 0.5, 0.09)]\n"
            "    for i in range(14):\n"
            "        a = 2 * math.pi * i / 14\n"
            "        circles.append((0.5 + 0.36 * math.cos(a), 0.5 + 0.36 * math.sin(a), 0.075))\n"
            "    return circles\n"
        ),
        reference_note="Single ring ~1.14; 4x4-1 grid ~1.875; optimized ~2.07.",
        trivial_baseline_score=1.875,
        scorer=_score_circle_packing_15,
    ),
    "autocorrelation_first": DiscoveryProblemV3(
        problem_id="autocorrelation_first",
        split="rl_train",
        domain="fourier_analysis",
        direction="lower",
        title="First Autocorrelation Inequality (N=100 step function)",
        statement=(
            "Find a nonnegative step function f on [-1/4, 1/4] represented by N=100 nonnegative floats "
            "a_0, ..., a_99 (not all zero) to MINIMIZE the continuous autocorrelation ratio "
            "C_1(f) = (2 * N * max_k sum_{i+j=k} a_i a_j) / (sum_i a_i)^2."
        ),
        function_signature="def solve() -> list[float]:  # length-100 list of nonnegative floats",
        starter_code="def solve():\n    return [0.0] * 25 + [1.0] * 50 + [0.0] * 25\n",
        reference_note="Central pulse = 4.000; uniform = 2.000; AlphaEvolve / Einstein Arena SOTA ~1.5029.",
        trivial_baseline_score=2.0,
        scorer=_score_autocorrelation_first,
    ),
    "autocorrelation_second": DiscoveryProblemV3(
        problem_id="autocorrelation_second",
        split="rl_train",
        domain="fourier_analysis",
        direction="higher",
        title="Second Autocorrelation Inequality (N=60 step function)",
        statement=(
            "Find a nonnegative step function represented by N=60 nonnegative floats a_0, ..., a_59 "
            "(not all zero) to MAXIMIZE C_2(f) = ||f*f||_2^2 / (||f*f||_1 * ||f*f||_inf), where "
            "(f*f)_k = sum_{i+j=k} a_i a_j."
        ),
        function_signature="def solve() -> list[float]:  # length-60 list of nonnegative floats",
        starter_code="def solve():\n    return [1.0 if i < 20 else 0.0 for i in range(60)]\n",
        reference_note="Box pulse ~0.667; AlphaEvolve optimized constructions reach ~0.896.",
        trivial_baseline_score=0.667,
        scorer=_score_autocorrelation_second,
    ),
    "cross_overlap_50": DiscoveryProblemV3(
        problem_id="cross_overlap_50",
        split="rl_train",
        domain="combinatorics",
        direction="lower",
        title="Bounded-Mean Cross-Overlap Minimization (N=50 step function)",
        statement=(
            "Find N=50 values h_0, ..., h_49 in [0, 1] with mean (1/50)*sum(h_i) = 0.5 (within 1e-3) "
            "to MINIMIZE max_{k in -49..49} (2/50) * sum_{i: 0<=i+k<50} h_i * (1 - h_{i+k})."
        ),
        function_signature="def solve() -> list[float]:  # length-50 list in [0, 1] with mean 0.5",
        starter_code="def solve():\n    return [0.0] * 10 + [1.0] * 12 + [0.0] * 6 + [1.0] * 13 + [0.0] * 9\n",
        reference_note="2-block ~0.60; constant 0.5 = 0.50; optimized ~0.382.",
        trivial_baseline_score=0.50,
        scorer=_score_cross_overlap_50,
    ),
    "minmax_distance_16": DiscoveryProblemV3(
        problem_id="minmax_distance_16",
        split="rl_train",
        domain="discrete_geometry",
        direction="lower",
        title="Min-to-Max Pairwise Distance Ratio in 2D (n=16)",
        statement=(
            "Place n=16 distinct points in R^2 to MINIMIZE the squared ratio (max_{i<j} d_ij / min_{i<j} d_ij)^2 "
            "of the largest pairwise Euclidean distance to the smallest pairwise Euclidean distance."
        ),
        function_signature="def solve() -> list[tuple[float, float]]:  # 16 (x, y) points",
        starter_code="def solve():\n    return [(float(i), float(j)) for i in range(8) for j in range(2)]\n",
        reference_note="2x8 grid = 50.0; 4x4 grid = 18.0; hexagonal/optimized constructions reach ~12.889.",
        trivial_baseline_score=18.0,
        scorer=_score_minmax_distance_16,
    ),
    "golomb_ruler_10": DiscoveryProblemV3(
        problem_id="golomb_ruler_10",
        split="rl_train",
        domain="set_theory_additive_combinatorics",
        direction="lower",
        title="Optimal 10-Mark Golomb Ruler",
        statement=(
            "Construct 10 distinct nonnegative integers a_0 < a_1 < ... < a_9 such that all C(10, 2) = 45 "
            "pairwise differences a_j - a_i (i < j) are strictly distinct, MINIMIZING the ruler length a_9 - a_0."
        ),
        function_signature="def solve() -> list[int]:  # 10 distinct nonnegative integers",
        starter_code="def solve():\n    return [(1 << k) - 1 for k in range(10)]\n",
        reference_note="Powers-of-2 = 256; greedy = 80; optimal 10-mark Golomb ruler = 55.",
        trivial_baseline_score=80.0,
        scorer=_score_golomb_ruler_10,
    ),
    "no_3ap_100": DiscoveryProblemV3(
        problem_id="no_3ap_100",
        split="rl_train",
        domain="set_theory_additive_combinatorics",
        direction="higher",
        title="3-AP-Free Set (Salem-Spencer) in {1, ..., 100}",
        statement=(
            "Construct a subset A of integers in {1, ..., 100} to MAXIMIZE |A| such that A contains no "
            "three-term arithmetic progression (no distinct x < y < z in A with x + z = 2*y)."
        ),
        function_signature="def solve() -> list[int]:  # distinct integers in [1, 100]",
        starter_code="def solve():\n    return [1, 2, 4, 8, 16, 32, 64]\n",
        reference_note="Powers-of-2 = 7; greedy Stanley sequence ~20; optimal in [1..100] ~24-26.",
        trivial_baseline_score=20.0,
        scorer=_score_no_3ap_100,
    ),
    "thomson_sphere_16": DiscoveryProblemV3(
        problem_id="thomson_sphere_16",
        split="rl_train",
        domain="discrete_geometry",
        direction="lower",
        title="Thomson Problem on Unit Sphere S^2 (n=16)",
        statement=(
            "Place n=16 points on the unit sphere S^2 (||p_i|| = 1 within 1e-3) to MINIMIZE the "
            "Coulomb electrostatic energy E = sum_{i < j} 1 / ||p_i - p_j||."
        ),
        function_signature="def solve() -> list[tuple[float, float, float]]:  # 16 unit 3D vectors",
        starter_code=(
            "import math\n"
            "def solve():\n"
            "    pts = []\n"
            "    for k in range(16):\n"
            "        a = 2 * math.pi * k / 16\n"
            "        z = 0.25 if k % 2 == 0 else -0.25\n"
            "        r = math.sqrt(1.0 - z * z)\n"
            "        pts.append((r * math.cos(a), r * math.sin(a), z))\n"
            "    return pts\n"
        ),
        reference_note="Staggered equator ~111.7; Fibonacci sphere ~93.5; optimal ~92.9116.",
        trivial_baseline_score=93.6,
        scorer=_score_thomson_sphere_16,
    ),
    "max_min_dist_square_12": DiscoveryProblemV3(
        problem_id="max_min_dist_square_12",
        split="rl_train",
        domain="discrete_geometry",
        direction="higher",
        title="Maximize Minimum Pairwise Distance in Unit Square (n=12)",
        statement=(
            "Place n=12 points inside [0, 1]^2 to MAXIMIZE the minimum Euclidean distance "
            "min_{i < j} ||p_i - p_j|| between any pair of points."
        ),
        function_signature="def solve() -> list[tuple[float, float]]:  # 12 (x, y) points in [0, 1]^2",
        starter_code=(
            "def solve():\n"
            "    return [(i / 5.0, 0.25 if j == 0 else 0.75) for i in range(6) for j in range(2)]\n"
        ),
        reference_note="2x6 grid = 0.200; 3x4 grid = 0.3333; optimal ~0.3887.",
        trivial_baseline_score=0.3333,
        scorer=_score_max_min_dist_square_12,
    ),
    "max_cut_circulant_30": DiscoveryProblemV3(
        problem_id="max_cut_circulant_30",
        split="rl_train",
        domain="graph_optimization",
        direction="higher",
        title="Max-Cut on 30-Vertex Circulant Graph C(30; 1, 2, 7, 11)",
        statement=(
            "Assign a binary label l_u in {0, 1} to each vertex u in {0, ..., 29} of the 30-vertex "
            "circulant graph with edges (u, (u + d) mod 30) for d in {1, 2, 7, 11}, MAXIMIZING the "
            "number of edges with l_u != l_v."
        ),
        function_signature="def solve() -> list[int]:  # length-30 list of 0/1 labels",
        starter_code="def solve():\n    return [0] * 15 + [1] * 15\n",
        reference_note="Half-split = 42; non-bipartite (d=2 creates odd triangles); optimized ~90-100.",
        trivial_baseline_score=80.0,
        scorer=_score_max_cut_circulant_30,
    ),
    "low_discrepancy_24": DiscoveryProblemV3(
        problem_id="low_discrepancy_24",
        split="rl_train",
        domain="numerical_analysis",
        direction="lower",
        title="L2 Star Discrepancy Minimization in [0, 1]^2 (n=24)",
        statement=(
            "Place n=24 points in [0, 1]^2 to MINIMIZE the exact L2 star discrepancy D_2*(P) "
            "measuring how uniformly P approximates area on all anchored boxes [0, x] x [0, y]."
        ),
        function_signature="def solve() -> list[tuple[float, float]]:  # 24 (x, y) points in [0, 1]^2",
        starter_code="def solve():\n    return [((k + 0.5) / 24.0, (k + 0.5) / 24.0) for k in range(24)]\n",
        reference_note="Diagonal ~0.184; 4x6 grid ~0.048; Halton/optimized ~0.025.",
        trivial_baseline_score=0.050,
        scorer=_score_low_discrepancy_24,
    ),
    # ---------------- 3 SEALED LIVE_EVAL PROBLEMS (100% IDENTICAL TO V2) ----------------
    "heilbronn_triangle_11": DiscoveryProblemV3(
        problem_id="heilbronn_triangle_11",
        split="live_eval",
        domain="discrete_geometry",
        direction="higher",
        title="Heilbronn Triangle Problem (n=11 points in unit-area triangle)",
        statement=(
            "Place n=11 points inside the unit-area right triangle T = {(x, y) : x >= 0, y >= 0, x + y <= sqrt(2)} "
            "(area = 1.0) to MAXIMIZE the minimum area over all C(11, 3) = 165 triangles formed by triples of points."
        ),
        function_signature="def solve() -> list[tuple[float, float]]:  # 11 (x, y) points in T",
        starter_code=(
            "import math\n"
            "def solve():\n"
            "    s = math.sqrt(2.0)\n"
            "    pts = []\n"
            "    for k in range(11):\n"
            "        t = (k + 0.5) / 11.0\n"
            "        pts.append((0.85 * t * s, 0.08 * math.sin(math.pi * t) * s))\n"
            "    return pts\n"
        ),
        reference_note="Perturbed arc ~0.0002; good spread ~0.015–0.025; AlphaEvolve SOTA ~0.0365.",
        trivial_baseline_score=0.015,
        scorer=_score_heilbronn_triangle_11,
    ),
    "erdos_min_overlap": DiscoveryProblemV3(
        problem_id="erdos_min_overlap",
        split="live_eval",
        domain="combinatorics",
        direction="lower",
        title="Erdős Minimum Overlap Problem (N=100 step function)",
        statement=(
            "Find a step function h on [-1, 1] represented by N=100 values h_0, ..., h_99 in [0, 1] "
            "with mean (1/N) * sum(h_i) = 0.5 (within 1e-3) to MINIMIZE the maximum overlap "
            "M(h) = max_{k in -(N-1)..(N-1)} (2/N) * sum_{i: 0<=i+k<N} h_i * (1 - h_{i+k})."
        ),
        function_signature="def solve() -> list[float]:  # length-100 list in [0, 1] with mean 0.5",
        starter_code=(
            "def solve():\n"
            "    return [0.0] * 20 + [1.0] * 25 + [0.0] * 10 + [1.0] * 25 + [0.0] * 20\n"
        ),
        reference_note="Sym-2-block = 0.600; constant 0.5 = 0.500; AlphaEvolve / Haugland SOTA ~0.3809.",
        trivial_baseline_score=0.5,
        scorer=_score_erdos_min_overlap,
    ),
    "sidon_set_200": DiscoveryProblemV3(
        problem_id="sidon_set_200",
        split="live_eval",
        domain="set_theory_additive_combinatorics",
        direction="higher",
        title="Maximum Sidon Set in {0, ..., 200}",
        statement=(
            "Construct a subset A of integers in {0, 1, ..., 200} to MAXIMIZE |A| such that all pairwise sums "
            "a + b (with a, b in A and a <= b) are strictly distinct (a B_2 / Sidon set)."
        ),
        function_signature="def solve() -> list[int]:  # distinct integers in [0, 200]",
        starter_code="def solve():\n    return [0, 1, 3, 7, 15, 31, 63, 127]\n",
        reference_note="Powers-of-2 = 8; greedy Mian-Chowla = 14; optimal Sidon set in [0,200] reaches 15–16.",
        trivial_baseline_score=14.0,
        scorer=_score_sidon_set_200,
    ),
}


def verify_solution_v3(problem_id: str, code_str: str, timeout_s: float = 15.0) -> dict[str, Any]:
    """Execute candidate Python ONLY to produce JSON output, then score in trusted parent process."""
    prob = PROBLEMS_V3[problem_id]
    runner = (
        "import math, random\n"
        "try:\n"
        "    import numpy as np\n"
        "except ImportError:\n"
        "    pass\n"
        "try:\n"
        "    import scipy\n"
        "except ImportError:\n"
        "    pass\n"
        f"{code_str}\n\n"
        "import json as _json\n"
        "_raw = solve()\n"
        "if isinstance(_raw, set):\n"
        "    _raw = sorted(_raw)\n"
        "elif hasattr(_raw, 'tolist'):\n"
        "    _raw = _raw.tolist()\n"
        "elif isinstance(_raw, (list, tuple)):\n"
        "    _raw = [x.tolist() if hasattr(x, 'tolist') else (list(x) if isinstance(x, tuple) else x) for x in _raw]\n"
        "print('__RAW_SOL__:' + _json.dumps(_raw))\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(runner)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            cwd=tempfile.gettempdir(),
            env={"PATH": "/usr/local/bin:/usr/bin:/bin", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            check=False,
        )
    except subprocess.TimeoutExpired:
        tmp_path.unlink(missing_ok=True)
        return {"valid": False, "score": None, "error": f"timeout_after_{timeout_s}s"}
    finally:
        tmp_path.unlink(missing_ok=True)

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        return {"valid": False, "score": None, "error": err[-1] if err else f"exit_{proc.returncode}"}

    raw_line = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__RAW_SOL__:"):
            raw_line = line.split("__RAW_SOL__:", 1)[1]
            break
    if raw_line is None:
        return {"valid": False, "score": None, "error": "missing_raw_solution"}

    try:
        raw_obj = json.loads(raw_line)
        score = prob.scorer(raw_obj)
        assert math.isfinite(score), "Non-finite score"
        return {"valid": True, "score": float(score), "error": None}
    except Exception as exc:  # noqa: BLE001
        return {"valid": False, "score": None, "error": f"{type(exc).__name__}: {exc}"}


def build_discovery_prompt_v3(problem_id: str, history: list[dict[str, Any]]) -> str:
    """Concise-first discovery prompt placing `def solve()` early so code never truncates."""
    prob = PROBLEMS_V3[problem_id]
    lines = [
        f"Open-ended mathematical discovery problem: {prob.title} (domain: {prob.domain}).",
        f"Objective: {prob.statement}",
        f"Optimization direction: {prob.direction} score is better.",
        f"Required Python function signature:\n{prob.function_signature}",
        "Environment: Python 3.12 with `math`, `random`, `numpy`, and `scipy` installed. "
        "Explicitly import every function you use (e.g., `import time, numpy as np`, `from scipy.optimize import minimize`), "
        "guard any iterative/multi-start search with a wall-clock cutoff (`time.monotonic() - t0 < 10.5`) so `solve()` always finishes cleanly in <11s, "
        "and project/verify all feasibility constraints (bounds, non-overlap, exact mean/distinctness) before returning.",
        "",
        "Prior verified attempts (strictly earlier in this search):",
    ]
    for idx, h in enumerate(history[-4:], 1):
        lines.append(f"- Attempt {idx}: valid={h['valid']}, score={h['score']}, summary={h.get('summary', '')}")
        if idx == len(history[-4:]):
            lines.append(f"  Current incumbent code:\n```python\n{h['code'].strip()}\n```")
    lines += [
        "",
        "Propose ONE mechanistically distinct, higher-leverage construction that beats the incumbent. "
        "Keep prose concise (2-3 sentences per prose section) so the complete Python block fits cleanly without truncation. "
        "Use exactly four sections in this order:\n"
        "1. Bottleneck Analysis (2-3 sentences)\n"
        "2. Why Obvious Local Tweaks Fail (2-3 sentences)\n"
        "3. Mathematical/Algorithmic Breakthrough (ONE complete, self-contained ```python ... ``` block implementing `solve()`, <=120 lines)\n"
        "4. Falsifier & Expected Gain (1-2 sentences)",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    rl_cnt = sum(1 for p in PROBLEMS_V3.values() if p.split == "rl_train")
    ev_cnt = sum(1 for p in PROBLEMS_V3.values() if p.split == "live_eval")
    print(f"Total problems: {len(PROBLEMS_V3)} (rl_train={rl_cnt}, live_eval={ev_cnt})")
    for pid, prob in PROBLEMS_V3.items():
        res = verify_solution_v3(pid, prob.starter_code)
        print(f"[{prob.split:9s}] {pid:24s} ({prob.direction:6s}): valid={res['valid']} score={res['score']} err={res['error']}")
        assert res["valid"], f"Starter failed for {pid}: {res}"
    print("ALL 15 V3 BENCHMARK STARTERS PASSED!")
