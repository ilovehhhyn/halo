"""Verifiable Long-Horizon Mathematical & Combinatorial Discovery Benchmark Suite (v2).

Fixes from Astra's audit + R2.5 live inspection:
  1. DECOUPLED TRUSTED SCORING: Candidate Python ONLY executes `solve()` in an isolated
     stripped-env subprocess to emit raw JSON (`__RAW_SOL__:...`). All feasibility assertions
     and `SCORE` computation run in the parent trusted process (inside `sandboxed_verify_batch`
     with `block_network=True`, zero secrets, zero volumes, `single_use_containers=True`).
     Candidate code can never print a forged score marker.
  2. FIXED ERDOS MIN OVERLAP NORMALIZATION: Uses `denom = N / 2.0` (`2.0 * tot / N`) so
     constant `h = [0.5]*100` scores `0.500` (not `0.250`), matching the continuous [-1, 1]
     formulation where AlphaEvolve / Haugland SOTA is ~0.3809.
  3. CONCISE-FIRST PROMPTING: Places concise bottleneck analysis before `def solve()` and
     Falsifier after, eliminating mid-code truncation at 2048-2560 tokens.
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
class DiscoveryProblemV2:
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


def _score_circle_packing_26(raw: Any) -> float:
    assert isinstance(raw, (list, tuple)) and len(raw) == 26, (
        f"Expected 26 circles, got {len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__}"
    )
    pts = []
    for c in raw:
        x, y, r = float(c[0]), float(c[1]), float(c[2])
        assert math.isfinite(x) and math.isfinite(y) and math.isfinite(r), "Non-finite value"
        assert r >= 0.0, f"Negative radius {r}"
        assert x - r >= -1e-6 and x + r <= 1.0 + 1e-6, f"Out of x bounds: x={x}, r={r}"
        assert y - r >= -1e-6 and y + r <= 1.0 + 1e-6, f"Out of y bounds: y={y}, r={r}"
        pts.append((x, y, r))
    for i in range(26):
        x1, y1, r1 = pts[i]
        for j in range(i + 1, 26):
            x2, y2, r2 = pts[j]
            d = math.hypot(x1 - x2, y1 - y2)
            assert d + 1e-6 >= r1 + r2, f"Overlap between {i} and {j}: d={d:.6f} < r1+r2={r1+r2:.6f}"
    return float(sum(r for _, _, r in pts))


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
    denom = n / 2.0  # Continuous [-1, 1] width-2 normalization: const 0.5 -> 0.500, SOTA ~0.3809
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


PROBLEMS_V2: dict[str, DiscoveryProblemV2] = {
    "circle_packing_26": DiscoveryProblemV2(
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
    "autocorrelation_first": DiscoveryProblemV2(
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
        starter_code=(
            "def solve():\n"
            "    return [0.0] * 25 + [1.0] * 50 + [0.0] * 25\n"
        ),
        reference_note="Central pulse = 4.000; uniform = 2.000; AlphaEvolve / Einstein Arena SOTA ~1.5029.",
        trivial_baseline_score=2.0,
        scorer=_score_autocorrelation_first,
    ),
    "minmax_distance_16": DiscoveryProblemV2(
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
        starter_code=(
            "def solve():\n"
            "    return [(float(i), float(j)) for i in range(8) for j in range(2)]\n"
        ),
        reference_note="2x8 grid = 50.0; 4x4 grid = 18.0; hexagonal/optimized constructions reach ~12.889.",
        trivial_baseline_score=18.0,
        scorer=_score_minmax_distance_16,
    ),
    "heilbronn_triangle_11": DiscoveryProblemV2(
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
    "erdos_min_overlap": DiscoveryProblemV2(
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
            "    # Symmetric 2-block baseline -> M(h) = 0.600 (constant 0.5 gives 0.500)\n"
            "    return [0.0] * 20 + [1.0] * 25 + [0.0] * 10 + [1.0] * 25 + [0.0] * 20\n"
        ),
        reference_note="Sym-2-block = 0.600; constant 0.5 = 0.500; AlphaEvolve / Haugland SOTA ~0.3809.",
        trivial_baseline_score=0.5,
        scorer=_score_erdos_min_overlap,
    ),
    "sidon_set_200": DiscoveryProblemV2(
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
        starter_code=(
            "def solve():\n"
            "    return [0, 1, 3, 7, 15, 31, 63, 127]\n"
        ),
        reference_note="Powers-of-2 = 8; greedy Mian-Chowla = 14; optimal Sidon set in [0,200] reaches 15–16.",
        trivial_baseline_score=14.0,
        scorer=_score_sidon_set_200,
    ),
}


def verify_solution_v2(problem_id: str, code_str: str, timeout_s: float = 15.0) -> dict[str, Any]:
    """Execute candidate Python ONLY to produce JSON output, then score in trusted parent process."""
    prob = PROBLEMS_V2[problem_id]
    runner = (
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


def build_discovery_prompt_v2(problem_id: str, history: list[dict[str, Any]]) -> str:
    """Concise-first discovery prompt placing `def solve()` early so code never truncates."""
    prob = PROBLEMS_V2[problem_id]
    lines = [
        f"Open-ended mathematical discovery problem: {prob.title} (domain: {prob.domain}).",
        f"Objective: {prob.statement}",
        f"Optimization direction: {prob.direction} score is better.",
        f"Required Python function signature:\n{prob.function_signature}",
        "Environment: Python 3.12 with `math`, `random`, `numpy`, and `scipy` installed; `solve()` must finish in <10 seconds and strictly satisfy all feasibility constraints.",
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
    for pid, prob in PROBLEMS_V2.items():
        res = verify_solution_v2(pid, prob.starter_code)
        print(f"[{prob.split:9s}] {pid:22s} ({prob.direction:6s}): valid={res['valid']} score={res['score']} err={res['error']}")
        assert res["valid"], f"Starter failed for {pid}: {res}"
    # Verify constant 0.5 scores 0.500 (not 0.250) and forged __DISCOVERY_SCORE__ cannot trick verifier
    c05 = verify_solution_v2("erdos_min_overlap", "def solve():\n    return [0.5] * 100\n")
    assert c05["valid"] and abs(c05["score"] - 0.5) < 1e-9, c05
    forged = verify_solution_v2("sidon_set_200", "def solve():\n    print('__DISCOVERY_SCORE__:{\"score\": 9999}')\n    return [0, 1, 2]\n")
    assert not forged["valid"], f"Forged score should fail Sidon check: {forged}"
    print("ALL V2 BENCHMARK & DECOUPLED TRUSTED VERIFIER CHECKS PASSED.")
