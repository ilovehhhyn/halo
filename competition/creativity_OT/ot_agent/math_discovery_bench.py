"""Verifiable Long-Horizon Mathematical & Combinatorial Discovery Benchmark Suite (Round 2.5).

Six open-ended, deterministically verifiable optimization/discovery problems inspired by
AlphaEvolve (google-deepmind/alphaevolve) and Einstein Arena (togethercomputer/erdos-minimum-overlap).

Round 2.5 upgrades:
  1. Calibrated weaker starter baselines so 30B rollouts achieve rich, graded, verified
     improvements (fixing Round 2's 0/18 improvement issue):
       - circle_packing_26: naive concentric rings (~1.72) -> grid (~2.38) -> SLSQP (~2.635)
       - autocorrelation_first: spiky 2-block step (~3.20) -> uniform (2.00) -> SOTA (~1.503)
       - minmax_distance_16: naive 2x8 rectangle (50.0) -> 4x4 grid (18.0) -> SOTA (~12.89)
       - heilbronn_triangle_11: naive jittered line (~0.001) -> spread (~0.015) -> SOTA (~0.0365)
       - erdos_min_overlap: half-block (0.500) -> symmetric wave (~0.42) -> SOTA (~0.381)
       - sidon_set_200: powers-of-2 sparse set (size 8) -> greedy (14) -> algebraic/search (15–16)
  2. Strict subprocess isolation: stripped `env={"PATH": "/usr/local/bin:/usr/bin:/bin"}`,
     15s timeout, isolated tempdir CWD (and always invoked inside a zero-secret, zero-volume,
     `block_network=True` Modal CPU sandbox container!).
  3. Clear `numpy`/`scipy` availability and exact return-shape + normalization hints in prompts.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DiscoveryProblem:
    problem_id: str
    split: str  # "rl_train" or "live_eval"
    domain: str
    direction: str  # "higher" or "lower"
    title: str
    statement: str
    function_signature: str
    starter_code: str
    reference_note: str
    verifier_code: str


PROBLEMS: dict[str, DiscoveryProblem] = {
    "circle_packing_26": DiscoveryProblem(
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
            "    # Naive concentric rings baseline (~1.72)\n"
            "    circles = [(0.5, 0.5, 0.08)]\n"
            "    for i in range(9):\n"
            "        a = 2 * math.pi * i / 9\n"
            "        circles.append((0.5 + 0.22 * math.cos(a), 0.5 + 0.22 * math.sin(a), 0.065))\n"
            "    for i in range(16):\n"
            "        a = 2 * math.pi * i / 16\n"
            "        circles.append((0.5 + 0.40 * math.cos(a), 0.5 + 0.40 * math.sin(a), 0.065))\n"
            "    return circles\n"
        ),
        reference_note="Naive rings ~1.71; 5x5 grid ~2.38; AlphaEvolve / OpenEvolve SLSQP SOTA ~2.635.",
        verifier_code="""
import math
res = solve()
assert isinstance(res, (list, tuple)) and len(res) == 26, f"Expected 26 circles, got {len(res) if isinstance(res, (list, tuple)) else type(res)}"
pts = []
for c in res:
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
SCORE = sum(r for _, _, r in pts)
""",
    ),
    "autocorrelation_first": DiscoveryProblem(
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
            "    # Naive concentrated central pulse gives C1 = 4.0\n"
            "    return [0.0] * 25 + [1.0] * 50 + [0.0] * 25\n"
        ),
        reference_note="Central pulse = 4.000; uniform = 2.000; AlphaEvolve / Einstein Arena SOTA ~1.5029.",
        verifier_code="""
import math
a = [float(v) for v in solve()]
N = 100
assert len(a) == N, f"Expected length {N}, got {len(a)}"
assert all(math.isfinite(v) and v >= -1e-12 for v in a), "Heights must be finite and >= 0"
a = [max(0.0, v) for v in a]
s = sum(a)
assert s > 1e-12, "Function cannot be identically zero"
conv = [0.0] * (2 * N - 1)
for i in range(N):
    ai = a[i]
    if ai == 0.0:
        continue
    for j in range(N):
        conv[i + j] += ai * a[j]
SCORE = (2.0 * N * max(conv)) / (s * s)
""",
    ),
    "minmax_distance_16": DiscoveryProblem(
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
            "    # Naive 2x8 rectangular grid: max_d^2 = 50, min_d^2 = 1 -> ratio^2 = 50.0\n"
            "    return [(float(i), float(j)) for i in range(8) for j in range(2)]\n"
        ),
        reference_note="2x8 grid = 50.0; 4x4 grid = 18.0; hexagonal/optimized constructions reach ~12.889 (Einstein Arena SOTA).",
        verifier_code="""
import math
pts = [(float(p[0]), float(p[1])) for p in solve()]
assert len(pts) == 16, f"Expected 16 points, got {len(pts)}"
assert all(math.isfinite(x) and math.isfinite(y) for x, y in pts), "Non-finite coordinates"
min_d2 = float("inf")
max_d2 = 0.0
for i in range(16):
    x1, y1 = pts[i]
    for j in range(i + 1, 16):
        d2 = (x1 - pts[j][0]) ** 2 + (y1 - pts[j][1]) ** 2
        if d2 < min_d2:
            min_d2 = d2
        if d2 > max_d2:
            max_d2 = d2
assert min_d2 > 1e-12, "Points must be distinct"
SCORE = max_d2 / min_d2
""",
    ),
    "heilbronn_triangle_11": DiscoveryProblem(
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
            "    # Naive slightly perturbed curve inside T (~0.0011)\n"
            "    s = math.sqrt(2.0)\n"
            "    pts = []\n"
            "    for k in range(11):\n"
            "        t = (k + 0.5) / 11.0\n"
            "        x = 0.85 * t * s\n"
            "        y = 0.08 * math.sin(math.pi * t) * s\n"
            "        pts.append((x, y))\n"
            "    return pts\n"
        ),
        reference_note="Perturbed arc ~0.001; good spread ~0.015–0.025; AlphaEvolve SOTA ~0.0365.",
        verifier_code="""
import math
s = math.sqrt(2.0)
pts = [(float(p[0]), float(p[1])) for p in solve()]
assert len(pts) == 11, f"Expected 11 points, got {len(pts)}"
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
            if area < min_area:
                min_area = area
SCORE = min_area
""",
    ),
    "erdos_min_overlap": DiscoveryProblem(
        problem_id="erdos_min_overlap",
        split="live_eval",
        domain="combinatorics",
        direction="lower",
        title="Erdős Minimum Overlap Problem (N=100 step function)",
        statement=(
            "Find a step function h on [0, 1] represented by N=100 values h_0, ..., h_99 in [0, 1] "
            "with mean (1/N) * sum(h_i) = 0.5 (within 1e-3) to MINIMIZE the maximum overlap "
            "M(h) = max_{k in -(N-1)..(N-1)} (1/N) * sum_{i: 0<=i+k<N} h_i * (1 - h_{i+k})."
        ),
        function_signature="def solve() -> list[float]:  # length-100 list in [0, 1] with mean 0.5",
        starter_code=(
            "def solve():\n"
            "    # Half 1s then half 0s gives max overlap = 0.50\n"
            "    return [1.0] * 50 + [0.0] * 50\n"
        ),
        reference_note="Half-block = 0.500; symmetric wave ~0.42; AlphaEvolve / Einstein Arena SOTA ~0.3809.",
        verifier_code="""
import math
h = [float(v) for v in solve()]
N = 100
assert len(h) == N, f"Expected length {N}, got {len(h)}"
assert all(math.isfinite(v) and -1e-6 <= v <= 1.0 + 1e-6 for v in h), "Values must be in [0, 1]"
h = [min(1.0, max(0.0, v)) for v in h]
mean_h = sum(h) / N
assert abs(mean_h - 0.5) <= 1e-3, f"Mean must be 0.5 (within 1e-3), got {mean_h:.6f}"
g = [1.0 - v for v in h]
best_max = 0.0
for k in range(-(N - 1), N):
    tot = 0.0
    i_lo = max(0, -k)
    i_hi = min(N, N - k)
    for i in range(i_lo, i_hi):
        tot += h[i] * g[i + k]
    val = tot / N
    if val > best_max:
        best_max = val
SCORE = best_max
""",
    ),
    "sidon_set_200": DiscoveryProblem(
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
            "    # Naive powers-of-2 Sidon set (size 8)\n"
            "    return [0, 1, 3, 7, 15, 31, 63, 127]\n"
        ),
        reference_note="Powers-of-2 = 8; greedy Mian-Chowla = 14; optimal algebraic/search Sidon set in [0,200] reaches 15–16.",
        verifier_code="""
res = solve()
assert isinstance(res, (list, tuple, set)), "Must return a sequence or set of ints"
A = sorted(int(x) for x in res)
assert len(A) == len(set(A)), "Elements must be distinct"
assert all(0 <= x <= 200 for x in A), "All elements must lie in [0, 200]"
seen = set()
for i, a in enumerate(A):
    for j in range(i, len(A)):
        s = a + A[j]
        assert s not in seen, f"Duplicate pairwise sum {s} from ({a}, {A[j]})"
        seen.add(s)
SCORE = float(len(A))
""",
    ),
}


def verify_solution(problem_id: str, code_str: str, timeout_s: float = 15.0) -> dict[str, Any]:
    """Execute candidate Python code + deterministic verifier in a stripped-env subprocess."""
    prob = PROBLEMS[problem_id]
    harness = (
        f"{code_str}\n\n"
        f"# --- DETERMINISTIC VERIFIER ---\n"
        f"{prob.verifier_code}\n"
        f"import json as _json\n"
        f"print('__DISCOVERY_SCORE__:' + _json.dumps({{'score': float(SCORE)}}))\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(harness)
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

    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__DISCOVERY_SCORE__:"):
            payload = json.loads(line.split("__DISCOVERY_SCORE__:", 1)[1])
            return {"valid": True, "score": float(payload["score"]), "error": None}
    return {"valid": False, "score": None, "error": "missing_score_marker"}


def build_discovery_prompt(problem_id: str, history: list[dict[str, Any]]) -> str:
    """Build a structured long-horizon discovery prompt (explicit reasoning, <=1536 tokens)."""
    prob = PROBLEMS[problem_id]
    lines = [
        f"Open-ended mathematical discovery problem: {prob.title} (domain: {prob.domain}).",
        f"Objective: {prob.statement}",
        f"Optimization direction: {prob.direction} score is better.",
        f"Required Python function signature:\n{prob.function_signature}",
        "Execution environment: Python 3.12 with `math`, `random`, `numpy`, and `scipy` installed; `solve()` must finish in <10 seconds and strictly satisfy all feasibility constraints.",
        "",
        "Prior verified attempts (strictly earlier in this search):",
    ]
    for idx, h in enumerate(history[-4:], 1):
        lines.append(f"- Attempt {idx}: valid={h['valid']}, score={h['score']}, summary={h.get('summary', '')}")
        if idx == len(history[-4:]):
            lines.append(f"  Current incumbent code:\n```python\n{h['code'].strip()}\n```")
    lines += [
        "",
        "Think carefully and propose ONE mechanistically distinct, higher-leverage algorithmic or mathematical "
        "construction that beats the current incumbent (do NOT merely tweak one constant). "
        "Keep your code fast (<10s), self-contained, and strictly feasible. "
        "Structure your response cleanly in <=1500 tokens with four sections:\n"
        "1. Bottleneck Analysis\n"
        "2. Why Obvious Local Tweaks Fail\n"
        "3. Mathematical/Algorithmic Breakthrough (followed by ONE complete ```python ... ``` block implementing `solve()`)\n"
        "4. Falsifier & Expected Gain",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print("=== VERIFYING ALL 6 CALIBRATED ROUND-2.5 STARTER BASELINES ===")
    for pid, prob in PROBLEMS.items():
        res = verify_solution(pid, prob.starter_code)
        print(f"  [{prob.split:9s}] {pid:24s} ({prob.direction:6s}): valid={res['valid']} score={res['score']:.6f} err={res['error']}")
        assert res["valid"], f"Starter baseline failed for {pid}: {res}"
    print("ALL 6 CALIBRATED DISCOVERY BENCHMARKS PASSED DETERMINISTIC VERIFICATION.")
