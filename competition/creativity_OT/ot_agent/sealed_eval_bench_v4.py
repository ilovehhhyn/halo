"""Ambitious, Defensible Sealed Evaluation Suite (v4) — 9 Verifiable Discovery Tasks + General Capability Slice.

Designed to eliminate every evaluation vulnerability before Halo Competition submission:
  - Part A (3 Legacy Continuity Tasks — identical to v2/v3):
      1. `heilbronn_triangle_11` (discrete geometry, higher)
      2. `erdos_min_overlap` (size generalization N=50 -> N=100, lower)
      3. `sidon_set_200` (additive combinatorics, higher)
  - Part B (6 Brand-New, ZERO-OVERLAP Unseen Discovery Families — zero shared objectives with rl_train):
      4. `labs_merit_factor_25` (signal processing / statistical physics: LABS merit factor, higher)
      5. `tammes_sphere_14` (spherical coding theory: minimax chord distance on S^2, higher)
      6. `ramsey_r44_avoid_17` (extremal graph theory: minimize monochromatic K_4 in K_17, lower; Paley=0!)
      7. `hadamard_det_10` (matrix theory: maximize log10|det(M)| for +-1 10x10 matrix, higher)
      8. `tsp_tour_30` (combinatorial optimization: 30-city Euclidean TSP tour length, lower)
      9. `kissing_4d_16` (4D coding theory: maximize 1 - max_{i<j} <x_i, x_j> on S^3, higher)
  - All candidate code executes ONLY in an isolated stripped-env subprocess emitting `__RAW_SOL__:<json>`,
    with all feasibility checks & scoring running in the trusted parent process inside air-gapped Modal containers.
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
class SealedProblemV4:
    problem_id: str
    suite: str  # "legacy_sealed" or "unseen_zero_overlap"
    domain: str
    direction: str  # "higher" or "lower"
    title: str
    statement: str
    function_signature: str
    starter_code: str
    trivial_baseline_score: float
    sota_reference: float
    reference_note: str
    scorer: Callable[[Any], float]


# ---------------------------------------------------------------------------
# Fixed deterministic 30-city Euclidean TSP coordinates in [0, 1]^2
# ---------------------------------------------------------------------------
TSP_30_COORDS: list[tuple[float, float]] = [
    (0.12, 0.85), (0.88, 0.14), (0.45, 0.52), (0.71, 0.79), (0.23, 0.31),
    (0.64, 0.22), (0.09, 0.48), (0.93, 0.67), (0.37, 0.91), (0.55, 0.08),
    (0.18, 0.15), (0.81, 0.43), (0.29, 0.68), (0.76, 0.92), (0.42, 0.19),
    (0.61, 0.63), (0.05, 0.74), (0.95, 0.31), (0.49, 0.84), (0.33, 0.06),
    (0.84, 0.81), (0.14, 0.59), (0.69, 0.37), (0.26, 0.44), (0.58, 0.95),
    (0.79, 0.09), (0.07, 0.27), (0.91, 0.53), (0.41, 0.36), (0.52, 0.69),
]


# ---------------------------------------------------------------------------
# Part A: 3 Legacy Continuity Scorers (100% identical to v2/v3)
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


# ---------------------------------------------------------------------------
# Part B: 6 Brand-New ZERO-OVERLAP Unseen Discovery Scorers
# ---------------------------------------------------------------------------

def _score_labs_merit_factor_25(raw: Any) -> float:
    """Maximize LABS merit factor F(s) = N^2 / (2 * sum_{k=1}^{N-1} C_k^2) for N=25 in {-1, +1}."""
    assert isinstance(raw, (list, tuple)) and len(raw) == 25, (
        f"Expected length 25, got {len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__}"
    )
    s = [int(v) for v in raw]
    assert all(v in (-1, 1) for v in s), "All entries must be -1 or +1"
    n = 25
    energy = 0
    for k in range(1, n):
        ck = sum(s[i] * s[i + k] for i in range(n - k))
        energy += ck * ck
    assert energy > 0, "Zero sidelobe energy impossible for N=25"
    return float((n * n) / (2.0 * energy))


def _score_tammes_sphere_14(raw: Any) -> float:
    """Maximize minimum pairwise chord distance min_{i<j} ||x_i - x_j|| for 14 unit vectors on S^2."""
    assert isinstance(raw, (list, tuple)) and len(raw) == 14, (
        f"Expected 14 3D unit vectors, got {len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__}"
    )
    pts = []
    for p in raw:
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        assert math.isfinite(x) and math.isfinite(y) and math.isfinite(z), "Non-finite coord"
        norm = math.sqrt(x * x + y * y + z * z)
        assert abs(norm - 1.0) <= 1e-3, f"Vector norm {norm:.6f} not on unit sphere"
        pts.append((x / norm, y / norm, z / norm))
    min_d = float("inf")
    for i in range(14):
        x1, y1, z1 = pts[i]
        for j in range(i + 1, 14):
            d = math.sqrt((x1 - pts[j][0]) ** 2 + (y1 - pts[j][1]) ** 2 + (z1 - pts[j][2]) ** 2)
            min_d = min(min_d, d)
    return float(min_d)


def _score_ramsey_r44_avoid_17(raw: Any) -> float:
    """Minimize number of monochromatic K_4 cliques in a 2-edge-coloring of K_17 (Paley(17) = 0!)."""
    assert isinstance(raw, (list, tuple)) and len(raw) == 17, (
        f"Expected 17x17 matrix, got {len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__}"
    )
    n = 17
    adj = [[0] * n for _ in range(n)]
    for i in range(n):
        row = raw[i]
        assert isinstance(row, (list, tuple)) and len(row) == n, f"Row {i} must have length 17"
        for j in range(n):
            v = int(row[j])
            assert v in (0, 1), f"Entry ({i},{j})={v} must be 0 or 1"
            adj[i][j] = v
    for i in range(n):
        for j in range(i + 1, n):
            assert adj[i][j] == adj[j][i], f"Adjacency matrix not symmetric at ({i},{j})"
    mono_k4 = 0
    for a in range(n):
        for b in range(a + 1, n):
            c = adj[a][b]
            for d in range(b + 1, n):
                if adj[a][d] == c and adj[b][d] == c:
                    for e in range(d + 1, n):
                        if adj[a][e] == c and adj[b][e] == c and adj[d][e] == c:
                            mono_k4 += 1
    return float(mono_k4)


def _score_hadamard_det_10(raw: Any) -> float:
    """Maximize log10(|det(M)| + 1) for a 10x10 matrix with entries in {-1, +1}."""
    assert isinstance(raw, (list, tuple)) and len(raw) == 10, (
        f"Expected 10x10 matrix, got {len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__}"
    )
    n = 10
    mat = []
    for i in range(n):
        row = raw[i]
        assert isinstance(row, (list, tuple)) and len(row) == n, f"Row {i} must have length 10"
        r = [int(v) for v in row]
        assert all(v in (-1, 1) for v in r), f"Row {i} contains entry outside {{-1, +1}}"
        mat.append([float(v) for v in r])
    # Exact Gaussian elimination with partial pivoting (zero numpy dependency needed)
    det = 1.0
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[piv][col]) < 1e-12:
            return 0.0
        if piv != col:
            mat[col], mat[piv] = mat[piv], mat[col]
            det = -det
        det *= mat[col][col]
        for r in range(col + 1, n):
            fac = mat[r][col] / mat[col][col]
            for c in range(col + 1, n):
                mat[r][c] -= fac * mat[col][c]
    return float(math.log10(abs(det) + 1.0))


def _score_tsp_tour_30(raw: Any) -> float:
    """Minimize closed Euclidean tour length over the fixed 30 cities TSP_30_COORDS."""
    assert isinstance(raw, (list, tuple)) and len(raw) == 30, (
        f"Expected permutation of 30 cities, got {len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__}"
    )
    tour = [int(x) for x in raw]
    assert sorted(tour) == list(range(30)), "Must be a valid permutation of 0..29"
    tot = 0.0
    for i in range(30):
        x1, y1 = TSP_30_COORDS[tour[i]]
        x2, y2 = TSP_30_COORDS[tour[(i + 1) % 30]]
        tot += math.hypot(x1 - x2, y1 - y2)
    return float(tot)


def _score_kissing_4d_16(raw: Any) -> float:
    """Maximize angular separation 1 - max_{i<j} <x_i, x_j> for 16 unit vectors on S^3 in R^4."""
    assert isinstance(raw, (list, tuple)) and len(raw) == 16, (
        f"Expected 16 4D unit vectors, got {len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__}"
    )
    pts = []
    for p in raw:
        assert len(p) == 4, "Each vector must be 4D"
        v = [float(c) for c in p]
        assert all(math.isfinite(c) for c in v), "Non-finite coord"
        norm = math.sqrt(sum(c * c for c in v))
        assert abs(norm - 1.0) <= 1e-3, f"Vector norm {norm:.6f} not on unit S^3"
        pts.append([c / norm for c in v])
    max_dot = -1.0
    for i in range(16):
        for j in range(i + 1, 16):
            dot = sum(pts[i][k] * pts[j][k] for k in range(4))
            if dot > max_dot:
                max_dot = dot
    return float(1.0 - max_dot)


SEALED_PROBLEMS_V4: dict[str, SealedProblemV4] = {
    # ---------------- PART A: 3 LEGACY SEALED TASKS ----------------
    "heilbronn_triangle_11": SealedProblemV4(
        problem_id="heilbronn_triangle_11",
        suite="legacy_sealed",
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
        trivial_baseline_score=0.015,
        sota_reference=0.0365,
        reference_note="Starter ~0.0002; good spread ~0.015; AlphaEvolve SOTA ~0.0365.",
        scorer=_score_heilbronn_triangle_11,
    ),
    "erdos_min_overlap": SealedProblemV4(
        problem_id="erdos_min_overlap",
        suite="legacy_sealed",
        domain="combinatorics",
        direction="lower",
        title="Erdős Minimum Overlap Problem (N=100 step function)",
        statement=(
            "Find a step function h on [-1, 1] represented by N=100 values h_0, ..., h_99 in [0, 1] "
            "with mean (1/N) * sum(h_i) = 0.5 (within 1e-3) to MINIMIZE the maximum overlap "
            "M(h) = max_{k in -(N-1)..(N-1)} (2/N) * sum_{i: 0<=i+k<N} h_i * (1 - h_{i+k})."
        ),
        function_signature="def solve() -> list[float]:  # length-100 list in [0, 1] with mean 0.5",
        starter_code="def solve():\n    return [0.0] * 20 + [1.0] * 25 + [0.0] * 10 + [1.0] * 25 + [0.0] * 20\n",
        trivial_baseline_score=0.50,
        sota_reference=0.3809,
        reference_note="Starter = 0.600; constant 0.5 = 0.500; SOTA ~0.3809.",
        scorer=_score_erdos_min_overlap,
    ),
    "sidon_set_200": SealedProblemV4(
        problem_id="sidon_set_200",
        suite="legacy_sealed",
        domain="set_theory_additive_combinatorics",
        direction="higher",
        title="Maximum Sidon Set in {0, ..., 200}",
        statement=(
            "Construct a subset A of integers in {0, 1, ..., 200} to MAXIMIZE |A| such that all pairwise sums "
            "a + b (with a, b in A and a <= b) are strictly distinct (a B_2 / Sidon set)."
        ),
        function_signature="def solve() -> list[int]:  # distinct integers in [0, 200]",
        starter_code="def solve():\n    return [0, 1, 3, 7, 15, 31, 63, 127]\n",
        trivial_baseline_score=14.0,
        sota_reference=16.0,
        reference_note="Starter = 8; greedy Mian-Chowla = 14; optimal = 15-16.",
        scorer=_score_sidon_set_200,
    ),
    # ---------------- PART B: 6 BRAND-NEW ZERO-OVERLAP UNSEEN TASKS ----------------
    "labs_merit_factor_25": SealedProblemV4(
        problem_id="labs_merit_factor_25",
        suite="unseen_zero_overlap",
        domain="signal_processing_statistical_physics",
        direction="higher",
        title="Low Autocorrelation Binary Sequence (LABS) Merit Factor (N=25)",
        statement=(
            "Construct a binary sequence s = (s_0, ..., s_24) with each s_i in {-1, +1} to MAXIMIZE "
            "the Bernasconi merit factor F(s) = 25^2 / (2 * sum_{k=1}^{24} C_k^2), where "
            "C_k = sum_{i=0}^{24-k} s_i * s_{i+k}."
        ),
        function_signature="def solve() -> list[int]:  # length-25 list of -1 or +1",
        starter_code="def solve():\n    return [1] * 25\n",
        trivial_baseline_score=2.5,
        sota_reference=8.68,
        reference_note="All-ones = 0.064; random/greedy ~2.5; exact N=25 LABS optimum = 8.68.",
        scorer=_score_labs_merit_factor_25,
    ),
    "tammes_sphere_14": SealedProblemV4(
        problem_id="tammes_sphere_14",
        suite="unseen_zero_overlap",
        domain="spherical_coding_theory",
        direction="higher",
        title="Tammes Spherical Code Problem on S^2 (n=14)",
        statement=(
            "Place n=14 unit vectors on the sphere S^2 (||p_i|| = 1 within 1e-3) to MAXIMIZE the "
            "minimum pairwise Euclidean chord distance min_{i < j} ||p_i - p_j||."
        ),
        function_signature="def solve() -> list[tuple[float, float, float]]:  # 14 unit 3D vectors",
        starter_code=(
            "import math\n"
            "def solve():\n"
            "    return [(math.cos(2 * math.pi * k / 14), math.sin(2 * math.pi * k / 14), 0.0) for k in range(14)]\n"
        ),
        trivial_baseline_score=0.90,
        sota_reference=1.007,
        reference_note="Equatorial ring = 0.445; Fibonacci sphere ~0.90; optimal 14-point Tammes ~1.007.",
        scorer=_score_tammes_sphere_14,
    ),
    "ramsey_r44_avoid_17": SealedProblemV4(
        problem_id="ramsey_r44_avoid_17",
        suite="unseen_zero_overlap",
        domain="extremal_graph_theory",
        direction="lower",
        title="Ramsey R(4, 4) Avoidance Coloring of K_17",
        statement=(
            "Construct a symmetric 17x17 binary matrix A (entries in {0, 1}, A[i][j] == A[j][i]) "
            "representing a 2-coloring of the edges of K_17 to MINIMIZE the number of monochromatic "
            "K_4 cliques (4-vertex subsets whose 6 edges all share color 0 or all share color 1). "
            "Because R(4,4) = 18, a 0-clique coloring exists!"
        ),
        function_signature="def solve() -> list[list[int]]:  # 17x17 symmetric 0/1 matrix",
        starter_code=(
            "def solve():\n"
            "    return [[0 if (i < 8 and j < 8) or (i >= 8 and j >= 8) else 1 for j in range(17)] for i in range(17)]\n"
        ),
        trivial_baseline_score=40.0,
        sota_reference=0.0,
        reference_note="Half-split = 392; random ~297; local search ~5-20; Paley(17) exact optimum = 0.",
        scorer=_score_ramsey_r44_avoid_17,
    ),
    "hadamard_det_10": SealedProblemV4(
        problem_id="hadamard_det_10",
        suite="unseen_zero_overlap",
        domain="matrix_theory",
        direction="higher",
        title="Hadamard Maximal Determinant Problem for {-1, +1} 10x10 Matrix",
        statement=(
            "Construct a 10x10 matrix M with every entry in {-1, +1} to MAXIMIZE log10(|det(M)| + 1). "
            "(Since 10 = 2 mod 4, no Hadamard matrix exists; the Ehlich-Wojtas optimum is |det| = 1,474,560, "
            "giving log10(|det| + 1) = 6.1687.)"
        ),
        function_signature="def solve() -> list[list[int]]:  # 10x10 matrix of -1 or +1",
        starter_code=(
            "def solve():\n"
            "    return [[1 if i == j else -1 for j in range(10)] for i in range(10)]\n"
        ),
        trivial_baseline_score=5.0,
        sota_reference=6.1687,
        reference_note="J-2I = 3.612; random ~4.5; local-swap ~5.8-6.1; Ehlich optimum = 6.1687.",
        scorer=_score_hadamard_det_10,
    ),
    "tsp_tour_30": SealedProblemV4(
        problem_id="tsp_tour_30",
        suite="unseen_zero_overlap",
        domain="combinatorial_optimization",
        direction="lower",
        title="30-City Euclidean Traveling Salesperson Problem (Fixed Coordinates)",
        statement=(
            "Given the fixed 30 city coordinates COORDS = "
            + repr(TSP_30_COORDS)
            + ", return a valid permutation of [0, 1, ..., 29] MINIMIZING the total closed Euclidean tour length "
            "sum_{i=0}^{29} hypot(x_{tour[i]} - x_{tour[(i+1)%30]}, y_{tour[i]} - y_{tour[(i+1)%30]})."
        ),
        function_signature="def solve() -> list[int]:  # permutation of 0..29",
        starter_code="def solve():\n    return list(range(30))\n",
        trivial_baseline_score=5.20,
        sota_reference=4.35,
        reference_note="Identity order = 16.58; nearest-neighbor ~5.2; 2-opt/3-opt ~4.35-4.55.",
        scorer=_score_tsp_tour_30,
    ),
    "kissing_4d_16": SealedProblemV4(
        problem_id="kissing_4d_16",
        suite="unseen_zero_overlap",
        domain="high_dimensional_coding_theory",
        direction="higher",
        title="4D Spherical Code Separation on S^3 (n=16 unit vectors)",
        statement=(
            "Place n=16 unit vectors on the 3-sphere S^3 in R^4 (||p_i|| = 1 within 1e-3) to MAXIMIZE "
            "the angular separation margin 1 - max_{i < j} <p_i, p_j>."
        ),
        function_signature="def solve() -> list[tuple[float, float, float, float]]:  # 16 unit 4D vectors",
        starter_code=(
            "import math\n"
            "def solve():\n"
            "    return [(math.cos(2*math.pi*k/16), math.sin(2*math.pi*k/16), 0.0, 0.0) for k in range(16)]\n"
        ),
        trivial_baseline_score=0.50,
        sota_reference=0.75,
        reference_note="2D circle = 0.076; 4D hypercube vertices = 0.500; optimized ~0.68-0.75.",
        scorer=_score_kissing_4d_16,
    ),
}


def verify_sealed_v4(problem_id: str, code_str: str, timeout_s: float = 15.0) -> dict[str, Any]:
    """Execute candidate Python ONLY to emit raw JSON, then score in trusted parent process."""
    prob = SEALED_PROBLEMS_V4[problem_id]
    runner = (
        "import math, random, time, itertools, collections, heapq, functools\n"
        "try:\n"
        "    import numpy as np\n"
        "except ImportError:\n"
        "    pass\n"
        "try:\n"
        "    import scipy\n"
        "    from scipy import optimize, spatial, linalg, stats\n"
        "    from scipy.optimize import minimize, differential_evolution, dual_annealing, basinhopping, linear_sum_assignment\n"
        "    from scipy.spatial.distance import pdist, squareform, cdist\n"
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
        return {"valid": False, "score": None, "error": f"timeout_after_{timeout_s}s", "err_cat": "timeout"}
    finally:
        tmp_path.unlink(missing_ok=True)

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = err[-1] if err else f"exit_{proc.returncode}"
        cat = "syntax" if "SyntaxError" in msg or "IndentationError" in msg else ("import_or_name" if "NameError" in msg or "ImportError" in msg else "runtime")
        return {"valid": False, "score": None, "error": msg, "err_cat": cat}

    raw_line = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__RAW_SOL__:"):
            raw_line = line.split("__RAW_SOL__:", 1)[1]
            break
    if raw_line is None:
        return {"valid": False, "score": None, "error": "missing_raw_solution", "err_cat": "missing_output"}

    try:
        raw_obj = json.loads(raw_line)
        score = prob.scorer(raw_obj)
        assert math.isfinite(score), "Non-finite score"
        return {"valid": True, "score": float(score), "error": None, "err_cat": None}
    except Exception as exc:  # noqa: BLE001
        return {"valid": False, "score": None, "error": f"{type(exc).__name__}: {exc}", "err_cat": "constraint_violation"}


def build_sealed_prompt_v4(problem_id: str, history: list[dict[str, Any]]) -> str:
    prob = SEALED_PROBLEMS_V4[problem_id]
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
    leg = sum(1 for p in SEALED_PROBLEMS_V4.values() if p.suite == "legacy_sealed")
    new = sum(1 for p in SEALED_PROBLEMS_V4.values() if p.suite == "unseen_zero_overlap")
    print(f"Total sealed v4 problems: {len(SEALED_PROBLEMS_V4)} (legacy={leg}, unseen_zero_overlap={new})")
    for pid, prob in SEALED_PROBLEMS_V4.items():
        res = verify_sealed_v4(pid, prob.starter_code)
        print(f"[{prob.suite:19s}] {pid:22s} ({prob.direction:6s}): valid={res['valid']} score={res['score']} err={res['error']}")
        assert res["valid"], f"Starter failed for {pid}: {res}"
    # Verify Paley(17) scores EXACTLY 0.0 on ramsey_r44_avoid_17!
    paley_code = (
        "def solve():\n"
        "    qr = {(x*x) % 17 for x in range(1, 17)}\n"
        "    return [[0 if i == j else (1 if (i - j) % 17 in qr else 0) for j in range(17)] for i in range(17)]\n"
    )
    pr = verify_sealed_v4("ramsey_r44_avoid_17", paley_code)
    assert pr["valid"] and pr["score"] == 0.0, f"Paley(17) check failed: {pr}"
    print(f"Paley(17) exact R(4,4) verification: valid={pr['valid']} score={pr['score']}")
    print("ALL 9 SEALED V4 BENCHMARK STARTERS & REFERENCE CHECKS PASSED!")
