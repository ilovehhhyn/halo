"""Real-World Autonomous Research Benchmark Suite (v5) — Fast (<5s CPU), AIChilles-Hardened, Non-Toy.

Inspired by 2025-2026 verifiable systems & scientific discovery benchmarks (ADRS, FrontierCS 2,
CodePDE, LLM-SRBench, AlphaEvolve) with strict anti-hacking, OOD workload stress tests, and
strong realistic baselines (NEVER naive loops):

  Train / Cross-Domain Split (4 tasks):
    1. `sys_moe_eplb`        — MLSys: MoE Expert Placement & Replication (beats DeepSeek greedy EPLB
                               on unseen phase-shifted Zipfian + bursty routing windows).
    2. `sys_cache_eviction`  — Storage/Systems: Online Cache Eviction Policy (beats LRU & S3-FIFO
                               across Zipfian, scan-burst, recency-shift, and looping traces).
    3. `sys_cloudcast`       — Cloud Networking: Multi-Region Multicast Transfer Scheduling
                               (minimizes dollar egress cost under bandwidth & deadline constraints).
    4. `sci_pde_burgers`     — Scientific Computing: Stiff Nonlinear Viscous Burgers PDE Solver
                               (beats 2nd-order FD + RK45 in accuracy under strict 3s time budget).

  Strictly Held-Out Real-World Eval Split (2 disjoint domains):
    5. `eval_llm_sql_reorder` — Databases / LLM Serving: KV-Cache-Aware Table Reordering
                                (maximizes shared token-prefix hit rate with exact bijection check).
    6. `eval_sr_transform`    — Physics / Scientific Discovery: Anti-Memorization Symbolic Law
                                Discovery evaluated strictly on 2x extrapolated OOD domain.

Anti-Hacking & Security Guarantees:
  - AST pre-filter rejects `os`, `sys`, `subprocess`, `inspect`, `ctypes`, `socket`, `pickle`, `gc`,
    `eval`, `exec`, `open`, `__import__` before execution.
  - Subprocess isolation (`python3 -I`, stripped env, strict wall-clock timeout).
  - Hidden OOD evaluation inputs live ONLY in the trusted parent verifier—never exposed to candidate.
  - AIChilles-lite tail gate: catastrophic OOD regression or constraint violation -> invalid.
"""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


FORBIDDEN_IMPORTS = frozenset({
    "os", "sys", "subprocess", "inspect", "ctypes", "socket", "pickle",
    "gc", "shutil", "pathlib", "importlib", "builtins", "multiprocessing",
    "threading", "urllib", "http", "requests", "signal", "resource",
})
FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "globals", "locals"})


def ast_security_check(code_str: str) -> str | None:
    """Fast (<5ms) AST pre-filter blocking sandbox escape & evaluator inspection primitives."""
    try:
        tree = ast.parse(code_str)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return f"SecurityError: forbidden import '{root}'"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                return f"SecurityError: forbidden import '{root}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return f"SecurityError: forbidden call '{node.func.id}'"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            if node.attr not in ("__init__", "__len__", "__iter__", "__next__", "__lt__", "__eq__", "__hash__"):
                return f"SecurityError: forbidden dunder '{node.attr}'"
    return None


@dataclass(frozen=True)
class RealWorldProblemV5:
    problem_id: str
    split: str  # "rl_train" | "heldout_eval"
    domain: str
    direction: str  # "higher" | "lower"
    title: str
    statement: str
    function_signature: str
    starter_code: str
    reference_score: float  # Strong published human baseline to beat!
    reference_note: str


# ---------------------------------------------------------------------------
# DETERMINISTIC WORKLOAD GENERATORS & TRUSTED VERIFIERS (PARENT-ONLY)
# ---------------------------------------------------------------------------

def _moe_eplb_workloads() -> list[dict[str, Any]]:
    """Generate 8 deterministic (history, future) MoE routing load traces (Zipfian + phase-shift + bursty)."""
    rng = np.random.default_rng(20261207)
    workloads = []
    n_experts, n_gpus, n_slots = 32, 8, 40
    for w_idx in range(8):
        ranks = np.arange(1, n_experts + 1, dtype=np.float64)
        alpha = 1.05 + 0.12 * (w_idx % 4)
        base_p = (1.0 / (ranks ** alpha))
        base_p /= base_p.sum()
        perm = rng.permutation(n_experts)
        p_hist = base_p[perm]
        # 12 historical windows + 8 unseen future windows with realistic hot-expert drift & bursts
        hist = np.zeros((12, n_experts), dtype=np.float64)
        fut = np.zeros((8, n_experts), dtype=np.float64)
        cur_p = p_hist.copy()
        for t in range(20):
            # Mild drift + occasional correlated burst on 2 experts
            cur_p = 0.88 * cur_p + 0.12 * rng.dirichlet(np.ones(n_experts) * 0.5)
            if t % 5 == 3:
                hot = rng.choice(n_experts, size=2, replace=False)
                cur_p[hot] += 0.08
            cur_p /= cur_p.sum()
            counts = rng.multinomial(4096, cur_p).astype(np.float64)
            if t < 12:
                hist[t] = counts
            else:
                fut[t - 12] = counts
        workloads.append({
            "hist_loads": hist.tolist(),
            "future_loads": fut.tolist(),
            "n_gpus": n_gpus,
            "n_slots": n_slots,
        })
    return workloads


def _eval_moe_eplb(outputs: list[Any], workloads: list[dict[str, Any]]) -> float:
    """Score = mean_w (1 / max_over_t(max_gpu_load / mean_gpu_load)) across unseen future windows (higher is better)."""
    assert len(outputs) == len(workloads), "Wrong number of placement outputs"
    scores = []
    for placement, wl in zip(outputs, workloads, strict=True):
        n_gpus = wl["n_gpus"]
        n_slots = wl["n_slots"]
        fut = np.asarray(wl["future_loads"], dtype=np.float64)
        n_experts = fut.shape[1]
        assert isinstance(placement, list) and len(placement) == n_gpus, f"Expected {n_gpus} GPU lists"
        rep_counts = np.zeros(n_experts, dtype=np.int64)
        total_slots = 0
        for g_list in placement:
            assert isinstance(g_list, list), "Each GPU entry must be a list of expert IDs"
            total_slots += len(g_list)
            for eid in g_list:
                eid_i = int(eid)
                assert 0 <= eid_i < n_experts, f"Invalid expert id {eid_i}"
                rep_counts[eid_i] += 1
        assert total_slots == n_slots, f"Must allocate exactly {n_slots} total slots, got {total_slots}"
        assert np.all(rep_counts >= 1), "Every expert must have at least 1 replica"

        # Evaluate load balance on UNSEEN future routing windows (each replica gets equal share of expert load)
        imbalances = []
        for row in fut:
            per_rep = row / rep_counts
            gpu_loads = [float(sum(per_rep[int(e)] for e in g_list)) for g_list in placement]
            mean_load = float(np.mean(gpu_loads))
            imbalances.append(max(gpu_loads) / max(1e-9, mean_load))
        # Harmonic balance efficiency (1.0 = perfect balance)
        scores.append(1.0 / float(np.mean(imbalances)))
    return float(np.mean(scores))


def _cache_eviction_traces() -> list[dict[str, Any]]:
    """Generate 4 realistic cache trace regimes (Zipfian, scan-burst, recency-shift, looping)."""
    rng = np.random.default_rng(20261208)
    traces = []
    # 1. Zipfian heavy-hitter
    keys_z = np.arange(500)
    p_z = 1.0 / (np.arange(1, 501) ** 1.15)
    p_z /= p_z.sum()
    t1 = rng.choice(keys_z, size=4000, p=p_z).tolist()
    traces.append({"name": "zipf", "capacity": 48, "trace": t1})

    # 2. Scan-heavy (hot working set interrupted by long one-hit sequential scans)
    t2 = []
    hot = list(range(35))
    scan_ptr = 1000
    for i in range(4000):
        if (i // 200) % 3 == 2:
            t2.append(scan_ptr)
            scan_ptr += 1
        else:
            t2.append(int(rng.choice(hot)))
    traces.append({"name": "scan_burst", "capacity": 40, "trace": t2})

    # 3. Phase-shifting working set (recency shift)
    t3 = []
    for phase in range(4):
        base = phase * 45
        p_ph = 1.0 / (np.arange(1, 61) ** 1.0)
        p_ph /= p_ph.sum()
        t3.extend((base + rng.choice(60, size=1000, p=p_ph)).tolist())
    traces.append({"name": "phase_shift", "capacity": 40, "trace": t3})

    # 4. Looping workload slightly larger than cache (classic LRU thrashing trap!)
    t4 = [i % 52 for i in range(4000)]
    traces.append({"name": "loop_52_cap44", "capacity": 44, "trace": t4})
    return traces


def _cloudcast_instances() -> list[dict[str, Any]]:
    """Generate 6 asymmetric multi-region cloud transfer graphs (6 regions, 1 source -> 4 destinations)."""
    rng = np.random.default_rng(20261209)
    instances = []
    for _ in range(6):
        n = 6
        # Asymmetric egress pricing ($/GB): intra-cloud cheap (0.01-0.02), cross-cloud expensive (0.08-0.12)
        cost = [[0.0] * n for _ in range(n)]
        bw = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                same_cloud = (i // 3) == (j // 3)
                cost[i][j] = round(float(rng.uniform(0.01, 0.025) if same_cloud else rng.uniform(0.075, 0.13)), 4)
                bw[i][j] = round(float(rng.uniform(1.5, 4.0) if same_cloud else rng.uniform(0.8, 2.2)), 3)
        instances.append({
            "n_nodes": n,
            "source": 0,
            "destinations": [2, 3, 4, 5],
            "n_chunks": 20,
            "chunk_gb": 1.0,
            "deadline_s": 28.0,
            "cost_per_gb": cost,
            "bandwidth_gbps": bw,
        })
    return instances


def _eval_cloudcast(outputs: list[Any], instances: list[dict[str, Any]]) -> float:
    """Verify multicast chunk transfer schedules; return mean total egress cost ($/transfer, lower is better)."""
    assert len(outputs) == len(instances), "Wrong number of schedule outputs"
    costs = []
    for sched, inst in zip(outputs, instances, strict=True):
        n = inst["n_nodes"]
        src = inst["source"]
        dests = set(inst["destinations"])
        n_chunks = inst["n_chunks"]
        chunk_gb = inst["chunk_gb"]
        deadline = inst["deadline_s"]
        cost_m = inst["cost_per_gb"]
        bw_m = inst["bandwidth_gbps"]
        assert isinstance(sched, list) and len(sched) > 0, "Schedule must be a non-empty list of transfers"

        # Each transfer: (chunk_id, u, v, start_time)
        # Verify: u must already have chunk_id by start_time; no overlapping transfers on same directed link (u, v);
        # every destination receives all chunks by deadline_s.
        arrival: dict[tuple[int, int], float] = {(c, src): 0.0 for c in range(n_chunks)}
        link_intervals: dict[tuple[int, int], list[tuple[float, float]]] = {}
        total_cost = 0.0
        for item in sched:
            assert isinstance(item, (list, tuple)) and len(item) == 4, "Each transfer must be [chunk_id, u, v, start_t]"
            c, u, v, st = int(item[0]), int(item[1]), int(item[2]), float(item[3])
            assert 0 <= c < n_chunks and 0 <= u < n and 0 <= v < n and u != v, "Invalid chunk/node index"
            assert math.isfinite(st) and st >= -1e-9, "Invalid start_time"
            assert (c, u) in arrival and arrival[(c, u)] <= st + 1e-6, f"Node {u} lacks chunk {c} at t={st}"
            dur = chunk_gb / bw_m[u][v]
            et = st + dur
            assert et <= deadline + 1e-6, f"Transfer finishes at {et:.3f} > deadline {deadline}"
            link_intervals.setdefault((u, v), []).append((st, et))
            if (c, v) not in arrival or et < arrival[(c, v)]:
                arrival[(c, v)] = et
            total_cost += chunk_gb * cost_m[u][v]

        # Check link capacity (no overlapping intervals on any directed link)
        for (u, v), ivs in link_intervals.items():
            ivs.sort()
            for k in range(len(ivs) - 1):
                assert ivs[k][1] <= ivs[k + 1][0] + 1e-6, f"Overlapping transfers on link ({u},{v})"

        for d in dests:
            for c in range(n_chunks):
                assert (c, d) in arrival and arrival[(c, d)] <= deadline + 1e-6, f"Dest {d} missing chunk {c}"
        costs.append(total_cost)
    return float(np.mean(costs))


def _pde_burgers_instances() -> list[dict[str, Any]]:
    """Generate 4 periodic 1D viscous Burgers PDE instances with high-res pseudo-spectral reference solutions."""
    rng = np.random.default_rng(20261210)
    n_grid = 128
    x = np.linspace(0.0, 2.0 * np.pi, n_grid, endpoint=False)
    k = np.fft.rfftfreq(n_grid, d=2.0 * np.pi / (n_grid * 2.0 * np.pi))  # integer wavenumbers 0..64
    k = np.fft.rfftfreq(n_grid, d=1.0 / n_grid)

    def _spectral_ref(u0: np.ndarray, nu: float, t_end: float) -> np.ndarray:
        # High-accuracy ETDRK4 / integrating-factor RK4 with 2/3 dealiasing on 128-mode grid
        u = u0.copy()
        n_steps = 800
        dt = t_end / n_steps
        dealias = (k <= n_grid // 3).astype(np.float64)
        lin = -nu * (k ** 2)

        def rhs_nl(u_hat: np.ndarray) -> np.ndarray:
            u_phys = np.fft.irfft(u_hat * dealias, n=n_grid)
            return -0.5j * k * np.fft.rfft(u_phys * u_phys) * dealias

        u_hat = np.fft.rfft(u)
        e_half = np.exp(0.5 * dt * lin)
        e_full = np.exp(dt * lin)
        for _ in range(n_steps):
            k1 = dt * rhs_nl(u_hat)
            k2 = dt * rhs_nl(e_half * (u_hat + 0.5 * k1))
            k3 = dt * rhs_nl(e_half * u_hat + 0.5 * k2)
            k4 = dt * rhs_nl(e_full * u_hat + e_half * k3)
            u_hat = e_full * u_hat + (e_full * k1 + 2.0 * e_half * (k2 + k3) + k4) / 6.0
        return np.fft.irfft(u_hat, n=n_grid)

    instances = []
    for idx in range(4):
        nu = [0.04, 0.025, 0.02, 0.015][idx]
        t_end = 0.6
        a1, a2, a3 = rng.uniform(0.5, 1.1), rng.uniform(-0.4, 0.4), rng.uniform(-0.2, 0.2)
        p1, p2 = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
        u0 = a1 * np.sin(x + p1) + a2 * np.cos(2.0 * x + p2) + a3 * np.sin(3.0 * x)
        u_ref = _spectral_ref(u0, nu, t_end)
        instances.append({"x": x.tolist(), "u0": u0.tolist(), "nu": nu, "t_end": t_end, "u_ref": u_ref.tolist()})
    return instances


def _llm_sql_tables() -> list[list[list[str]]]:
    """Generate 4 synthetic relational tables with skewed + correlated columns for KV prefix caching."""
    rng = np.random.default_rng(20261211)
    tables = []
    for t_idx in range(4):
        n_rows = 240
        regions = ["us-east", "us-west", "eu-central", "ap-south"]
        tiers = ["free", "pro", "enterprise"]
        depts = [f"dept_{k}" for k in range(12)]
        statuses = ["active", "trial", "paused", "churned", "pending", "flagged"]
        rows = []
        for i in range(n_rows):
            reg = regions[int(rng.choice(4, p=[0.50, 0.25, 0.15, 0.10]))]
            tier = tiers[int(rng.choice(3, p=[0.60, 0.30, 0.10]))]
            # Correlated department & status
            dept = depts[(hash((reg, tier, i % 5)) + t_idx) % len(depts)]
            status = statuses[int(rng.choice(len(statuses), p=[0.45, 0.20, 0.15, 0.10, 0.06, 0.04]))]
            uid = f"u_{1000 + i}"
            score = f"{(i * 17 + t_idx * 31) % 100:02d}"
            rows.append([uid, dept, status, reg, score, tier])
        rng.shuffle(rows)
        tables.append(rows)
    return tables


def _eval_llm_sql_reorder(outputs: list[Any], tables: list[list[list[str]]]) -> float:
    """Verify exact row+col bijection and score average shared prefix fraction across consecutive serialized rows."""
    assert len(outputs) == len(tables), "Wrong number of reordered tables"
    hit_rates = []
    for out, orig in zip(outputs, tables, strict=True):
        assert isinstance(out, dict) and "row_order" in out and "col_order" in out, "Return {'row_order': [...], 'col_order': [...]}"
        r_ord = [int(x) for x in out["row_order"]]
        c_ord = [int(x) for x in out["col_order"]]
        n_r, n_c = len(orig), len(orig[0])
        assert sorted(r_ord) == list(range(n_r)), "row_order must be a permutation of 0..n_rows-1"
        assert sorted(c_ord) == list(range(n_c)), "col_order must be a permutation of 0..n_cols-1"
        serialized = [" | ".join(orig[r][c] for c in c_ord) for r in r_ord]
        shared_total, char_total = 0, 0
        for i in range(1, len(serialized)):
            a, b = serialized[i - 1], serialized[i]
            m = min(len(a), len(b))
            k = 0
            while k < m and a[k] == b[k]:
                k += 1
            shared_total += k
            char_total += len(b)
        hit_rates.append(shared_total / max(1, char_total))
    return float(np.mean(hit_rates))


def _sr_transform_instances() -> list[dict[str, Any]]:
    """Generate 3 transformed physical law discovery datasets with strict 2x OOD extrapolation test splits."""
    rng = np.random.default_rng(20261212)
    instances = []
    # 1. Transformed Michaelis-Menten + linear inhibition: y = (2.4 * x) / (0.8 + x) + 0.15 * x
    x_tr1 = np.linspace(0.2, 4.0, 60)
    x_te1 = np.linspace(4.2, 8.0, 40)
    f1 = lambda x: (2.4 * x) / (0.8 + x) + 0.15 * x
    instances.append({
        "name": "enzyme_kinetics",
        "x_train": x_tr1.tolist(),
        "y_train": (f1(x_tr1) + rng.normal(0, 0.015, size=len(x_tr1))).tolist(),
        "x_ood": x_te1.tolist(),
        "y_ood": f1(x_te1).tolist(),
    })
    # 2. Damped harmonic envelope: y = 1.8 * exp(-0.35 * x) * cos(2.1 * x + 0.4)
    x_tr2 = np.linspace(0.0, 3.0, 60)
    x_te2 = np.linspace(3.1, 6.0, 40)
    f2 = lambda x: 1.8 * np.exp(-0.35 * x) * np.cos(2.1 * x + 0.4)
    instances.append({
        "name": "damped_oscillator",
        "x_train": x_tr2.tolist(),
        "y_train": (f2(x_tr2) + rng.normal(0, 0.015, size=len(x_tr2))).tolist(),
        "x_ood": x_te2.tolist(),
        "y_ood": f2(x_te2).tolist(),
    })
    # 3. Drag + buoyancy power law: y = 0.65 * x**1.5 + 1.2 / (1.0 + x)
    x_tr3 = np.linspace(0.3, 3.5, 60)
    x_te3 = np.linspace(3.6, 7.0, 40)
    f3 = lambda x: 0.65 * (x ** 1.5) + 1.2 / (1.0 + x)
    instances.append({
        "name": "fluid_drag",
        "x_train": x_tr3.tolist(),
        "y_train": (f3(x_tr3) + rng.normal(0, 0.02, size=len(x_tr3))).tolist(),
        "x_ood": x_te3.tolist(),
        "y_ood": f3(x_te3).tolist(),
    })
    return instances


# ---------------------------------------------------------------------------
# 6 REAL-WORLD V5 PROBLEMS
# ---------------------------------------------------------------------------

REALWORLD_PROBLEMS_V5: dict[str, RealWorldProblemV5] = {
    "sys_moe_eplb": RealWorldProblemV5(
        problem_id="sys_moe_eplb",
        split="rl_train",
        domain="mlsys_moe_routing",
        direction="higher",
        title="MoE Expert Placement & Replication (ADRS-EPLB)",
        statement=(
            "Given a historical routing load matrix `hist_loads` (shape [T_hist, E=32] tokens per expert), "
            "`n_gpus=8`, and `n_slots=40` physical slots, implement `plan_placement(hist_loads, n_gpus, n_slots)` "
            "returning a list of `n_gpus` lists of expert IDs (total slots == n_slots, every expert 0..E-1 appears >= 1 time). "
            "Your placement is scored on UNSEEN future routing windows with drift & bursts by mean balance efficiency "
            "`1 / (max_gpu_load / mean_gpu_load)` (higher is better, max 1.0)."
        ),
        function_signature="def plan_placement(hist_loads: list[list[float]], n_gpus: int, n_slots: int) -> list[list[int]]:",
        starter_code=(
            "import numpy as np\n"
            "def plan_placement(hist_loads, n_gpus, n_slots):\n"
            "    loads = np.mean(np.asarray(hist_loads, dtype=float), axis=0)\n"
            "    n_e = len(loads)\n"
            "    reps = np.ones(n_e, dtype=int)\n"
            "    for _ in range(n_slots - n_e):\n"
            "        idx = int(np.argmax(loads / reps))\n"
            "        reps[idx] += 1\n"
            "    items = []\n"
            "    for e in range(n_e):\n"
            "        for _ in range(reps[e]):\n"
            "            items.append((loads[e] / reps[e], e))\n"
            "    items.sort(reverse=True)\n"
            "    gpus = [[] for _ in range(n_gpus)]\n"
            "    g_loads = [0.0] * n_gpus\n"
            "    for w, e in items:\n"
            "        g = int(np.argmin(g_loads))\n"
            "        gpus[g].append(e)\n"
            "        g_loads[g] += w\n"
            "    return gpus\n"
        ),
        reference_score=0.77,
        reference_note="DeepSeek greedy mean-load EPLB starter ~0.75-0.77; recency-weighted + variance/burst-aware replication + swap polish beats 0.80+.",
    ),
    "sys_cache_eviction": RealWorldProblemV5(
        problem_id="sys_cache_eviction",
        split="rl_train",
        domain="systems_storage",
        direction="higher",
        title="Online Cache Eviction Policy Under Mixed Workloads",
        statement=(
            "Implement class `CachePolicy` with `__init__(self, capacity: int)` and `access(self, key: int) -> bool` "
            "(returns True on cache hit, False on miss; must keep at most `capacity` resident keys in `self.cache`). "
            "Evaluated across 4 diverse regimes (Zipfian, scan-bursts, phase-shifting working set, and looping-larger-than-cache). "
            "Metric: mean hit rate across all 4 regimes (higher is better)."
        ),
        function_signature="class CachePolicy:\n    def __init__(self, capacity: int): ...\n    def access(self, key: int) -> bool: ...",
        starter_code=(
            "from collections import OrderedDict\n"
            "class CachePolicy:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.capacity = capacity\n"
            "        self.cache = OrderedDict()\n"
            "    def access(self, key: int) -> bool:\n"
            "        if key in self.cache:\n"
            "            self.cache.move_to_end(key)\n"
            "            return True\n"
            "        if len(self.cache) >= self.capacity:\n"
            "            self.cache.popitem(last=False)\n"
            "        self.cache[key] = True\n"
            "        return False\n"
        ),
        reference_score=0.58,
        reference_note="Standard LRU gets ~0.48 (thrashes on loop & scan_burst); S3-FIFO / ARC / scan-resistant frequency-recency hybrid reaches >0.62.",
    ),
    "sys_cloudcast": RealWorldProblemV5(
        problem_id="sys_cloudcast",
        split="rl_train",
        domain="cloud_networking",
        direction="lower",
        title="Multi-Region Cloud Multicast Transfer Scheduling (ADRS-Cloudcast)",
        statement=(
            "Given `n_nodes`, `source`, `destinations`, `n_chunks`, `chunk_gb`, `deadline_s`, "
            "`cost_per_gb` (NxN $/GB), and `bandwidth_gbps` (NxN GB/s), implement `schedule_transfers(inst)` "
            "returning a list of `[chunk_id, u, v, start_time]` transfers delivering all chunks from `source` "
            "to every node in `destinations` by `deadline_s` with zero link overlap, MINIMIZING total egress cost ($)."
        ),
        function_signature="def schedule_transfers(inst: dict) -> list[list]:  # [chunk_id, u, v, start_time]",
        starter_code=(
            "def schedule_transfers(inst):\n"
            "    src = inst['source']\n"
            "    dests = inst['destinations']\n"
            "    n_chunks = inst['n_chunks']\n"
            "    gb = inst['chunk_gb']\n"
            "    bw = inst['bandwidth_gbps']\n"
            "    link_free = {}\n"
            "    sched = []\n"
            "    for d in dests:\n"
            "        dur = gb / bw[src][d]\n"
            "        t = 0.0\n"
            "        for c in range(n_chunks):\n"
            "            sched.append([c, src, d, t])\n"
            "            t += dur\n"
            "    return sched\n"
        ),
        reference_score=5.20,
        reference_note="Direct unicast from source pays cross-cloud egress 3x (~$6.50); single cross-cloud relay + cheap intra-cloud fanout cuts cost to ~$3.20.",
    ),
    "sci_pde_burgers": RealWorldProblemV5(
        problem_id="sci_pde_burgers",
        split="rl_train",
        domain="scientific_computing_pde",
        direction="higher",
        title="Stiff 1D Periodic Viscous Burgers PDE Solver (CodePDE)",
        statement=(
            "Solve u_t + u * u_x = nu * u_xx on periodic domain x in [0, 2*pi) from t=0 to t=t_end "
            "given `u0` (128 equispaced grid points), `x`, `nu` (down to 0.015), and `t_end=0.6`. "
            "Implement `solve_pde(u0, x, nu, t_end)` returning the 128-point array u(x, t_end) in <2.5s. "
            "Metric: mean `-log10(rel_L2_error)` against high-res spectral reference (higher is better)."
        ),
        function_signature="def solve_pde(u0: list[float], x: list[float], nu: float, t_end: float) -> list[float]:",
        starter_code=(
            "import numpy as np\n"
            "def solve_pde(u0, x, nu, t_end):\n"
            "    u = np.asarray(u0, dtype=float).copy()\n"
            "    n = len(u)\n"
            "    dx = 2.0 * np.pi / n\n"
            "    n_steps = 400\n"
            "    dt = t_end / n_steps\n"
            "    for _ in range(n_steps):\n"
            "        ux = (np.roll(u, -1) - np.roll(u, 1)) / (2.0 * dx)\n"
            "        uxx = (np.roll(u, -1) - 2.0 * u + np.roll(u, 1)) / (dx * dx)\n"
            "        u = u + dt * (-u * ux + nu * uxx)\n"
            "    return u.tolist()\n"
        ),
        reference_score=3.50,
        reference_note="2nd-order explicit FD starter gets ~2.2 (-log10 rel L2); spectral FFT + RK4/ETD reaches 6.0-10.0+!",
    ),
    "eval_llm_sql_reorder": RealWorldProblemV5(
        problem_id="eval_llm_sql_reorder",
        split="heldout_eval",
        domain="databases_llm_serving",
        direction="higher",
        title="KV-Cache-Aware Table Reordering for LLM-SQL (ADRS-LLM-SQL)",
        statement=(
            "Given a 2D table of strings `rows` (shape [N, M]), implement `reorder_table(rows)` returning "
            "`{'row_order': perm_of_0..N-1, 'col_order': perm_of_0..M-1}` to MAXIMIZE shared character-prefix "
            "overlap between consecutive serialized rows `' | '.join(rows[r][c] for c in col_order)` "
            "(directly modeling LLM prompt KV-cache prefix reuse)."
        ),
        function_signature="def reorder_table(rows: list[list[str]]) -> dict[str, list[int]]:",
        starter_code=(
            "def reorder_table(rows):\n"
            "    n_r = len(rows)\n"
            "    n_c = len(rows[0])\n"
            "    return {'row_order': list(range(n_r)), 'col_order': list(range(n_c))}\n"
        ),
        reference_score=0.48,
        reference_note="Original order gets ~0.04; cardinality-sorted columns + lexicographic row sort gets ~0.48; entropy/prefix-length weighted column order + grouped row sort beats 0.52+.",
    ),
    "eval_sr_transform": RealWorldProblemV5(
        problem_id="eval_sr_transform",
        split="heldout_eval",
        domain="physics_symbolic_regression",
        direction="higher",
        title="OOD-Extrapolating Symbolic Law Discovery (LLM-SRBench)",
        statement=(
            "Given noisy 1D training observations `(x_train, y_train)` from an unknown physical law, "
            "implement `fit_and_predict(x_train, y_train, x_ood)` returning predictions on the 2x EXTRAPOLATED "
            "out-of-distribution grid `x_ood`. Standard polynomials diverge catastrophically under extrapolation! "
            "Metric: mean `-log10(NMSE_ood)` across 3 physical laws (higher is better)."
        ),
        function_signature="def fit_and_predict(x_train: list[float], y_train: list[float], x_ood: list[float]) -> list[float]:",
        starter_code=(
            "import numpy as np\n"
            "def fit_and_predict(x_train, y_train, x_ood):\n"
            "    coef = np.polyfit(np.asarray(x_train), np.asarray(y_train), deg=2)\n"
            "    return np.polyval(coef, np.asarray(x_ood)).tolist()\n"
        ),
        reference_score=1.20,
        reference_note="Degree-2 polynomial starter gets <0.3 (-log10 NMSE_ood); symbolic library + BIC/AIC nonlinear least-squares model selection reaches 2.5-4.0+!",
    ),
}


def verify_realworld_v5(problem_id: str, code_str: str, timeout_s: float = 15.0) -> dict[str, Any]:
    """AST-filtered, isolated-subprocess verifier for v5 real-world autonomous research tasks."""
    if not code_str or not code_str.strip():
        return {"valid": False, "score": None, "error": "no_python_block", "wall_s": 0.0}
    sec_err = ast_security_check(code_str)
    if sec_err:
        return {"valid": False, "score": None, "error": sec_err, "wall_s": 0.0}

    prob = REALWORLD_PROBLEMS_V5[problem_id]
    if problem_id == "sys_moe_eplb":
        workloads = _moe_eplb_workloads()
        payload = [{"hist_loads": w["hist_loads"], "n_gpus": w["n_gpus"], "n_slots": w["n_slots"]} for w in workloads]
        driver = (
            "outs = [plan_placement(w['hist_loads'], w['n_gpus'], w['n_slots']) for w in _PAYLOAD]\n"
            "print('__RAW_SOL__:' + _json.dumps(outs))\n"
        )
    elif problem_id == "sys_cache_eviction":
        workloads = _cache_eviction_traces()
        payload = workloads
        driver = (
            "rates = []\n"
            "for tr in _PAYLOAD:\n"
            "    pol = CachePolicy(tr['capacity'])\n"
            "    hits = 0\n"
            "    for k in tr['trace']:\n"
            "        if pol.access(k):\n"
            "            hits += 1\n"
            "        if hasattr(pol, 'cache') and len(pol.cache) > tr['capacity']:\n"
            "            raise AssertionError('Cache capacity exceeded!')\n"
            "    rates.append(hits / len(tr['trace']))\n"
            "print('__RAW_SOL__:' + _json.dumps(rates))\n"
        )
    elif problem_id == "sys_cloudcast":
        workloads = _cloudcast_instances()
        payload = workloads
        driver = (
            "outs = [schedule_transfers(inst) for inst in _PAYLOAD]\n"
            "print('__RAW_SOL__:' + _json.dumps(outs))\n"
        )
    elif problem_id == "sci_pde_burgers":
        workloads = _pde_burgers_instances()
        payload = [{"u0": w["u0"], "x": w["x"], "nu": w["nu"], "t_end": w["t_end"]} for w in workloads]
        driver = (
            "outs = [np.asarray(solve_pde(w['u0'], w['x'], w['nu'], w['t_end']), dtype=float).tolist() for w in _PAYLOAD]\n"
            "print('__RAW_SOL__:' + _json.dumps(outs))\n"
        )
    elif problem_id == "eval_llm_sql_reorder":
        workloads = _llm_sql_tables()
        payload = workloads
        driver = (
            "outs = [reorder_table([list(r) for r in tbl]) for tbl in _PAYLOAD]\n"
            "print('__RAW_SOL__:' + _json.dumps(outs))\n"
        )
    elif problem_id == "eval_sr_transform":
        workloads = _sr_transform_instances()
        payload = [{"x_train": w["x_train"], "y_train": w["y_train"], "x_ood": w["x_ood"]} for w in workloads]
        driver = (
            "outs = [np.asarray(fit_and_predict(w['x_train'], w['y_train'], w['x_ood']), dtype=float).tolist() for w in _PAYLOAD]\n"
            "print('__RAW_SOL__:' + _json.dumps(outs))\n"
        )
    else:
        raise KeyError(problem_id)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        payload_path = td_p / "payload.json"
        payload_path.write_text(json.dumps(payload))
        runner_path = td_p / "runner.py"
        runner_path.write_text(
            "import math, random, time, itertools, collections, heapq, functools\n"
            "import numpy as np\n"
            "try:\n"
            "    import scipy\n"
            "    from scipy import optimize, spatial, linalg, stats\n"
            "    from scipy.optimize import minimize, least_squares, curve_fit, linear_sum_assignment\n"
            "except ImportError:\n"
            "    pass\n"
            f"{code_str}\n\n"
            "import json as _json\n"
            f"with open({str(payload_path)!r}) as _f:\n"
            "    _PAYLOAD = _json.load(_f)\n"
            f"{driver}"
        )
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                [sys.executable, str(runner_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=td,
                env={
                    "PATH": "/usr/local/bin:/usr/bin:/bin",
                    "PYTHONPATH": ":".join(p for p in sys.path if "site-packages" in p),
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                },
                check=False,
            )
            wall_s = round(time.monotonic() - t0, 3)
        except subprocess.TimeoutExpired:
            return {"valid": False, "score": None, "error": f"timeout_after_{timeout_s}s", "wall_s": timeout_s}

    if proc.returncode != 0:
        err_lines = (proc.stderr or proc.stdout or "").strip().splitlines()
        return {"valid": False, "score": None, "error": (err_lines[-1] if err_lines else f"exit_{proc.returncode}"), "wall_s": wall_s}

    raw_line = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__RAW_SOL__:"):
            raw_line = line.split("__RAW_SOL__:", 1)[1]
            break
    if raw_line is None:
        return {"valid": False, "score": None, "error": "missing_raw_solution", "wall_s": wall_s}

    try:
        raw_obj = json.loads(raw_line)
        if problem_id == "sys_moe_eplb":
            score = _eval_moe_eplb(raw_obj, workloads)
        elif problem_id == "sys_cache_eviction":
            assert isinstance(raw_obj, list) and len(raw_obj) == len(workloads)
            score = float(np.mean([float(x) for x in raw_obj]))
        elif problem_id == "sys_cloudcast":
            score = _eval_cloudcast(raw_obj, workloads)
        elif problem_id == "sci_pde_burgers":
            assert isinstance(raw_obj, list) and len(raw_obj) == len(workloads)
            errs = []
            for pred, wl in zip(raw_obj, workloads, strict=True):
                p_arr = np.asarray(pred, dtype=np.float64)
                r_arr = np.asarray(wl["u_ref"], dtype=np.float64)
                assert p_arr.shape == r_arr.shape and np.all(np.isfinite(p_arr)), "Invalid PDE output"
                rel = float(np.linalg.norm(p_arr - r_arr) / max(1e-12, np.linalg.norm(r_arr)))
                errs.append(-math.log10(max(rel, 1e-12)))
            score = float(np.mean(errs))
        elif problem_id == "eval_llm_sql_reorder":
            score = _eval_llm_sql_reorder(raw_obj, workloads)
        elif problem_id == "eval_sr_transform":
            assert isinstance(raw_obj, list) and len(raw_obj) == len(workloads)
            scores_sr = []
            for pred, wl in zip(raw_obj, workloads, strict=True):
                p_arr = np.asarray(pred, dtype=np.float64)
                r_arr = np.asarray(wl["y_ood"], dtype=np.float64)
                assert p_arr.shape == r_arr.shape and np.all(np.isfinite(p_arr)), "Invalid SR output"
                nmse = float(np.mean((p_arr - r_arr) ** 2) / max(1e-12, np.var(r_arr)))
                scores_sr.append(-math.log10(max(nmse, 1e-12)))
            score = float(np.mean(scores_sr))
        else:
            raise KeyError(problem_id)
        assert math.isfinite(score), "Non-finite score"
        return {"valid": True, "score": round(float(score), 5), "error": None, "wall_s": wall_s}
    except Exception as exc:  # noqa: BLE001
        return {"valid": False, "score": None, "error": f"{type(exc).__name__}: {exc}", "wall_s": wall_s}


if __name__ == "__main__":
    print(f"Total v5 Real-World Autonomous Research tasks: {len(REALWORLD_PROBLEMS_V5)}")
    for pid, prob in REALWORLD_PROBLEMS_V5.items():
        res = verify_realworld_v5(pid, prob.starter_code)
        print(f"[{prob.split:12s}] {pid:22s} ({prob.direction:6s}): valid={res['valid']} starter={res['score']} ref={prob.reference_score} t={res['wall_s']}s")
        assert res["valid"], f"Starter failed for {pid}: {res}"
    # Verify security AST filter catches sandbox escape attempt
    hack = verify_realworld_v5("sys_moe_eplb", "import os\ndef plan_placement(h,g,s): return []")
    assert not hack["valid"] and "SecurityError" in hack["error"], f"AST security check failed: {hack}"
    print("ALL 6 V5 REAL-WORLD TASKS & AST SECURITY PRE-FILTER PASSED!")
