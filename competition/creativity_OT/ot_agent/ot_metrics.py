"""Exact Optimal-Transport (Wasserstein-1) behavioral metrics and cluster-bootstrap CIs.

Computes exact empirical W1 distance in unit-normalized semantic action embedding space:
  C_ij = 1 - e_i^T e_j  (cosine distance in [0, 2]).
For equal-size empirical distributions, uses `scipy.optimize.linear_sum_assignment` (O(n^3) exact).
For unequal-size empirical distributions, solves the exact Earth Mover's Distance LP via `scipy.optimize.linprog` (HiGHS).
"""

import numpy as np
from scipy.optimize import linear_sum_assignment, linprog


def _normalize_rows(embs: np.ndarray) -> np.ndarray:
    arr = np.asarray(embs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D array, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


def cosine_cost_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = _normalize_rows(a)
    nb = _normalize_rows(b)
    cost = 1.0 - na @ nb.T
    return np.clip(cost, 0.0, 2.0)


def exact_w1_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Exact empirical Wasserstein-1 distance between two sets of embeddings under cosine distance."""
    cost = cosine_cost_matrix(a, b)
    n, m = cost.shape
    if n == m:
        row_ind, col_ind = linear_sum_assignment(cost)
        return float(cost[row_ind, col_ind].mean())

    # Exact EMD LP for unequal empirical sizes: min sum_{i,j} C_ij pi_ij
    # s.t. sum_j pi_ij = 1/n, sum_i pi_ij = 1/m, pi_ij >= 0
    c = cost.reshape(-1)
    a_eq = np.zeros((n + m, n * m), dtype=np.float64)
    b_eq = np.empty(n + m, dtype=np.float64)
    for i in range(n):
        a_eq[i, i * m : (i + 1) * m] = 1.0
        b_eq[i] = 1.0 / n
    for j in range(m):
        a_eq[n + j, j :: m] = 1.0
        b_eq[n + j] = 1.0 / m
    res = linprog(c, A_eq=a_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    if not res.success:
        raise RuntimeError(f"EMD LP failed: {res.message}")
    return float(max(0.0, res.fun))


def mean_pairwise_cosine_distance(embs: np.ndarray) -> float:
    """Measure internal diversity of a set of proposed interventions."""
    cost = cosine_cost_matrix(embs, embs)
    n = cost.shape[0]
    if n < 2:
        return 0.0
    return float((cost.sum() - np.trace(cost)) / (n * (n - 1)))


def compute_ot_report(base_embs: np.ndarray, model_embs: np.ndarray, expert_embs: np.ndarray) -> dict:
    """Return behavioral transport metrics measuring shift away from base habits and toward expert taste."""
    w1_base_model = exact_w1_distance(base_embs, model_embs)
    w1_base_expert = exact_w1_distance(base_embs, expert_embs)
    w1_model_expert = exact_w1_distance(model_embs, expert_embs)
    return {
        "W1_base_to_model": w1_base_model,
        "W1_base_to_expert": w1_base_expert,
        "W1_model_to_expert": w1_model_expert,
        "transport_gain": w1_base_expert - w1_model_expert,
        "base_diversity": mean_pairwise_cosine_distance(base_embs),
        "model_diversity": mean_pairwise_cosine_distance(model_embs),
        "expert_diversity": mean_pairwise_cosine_distance(expert_embs),
    }


def cluster_bootstrap_ci(
    values: list[float] | np.ndarray,
    groups: list[str],
    n_resamples: int = 10000,
    seed: int = 11,
) -> dict:
    """Cluster-bootstrap 95% confidence interval resampling whole task/competition families."""
    vals = np.asarray(values, dtype=np.float64)
    if len(vals) != len(groups) or len(vals) == 0:
        raise ValueError("values and groups must be non-empty and equal length")
    by_group: dict[str, list[float]] = {}
    for v, g in zip(vals, groups, strict=True):
        by_group.setdefault(str(g), []).append(float(v))
    group_arrays = [np.asarray(vs, dtype=np.float64) for vs in by_group.values()]
    group_sums = np.array([a.sum() for a in group_arrays], dtype=np.float64)
    group_counts = np.array([len(a) for a in group_arrays], dtype=np.float64)
    n_groups = len(group_arrays)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_groups, size=(n_resamples, n_groups))
    boot_means = group_sums[idx].sum(axis=1) / group_counts[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": float(vals.mean()),
        "interval_95": [float(lo), float(hi)],
        "n_obs": int(len(vals)),
        "n_clusters": int(n_groups),
        "n_resamples": int(n_resamples),
    }
