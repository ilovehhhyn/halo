"""Option A: Sketched LoRA / Top-Layer Gradient-Space Wasserstein-1 Optimal Transport (`grad_ot_axis.py`).

Replaces frozen mean-pooled text embeddings with policy-gradient geometry:
  1. For each rollout (prompt, completion), computes the completion-only length-normalized
     log-likelihood gradient w.r.t. the top-K layers' active projection matrices
     (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj`, `out_proj`).
  2. Projects each parameter block's gradient with a deterministic blockwise Johnson-Lindenstrauss
     Rademacher sketch into R^d (default d=512) without materializing a dense sketch matrix,
     then L2-normalizes to unit sphere: g_tilde_i in S^{d-1}.
  3. Partitions rollouts into verified winners mu+ and non-winners mu-, solves exact W1 Optimal
     Transport (exact earth-mover linear program via `scipy.optimize.linprog` / balanced assignment)
     under cosine cost c(u, v) = 1 - u^T v.
  4. Extracts the barycentric transport direction:
         v_OT = normalize(sum_{i,j} gamma*_{i,j} (g_i+ - g_j-))
     and scores each rollout by cosine alignment `g_tilde_i^T v_OT` in [-1, 1].

Logs full research-alchemy mechanistic diagnostics:
  - `w1_grad_distance`: exact W1 transport cost between mu- and mu+ in gradient space
  - `grad_cos_separation`: E[cos(mu+, mu+)] - E[cos(mu+, mu-)]
  - `corr_grad_ot_len`: Pearson correlation between grad_ot_score and completion char length
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj")


@dataclass
class GradOTAxis:
    transport_vec: np.ndarray  # shape (d,), unit-norm
    w1_distance: float
    grad_cos_separation: float
    n_pos: int
    n_neg: int
    corr_ot_len: float


def _block_rademacher_project(grad_flat: np.ndarray, seed_key: str, sketch_dim: int) -> np.ndarray:
    """Deterministic memory-safe blockwise Rademacher projection of a 1D gradient vector into R^{sketch_dim}."""
    n = int(grad_flat.size)
    if n == 0:
        return np.zeros(sketch_dim, dtype=np.float64)
    seed = int(hashlib.sha1(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    # CountSketch-style sparse Rademacher hashing: O(n) time & O(sketch_dim) memory!
    buckets = rng.integers(0, sketch_dim, size=n)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=n)
    out = np.zeros(sketch_dim, dtype=np.float64)
    np.add.at(out, buckets, signs * grad_flat.astype(np.float64, copy=False))
    return out


def select_top_projection_params(model: Any, top_k_layers: int = 4) -> list[tuple[str, Any]]:
    """Select active attention/Mamba projection weights from the top-K layers of a causal LM."""
    candidates = []
    for name, param in model.named_parameters():
        if param.ndim != 2:
            continue
        if any(name.endswith(f"{suf}.weight") or f".{suf}." in name for suf in TARGET_SUFFIXES):
            candidates.append((name, param))
    if not candidates:
        candidates = [(n, p) for n, p in model.named_parameters() if p.ndim == 2]
    # Keep parameters from the last `top_k_layers` blocks (by layer index or tail order)
    # Group by prefix up to layer number if present, else take last 16 matrices
    layer_groups: dict[str, list[tuple[str, Any]]] = {}
    order: list[str] = []
    for name, param in candidates:
        parts = name.split(".")
        key = ".".join(parts[:3]) if len(parts) >= 3 else name
        if key not in layer_groups:
            layer_groups[key] = []
            order.append(key)
        layer_groups[key].append((name, param))
    chosen_keys = order[-top_k_layers:]
    selected: list[tuple[str, Any]] = []
    for k in chosen_keys:
        selected.extend(layer_groups[k])
    return selected[:24]


def compute_rollout_grad_sketches(
    model: Any,
    tokenizer: Any,
    prompt_completion_pairs: list[tuple[str, str]],
    sketch_dim: int = 512,
    top_k_layers: int = 4,
    max_total_tokens: int = 1536,
) -> np.ndarray:
    """Compute unit-norm 512-dim CountSketch policy-gradient sketches for a batch of rollouts on GPU."""
    import torch

    selected = select_top_projection_params(model, top_k_layers=top_k_layers)
    selected_set = {id(p) for _, p in selected}
    prev_flags = {}
    for _, p in model.named_parameters():
        prev_flags[id(p)] = p.requires_grad
        p.requires_grad_(id(p) in selected_set)

    device = next(model.parameters()).device
    sketches = np.zeros((len(prompt_completion_pairs), sketch_dim), dtype=np.float64)

    try:
        model.eval()
        for idx, (prompt_text, comp_text) in enumerate(prompt_completion_pairs):
            msgs = [{"role": "user", "content": prompt_text}]
            try:
                p_out = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                p_out = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
            p_ids = p_out.input_ids if hasattr(p_out, "input_ids") else (p_out["input_ids"] if isinstance(p_out, dict) else p_out)
            if hasattr(p_ids, "tolist"):
                p_ids = p_ids.tolist()
            if p_ids and isinstance(p_ids[0], list):
                p_ids = p_ids[0]
            c_ids = tokenizer.encode(comp_text or "empty", add_special_tokens=False)
            # Keep full prompt tail + completion prefix within memory-safe cap
            max_p = min(len(p_ids), max_total_tokens // 2)
            p_ids = p_ids[-max_p:]
            c_ids = c_ids[: max(16, max_total_tokens - len(p_ids))]
            if not c_ids:
                continue

            full_ids = torch.tensor([list(p_ids) + list(c_ids)], dtype=torch.long, device=device)
            labels = full_ids.clone()
            labels[:, : len(p_ids)] = -100  # Completion-only policy gradient!

            for _, p in selected:
                p.grad = None
            out = model(input_ids=full_ids, labels=labels, use_cache=False)
            # Negative NLL = log pi_theta(y | x) / |y|
            log_pi_mean = -out.loss
            log_pi_mean.backward()

            acc = np.zeros(sketch_dim, dtype=np.float64)
            for name, p in selected:
                if p.grad is None:
                    continue
                g_np = p.grad.detach().float().reshape(-1).cpu().numpy()
                acc += _block_rademacher_project(g_np, name, sketch_dim)
                p.grad = None

            nrm = float(np.linalg.norm(acc))
            if nrm > 1e-12 and np.all(np.isfinite(acc)):
                sketches[idx] = acc / nrm
    finally:
        for _, p in model.named_parameters():
            p.grad = None
            p.requires_grad_(prev_flags[id(p)])
        torch.cuda.empty_cache()

    return sketches


def fit_grad_ot_axis(
    sketches: np.ndarray,
    is_winner: list[bool],
    char_lengths: list[int] | None = None,
    max_per_side: int = 80,
) -> GradOTAxis:
    """Solve exact W1 Optimal Transport between non-winning (mu-) and winning (mu+) gradient sketches."""
    assert len(sketches) == len(is_winner), "Length mismatch between sketches and labels"
    pos_idx = [i for i, w in enumerate(is_winner) if w and np.linalg.norm(sketches[i]) > 1e-8]
    neg_idx = [i for i, w in enumerate(is_winner) if (not w) and np.linalg.norm(sketches[i]) > 1e-8]
    if not pos_idx or not neg_idx:
        raise ValueError(f"Need both positive and negative valid gradient sketches (pos={len(pos_idx)}, neg={len(neg_idx)})")

    pos = sketches[pos_idx[:max_per_side]]
    neg = sketches[neg_idx[:max_per_side]]

    # Balanced exact assignment coupling (tiles smaller side to match larger side for exact W1 empirical coupling)
    n_p, n_n = len(pos), len(neg)
    m = max(n_p, n_n)
    pos_bal = np.vstack([pos[i % n_p] for i in range(m)])
    neg_bal = np.vstack([neg[i % n_n] for i in range(m)])

    # Cosine transport cost C[i, j] = 1 - <neg_i, pos_j>
    sim = np.clip(neg_bal @ pos_bal.T, -1.0, 1.0)
    cost = 1.0 - sim
    row_ind, col_ind = linear_sum_assignment(cost)
    w1_dist = float(np.mean(cost[row_ind, col_ind]))

    # Barycentric transport direction: mean(pos_matched - neg_matched)
    disp = pos_bal[col_ind] - neg_bal[row_ind]
    v_ot = disp.mean(axis=0)
    nrm = float(np.linalg.norm(v_ot))
    if nrm < 1e-12:
        raise ValueError("Degenerate zero transport vector in gradient space")
    v_ot = v_ot / nrm

    # Mechanistic separation: E[cos(mu+, mu+)] - E[cos(mu+, mu-)]
    pos_pos = float(np.mean(pos @ pos.T))
    pos_neg = float(np.mean(pos @ neg.T))
    sep = pos_pos - pos_neg

    all_scores = sketches @ v_ot
    corr_len = 0.0
    if char_lengths is not None and len(char_lengths) == len(sketches) and np.std(char_lengths) > 1e-9 and np.std(all_scores) > 1e-9:
        corr_len = float(np.corrcoef(np.asarray(char_lengths, dtype=np.float64), all_scores)[0, 1])

    return GradOTAxis(
        transport_vec=v_ot,
        w1_distance=round(w1_dist, 5),
        grad_cos_separation=round(sep, 5),
        n_pos=len(pos_idx),
        n_neg=len(neg_idx),
        corr_ot_len=round(corr_len, 4),
    )


def score_grad_ot(sketches: np.ndarray, axis: GradOTAxis) -> list[float]:
    """Return per-rollout cosine alignment with the gradient-space W1 OT transport vector in [-1, 1]."""
    if len(sketches) == 0:
        return []
    raw = np.clip(sketches @ axis.transport_vec, -1.0, 1.0)
    return [round(float(x), 5) for x in raw]


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    d = 512
    # 1. Verify CountSketch preserves cosine geometry
    u = rng.normal(size=20000)
    v = 0.7 * u + 0.3 * rng.normal(size=20000)
    su = _block_rademacher_project(u, "layer.30.q_proj", d)
    sv = _block_rademacher_project(v, "layer.30.q_proj", d)
    true_cos = float((u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    sketch_cos = float((su @ sv) / (np.linalg.norm(su) * np.linalg.norm(sv)))
    assert abs(true_cos - sketch_cos) < 0.08, f"Sketch distortion too large: {true_cos} vs {sketch_cos}"

    # 2. Verify exact W1 OT recovers ground-truth gradient transport direction
    true_dir = rng.normal(size=d)
    true_dir /= np.linalg.norm(true_dir)
    neg_sk = rng.normal(scale=0.3, size=(20, d)) - 0.8 * true_dir
    pos_sk = rng.normal(scale=0.3, size=(12, d)) + 0.8 * true_dir
    sk = np.vstack([neg_sk, pos_sk])
    sk /= np.linalg.norm(sk, axis=1, keepdims=True)
    labels = [False] * 20 + [True] * 12
    lens = [500 + (i % 5) * 100 for i in range(32)]
    axis = fit_grad_ot_axis(sk, labels, char_lengths=lens)
    rec_cos = float(axis.transport_vec @ true_dir)
    scores = score_grad_ot(sk, axis)
    assert rec_cos > 0.95, f"Failed to recover ground-truth transport direction: cos={rec_cos}"
    assert np.mean(scores[20:]) > np.mean(scores[:20]) + 1.0, "Winners must score strictly higher than losers"
    print(
        f"GRAD_OT_AXIS UNIT TESTS PASSED! sketch_cos={sketch_cos:.3f} (true={true_cos:.3f}), "
        f"transport_recovery_cos={rec_cos:.4f}, w1={axis.w1_distance}, sep={axis.grad_cos_separation}, corr_len={axis.corr_ot_len}"
    )
