"""Dynamic Decision Chunking, Hindsight Pivotal Attribution, and OT Improvement Axis.

Implements the 3-stage core research framework:
  1. Dynamic Decision Chunking (`segment_decision_chunks`):
     Segments trajectories/rollouts into variable-length strategic decision chunks
     (using structural/conceptual pivots + embedding-shift spikes + optional token-entropy
     spikes), cleanly separating conceptual decisions from execution boilerplate.
  2. Hindsight Pivotal-Decision Attribution (`attribute_pivotal_decisions`):
     Works backward from verified outcomes R(tau) using counterfactual sibling comparison
     (or step-level incumbent deltas in multi-round discovery) so chunks shared with
     low-outcome rollouts get attenuated and truly pivotal strategic shifts get credit.
  3. Optimal Transport as an Improvement Axis (`fit_ot_improvement_axis` / `score_chunk_on_axis`):
     Computes the exact EMD coupling gamma* between low-outcome chunks (mu_-) and
     hindsight-pivotal high-outcome chunks (mu_+), extracts BOTH the barycentric
     displacement field v(x) = T(x) - x (and principal axis u*) AND the dual Kantorovich
     potential phi(x), and scores any new chunk/move along that improvement axis.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linprog

BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:import |from .+ import |# ---|```|def solve\(|return\b|try:|except\b|for .+ in range\(|"
    r"Accept only if .*(?:strictly|increases|decreases)|Verify on the next fixed-budget|"
    r"(?:1\.|2\.|3\.|4\.)?\s*(?:Bottleneck Analysis|Why Obvious Local Tweaks Fail|"
    r"Mathematical/Algorithmic Breakthrough|Falsifier & Expected Gain|Hypothesis & Mechanism|"
    r"Falsification Criterion|Implementation Plan):?\s*$)",
    re.IGNORECASE,
)

PIVOT_MARKERS_RE = re.compile(
    r"\b(instead of|rather than|however|key insight|bottleneck|breakthrough|replace|reformulate|"
    r"switch(?:ing)? from|decouple|eliminate|orthogonal|relaxation|constrain|invariant|"
    r"counterexample|dual|spectral|simulated annealing|slsqp|legendre|paley|quadratic residue|"
    r"falsif|reject if|accept only)\b",
    re.IGNORECASE,
)

MOVE_TYPE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("constraint_reformulation", re.compile(r"\b(constraint|feasible|bound|penalty|reformulat|invariant|relax|lagrang|kkt|convex)\b", re.I)),
    ("algorithmic_choice", re.compile(r"\b(slsqp|l-bfgs|fft|anneal|branch|dynamic programming|greedy|legendre|paley|residue|kernel|spectral|barycent|transport)\b", re.I)),
    ("ansatz_shift", re.compile(r"\b(instead of|rather than|switch|replace|breakthrough|key insight|decouple|symmetry|signed|asymmetric)\b", re.I)),
    ("failure_critique", re.compile(r"\b(fail|insufficient|plateau|stuck|local optimum|myopi|saturat|degenerate|collapse)\b", re.I)),
    ("falsifier_test", re.compile(r"\b(falsif|reject if|accept only|verify|expected gain|ablation)\b", re.I)),
    ("bottleneck_diagnosis", re.compile(r"\b(bottleneck|cause|because|dominated by|limitation|overhead)\b", re.I)),
]


@dataclass
class DecisionChunk:
    chunk_id: str
    trajectory_id: str
    chunk_index: int
    move_type: str
    text: str
    is_boilerplate: bool
    char_len: int
    pivotal_score: float = 0.0
    cf_specificity: float = 1.0
    outcome_advantage: float = 0.0
    embedding: np.ndarray | None = None


def _strip_think(text: str) -> str:
    if not text:
        return ""
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def _hash_ngram_embed(texts: list[str], dim: int = 256) -> np.ndarray:
    """Fast deterministic unit-normalized lexical+structural embedding for CPU-only use."""
    if not texts:
        return np.zeros((0, dim), dtype=np.float64)
    mat = np.zeros((len(texts), dim), dtype=np.float64)
    for row_idx, txt in enumerate(texts):
        clean = re.sub(r"\s+", " ", (txt or "").lower()).strip()
        words = re.findall(r"[a-z_][a-z0-9_]{1,}", clean)
        tokens = words + [f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1)]
        # Add character 4-grams for mathematical/symbolic smoothness
        for i in range(max(0, len(clean) - 3)):
            tokens.append("#" + clean[i : i + 4])
        for tok in tokens:
            h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little")
            idx = h % dim
            sign = 1.0 if ((h >> 17) & 1) == 0 else -1.0
            weight = 1.5 if "_" in tok else (1.2 if not tok.startswith("#") else 0.4)
            mat[row_idx, idx] += sign * weight
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return mat / norms


def _classify_move(text: str) -> str:
    for mtype, pat in MOVE_TYPE_PATTERNS:
        if pat.search(text):
            return mtype
    return "strategic_step"


def _is_execution_boilerplate(text: str) -> bool:
    s = (text or "").strip()
    if len(s) < 28:
        return True
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if not lines:
        return True
    non_bp = [ln for ln in lines if not BOILERPLATE_LINE_RE.match(ln)]
    if not non_bp:
        return True
    # Pure code assignment / loop without conceptual commentary
    alpha_words = re.findall(r"[A-Za-z]{3,}", " ".join(non_bp))
    if len(alpha_words) < 5:
        return True
    # Pure generic falsifier sentence with no task-specific variable/mechanism
    if (
        s.lower().startswith(("accept only if", "verify on the next fixed-budget"))
        and len(alpha_words) < 22
        and not any(k in s.lower() for k in ("because", "without", "within", "exceed", "overlap", "variance"))
    ):
        return True
    return False


def _extract_atomic_units(raw_text: str) -> list[tuple[str, bool]]:
    """Split text into (unit_text, from_code_comment_or_sig) while stripping pure code scaffolding."""
    vis = _strip_think(raw_text)
    if not vis:
        return []
    units: list[tuple[str, bool]] = []
    # Match both closed ```...``` blocks AND unclosed trailing ```... blocks from truncated rollouts
    parts = re.split(r"(```(?:python)?\s*\n.*?(?:```|$))", vis, flags=re.DOTALL | re.IGNORECASE)
    for part in parts:
        p = part.strip()
        if not p:
            continue
        if p.startswith("```"):
            inner = re.sub(r"^```(?:python)?\s*\n|```$", "", p, flags=re.DOTALL | re.IGNORECASE).strip()
            strat_lines = []
            for ln in inner.splitlines():
                ls = ln.strip()
                if ls.startswith("#") and len(ls) > 14 and not ls.startswith("# ---"):
                    strat_lines.append(ls.lstrip("# -"))
                elif any(k in ls for k in ("minimize(", "linprog(", "differential_evolution(", "basinhopping(", "fft", "convolve", "anneal")):
                    strat_lines.append(ls[:140])
            if strat_lines:
                units.append(("Algorithmic implementation: " + "; ".join(strat_lines[:6]), True))
            continue

        # Also strip trailing raw Python (e.g., if `def solve` appeared without opening ```)
        if "\ndef solve(" in p:
            p = p.split("\ndef solve(", 1)[0].strip()
        for para in re.split(r"\n{2,}", p):
            para = para.strip()
            if not para:
                continue
            sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n(?=[-*•\d])", para) if x.strip()]
            for sent in sents:
                cleaned = re.sub(
                    r"^(?:\d+\.\s*)?\*{0,2}(?:Bottleneck Analysis|Why Obvious Local Tweaks Fail|Mathematical/Algorithmic Breakthrough|Falsifier & Expected Gain|Hypothesis & Mechanism|Falsification Criterion|Implementation Plan)\*{0,2}:?\s*",
                    "",
                    sent,
                    flags=re.I,
                ).strip()
                if cleaned:
                    units.append((cleaned, False))
    return units


def segment_decision_chunks(
    text: str,
    trajectory_id: str = "traj",
    embed_fn=None,
    token_entropies: list[float] | None = None,
    shift_z: float = 0.35,
    max_chunk_chars: int = 520,
) -> list[DecisionChunk]:
    """Dynamically segment a trajectory/rollout into variable-length decision chunks.

    Combines:
      - Execution-boilerplate stripping (raw code scaffolding / generic headers separated)
      - Structural pivot markers (`instead of`, `key insight`, `falsifier`, code strategy blocks)
      - Dynamic semantic shift spikes: splits whenever consecutive unit cosine distance
        exceeds mean + shift_z * std (adapting chunk boundaries to idea density)
      - Optional token-entropy spike guidance when token_entropies are supplied.
    """
    raw_units = _extract_atomic_units(text)
    if not raw_units:
        return []

    kept_units: list[tuple[str, bool]] = []
    boilerplate_units: list[str] = []
    for u_txt, is_code in raw_units:
        if not is_code and _is_execution_boilerplate(u_txt):
            boilerplate_units.append(u_txt)
        else:
            kept_units.append((u_txt, is_code))

    if not kept_units:
        return []

    unit_texts = [u[0] for u in kept_units]
    embs = embed_fn(unit_texts) if embed_fn is not None else _hash_ngram_embed(unit_texts)

    # Compute consecutive semantic shifts
    shifts = [0.0]
    for i in range(1, len(embs)):
        cos = float(np.dot(embs[i - 1], embs[i]))
        shifts.append(max(0.0, 1.0 - cos))
    arr_s = np.asarray(shifts[1:], dtype=np.float64) if len(shifts) > 1 else np.array([0.0])
    thresh = float(arr_s.mean() + shift_z * arr_s.std()) if len(arr_s) > 1 else 0.5

    # Optional entropy spike signal mapped proportionally across units
    ent_spikes = [False] * len(kept_units)
    if token_entropies and len(token_entropies) >= len(kept_units):
        he = np.asarray(token_entropies, dtype=np.float64)
        e_thresh = float(he.mean() + 0.75 * he.std())
        step = len(he) / len(kept_units)
        for idx in range(len(kept_units)):
            seg = he[int(idx * step) : max(int(idx * step) + 1, int((idx + 1) * step))]
            if len(seg) > 0 and float(seg.max()) > e_thresh:
                ent_spikes[idx] = True

    groups: list[list[str]] = [[kept_units[0][0]]]
    prev_is_code = kept_units[0][1]
    for i in range(1, len(kept_units)):
        u_txt, is_code = kept_units[i]
        cur_len = sum(len(x) for x in groups[-1])
        has_pivot = bool(PIVOT_MARKERS_RE.search(u_txt[:120]))
        split_here = (
            (is_code != prev_is_code)
            or (shifts[i] > thresh and cur_len >= 80)
            or (has_pivot and cur_len >= 120)
            or ent_spikes[i]
            or (cur_len + len(u_txt) > max_chunk_chars)
        )
        if split_here:
            groups.append([u_txt])
        else:
            groups[-1].append(u_txt)
        prev_is_code = is_code

    chunks: list[DecisionChunk] = []
    for k, grp in enumerate(groups):
        c_txt = " ".join(grp).strip()
        if not c_txt:
            continue
        chunks.append(
            DecisionChunk(
                chunk_id=f"{trajectory_id}#c{k}",
                trajectory_id=trajectory_id,
                chunk_index=k,
                move_type=_classify_move(c_txt),
                text=c_txt,
                is_boilerplate=False,
                char_len=len(c_txt),
            )
        )
    if chunks:
        c_embs = embed_fn([c.text for c in chunks]) if embed_fn is not None else _hash_ngram_embed([c.text for c in chunks])
        for c, e in zip(chunks, c_embs, strict=True):
            c.embedding = e
    return chunks


def attribute_pivotal_decisions(
    groups: list[dict[str, Any]],
    embed_fn=None,
) -> list[DecisionChunk]:
    """Hindsight attribution working backward from verified outcomes R(tau).

    Each item in `groups` represents one same-problem / same-parent comparison group:
      {
        "group_id": str,
        "trajectories": [
          {
            "trajectory_id": str,
            "text": str,
            "outcome": float,                 # R(tau), higher is better
            "step_delta": float | None,       # Optional step-level delta over prior best (multi-round)
            "valid": bool,
          }, ...
        ]
      }
    """
    all_attributed: list[DecisionChunk] = []
    for grp in groups:
        trajs = grp["trajectories"]
        if len(trajs) < 2:
            continue
        outcomes = np.asarray([float(t["outcome"]) for t in trajs], dtype=np.float64)
        std_o = float(outcomes.std())
        if std_o < 1e-12:
            continue
        mean_o = float(outcomes.mean())

        # Chunk every trajectory dynamically
        traj_chunks: list[tuple[dict[str, Any], float, list[DecisionChunk]]] = []
        for t in trajs:
            adv = (float(t["outcome"]) - mean_o) / (std_o + 1e-9)
            if t.get("step_delta") is not None:
                # Multi-step counterfactual: only credit positive step delta over prior incumbent
                sd = float(t["step_delta"])
                if sd <= 0 and adv > 0:
                    adv = min(adv, -0.05)  # valid but non-improving round shouldn't look pivotal
            chs = segment_decision_chunks(t["text"], trajectory_id=t["trajectory_id"], embed_fn=embed_fn)
            traj_chunks.append((t, adv, chs))

        # Pool opposite-outcome embeddings for counterfactual specificity check
        pos_embs = [c.embedding for _, adv, chs in traj_chunks if adv > 0.1 for c in chs if c.embedding is not None]
        neg_embs = [c.embedding for _, adv, chs in traj_chunks if adv <= 0.0 for c in chs if c.embedding is not None]
        pos_mat = np.stack(pos_embs, axis=0) if pos_embs else None
        neg_mat = np.stack(neg_embs, axis=0) if neg_embs else None

        for t, adv, chs in traj_chunks:
            if not chs:
                continue
            opp_mat = neg_mat if adv > 0 else pos_mat
            for c in chs:
                if c.embedding is None:
                    continue
                if opp_mat is not None and len(opp_mat) > 0:
                    max_opp_sim = float((opp_mat @ c.embedding).max())
                    cf_spec = float(np.clip(1.0 - max_opp_sim, 0.10, 1.0))
                else:
                    cf_spec = 1.0
                # Strategic leverage bonus: ansatz shifts & algorithmic choices carry higher decision leverage
                lev = 1.25 if c.move_type in ("ansatz_shift", "algorithmic_choice", "constraint_reformulation") else 0.85
                c.outcome_advantage = float(adv)
                c.cf_specificity = cf_spec
                c.pivotal_score = float(adv * cf_spec * lev)
                all_attributed.append(c)

    return all_attributed


@dataclass
class OTImprovementAxis:
    mu_minus_embs: np.ndarray        # (n, d)
    mu_plus_embs: np.ndarray         # (m, d)
    weights_minus: np.ndarray        # (n,)
    weights_plus: np.ndarray         # (m,)
    coupling: np.ndarray             # (n, m) exact gamma*
    w1_distance: float
    barycentric_targets: np.ndarray  # (n, d) T(x_i)
    displacement_vectors: np.ndarray # (n, d) v(x_i) = T(x_i) - x_i
    principal_axis: np.ndarray       # (d,) unit mean displacement u*
    dual_psi: np.ndarray             # (n,)
    dual_phi: np.ndarray             # (m,)
    mean_len_minus: float
    mean_len_plus: float


def fit_ot_improvement_axis(chunks: list[DecisionChunk], max_per_side: int = 80) -> OTImprovementAxis:
    """Solve exact EMD LP between low-outcome chunks (mu_-) and hindsight-pivotal chunks (mu_+)."""
    pos = sorted([c for c in chunks if c.pivotal_score > 0.15 and c.embedding is not None], key=lambda c: -c.pivotal_score)[:max_per_side]
    neg = sorted([c for c in chunks if c.pivotal_score < -0.10 and c.embedding is not None], key=lambda c: c.pivotal_score)[:max_per_side]
    if not pos or not neg:
        raise ValueError(f"Need both positive and negative pivotal chunks to fit OT axis (got pos={len(pos)}, neg={len(neg)})")

    x_mat = np.stack([c.embedding for c in neg], axis=0).astype(np.float64)
    y_mat = np.stack([c.embedding for c in pos], axis=0).astype(np.float64)
    x_mat /= np.clip(np.linalg.norm(x_mat, axis=1, keepdims=True), 1e-12, None)
    y_mat /= np.clip(np.linalg.norm(y_mat, axis=1, keepdims=True), 1e-12, None)

    a = np.asarray([abs(c.pivotal_score) for c in neg], dtype=np.float64)
    b = np.asarray([c.pivotal_score for c in pos], dtype=np.float64)
    a /= a.sum()
    b /= b.sum()

    n, m = len(neg), len(pos)
    cost = np.clip(1.0 - x_mat @ y_mat.T, 0.0, 2.0)

    c_vec = cost.reshape(-1)
    a_eq = np.zeros((n + m, n * m), dtype=np.float64)
    b_eq = np.concatenate([a, b])
    for i in range(n):
        a_eq[i, i * m : (i + 1) * m] = 1.0
    for j in range(m):
        a_eq[n + j, j :: m] = 1.0

    res = linprog(c_vec, A_eq=a_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    if not res.success:
        raise RuntimeError(f"Exact OT LP failed: {res.message}")

    gamma = res.x.reshape(n, m)
    # Barycentric map T(x_i) = sum_j (gamma_ij / a_i) y_j
    t_map = (gamma / np.clip(a[:, None], 1e-12, None)) @ y_mat
    disp = t_map - x_mat
    mean_disp = (a[:, None] * disp).sum(axis=0)
    axis_norm = float(np.linalg.norm(mean_disp))
    u_star = (mean_disp / axis_norm) if axis_norm > 1e-12 else np.zeros_like(mean_disp)

    # Extract Kantorovich dual potentials from LP duals (align sign so E_{mu+}[phi] > E_{mu-}[phi])
    duals = np.asarray(res.eqlin.marginals, dtype=np.float64)
    psi_raw, phi_raw = -duals[:n], duals[n:]
    # Check primal-dual sign orientation: phi_j - psi_i <= C_ij vs -psi_i + phi_j
    if float(np.dot(b, phi_raw) - np.dot(a, psi_raw)) < 0:
        psi_raw, phi_raw = -psi_raw, -phi_raw
    # Center potentials around 0
    shift = 0.5 * (float(np.dot(b, phi_raw)) + float(np.dot(a, psi_raw)))
    phi = phi_raw - shift
    psi = psi_raw - shift

    return OTImprovementAxis(
        mu_minus_embs=x_mat,
        mu_plus_embs=y_mat,
        weights_minus=a,
        weights_plus=b,
        coupling=gamma,
        w1_distance=float(max(0.0, res.fun)),
        barycentric_targets=t_map,
        displacement_vectors=disp,
        principal_axis=u_star,
        dual_psi=psi,
        dual_phi=phi,
        mean_len_minus=float(np.mean([c.char_len for c in neg])),
        mean_len_plus=float(np.mean([c.char_len for c in pos])),
    )


def score_chunk_on_axis(chunk_emb: np.ndarray, axis: OTImprovementAxis, ref_emb: np.ndarray | None = None) -> dict[str, float]:
    """Project a decision chunk embedding onto the fitted OT improvement axis.

    Returns:
      - `kantorovich_phi`: 1-Lipschitz McShane-Whitney dual potential phi(z)
      - `axis_projection`: dot(z, u*) along the principal barycentric improvement axis
      - `local_barycentric_align`: cosine alignment of (z - x_nearest) with local v(x_nearest) = T(x_nearest) - x_nearest
      - `delta_phi`: phi(z) - phi(ref) when `ref_emb` is given
      - `combined_axis_score`: bounded composite score in [-1, 1] combining potential + barycentric direction
    """
    z = np.asarray(chunk_emb, dtype=np.float64)
    z = z / max(1e-12, float(np.linalg.norm(z)))

    c_to_plus = np.clip(1.0 - axis.mu_plus_embs @ z, 0.0, 2.0)
    phi_z = float(np.max(axis.dual_phi - c_to_plus))

    # Local barycentric displacement around nearest low-outcome support point x_i
    sims_minus = axis.mu_minus_embs @ z
    nearest_i = int(np.argmax(sims_minus))
    x_near = axis.mu_minus_embs[nearest_i]
    v_near = axis.displacement_vectors[nearest_i]
    v_norm = float(np.linalg.norm(v_near))
    step_vec = z - x_near
    s_norm = float(np.linalg.norm(step_vec))
    local_align = float(np.dot(step_vec, v_near) / (s_norm * v_norm)) if (s_norm > 1e-9 and v_norm > 1e-9) else 0.0

    proj = float(np.dot(z, axis.principal_axis))
    delta_phi = 0.0
    if ref_emb is not None:
        r = np.asarray(ref_emb, dtype=np.float64)
        r = r / max(1e-12, float(np.linalg.norm(r)))
        c_ref = np.clip(1.0 - axis.mu_plus_embs @ r, 0.0, 2.0)
        delta_phi = phi_z - float(np.max(axis.dual_phi - c_ref))

    # Normalize combined axis score smoothly into [-1, 1]
    phi_scale = max(1e-4, float(np.std(axis.dual_phi)) + 0.05)
    phi_norm = float(math.tanh(phi_z / (2.0 * phi_scale)))
    combined = 0.50 * phi_norm + 0.30 * local_align + 0.20 * float(math.tanh(proj * 3.0))

    return {
        "kantorovich_phi": phi_z,
        "delta_phi": delta_phi,
        "axis_projection": proj,
        "local_barycentric_align": local_align,
        "combined_axis_score": float(combined),
    }


def score_trajectory_on_axis(
    text: str,
    axis: OTImprovementAxis,
    trajectory_id: str = "eval",
    embed_fn=None,
    ref_emb: np.ndarray | None = None,
) -> dict[str, Any]:
    """Segment a rollout into dynamic decision chunks and score its strategic choices on the OT axis."""
    chunks = segment_decision_chunks(text, trajectory_id=trajectory_id, embed_fn=embed_fn)
    if not chunks:
        return {"n_chunks": 0, "axis_score": 0.0, "max_chunk_score": 0.0, "mean_delta_phi": 0.0, "chunks": []}
    scored = []
    weights = []
    for c in chunks:
        sc = score_chunk_on_axis(c.embedding, axis, ref_emb=ref_emb)
        # Weight conceptual strategic moves higher than diagnosis restatements
        w = 1.4 if c.move_type in ("ansatz_shift", "algorithmic_choice", "constraint_reformulation") else 0.8
        scored.append({"chunk": c, **sc})
        weights.append(w)
    w_arr = np.asarray(weights, dtype=np.float64)
    w_arr /= w_arr.sum()
    axis_score = float(sum(w * s["combined_axis_score"] for w, s in zip(w_arr, scored, strict=True)))
    max_score = float(max(s["combined_axis_score"] for s in scored))
    mean_dphi = float(sum(w * s["delta_phi"] for w, s in zip(w_arr, scored, strict=True)))
    return {
        "n_chunks": len(chunks),
        "axis_score": axis_score,
        "max_chunk_score": max_score,
        "mean_delta_phi": mean_dphi,
        "chunks": scored,
    }
