"""Unit tests for dynamic decision chunking, hindsight counterfactual attribution, and OT improvement axis."""

import numpy as np

from ot_agent.ot_decision_axis import (
    attribute_pivotal_decisions,
    fit_ot_improvement_axis,
    score_chunk_on_axis,
    segment_decision_chunks,
)


def test_dynamic_chunker_strips_boilerplate_and_segments_moves() -> None:
    text = (
        "1. Bottleneck Analysis\n"
        "The current concentric-ring packing forces uniform radii across inner and boundary circles, wasting corner slack.\n\n"
        "2. Why Obvious Local Tweaks Fail\n"
        "However, nudging the ring radii uniformly hits boundary contact before interior circles grow. "
        "Instead of fixed rings, we reformulate the problem as a joint variable-radius SLSQP program with slack margins.\n\n"
        "```python\n"
        "import math\n"
        "import numpy as np\n"
        "from scipy.optimize import minimize\n"
        "def solve():\n"
        "    # Jointly optimize (x, y, r) via SLSQP with multi-start hexagonal seed\n"
        "    res = minimize(obj, x0, method='SLSQP')\n"
        "    return res.x\n"
        "```\n\n"
        "4. Falsifier & Expected Gain\n"
        "Accept only if sum of radii strictly increases on the next run."
    )
    chunks = segment_decision_chunks(text, trajectory_id="t1")
    assert len(chunks) >= 2
    assert all(not c.is_boilerplate for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert "import math" not in joined
    assert "SLSQP" in joined


def test_dynamic_chunker_handles_truncated_unclosed_code_blocks() -> None:
    text = (
        "1. Bottleneck Analysis\n"
        "Uniform grids trap local search in suboptimal symmetric basins.\n\n"
        "```python\n"
        "def solve():\n"
        "    eps = 1e-7\n"
        "    def feasible(circles):\n"
        "        for i in range(26):\n"
        "            if not (0 <= eps):"
    )
    chunks = segment_decision_chunks(text, trajectory_id="trunc1")
    joined = " ".join(c.text for c in chunks)
    assert "feasible(circles)" not in joined
    assert "eps = 1e-7" not in joined
    assert "Uniform grids" in joined


def test_hindsight_attenuates_shared_chunks_and_credits_pivotal_shift() -> None:
    shared_setup = "The current baseline uses a uniform grid and plateaus because local coordinate steps get trapped."
    groups = [
        {
            "group_id": "g1",
            "trajectories": [
                {
                    "trajectory_id": "win",
                    "text": shared_setup + " Instead of a uniform grid, switch to signed Legendre spectral optimization to cancel autocorrelation sidelobes.",
                    "outcome": 0.9,
                    "step_delta": None,
                    "valid": True,
                },
                {
                    "trajectory_id": "lose",
                    "text": shared_setup + " Just nudge one grid step size by 0.01 and rerun.",
                    "outcome": 0.1,
                    "step_delta": None,
                    "valid": True,
                },
            ],
        }
    ]
    attributed = attribute_pivotal_decisions(groups)
    win_chunks = [c for c in attributed if c.trajectory_id == "win"]
    assert len(win_chunks) >= 2
    # The unique strategic move ("Legendre spectral optimization") must get higher cf_specificity & pivotal_score than shared setup
    shared_c = min(win_chunks, key=lambda c: c.cf_specificity)
    pivotal_c = max(win_chunks, key=lambda c: c.cf_specificity)
    assert "Legendre" in pivotal_c.text
    assert pivotal_c.pivotal_score > shared_c.pivotal_score


def test_ot_axis_potential_and_barycentric_displacement() -> None:
    # Synthetic unit embeddings in R^3: mu_- near [1, 0, 0], mu_+ near [0, 1, 0]
    rng = np.random.default_rng(7)
    chunks = []
    for i in range(6):
        e_neg = np.array([1.0, 0.05 * rng.normal(), 0.05 * rng.normal()])
        e_neg /= np.linalg.norm(e_neg)
        e_pos = np.array([0.05 * rng.normal(), 1.0, 0.05 * rng.normal()])
        e_pos /= np.linalg.norm(e_pos)
        chunks.append(
            type("C", (), {"embedding": e_neg, "pivotal_score": -1.0, "char_len": 100})()
        )
        chunks.append(
            type("C", (), {"embedding": e_pos, "pivotal_score": 1.0, "char_len": 100})()
        )
    axis = fit_ot_improvement_axis(chunks)
    assert axis.w1_distance > 0.5
    # Principal axis u* should point from [1,0,0] toward [0,1,0] (negative x, positive y)
    assert axis.principal_axis[1] > 0.5 and axis.principal_axis[0] < -0.5
    sc_good = score_chunk_on_axis(np.array([0.0, 1.0, 0.0]), axis)
    sc_bad = score_chunk_on_axis(np.array([1.0, 0.0, 0.0]), axis)
    assert sc_good["kantorovich_phi"] > sc_bad["kantorovich_phi"]
    assert sc_good["combined_axis_score"] > sc_bad["combined_axis_score"]
