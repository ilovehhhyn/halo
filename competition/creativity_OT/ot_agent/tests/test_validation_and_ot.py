"""Unit tests for corpus validation canaries and exact OT behavioral metrics."""

import numpy as np

from ot_agent.ot_metrics import cluster_bootstrap_ci, compute_ot_report, exact_w1_distance
from ot_agent.validate_corpus import run_canary_test, validate_audit_records, validate_pref_records


def test_canary_catches_all_five_planted_leaks() -> None:
    res = run_canary_test()
    assert res["planted"] == 5
    assert res["caught"] == 5
    assert res["passed"] is True


def test_group_overlap_detected() -> None:
    base = {
        "source": "s1",
        "task_family": "nanochat_d12",
        "source_pointers": {"trial_id": "exp_1"},
        "input": {"objective": "min bpb", "parent_metric": 1.5, "prior_history": []},
        "target": {"diagnosis": "a", "intervention": "b", "falsifier": "c"},
        "verifier": {"outcome_metric": 1.4123, "status": "kept"},
    }
    r1 = base | {"id": "1", "split": "train"}
    r2 = base | {"id": "2", "split": "test"}
    report = validate_audit_records([r1, r2])
    assert report["passed"] is False
    assert "nanochat_d12" in report["overlapping_task_families"]


def test_pref_length_ratio_violation_detected() -> None:
    pairs = [
        {
            "prompt": [{"role": "user", "content": "Choose next experiment"}],
            "chosen": [{"role": "assistant", "content": "word " * 120}],
            "rejected": [{"role": "assistant", "content": "word " * 20}],
            "chosen_id": "A",
        },
        {
            "prompt": [{"role": "user", "content": "Choose next experiment"}],
            "chosen": [{"role": "assistant", "content": "word " * 120}],
            "rejected": [{"role": "assistant", "content": "word " * 20}],
            "chosen_id": "B",
        },
    ]
    report = validate_pref_records(pairs)
    assert report["passed"] is False
    assert report["chosen_to_rejected_len_ratio"] > 1.15


def test_exact_w1_identical_and_orthogonal() -> None:
    a = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert abs(exact_w1_distance(a, a)) < 1e-12
    # Orthogonal shift: every point moves by cosine distance 1.0
    b = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    c = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert abs(exact_w1_distance(b, c) - 1.0) < 1e-9


def test_exact_w1_unequal_sizes_and_ot_report() -> None:
    base = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    expert = np.array([[0.0, 1.0], [0.0, 1.0]])
    # Model moves halfway (45 degrees) toward expert: cosine distance to each is 1 - 1/sqrt(2) ≈ 0.2929
    mid = np.array([[1.0, 1.0], [1.0, 1.0]])
    rep = compute_ot_report(base, mid, expert)
    assert abs(rep["W1_base_to_expert"] - 1.0) < 1e-9
    assert abs(rep["W1_model_to_expert"] - (1.0 - 1.0 / np.sqrt(2))) < 1e-6
    assert rep["transport_gain"] > 0.7


def test_cluster_bootstrap_ci_bounds() -> None:
    vals = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    groups = ["g1", "g1", "g1", "g2", "g2", "g2"]
    ci = cluster_bootstrap_ci(vals, groups, n_resamples=2000, seed=11)
    assert abs(ci["mean"] - 0.5) < 1e-9
    assert ci["n_clusters"] == 2
    assert ci["interval_95"][0] == 0.0
    assert ci["interval_95"][1] == 1.0
