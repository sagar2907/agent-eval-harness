"""Calibration maths. Pure functions, no network, no model."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.evals.calibration import (
    calibrate,
    cohens_kappa,
    correlation,
    interpret,
    measure_judge_biases,
)
from aeh.evals.judge import CRITERIA, JudgeVerdict

# ---- kappa ----------------------------------------------------------------


def test_perfect_agreement_is_one():
    ratings = [1, 2, 3, 4, 5, 3, 2]
    assert cohens_kappa(ratings, ratings) == 1.0
    assert cohens_kappa(ratings, ratings, "none") == 1.0


def test_quadratic_weighting_is_kinder_to_near_misses():
    """4-vs-5 is a smaller failure than 1-vs-5, and kappa should say so."""
    human = [5, 5, 4, 4, 3, 3, 2, 2]
    near = [4, 5, 5, 4, 3, 2, 2, 3]
    far = [1, 5, 1, 4, 5, 3, 5, 2]
    assert cohens_kappa(human, near) > cohens_kappa(human, far)


def test_weighted_exceeds_unweighted_when_errors_are_adjacent():
    human = [3, 4, 5, 2, 3, 4]
    judge = [4, 5, 4, 3, 2, 3]  # every disagreement is off by exactly one
    assert cohens_kappa(human, judge, "quadratic") > cohens_kappa(human, judge, "none")


def test_constant_identical_raters_return_one_not_nan():
    """Kappa is undefined with zero variance; a NaN in a CI gate is worse."""
    assert cohens_kappa([4, 4, 4, 4], [4, 4, 4, 4]) == 1.0


def test_constant_but_different_raters_return_zero():
    assert cohens_kappa([4, 4, 4, 4], [2, 2, 2, 2]) == 0.0


def test_empty_input_is_zero_not_an_exception():
    assert cohens_kappa([], []) == 0.0


def test_length_mismatch_raises():
    import pytest

    with pytest.raises(ValueError):
        cohens_kappa([1, 2], [1])


def test_interpretation_bands():
    assert interpret(0.85) == "almost perfect"
    assert interpret(0.70) == "substantial"
    assert interpret(0.50) == "moderate"
    assert interpret(0.30) == "fair"
    assert interpret(-0.2) == "poor / worse than chance"


# ---- correlation ----------------------------------------------------------


def test_correlation_detects_a_monotonic_relationship():
    lengths = [10, 50, 100, 200, 400, 800]
    scores = [1, 2, 2, 3, 4, 5]
    assert correlation(lengths, scores, "spearman") > 0.9


def test_correlation_is_zero_without_variance():
    assert correlation([1, 2, 3], [4, 4, 4]) == 0.0


# ---- bias measurement -----------------------------------------------------


def verdict(case_id, mean, chars, delta=0.0) -> JudgeVerdict:
    return JudgeVerdict(
        case_id=case_id,
        scores={c.key: mean for c in CRITERIA},
        rationale="because",
        criterion_order_delta=delta,
        response_chars=chars,
        judge_model="test-judge",
    )


def test_verbosity_bias_is_measured_not_corrected():
    """Longer replies scoring higher must show up as a number."""
    verdicts = [
        verdict("a", 2, 40),
        verdict("b", 3, 120),
        verdict("c", 4, 300),
        verdict("d", 5, 900),
    ]
    biases = measure_judge_biases(verdicts)
    assert biases["verbosity_bias_spearman"] > 0.9


def test_criterion_order_delta_is_reported():
    verdicts = [verdict("a", 4, 100, delta=0.0), verdict("b", 3, 100, delta=1.2)]
    biases = measure_judge_biases(verdicts)
    assert biases["criterion_order_max_delta"] == 1.2
    assert biases["criterion_order_disagreement_rate"] == 0.5


# ---- the honesty guarantee ------------------------------------------------


def test_no_human_labels_yields_none_not_a_fabricated_number():
    """The whole point of calibration is that it cannot be faked."""
    report = calibrate([verdict("a", 4, 100)], {}, "test-judge", "v1")
    assert report.overall_kappa_quadratic is None
    assert report.n_labelled == 0
    assert any("No human labels" in note for note in report.notes)


def test_biases_are_still_reported_without_labels():
    """Judge properties do not depend on having labelled anything."""
    report = calibrate(
        [verdict("a", 2, 50, 0.4), verdict("b", 5, 500, 0.2)], {}, "test-judge", "v1"
    )
    assert report.verbosity_bias_pearson is not None
    assert report.criterion_order_mean_delta is not None


def test_calibration_computes_per_criterion_agreement():
    verdicts = [verdict(f"c{i}", 4, 100) for i in range(6)]
    labels = {f"c{i}": {c.key: 4 for c in CRITERIA} for i in range(6)}
    report = calibrate(verdicts, labels, "test-judge", "v1")
    assert report.n_labelled == 6
    assert len(report.per_criterion) == len(CRITERIA)
    assert report.overall_kappa_quadratic == 1.0


def test_divergences_are_surfaced_and_ranked():
    verdicts = [verdict("c0", 5, 100), verdict("c1", 5, 100)]
    labels = {
        "c0": {"policy_accuracy": 2},   # delta 3
        "c1": {"policy_accuracy": 4},   # delta 1, below the threshold
    }
    report = calibrate(verdicts, labels, "test-judge", "v1")
    assert len(report.divergences) == 1
    assert report.divergences[0]["case_id"] == "c0"
    assert report.divergences[0]["delta"] == 3.0


def test_unlabelled_cases_are_skipped_not_imputed():
    verdicts = [verdict("c0", 4, 100), verdict("c1", 4, 100)]
    report = calibrate(verdicts, {"c0": {"tone": 4}}, "test-judge", "v1")
    assert report.n_labelled == 1
