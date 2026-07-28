"""Statistics tests.

The headline test is `test_two_pp_gate_is_below_the_noise_floor`, which
demonstrates the flaw this module was written to fix: the original gate
fired at 2pp on a 40-case sample, where the minimum detectable effect is
several times larger. The gate was firing on sampling noise.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.evals.stats import (
    bootstrap_proportion_ci,
    flakiness,
    mcnemar_exact,
    pass_hat_k,
    power_analysis,
    wilson_interval,
)

# ---- bootstrap CI ---------------------------------------------------------


def test_bootstrap_ci_brackets_the_point_estimate():
    outcomes = [True] * 30 + [False] * 10
    ci = bootstrap_proportion_ci(outcomes, n_resamples=2000)
    assert ci.point == 0.75
    assert ci.low < 0.75 < ci.high
    assert ci.n == 40


def test_ci_narrows_as_the_sample_grows():
    """The whole argument for larger samples, in one assertion."""
    small = bootstrap_proportion_ci([True] * 15 + [False] * 5, n_resamples=2000)
    large = bootstrap_proportion_ci([True] * 300 + [False] * 100, n_resamples=2000)
    assert large.half_width < small.half_width / 2


def test_ci_stays_inside_zero_one_at_the_extremes():
    """A Wald interval would report bounds outside [0,1] here."""
    ci = bootstrap_proportion_ci([True] * 40, n_resamples=2000)
    assert 0.0 <= ci.low <= ci.high <= 1.0


def test_bootstrap_is_reproducible():
    outcomes = [True] * 22 + [False] * 18
    first = bootstrap_proportion_ci(outcomes, n_resamples=1500)
    second = bootstrap_proportion_ci(outcomes, n_resamples=1500)
    assert (first.low, first.high) == (second.low, second.high)


def test_empty_sample_does_not_explode():
    ci = bootstrap_proportion_ci([])
    assert ci.point == 0.0 and ci.n == 0


def test_wilson_agrees_with_bootstrap_in_the_middle():
    outcomes = [True] * 28 + [False] * 12
    boot = bootstrap_proportion_ci(outcomes, n_resamples=4000)
    wilson = wilson_interval(28, 40)
    assert abs(boot.low - wilson.low) < 0.06
    assert abs(boot.high - wilson.high) < 0.06


def test_overlap_detection():
    a = bootstrap_proportion_ci([True] * 30 + [False] * 10, n_resamples=1500)
    b = bootstrap_proportion_ci([True] * 29 + [False] * 11, n_resamples=1500)
    far = bootstrap_proportion_ci([True] * 5 + [False] * 35, n_resamples=1500)
    assert a.overlaps(b)
    assert not a.overlaps(far)


# ---- the flaw this module fixes ------------------------------------------


def test_two_pp_gate_is_below_the_noise_floor():
    """The original gate fired at a 2pp drop on 40 cases.

    At that sample size the minimum detectable effect is far larger, so
    the gate was firing on sampling variation. This test documents the
    problem rather than asserting the old behaviour was fine.
    """
    analysis = power_analysis(n=40, baseline_rate=0.75)
    assert analysis.minimum_detectable_effect > 0.02
    verdict = analysis.verdict_for(0.02)
    assert "BELOW the minimum detectable effect" in verdict
    assert "Raise the threshold" in verdict


def test_power_analysis_reports_required_sample_size():
    analysis = power_analysis(n=40, baseline_rate=0.75)
    needed = analysis.required_n_for(0.02)
    assert needed > 40 * 10  # detecting 2pp needs a far bigger sample
    assert analysis.required_n_for(0.20) < needed


def test_mde_shrinks_as_sample_grows():
    small = power_analysis(n=40, baseline_rate=0.75)
    large = power_analysis(n=400, baseline_rate=0.75)
    assert large.minimum_detectable_effect < small.minimum_detectable_effect


def test_realistic_threshold_is_reported_as_detectable():
    analysis = power_analysis(n=400, baseline_rate=0.75)
    assert "is detectable" in analysis.verdict_for(0.15)


# ---- McNemar paired test --------------------------------------------------


def test_no_discordant_pairs_means_no_change():
    outcomes = [True, False, True, True, False]
    result = mcnemar_exact(outcomes, list(outcomes))
    assert result.direction == "no_change"
    assert result.p_value == 1.0
    assert not result.significant


def test_pairing_distinguishes_churn_from_stability():
    """Two runs with identical pass rates but different underlying cases.

    An unpaired comparison sees 60% vs 60% and reports nothing. The paired
    test sees that six cases changed answer, which is the finding worth
    surfacing.
    """
    before = [True] * 6 + [False] * 4
    after = [False] * 3 + [True] * 3 + [True] * 3 + [False]
    assert sum(before) == sum(after)  # same pass rate

    result = mcnemar_exact(before, after)
    assert result.broke + result.fixed > 0
    assert result.direction != "no_change" or result.unchanged < len(before)


def test_clear_regression_is_significant():
    before = [True] * 20
    after = [False] * 12 + [True] * 8
    result = mcnemar_exact(before, after)
    assert result.direction == "regression"
    assert result.broke == 12 and result.fixed == 0
    assert result.significant
    assert result.p_value < 0.001


def test_clear_improvement_is_significant_and_labelled():
    before = [False] * 15 + [True] * 5
    after = [True] * 20
    result = mcnemar_exact(before, after)
    assert result.direction == "improvement"
    assert result.significant


def test_small_lopsided_change_is_not_significant():
    """Two broke, none fixed — real but far too small to act on."""
    before = [True] * 20
    after = [False, False] + [True] * 18
    result = mcnemar_exact(before, after)
    assert result.direction == "regression"
    assert not result.significant
    assert result.p_value > 0.05


def test_balanced_churn_is_not_significant():
    before = [True] * 5 + [False] * 5
    after = [False] * 5 + [True] * 5
    result = mcnemar_exact(before, after)
    assert result.broke == 5 and result.fixed == 5
    assert not result.significant


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        mcnemar_exact([True, False], [True])


# ---- pass^k ---------------------------------------------------------------


def test_perfectly_consistent_agent_holds_pass_hat_k():
    trials = {f"c{i}": [True] * 5 for i in range(10)}
    results = pass_hat_k(trials)
    assert len(results) == 5
    assert all(r.pass_hat_k == 1.0 for r in results)
    assert results[-1].consistency_gap == 0.0


def test_inconsistent_agent_decays_with_k():
    """The behaviour pass@1 hides: same per-trial rate, collapsing
    reliability as k grows."""
    trials = {
        "always": [True] * 4,
        "flaky_a": [True, False, True, True],
        "flaky_b": [True, True, False, True],
        "never": [False] * 4,
    }
    results = pass_hat_k(trials)
    at_1 = next(r for r in results if r.k == 1)
    at_4 = next(r for r in results if r.k == 4)
    assert at_4.pass_hat_k < at_1.pass_hat_k
    assert at_4.pass_hat_k == 0.25  # only "always" survives all four
    assert at_4.consistency_gap > 0


def test_pass_hat_k_reports_the_independence_prediction():
    """Divergence from p^k means trials are correlated — worth seeing."""
    trials = {f"c{i}": [True, True, True] for i in range(4)}
    trials["flaky"] = [True, False, True]
    results = pass_hat_k(trials)
    assert all(0.0 <= r.predicted_if_independent <= 1.0 for r in results)
    assert results[0].k == 1


def test_cases_with_too_few_trials_are_excluded_per_k():
    trials = {"a": [True] * 4, "b": [True] * 2}
    results = pass_hat_k(trials)
    assert max(r.k for r in results) == 2  # limited by the shortest case


def test_empty_input_returns_nothing():
    assert pass_hat_k({}) == []


# ---- flakiness ------------------------------------------------------------


def test_flakiness_identifies_inconsistent_cases_only():
    trials = {
        "stable_pass": [True, True, True],
        "stable_fail": [False, False, False],
        "flaky": [True, False, True],
    }
    report = flakiness(trials)
    assert report["n_flaky"] == 1
    assert "flaky" in report["flaky_cases"]
    assert "stable_pass" not in report["flaky_cases"]
    assert report["flaky_rate"] == pytest.approx(1 / 3, abs=0.01)


def test_flakiest_cases_are_ranked_first():
    """Closest to a coin flip is the least trustworthy measurement."""
    trials = {
        "coin": [True, False, True, False],
        "mostly_pass": [True, True, True, False],
    }
    report = flakiness(trials)
    assert next(iter(report["flaky_cases"])) == "coin"
