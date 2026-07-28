"""Regression-gate tests.

The gate's job is to block real regressions without blocking noise. These
tests pin both halves of that, including the specific failure the old
fixed-delta gate had: firing on a difference far smaller than the sample
could resolve.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from compare_runs import MATERIAL_DROP, compare, to_markdown


def run(pass_flags, cost=0.0025, run_id="r"):
    """Build a results payload with per-case outcomes."""
    outcomes = [
        {
            "case_id": f"c{i:03d}",
            "passed": bool(flag),
            "difficulty": "medium",
            "failure_mode_target": "none",
            "provenance": "hand",
            "split": "dev",
            "expected_action": "refund",
            "classification": "none" if flag else "wrong_tool",
            "classification_detail": "",
            "cost_usd": cost,
            "latency_ms": 1500.0,
        }
        for i, flag in enumerate(pass_flags)
    ]
    passed = sum(bool(f) for f in pass_flags)
    return {
        "summary": {
            "run_id": run_id,
            "n_cases": len(pass_flags),
            "pass_rate": round(passed / len(pass_flags), 4),
            "cost_per_task_usd": cost,
            "total_cost_usd": cost * len(pass_flags),
            "latency_p50_ms": 1500.0,
            "latency_p95_ms": 2500.0,
            "tool_call": {"precision": 1.0, "recall": 1.0},
            "failure_distribution": {} if all(pass_flags) else {"wrong_tool": 1},
            "pass_rate_by_difficulty": {},
            "pass_rate_by_failure_mode": {},
            "judge_mean_score": None,
            "n_judged": 0,
        },
        "outcomes": outcomes,
    }


# ---- the flaw the statistical gate fixes ---------------------------------


def test_tiny_delta_no_longer_blocks():
    """One case flipping in 40 is noise, not a regression.

    Under the old fixed 2pp rule this blocked the PR: 1/40 = 2.5% > 2%.
    The minimum detectable effect at n=40 is ~24%, so that verdict was
    indistinguishable from chance.
    """
    baseline = run([True] * 30 + [False] * 10)
    current = run([True] * 29 + [False] * 11)

    verdict = compare(current, baseline)
    assert verdict["gate_passed"], verdict["reasons"]
    assert abs(verdict["pass_rate_delta"]) < MATERIAL_DROP


def test_real_regression_still_blocks():
    baseline = run([True] * 36 + [False] * 4)
    current = run([True] * 18 + [False] * 22)

    verdict = compare(current, baseline)
    assert not verdict["gate_passed"]
    assert any("regression" in r for r in verdict["reasons"])
    assert verdict["paired"]["significant"]
    assert verdict["paired"]["direction"] == "regression"


def test_improvement_never_blocks():
    baseline = run([True] * 10 + [False] * 30)
    current = run([True] * 34 + [False] * 6)

    verdict = compare(current, baseline)
    assert verdict["gate_passed"]
    assert verdict["paired"]["direction"] == "improvement"


# ---- what only the paired test can see -----------------------------------


def test_churn_under_a_flat_pass_rate_is_surfaced():
    """Same pass rate both runs, but many cases changed answer.

    A delta-based gate reports "no change". That is the wrong story: the
    system's behaviour moved substantially and a human should look.
    """
    baseline = run([True] * 20 + [False] * 20)
    current = run([False] * 20 + [True] * 20)

    verdict = compare(current, baseline)
    assert verdict["pass_rate_delta"] == 0.0
    assert verdict["paired"]["broke"] == 20
    assert verdict["paired"]["fixed"] == 20
    assert any("churn" in w for w in verdict["warnings"])


def test_significant_but_immaterial_regression_warns_only():
    """With enough cases a small drop can be significant yet unimportant."""
    baseline = run([True] * 400)
    current = run([False] * 8 + [True] * 392)

    verdict = compare(current, baseline)
    assert verdict["paired"]["direction"] == "regression"
    assert verdict["gate_passed"], "2% drop should not block"
    assert any("small regression" in w or "within chance" in w
               for w in verdict["warnings"])


# ---- cost -----------------------------------------------------------------


def test_cost_regression_blocks_independently_of_pass_rate():
    baseline = run([True] * 40, cost=0.0020)
    current = run([True] * 40, cost=0.0040)

    verdict = compare(current, baseline)
    assert not verdict["gate_passed"]
    assert any("cost per task rose" in r for r in verdict["reasons"])


def test_small_cost_rise_is_tolerated():
    baseline = run([True] * 40, cost=0.0020)
    current = run([True] * 40, cost=0.0021)
    assert compare(current, baseline)["gate_passed"]


# ---- reporting ------------------------------------------------------------


def test_first_run_becomes_the_baseline():
    verdict = compare(run([True] * 20), None)
    assert verdict["gate_passed"] and verdict["first_run"]
    assert "becomes the baseline" in to_markdown(verdict)


def test_comment_reports_confidence_intervals():
    baseline = run([True] * 30 + [False] * 10)
    current = run([True] * 29 + [False] * 11)
    body = to_markdown(compare(current, baseline))
    assert "95% CI" in body
    assert "McNemar" in body


def test_comment_states_what_the_sample_can_detect():
    """A reader must be able to see the gate's own resolution limit."""
    baseline = run([True] * 30 + [False] * 10)
    current = run([True] * 28 + [False] * 12)
    body = to_markdown(compare(current, baseline))
    assert "minimum detectable effect" in body
    assert "sampling noise" in body


def test_new_failure_category_is_flagged():
    baseline = run([True] * 40)
    current = run([True] * 38 + [False] * 2)
    verdict = compare(current, baseline)
    assert any("new failure categories" in w for w in verdict["warnings"])


def test_summary_only_baseline_degrades_honestly():
    """An old baseline without per-case outcomes cannot be paired.

    The gate must say so rather than implying a rigorous comparison.
    """
    baseline = {"summary": run([True] * 40)["summary"]}
    current = run([True] * 16 + [False] * 24)

    verdict = compare(current, baseline)
    assert verdict["paired"] is None
    assert not verdict["gate_passed"]
    assert any("unpaired comparison" in r for r in verdict["reasons"])
