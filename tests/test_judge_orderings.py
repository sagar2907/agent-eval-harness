"""Judge criterion-ordering tests.

Position bias in pointwise rubric judging comes from criterion order, and
the mitigation is to score under several orderings. These tests pin the
ordering generator and the fact that the resulting spread is *reported*
rather than silently averaged away.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.evals.judge import CRITERIA, Judge, criterion_orderings
from aeh.providers.base import Usage


def keys(order):
    return tuple(c.key for c in order)


# ---- ordering generation --------------------------------------------------


def test_default_is_forward_and_reverse():
    orders = criterion_orderings(2, "case-1")
    assert [name for name, _ in orders] == ["forward", "reverse"]
    assert keys(orders[0][1]) == keys(CRITERIA)
    assert keys(orders[1][1]) == keys(CRITERIA)[::-1]


def test_single_ordering_is_allowed_but_measures_nothing():
    orders = criterion_orderings(1, "case-1")
    assert len(orders) == 1 and orders[0][0] == "forward"


def test_more_than_two_adds_random_permutations():
    orders = criterion_orderings(5, "case-1")
    assert len(orders) == 5
    assert [n for n, _ in orders][:2] == ["forward", "reverse"]


def test_orderings_are_distinct():
    """Repeating an ordering would waste a judge call and bias the mean."""
    orders = criterion_orderings(5, "case-1")
    signatures = [keys(o) for _, o in orders]
    assert len(set(signatures)) == len(signatures)


def test_orderings_are_reproducible_per_case():
    """A case must be scored the same way every run, or the cached verdict
    and the fresh one disagree for no reason."""
    first = [keys(o) for _, o in criterion_orderings(4, "case-42")]
    second = [keys(o) for _, o in criterion_orderings(4, "case-42")]
    assert first == second


def test_different_cases_get_different_permutations():
    """Seeding on case_id spreads the ordering across the suite, so a
    single unlucky order cannot bias every case the same way."""
    a = [keys(o) for _, o in criterion_orderings(5, "case-a")]
    b = [keys(o) for _, o in criterion_orderings(5, "case-b")]
    assert a[2:] != b[2:]  # the random tail differs


def test_zero_orderings_is_rejected():
    with pytest.raises(ValueError):
        criterion_orderings(0, "case-1")


def test_request_beyond_available_permutations_terminates():
    """5 criteria give 120 orderings; asking for more must not hang."""
    orders = criterion_orderings(200, "case-1")
    assert 2 <= len(orders) <= 200


# ---- spread reporting -----------------------------------------------------


class StubJudgeClient:
    """Returns scores that depend on which criterion is listed first.

    That is precisely the bias being measured, so the stub makes it
    unmistakable rather than relying on a real model to misbehave.
    """

    model = "stub-judge"
    provider = "stub"

    def __init__(self) -> None:
        self.calls = 0

    def generate_json(self, prompt, schema, *, system=None, max_tokens=800,
                      temperature=0.0):
        self.calls += 1
        first_listed = prompt.split("RUBRIC:\n")[1].split("\n")[0]
        anchored_high = "Policy accuracy" in first_listed
        payload = {
            c.key: (5 if anchored_high else 2) for c in CRITERIA
        }
        payload["rationale"] = "stub"
        return payload, Usage(input_tokens=100, output_tokens=20, cost_usd=0.0), self.model


def test_order_sensitive_judge_produces_a_large_delta():
    client = StubJudgeClient()
    verdict = Judge(client, cache=None, n_orderings=2).score(
        case_id="c1",
        user_message="hello",
        agent_reply="a reply",
        expected_outcome="should refund",
    )
    assert client.calls == 2
    assert verdict.criterion_order_delta == 3.0  # 5 vs 2 on every criterion
    assert verdict.mean_score == 3.5             # averaged, not hidden


def test_more_orderings_means_more_calls():
    client = StubJudgeClient()
    Judge(client, cache=None, n_orderings=4).score(
        case_id="c1", user_message="hi", agent_reply="r", expected_outcome="x"
    )
    assert client.calls == 4


def test_single_ordering_reports_zero_delta_not_a_crash():
    """With one ordering there is no spread to measure — and no false
    claim that the judge was checked for order sensitivity."""
    client = StubJudgeClient()
    verdict = Judge(client, cache=None, n_orderings=1).score(
        case_id="c1", user_message="hi", agent_reply="r", expected_outcome="x"
    )
    assert client.calls == 1
    assert verdict.criterion_order_delta == 0.0
