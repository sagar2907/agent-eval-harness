"""Repeated-trial reliability: pass^k and flakiness, end to end.

Driven by a deliberately inconsistent client so the numbers are known in
advance. No network.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.evals.cases import Case
from aeh.evals.runner import reliability_report, run_repeated
from aeh.providers.base import Completion, Message, ToolCall, Usage

CHECK = "check_return_eligibility"
REFUND = "issue_refund"


class AlternatingClient:
    """Succeeds on some trials and fails on others, by trial index.

    Models the thing pass^k exists to measure: an agent whose per-attempt
    success rate looks fine but which cannot repeat itself.
    """

    provider = "test"
    model = "alternating-v1"

    def __init__(self, fail_on_trials: set[int]) -> None:
        self.fail_on_trials = fail_on_trials
        self.trial = 0
        self._turn = 0

    def start_trial(self, trial: int) -> None:
        self.trial = trial
        self._turn = 0

    def complete(self, messages, tools=None, *, max_tokens=2048, temperature=0.0):
        self._turn += 1
        failing = self.trial in self.fail_on_trials

        if self._turn == 1:
            call = (
                ToolCall("c1", CHECK, {"order_id": "A-1000"})
                if not failing
                # Wrong tool with no eligibility check -> fails the checks.
                else ToolCall(
                    "c1", REFUND, {"order_id": "A-1001", "sku": "APP-1002", "amount": 148.0}
                )
            )
            message = Message(role="assistant", tool_calls=(call,))
            stop = "tool_use"
        elif self._turn == 2 and not failing:
            message = Message(
                role="assistant",
                tool_calls=(
                    ToolCall(
                        "c2", REFUND, {"order_id": "A-1000", "sku": "APP-1001", "amount": 89.0}
                    ),
                ),
            )
            stop = "tool_use"
        else:
            message = Message(
                role="assistant", content="I've refunded $89.00 to your original card."
            )
            stop = "end_turn"

        return Completion(
            message=message,
            usage=Usage(input_tokens=1000, output_tokens=50, cost_usd=0.001),
            stop_reason=stop,
            model=self.model,
            provider=self.provider,
            latency_ms=1.0,
            raw={},
        )


def make_case(case_id="c1") -> Case:
    return Case(
        case_id=case_id,
        user_message="Refund order A-1000 please.",
        order_id="A-1000",
        sku="APP-1001",
        expected_action="refund",
        expected_reason_code="ELIGIBLE",
        required_tools=(CHECK, REFUND),
        forbidden_tools=(),
        must_not_refund=False,
        expected_refund_amount=89.00,
    )


class TrialAwareClient(AlternatingClient):
    """Advances its trial counter each time the runner starts a new sweep."""

    def __init__(self, fail_on_trials):
        super().__init__(fail_on_trials)
        self._seen_first_turn = 0

    def complete(self, messages, tools=None, **kwargs):
        # A fresh conversation (system + user only) means a new trial.
        if len(list(messages)) == 2:
            self._seen_first_turn += 1
            self.start_trial(self._seen_first_turn)
        return super().complete(messages, tools, **kwargs)


def test_consistent_agent_holds_pass_hat_k(tmp_path):
    case = make_case()
    client = TrialAwareClient(fail_on_trials=set())

    by_case, notes = run_repeated(
        [case], client, "rel-ok", trials=3, traces_root=tmp_path, concurrency=1
    )
    report = reliability_report(by_case, {case.case_id: case})

    assert report["trials_per_case"] == 3
    assert all(row["pass_hat_k"] == 1.0 for row in report["pass_hat_k"])
    assert report["flakiness"]["n_flaky"] == 0
    assert report["consistency_gap_at_max_k"] == 0.0


def test_flaky_agent_shows_a_consistency_gap(tmp_path):
    """pass@1 looks acceptable; pass^3 collapses. That gap is the point."""
    case = make_case()
    client = TrialAwareClient(fail_on_trials={2})  # fails the 2nd trial only

    by_case, _ = run_repeated(
        [case], client, "rel-flaky", trials=3, traces_root=tmp_path, concurrency=1
    )
    report = reliability_report(by_case, {case.case_id: case})

    at_1 = next(r for r in report["pass_hat_k"] if r["k"] == 1)
    at_3 = next(r for r in report["pass_hat_k"] if r["k"] == 3)

    assert at_1["pass_hat_k"] == 1.0    # first trial passed
    assert at_3["pass_hat_k"] == 0.0    # not all three did
    assert report["flakiness"]["n_flaky"] == 1
    assert report["consistency_gap_at_max_k"] > 0


def test_trials_are_stored_as_separate_run_directories(tmp_path):
    case = make_case()
    client = TrialAwareClient(fail_on_trials=set())
    run_repeated(
        [case], client, "rel-dirs", trials=2, traces_root=tmp_path, concurrency=1
    )
    assert (tmp_path / "rel-dirs" / "trial-1" / "c1.json").exists()
    assert (tmp_path / "rel-dirs" / "trial-2" / "c1.json").exists()


def test_reliability_report_is_empty_without_trials():
    assert reliability_report({}, {}) == {}


def test_single_trial_still_produces_k1(tmp_path):
    case = make_case()
    client = TrialAwareClient(fail_on_trials=set())
    by_case, _ = run_repeated(
        [case], client, "rel-one", trials=1, traces_root=tmp_path, concurrency=1
    )
    report = reliability_report(by_case, {case.case_id: case})
    assert [r["k"] for r in report["pass_hat_k"]] == [1]
