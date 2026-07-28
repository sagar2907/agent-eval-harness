"""Daily-quota detection.

Groq answers a per-minute burst limit and a per-day cap with the same HTTP
429; only the message body distinguishes them. Conflating the two cost a
real sweep here: the runner politely retried a daily cap with exponential
backoff, spending ~20 minutes per call before reporting a generic
transport failure, when the actionable fact was "the budget is gone until
tomorrow, 99,088 of 100,000 tokens used".
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.providers.base import (
    ProviderError,
    QuotaExhausted,
    TransientError,
)
from aeh.providers.groq import _daily_quota_error


class FakeResponse:
    def __init__(self, message: str) -> None:
        self._message = message

    def json(self):
        return {"error": {"message": self._message}}


DAILY = (
    "Rate limit reached for model `llama-3.3-70b-versatile` in organization "
    "`org_x` service tier `on_demand` on tokens per day (TPD): Limit 100000, "
    "Used 99088, Requested 2265. Please try again in 19m28.992s."
)
PER_MINUTE = (
    "Rate limit reached for model `llama-3.3-70b-versatile` on tokens per "
    "minute (TPM): Limit 12000, Used 11800, Requested 900."
)


def test_daily_cap_is_detected():
    exc = _daily_quota_error(FakeResponse(DAILY), 1169.0)
    assert isinstance(exc, QuotaExhausted)
    assert exc.limit == 100000
    assert exc.used == 99088
    assert exc.scope == "day"


def test_daily_cap_is_not_retryable():
    """The whole point of the split — a retry loop must not swallow it."""
    exc = _daily_quota_error(FakeResponse(DAILY), 1169.0)
    assert not isinstance(exc, TransientError)
    assert isinstance(exc, ProviderError)


def test_per_minute_limit_is_left_alone():
    """Burst limits stay retryable; only daily caps abort the sweep."""
    assert _daily_quota_error(FakeResponse(PER_MINUTE), 5.0) is None


def test_requests_per_day_is_also_detected():
    message = "Rate limit reached on requests per day (RPD): Limit 1000, Used 1000."
    exc = _daily_quota_error(FakeResponse(message), 60.0)
    assert isinstance(exc, QuotaExhausted)
    assert exc.limit == 1000


def test_summary_is_actionable():
    exc = _daily_quota_error(FakeResponse(DAILY), 1169.0)
    summary = exc.human_summary()
    assert "99,088/100,000" in summary
    assert "day quota exhausted" in summary
    assert "min" in summary


def test_unparseable_body_does_not_crash():
    class Broken:
        def json(self):
            raise ValueError("not json")

    assert _daily_quota_error(Broken(), 5.0) is None


def test_missing_numbers_still_classifies():
    exc = _daily_quota_error(
        FakeResponse("Rate limit reached on tokens per day for your org."), None
    )
    assert isinstance(exc, QuotaExhausted)
    assert exc.limit is None
    assert "day quota exhausted" in exc.human_summary()
