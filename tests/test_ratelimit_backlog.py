"""Regression test for the stall that killed a 12-case pilot sweep.

Symptom: the sweep wrote 5 traces then went 11 minutes without writing a
sixth, with no errors logged. Cause: every retry re-enters `acquire()` and
books another slot, so a burst of 429s queued a backlog of dead time that
long outlived the throttling that produced it. The limiter was faithfully
honouring a queue built during a condition that had already cleared.

These tests pin the two properties that fix it.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.providers.ratelimit import AdaptiveRateLimiter


def test_backlog_is_clamped_once_requests_succeed_again():
    """A queue built during throttling must not outlive the throttling."""
    limiter = AdaptiveRateLimiter(requests_per_minute=600)  # 0.1s base

    # Simulate a throttle burst: several penalties, each deferring the
    # next slot, plus queued acquires booking further slots.
    for _ in range(6):
        limiter.penalise(retry_after_s=2.0)

    backlog_before = limiter._next_slot - time.monotonic()
    assert backlog_before > 1.5, "test setup should build a real backlog"

    # The throttle clears and requests start succeeding.
    for _ in range(10):
        limiter.reward()

    backlog_after = limiter._next_slot - time.monotonic()
    assert backlog_after < backlog_before
    # Bounded by a few intervals, not by the accumulated penalty queue.
    assert backlog_after <= limiter.snapshot()["interval_s"] * 4 + 0.05


def test_interval_ceiling_stays_low_enough_to_drain():
    """At the old 30s ceiling a sweep could not clear its own backlog."""
    limiter = AdaptiveRateLimiter(requests_per_minute=60)
    for _ in range(40):
        limiter.penalise()
    assert limiter.snapshot()["interval_s"] <= 8.0


def test_recovery_is_fast_enough_for_a_short_sweep():
    """A sweep lasts minutes, so recovery must take a handful of successes,
    not hundreds."""
    limiter = AdaptiveRateLimiter(requests_per_minute=60)  # 1.0s base
    for _ in range(6):
        limiter.penalise()
    throttled = limiter.snapshot()["interval_s"]
    assert throttled > 2.0

    for _ in range(8):
        limiter.reward()
    assert limiter.snapshot()["interval_s"] < throttled / 2


def test_reward_never_drops_below_the_configured_pace():
    limiter = AdaptiveRateLimiter(requests_per_minute=30)  # 2.0s
    for _ in range(100):
        limiter.reward()
    assert limiter.snapshot()["interval_s"] >= 2.0 - 1e-6


def test_sweep_shaped_workload_completes_promptly():
    """End-to-end shape: throttle burst, then 20 paced requests must drain
    in seconds rather than stalling."""
    limiter = AdaptiveRateLimiter(requests_per_minute=1200)  # 0.05s base
    for _ in range(4):
        limiter.penalise(retry_after_s=0.3)

    start = time.monotonic()
    for _ in range(20):
        limiter.acquire()
        limiter.reward()
    elapsed = time.monotonic() - start
    assert elapsed < 6.0, f"drained too slowly: {elapsed:.1f}s"
