"""Rate-limiter tests. Timing-based, so tolerances are deliberately loose —
a flaky limiter test that fails on a busy CI runner is worse than useless."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.providers.ratelimit import (
    AdaptiveRateLimiter,
    _to_seconds,
    limiter_for,
)


def test_requests_are_paced_to_the_configured_rate():
    limiter = AdaptiveRateLimiter(requests_per_minute=600)  # 0.1s apart
    start = time.monotonic()
    for _ in range(5):
        limiter.acquire()
    elapsed = time.monotonic() - start
    # 5 slots at 0.1s: the first is free, so expect ~0.4s.
    assert 0.25 < elapsed < 1.2


def test_concurrent_workers_share_one_budget():
    """The whole point: four threads must not each get their own quota."""
    limiter = AdaptiveRateLimiter(requests_per_minute=600)
    timestamps: list[float] = []
    lock = threading.Lock()

    def worker():
        limiter.acquire()
        with lock:
            timestamps.append(time.monotonic())

    threads = [threading.Thread(target=worker) for _ in range(8)]
    start = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.monotonic() - start

    assert len(timestamps) == 8
    # Serialised through one limiter, not 8 simultaneous calls.
    assert elapsed > 0.5


def test_penalise_widens_the_interval():
    limiter = AdaptiveRateLimiter(requests_per_minute=60)  # 1.0s
    before = limiter.snapshot()["interval_s"]
    limiter.penalise()
    after = limiter.snapshot()["interval_s"]
    assert after > before
    assert limiter.snapshot()["throttle_events"] == 1


def test_penalise_respects_provider_retry_after():
    limiter = AdaptiveRateLimiter(requests_per_minute=6000)
    limiter.penalise(retry_after_s=0.4)
    start = time.monotonic()
    limiter.acquire()
    assert time.monotonic() - start > 0.25


def test_reward_recovers_toward_the_base_rate():
    limiter = AdaptiveRateLimiter(requests_per_minute=60)
    base = limiter.snapshot()["interval_s"]
    for _ in range(3):
        limiter.penalise()
    throttled = limiter.snapshot()["interval_s"]
    for _ in range(40):
        limiter.reward()
    recovered = limiter.snapshot()["interval_s"]

    assert throttled > recovered >= base


def test_interval_never_drops_below_base_rate():
    limiter = AdaptiveRateLimiter(requests_per_minute=60)
    for _ in range(200):
        limiter.reward()
    assert limiter.snapshot()["interval_s"] >= 1.0 - 1e-6


def test_headers_tighten_pace_when_allowance_runs_low():
    """20 requests left in 60s means one every 3s, not the configured pace."""
    limiter = AdaptiveRateLimiter(requests_per_minute=600)
    limiter.observe_headers(
        {
            "x-ratelimit-limit-requests": "1000",
            "x-ratelimit-remaining-requests": "20",
            "x-ratelimit-reset-requests": "60s",
        }
    )
    snapshot = limiter.snapshot()
    assert snapshot["observed_remaining"] == 20
    assert snapshot["interval_s"] >= 3.0


def test_headers_do_not_loosen_an_already_tight_pace():
    limiter = AdaptiveRateLimiter(requests_per_minute=6)  # 10s apart
    limiter.observe_headers(
        {
            "x-ratelimit-remaining-requests": "1000",
            "x-ratelimit-reset-requests": "60s",
        }
    )
    assert limiter.snapshot()["interval_s"] >= 10.0


def test_missing_or_junk_headers_are_ignored():
    limiter = AdaptiveRateLimiter(requests_per_minute=60)
    before = limiter.snapshot()["interval_s"]
    limiter.observe_headers({})
    limiter.observe_headers({"x-ratelimit-remaining-requests": "not-a-number"})
    assert limiter.snapshot()["interval_s"] == before


def test_duration_parsing_handles_groq_formats():
    assert _to_seconds("8.5s") == 8.5
    assert _to_seconds("1m30s") == 90.0
    assert _to_seconds("2m") == 120.0
    assert _to_seconds("45") == 45.0
    assert _to_seconds("") is None
    assert _to_seconds(None) is None


def test_registry_returns_one_limiter_per_key():
    a = limiter_for("test/model-x", 60)
    b = limiter_for("test/model-x", 999)
    c = limiter_for("test/model-y", 60)
    assert a is b       # same key -> same limiter, shared budget
    assert a is not c   # different model -> independent budget
