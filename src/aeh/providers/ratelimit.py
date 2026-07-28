"""Shared adaptive rate limiter.

Exponential backoff on its own does not solve free-tier rate limiting when
a sweep is concurrent. Backoff is *reactive and per-request*: every worker
independently discovers the limit by being rejected, sleeps, and then
retries into the same wall. With four workers that turns a 3-second case
into a 90-second case and exhausts the retry budget — which is exactly
what a 12-case pilot showed here (8/12 cases dead after 5 attempts, p50
latency 56s against a 1.7s single-case baseline).

The fix is *proactive and global*: one limiter shared by every worker,
pacing requests so the limit is approached rather than breached. It reads
the provider's own rate-limit headers when present, so the pace tracks the
real budget instead of a number guessed in advance.

On a 429 it multiplicatively backs off and only recovers slowly — the
standard AIMD shape, chosen because overshooting a free-tier limit costs a
whole sweep while undershooting only costs a little wall clock.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass


@dataclass
class RateLimitState:
    """What the limiter currently believes about the budget."""

    interval_s: float
    observed_limit: int | None = None
    observed_remaining: int | None = None
    observed_token_limit: int | None = None
    observed_token_remaining: int | None = None
    throttle_events: int = 0
    total_waited_s: float = 0.0


class AdaptiveRateLimiter:
    """Global pacer. One instance per (provider, model), shared by threads."""

    def __init__(
        self,
        requests_per_minute: float = 25.0,
        *,
        min_interval_s: float = 0.05,
        # Ceiling is 8s, not 30s. A 12-case pilot deadlocked at 30s: every
        # retry re-enters acquire() and books another slot, so with three
        # workers the queue grows faster than it drains and the sweep
        # stalls for tens of minutes without a single error. The limiter
        # must stay slow enough to respect the budget and fast enough that
        # the backlog still clears.
        max_interval_s: float = 8.0,
        # Gentler climb and a much faster climb-down, for the same reason:
        # AIMD tuned for a long-lived server is far too sticky for a sweep
        # that only lasts a few minutes.
        backoff_factor: float = 1.6,
        recovery_factor: float = 0.75,
        tokens_per_minute: float = 12000.0,
    ) -> None:
        self._lock = threading.Lock()
        self._interval = 60.0 / max(requests_per_minute, 0.1)
        self._base_interval = self._interval
        self._min_interval = min_interval_s
        self._max_interval = max_interval_s
        self._backoff = backoff_factor
        self._recovery = recovery_factor
        self._next_slot = 0.0
        # Sliding one-minute window of token spend. This, not the request
        # interval, is what actually binds on Groq's free tier.
        self._token_budget = float(tokens_per_minute)
        self._window_s = 60.0
        self._window: deque[tuple[float, int]] = deque()
        # Learned mean of real per-request token usage.
        self._observed_mean: float | None = None
        self._observed_samples = 0
        self.state = RateLimitState(interval_s=self._interval)

    def acquire(self, estimated_tokens: int = 0) -> float:
        """Block until this caller may issue a request. Returns seconds waited.

        Paces on BOTH requests and tokens, and obeys whichever binds first.

        Tokens matter more than requests on this provider, which is not
        obvious until you read the headers: Groq's free tier advertises
        1000 requests/minute but only 12,000 tokens/minute. A tool-calling
        agent carrying 7 JSON schemas plus a system prompt spends ~4,200
        input tokens per call, so the token budget is exhausted after
        roughly three calls while 997 requests of headroom remain. Pacing
        on requests alone — as this limiter originally did — reads the
        wrong meter entirely and stalls the sweep.
        """
        waited = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                self._expire_window(now)

                request_slot = max(now, self._next_slot)
                token_slot = self._earliest_token_slot(now, estimated_tokens)
                slot = max(request_slot, token_slot)
                wait = slot - now

                if wait <= 0:
                    self._next_slot = max(now, self._next_slot) + self._interval
                    if estimated_tokens:
                        self._window.append((now, estimated_tokens))
                    return waited

            time.sleep(min(wait, 5.0))
            waited += min(wait, 5.0)
            with self._lock:
                self.state.total_waited_s += min(wait, 5.0)

    def _expire_window(self, now: float) -> None:
        cutoff = now - self._window_s
        while self._window and self._window[0][0] < cutoff:
            self._window.popleft()

    def _earliest_token_slot(self, now: float, tokens: int) -> float:
        """When `tokens` more will fit inside the trailing-minute budget."""
        if not tokens or not self._token_budget:
            return now
        used = sum(t for _, t in self._window)
        if used + tokens <= self._token_budget:
            return now
        # Wait for enough of the oldest usage to roll out of the window.
        need = used + tokens - self._token_budget
        freed = 0
        for timestamp, amount in self._window:
            freed += amount
            if freed >= need:
                return timestamp + self._window_s
        return now + self._window_s

    def record_actual_tokens(self, tokens: int, estimated: int) -> None:
        """Correct the window once real usage is known, and learn from it.

        The character-count heuristic used before the request lands is
        badly pessimistic on JSON-heavy payloads: tool schemas are full of
        short, highly predictable tokens, so `len(json)/4` over-estimated
        real usage by roughly 3x here (≈5,000 estimated against ≈1,400
        actual). Pacing on that inflated figure throttled the sweep three
        times harder than the budget required.

        So the limiter learns. After the first response it tracks an
        exponentially-weighted mean of real usage and reports it via
        `suggested_estimate`, which the client prefers over the heuristic.
        """
        if not tokens:
            return
        with self._lock:
            delta = tokens - estimated
            if delta and self._window:
                timestamp, amount = self._window[-1]
                self._window[-1] = (timestamp, max(0, amount + delta))

            if self._observed_mean is None:
                self._observed_mean = float(tokens)
            else:
                alpha = 0.25
                self._observed_mean = (
                    alpha * tokens + (1 - alpha) * self._observed_mean
                )
            self._observed_samples += 1

    @property
    def suggested_estimate(self) -> int | None:
        """Learned per-request token cost, once enough samples exist.

        A 20% headroom margin is added because under-estimating pushes the
        window over budget and earns a 429, while over-estimating only
        costs a little wall clock.
        """
        with self._lock:
            if self._observed_mean is None or self._observed_samples < 2:
                return None
            return int(self._observed_mean * 1.2)

    def penalise(self, retry_after_s: float | None = None) -> None:
        """Called on a 429. Widen the interval and defer the next slot."""
        with self._lock:
            self._interval = min(self._interval * self._backoff, self._max_interval)
            self.state.interval_s = self._interval
            self.state.throttle_events += 1
            # Push every waiting worker past the provider's cooldown, not
            # just the one that got rejected.
            if retry_after_s:
                self._next_slot = max(
                    self._next_slot, time.monotonic() + retry_after_s
                )

    def reward(self) -> None:
        """Called on success. Ease back toward the configured pace.

        Also pulls `_next_slot` back when it has drifted far into the
        future. Slots are booked on every acquire *including retries*, so a
        burst of 429s can queue minutes of dead time that outlives the
        condition that caused it. Without this clamp the limiter keeps
        honouring a backlog built during a throttle that has already
        cleared — which is precisely how the pilot sweep stalled.
        """
        with self._lock:
            if self._interval > self._base_interval:
                self._interval = max(
                    self._base_interval, self._interval * self._recovery
                )
                self.state.interval_s = self._interval

            horizon = time.monotonic() + self._interval * 4
            if self._next_slot > horizon:
                self._next_slot = horizon

    def observe_headers(self, headers) -> None:
        """Adopt the provider's advertised budget when it reports one."""
        token_limit = _to_int(headers.get("x-ratelimit-limit-tokens"))
        token_remaining = _to_int(headers.get("x-ratelimit-remaining-tokens"))
        limit = _to_int(headers.get("x-ratelimit-limit-requests"))
        remaining = _to_int(headers.get("x-ratelimit-remaining-requests"))
        reset = _to_seconds(headers.get("x-ratelimit-reset-requests"))

        with self._lock:
            if limit is not None:
                self.state.observed_limit = limit
            if remaining is not None:
                self.state.observed_remaining = remaining
            if token_limit is not None:
                self.state.observed_token_limit = token_limit
                # Trust the provider's advertised token budget over
                # whatever was configured at construction time.
                self._token_budget = float(token_limit)
            if token_remaining is not None:
                self.state.observed_token_remaining = token_remaining

            # Running low with time left on the window: stretch the interval
            # so the remaining allowance covers the remaining window.
            if remaining is not None and reset and remaining > 0:
                needed = reset / remaining
                if needed > self._interval:
                    self._interval = min(needed, self._max_interval)
                    self.state.interval_s = self._interval

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "interval_s": round(self._interval, 3),
                "effective_rpm": round(60.0 / self._interval, 1),
                "token_budget_per_min": int(self._token_budget),
                "tokens_in_window": sum(t for _, t in self._window),
                "learned_tokens_per_request": (
                    int(self._observed_mean) if self._observed_mean else None
                ),
                "observed_token_remaining": self.state.observed_token_remaining,
                "observed_limit": self.state.observed_limit,
                "observed_remaining": self.state.observed_remaining,
                "throttle_events": self.state.throttle_events,
                "total_waited_s": round(self.state.total_waited_s, 1),
            }


def _to_int(value) -> int | None:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _to_seconds(value) -> float | None:
    """Groq reports resets as '1m30s', '8.5s', or plain seconds."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    total, number = 0.0, ""
    for char in text:
        if char.isdigit() or char == ".":
            number += char
        elif char == "m" and number:
            total += float(number) * 60
            number = ""
        elif char == "s" and number:
            total += float(number)
            number = ""
        elif char == "h" and number:
            total += float(number) * 3600
            number = ""
    if number:
        total += float(number)
    return total or None


#: Process-wide limiters, keyed by "provider/model". Threads in a sweep
#: must share one or the pacing is meaningless.
_LIMITERS: dict[str, AdaptiveRateLimiter] = {}
_REGISTRY_LOCK = threading.Lock()


def limiter_for(
    key: str,
    requests_per_minute: float = 25.0,
    tokens_per_minute: float = 12000.0,
) -> AdaptiveRateLimiter:
    with _REGISTRY_LOCK:
        if key not in _LIMITERS:
            _LIMITERS[key] = AdaptiveRateLimiter(
                requests_per_minute, tokens_per_minute=tokens_per_minute
            )
        return _LIMITERS[key]


def all_snapshots() -> dict[str, dict]:
    with _REGISTRY_LOCK:
        return {key: lim.snapshot() for key, lim in _LIMITERS.items()}


__all__ = [
    "AdaptiveRateLimiter",
    "RateLimitState",
    "all_snapshots",
    "limiter_for",
]
