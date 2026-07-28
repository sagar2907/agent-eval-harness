"""Statistics for evaluation: confidence intervals, paired tests, power.

WHY THIS MODULE EXISTS

The original regression gate fired when pass rate dropped more than 2
percentage points. That threshold is not defensible. Published practice
puts bootstrap CI half-widths on eval samples of this size at roughly 3–5
percentage points, which means a 2pp gate sits *inside* the noise band: it
fires on sampling variation as readily as on a real regression, and a gate
that cries wolf gets switched off.

Three things fix it, all implemented here.

**Bootstrap confidence intervals.** A pass rate from 40 cases is an
estimate, not a measurement. Percentile bootstrap resampling gives the
interval around it, so "72%" becomes "72% (95% CI 58–85%)" and the reader
can see how little 40 cases actually pin down.

**A paired test, not two independent ones.** Before and after run on the
*same* golden set, so the comparison is paired and McNemar's exact test is
the right instrument. Comparing two independent proportions throws away
the pairing and loses power — it cannot tell "5 cases flipped each way"
from "no case changed", even though those mean very different things.

**Power analysis.** Given a sample size, what is the smallest regression
detectable at all? If the answer is larger than the threshold you set, the
threshold is decoration.

Implemented with numpy only — no scipy — so the CI job stays light.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

DEFAULT_BOOTSTRAP_SAMPLES = 10_000
DEFAULT_CONFIDENCE = 0.95

#: Fixed so a CI comment is reproducible from the same results file.
BOOTSTRAP_SEED = 20260728


@dataclass(frozen=True)
class ConfidenceInterval:
    point: float
    low: float
    high: float
    confidence: float = DEFAULT_CONFIDENCE
    n: int = 0
    method: str = "percentile_bootstrap"

    @property
    def half_width(self) -> float:
        return round((self.high - self.low) / 2, 4)

    def overlaps(self, other: ConfidenceInterval) -> bool:
        return not (self.high < other.low or other.high < self.low)

    def __str__(self) -> str:
        return f"{self.point:.1%} (95% CI {self.low:.1%}–{self.high:.1%}, n={self.n})"

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "half_width": self.half_width}


def bootstrap_proportion_ci(
    outcomes: Sequence[bool],
    confidence: float = DEFAULT_CONFIDENCE,
    n_resamples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> ConfidenceInterval:
    """Percentile bootstrap CI for a pass rate.

    Resamples cases with replacement `n_resamples` times and takes the
    empirical percentiles. Preferred over a normal approximation because
    pass rates near 0 or 1 make the Wald interval badly wrong — it happily
    reports bounds outside [0, 1].
    """
    values = np.asarray([bool(o) for o in outcomes], dtype=float)
    n = len(values)
    if n == 0:
        return ConfidenceInterval(0.0, 0.0, 0.0, confidence, 0)
    point = float(values.mean())
    if n == 1:
        return ConfidenceInterval(point, 0.0, 1.0, confidence, 1, "degenerate_n1")

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(n_resamples, n))
    means = values[draws].mean(axis=1)
    alpha = 1.0 - confidence
    low, high = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return ConfidenceInterval(
        point=round(point, 4),
        low=round(float(low), 4),
        high=round(float(high), 4),
        confidence=confidence,
        n=n,
    )


def wilson_interval(
    successes: int, n: int, confidence: float = DEFAULT_CONFIDENCE
) -> ConfidenceInterval:
    """Wilson score interval — closed form, no resampling.

    Used where a deterministic answer matters more than distributional
    fidelity (docs, quick summaries). Agrees closely with the bootstrap
    for pass rates in the middle of the range and stays inside [0, 1] at
    the extremes, unlike the Wald interval.
    """
    if n == 0:
        return ConfidenceInterval(0.0, 0.0, 0.0, confidence, 0, "wilson")
    z = _z_for(confidence)
    p = successes / n
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    spread = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return ConfidenceInterval(
        point=round(p, 4),
        low=round(max(0.0, centre - spread), 4),
        high=round(min(1.0, centre + spread), 4),
        confidence=confidence,
        n=n,
        method="wilson",
    )


@dataclass(frozen=True)
class PairedTest:
    """Result of McNemar's exact test on paired pass/fail outcomes."""

    n_pairs: int
    #: Passed before, failed after — the regressions.
    broke: int
    #: Failed before, passed after — the fixes.
    fixed: int
    #: Unchanged either way.
    unchanged: int
    p_value: float
    significant: bool
    direction: str  # "regression" | "improvement" | "no_change"
    alpha: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        if self.direction == "no_change":
            return f"no discordant pairs among {self.n_pairs} cases"
        verdict = "significant" if self.significant else "not significant"
        return (
            f"{self.broke} broke / {self.fixed} fixed of {self.n_pairs}; "
            f"p={self.p_value:.4f} ({verdict} at alpha={self.alpha})"
        )


def mcnemar_exact(
    before: Sequence[bool], after: Sequence[bool], alpha: float = 0.05
) -> PairedTest:
    """Exact McNemar test for paired binary outcomes.

    Only the *discordant* pairs carry information. Cases that passed both
    times, or failed both times, say nothing about whether the change
    helped — so the test conditions on the discordant count and asks
    whether the split between "broke" and "fixed" is more lopsided than a
    fair coin would give.

    Exact binomial rather than the chi-squared approximation because
    discordant counts here are small (often under 10), where chi-squared
    is unreliable.
    """
    if len(before) != len(after):
        raise ValueError("paired vectors must be the same length")

    broke = sum(1 for b, a in zip(before, after, strict=True) if b and not a)
    fixed = sum(1 for b, a in zip(before, after, strict=True) if a and not b)
    unchanged = len(before) - broke - fixed
    discordant = broke + fixed

    if discordant == 0:
        return PairedTest(len(before), 0, 0, unchanged, 1.0, False, "no_change", alpha)

    # Two-sided exact binomial: P(|X - n/2| >= |observed - n/2|) with p=0.5.
    extreme = min(broke, fixed)
    tail = sum(_binom_pmf(k, discordant, 0.5) for k in range(extreme + 1))
    p_value = min(1.0, 2 * tail)

    direction = (
        "regression" if broke > fixed else "improvement" if fixed > broke else "no_change"
    )
    return PairedTest(
        n_pairs=len(before),
        broke=broke,
        fixed=fixed,
        unchanged=unchanged,
        p_value=round(p_value, 6),
        significant=p_value < alpha,
        direction=direction,
        alpha=alpha,
    )


@dataclass(frozen=True)
class PowerAnalysis:
    n: int
    baseline_rate: float
    #: Smallest true drop this sample can detect, in proportion terms.
    minimum_detectable_effect: float
    #: Expected bootstrap CI half-width at this n.
    expected_half_width: float
    alpha: float
    power: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def verdict_for(self, threshold: float) -> str:
        if threshold >= self.minimum_detectable_effect:
            return (
                f"threshold {threshold:.1%} is detectable at n={self.n} "
                f"(MDE {self.minimum_detectable_effect:.1%})"
            )
        return (
            f"threshold {threshold:.1%} is BELOW the minimum detectable effect "
            f"{self.minimum_detectable_effect:.1%} at n={self.n} — the gate will "
            f"fire on noise. Raise the threshold or raise n to "
            f"{self.required_n_for(threshold)}."
        )

    def required_n_for(self, effect: float) -> int:
        """Sample size needed to detect `effect` at this alpha and power."""
        if effect <= 0:
            return 0
        z_a = _z_for(1 - self.alpha)
        z_b = _z_for(self.power)
        p = self.baseline_rate
        variance = p * (1 - p) + (p - effect) * (1 - p + effect)
        return math.ceil(((z_a + z_b) ** 2 * variance) / (effect**2))


def power_analysis(
    n: int, baseline_rate: float, alpha: float = 0.05, power: float = 0.80
) -> PowerAnalysis:
    """What regression size can a sample of `n` actually detect?

    This is the question a gate threshold implies but rarely answers. A
    2pp threshold on 40 cases is not a strict gate — it is a random one.
    """
    p = min(max(baseline_rate, 1e-6), 1 - 1e-6)
    if n <= 1:
        return PowerAnalysis(n, baseline_rate, 1.0, 1.0, alpha, power)

    z_a = _z_for(1 - alpha)
    z_b = _z_for(power)
    # Solve the two-proportion sample-size formula for the effect.
    mde = (z_a + z_b) * math.sqrt(2 * p * (1 - p) / n)
    half_width = _z_for(1 - (1 - DEFAULT_CONFIDENCE) / 2) * math.sqrt(p * (1 - p) / n)
    return PowerAnalysis(
        n=n,
        baseline_rate=round(baseline_rate, 4),
        minimum_detectable_effect=round(min(1.0, mde), 4),
        expected_half_width=round(half_width, 4),
        alpha=alpha,
        power=power,
    )


# --------------------------------------------------------------------------
# pass^k — reliability across repeated trials
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PassAtK:
    """pass^k: the share of cases that succeed on ALL k attempts.

    Distinct from pass@k ("at least one of k succeeded"), and far more
    demanding. Introduced by tau-bench and now used in model cards,
    because a single-shot pass rate hides inconsistency: an agent that
    passes 90% of the time on any given attempt succeeds on all 8
    attempts only ~57% of the time. For a support agent that must be
    right every time, that gap is the whole story.
    """

    k: int
    n_cases: int
    #: Observed share of cases passing all k trials.
    pass_hat_k: float
    #: p^k, where p is the mean per-trial pass rate. Assumes independence.
    predicted_if_independent: float
    #: Mean per-trial pass rate (pass@1).
    pass_at_1: float

    @property
    def consistency_gap(self) -> float:
        """pass@1 minus pass^k — how much reliability is lost to variance."""
        return round(self.pass_at_1 - self.pass_hat_k, 4)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "consistency_gap": self.consistency_gap}


def pass_hat_k(trials_by_case: dict[str, Sequence[bool]]) -> list[PassAtK]:
    """Compute pass^k for every k from 1 up to the number of trials run.

    `trials_by_case` maps case_id -> outcomes of repeated runs. Cases with
    fewer than k trials are excluded from that k, so a partially-completed
    sweep still yields valid numbers at lower k.
    """
    if not trials_by_case:
        return []
    max_k = min(len(v) for v in trials_by_case.values())
    results: list[PassAtK] = []

    flat = [outcome for runs in trials_by_case.values() for outcome in runs]
    p1 = float(np.mean(flat)) if flat else 0.0

    for k in range(1, max_k + 1):
        eligible = {c: r for c, r in trials_by_case.items() if len(r) >= k}
        if not eligible:
            continue
        all_pass = sum(1 for runs in eligible.values() if all(runs[:k]))
        results.append(
            PassAtK(
                k=k,
                n_cases=len(eligible),
                pass_hat_k=round(all_pass / len(eligible), 4),
                predicted_if_independent=round(p1**k, 4),
                pass_at_1=round(p1, 4),
            )
        )
    return results


def flakiness(trials_by_case: dict[str, Sequence[bool]]) -> dict[str, Any]:
    """Cases that do not give the same answer every time.

    A flaky case is a measurement problem, not necessarily an agent
    problem: it inflates the variance of every metric computed from it. It
    is also the most useful thing to look at first, because a golden set
    with many flaky cases cannot support a tight regression gate at all.
    """
    flaky = {
        case_id: sum(runs) / len(runs)
        for case_id, runs in trials_by_case.items()
        if runs and 0 < sum(runs) < len(runs)
    }
    total = len(trials_by_case)
    return {
        "n_cases": total,
        "n_flaky": len(flaky),
        "flaky_rate": round(len(flaky) / total, 4) if total else 0.0,
        "flaky_cases": dict(sorted(flaky.items(), key=lambda kv: abs(kv[1] - 0.5))),
    }


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _binom_pmf(k: int, n: int, p: float) -> float:
    return math.comb(n, k) * (p**k) * ((1 - p) ** (n - k))


def _z_for(confidence: float) -> float:
    """Inverse normal CDF via a rational approximation (Acklam).

    Hand-rolled to avoid a scipy dependency for one function; accurate to
    about 1e-9 across the range, far beyond what a CI gate needs.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    p_low, p_high = 0.02425, 1 - 0.02425
    p = confidence
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > p_high:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5]) * q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


__all__ = [
    "ConfidenceInterval",
    "PairedTest",
    "PassAtK",
    "PowerAnalysis",
    "bootstrap_proportion_ci",
    "flakiness",
    "mcnemar_exact",
    "pass_hat_k",
    "power_analysis",
    "wilson_interval",
]
