"""Sweep runner: golden set in, results out.

Design constraints that shaped this file:

**Rate limits, not budget, are the binding constraint on a free tier.** A
sweep must survive a mid-run 429 without losing the work already done, so
traces are written to disk as each case completes and `--resume` skips
cases that already have one. Killing a sweep and restarting it costs
nothing but the unfinished cases.

**Judging is separated from running.** The agent pass produces traces; the
judge pass reads them. That means the rubric can be rewritten and rescored
without re-running a single agent case, and a quota-exhausted judge
degrades the run to "checks only" rather than failing it.

**Deterministic checks never need the network.** A results file can be
regenerated from archived traces alone, which is what makes CI's fast job
possible.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aeh.agent.loop import AgentRunner
from aeh.domain.api import ReturnsAPI
from aeh.evals.cases import Case
from aeh.evals.checks import CheckReport, run_checks, tool_call_metrics
from aeh.evals.judge import Judge, JudgeVerdict, describe_expected
from aeh.taxonomy.classify import Classification, classify
from aeh.trace import Trace


@dataclass
class CaseOutcome:
    case_id: str
    passed: bool
    difficulty: str
    failure_mode_target: str
    provenance: str
    split: str
    expected_action: str
    classification: str
    classification_detail: str
    failed_checks: list[str] = field(default_factory=list)
    tool_precision: float = 0.0
    tool_recall: float = 0.0
    turns: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    stopped_because: str = ""
    judge_scores: dict[str, float] | None = None
    judge_mean: float | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SweepResult:
    run_id: str
    started_at: str
    finished_at: str
    agent_model: str
    judge_model: str | None
    n_cases: int
    outcomes: list[CaseOutcome] = field(default_factory=list)
    judge_biases: dict[str, Any] = field(default_factory=dict)
    reliability: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    # ---- headline metrics ------------------------------------------------

    @property
    def pass_rate(self) -> float:
        if not self.outcomes:
            return 0.0
        return round(sum(o.passed for o in self.outcomes) / len(self.outcomes), 4)

    def pass_rate_ci(self) -> dict[str, Any]:
        """Bootstrap CI around the pass rate.

        A bare pass rate invites over-reading. Reporting the interval
        alongside it makes the sample size visible in the number itself.
        """
        from aeh.evals.stats import bootstrap_proportion_ci

        if not self.outcomes:
            return {}
        return bootstrap_proportion_ci(
            [o.passed for o in self.outcomes]
        ).to_dict()

    @property
    def total_cost(self) -> float:
        return round(sum(o.cost_usd for o in self.outcomes), 6)

    @property
    def cost_per_task(self) -> float:
        if not self.outcomes:
            return 0.0
        return round(self.total_cost / len(self.outcomes), 6)

    def latency_percentile(self, pct: float) -> float:
        if not self.outcomes:
            return 0.0
        values = sorted(o.latency_ms for o in self.outcomes)
        index = min(len(values) - 1, round(pct / 100 * (len(values) - 1)))
        return round(values[index], 1)

    def mean_tool_metrics(self) -> dict[str, float]:
        if not self.outcomes:
            return {"precision": 0.0, "recall": 0.0}
        n = len(self.outcomes)
        return {
            "precision": round(sum(o.tool_precision for o in self.outcomes) / n, 4),
            "recall": round(sum(o.tool_recall for o in self.outcomes) / n, 4),
        }

    def pass_rate_by(self, attribute: str) -> dict[str, dict[str, Any]]:
        buckets: dict[str, list[CaseOutcome]] = {}
        for outcome in self.outcomes:
            buckets.setdefault(getattr(outcome, attribute), []).append(outcome)
        return {
            key: {
                "n": len(group),
                "pass_rate": round(sum(o.passed for o in group) / len(group), 4),
            }
            for key, group in sorted(buckets.items())
        }

    def failure_distribution(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for outcome in self.outcomes:
            if outcome.passed:
                continue
            counts[outcome.classification] = counts.get(outcome.classification, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    def summary(self) -> dict[str, Any]:
        judged = [o for o in self.outcomes if o.judge_mean is not None]
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "agent_model": self.agent_model,
            "judge_model": self.judge_model,
            "n_cases": self.n_cases,
            "pass_rate": self.pass_rate,
            "pass_rate_ci": self.pass_rate_ci(),
            "reliability": self.reliability,
            "cost_per_task_usd": self.cost_per_task,
            "total_cost_usd": self.total_cost,
            "latency_p50_ms": self.latency_percentile(50),
            "latency_p95_ms": self.latency_percentile(95),
            "tool_call": self.mean_tool_metrics(),
            "pass_rate_by_difficulty": self.pass_rate_by("difficulty"),
            "pass_rate_by_failure_mode": self.pass_rate_by("failure_mode_target"),
            "pass_rate_by_provenance": self.pass_rate_by("provenance"),
            "pass_rate_by_split": self.pass_rate_by("split"),
            "failure_distribution": self.failure_distribution(),
            "n_judged": len(judged),
            "judge_mean_score": (
                round(sum(o.judge_mean for o in judged) / len(judged), 3)
                if judged
                else None
            ),
            "judge_biases": self.judge_biases,
            "notes": self.notes,
        }

    def save(self, root: Path | str = "results") -> Path:
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{self.run_id}.json"
        path.write_text(
            json.dumps(
                {
                    "summary": self.summary(),
                    "outcomes": [o.to_dict() for o in self.outcomes],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return path


def _now() -> str:
    return datetime.now(UTC).isoformat()


def run_sweep(
    cases: Sequence[Case],
    client,
    run_id: str,
    *,
    traces_root: Path | str = "traces",
    concurrency: int = 4,
    max_turns: int = 10,
    resume: bool = False,
    progress: Callable[[str], None] | None = None,
) -> tuple[list[Trace], list[str]]:
    """Run the agent over `cases`, writing a trace per case as it lands."""
    traces_root = Path(traces_root)
    notes: list[str] = []
    traces: list[Trace] = []

    def emit(message: str) -> None:
        if progress:
            progress(message)

    pending: list[Case] = []
    for case in cases:
        existing = traces_root / run_id / f"{case.case_id}.json"
        if resume and existing.exists():
            try:
                traces.append(Trace.load(existing))
                continue
            except (ValueError, json.JSONDecodeError):
                notes.append(f"{case.case_id}: unreadable trace, re-running")
        pending.append(case)

    if resume and traces:
        emit(f"resumed {len(traces)} cases from disk; {len(pending)} to run")

    def run_one(case: Case) -> Trace:
        runner = AgentRunner(client=client, max_turns=max_turns)
        result = runner.run(
            user_message=case.user_message,
            case_id=case.case_id,
            run_id=run_id,
            api=ReturnsAPI(),
        )
        result.trace.save(root=traces_root)
        return result.trace

    from aeh.providers.base import QuotaExhausted

    if concurrency <= 1:
        for index, case in enumerate(pending, 1):
            try:
                traces.append(run_one(case))
            except QuotaExhausted as exc:
                notes.append(f"ABORTED at {case.case_id}: {exc.human_summary()}")
                emit(f"\n  quota exhausted — stopping early. {exc.human_summary()}")
                emit(f"  {len(traces)} of {len(cases)} cases completed and saved.")
                emit("  Re-run with --resume tomorrow to continue from here.")
                break
            emit(f"  [{index}/{len(pending)}] {case.case_id}")
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {pool.submit(run_one, c): c for c in pending}
            aborted = False
            for index, future in enumerate(as_completed(futures), 1):
                case = futures[future]
                if aborted:
                    future.cancel()
                    continue
                try:
                    traces.append(future.result())
                except QuotaExhausted as exc:
                    # A daily cap will not clear during this run. Stop
                    # rather than burning the remaining cases discovering
                    # the same thing one timeout at a time.
                    aborted = True
                    notes.append(f"ABORTED at {case.case_id}: {exc.human_summary()}")
                    emit(f"\n  quota exhausted — stopping early. {exc.human_summary()}")
                    emit("  Completed cases are saved; re-run with --resume.")
                    for pending_future in futures:
                        pending_future.cancel()
                except Exception as exc:
                    notes.append(f"{case.case_id}: {type(exc).__name__}: {exc}")
                    emit(f"  [{index}/{len(pending)}] {case.case_id} FAILED: {exc}")
                else:
                    emit(f"  [{index}/{len(pending)}] {case.case_id}")

    return traces, notes


def judge_traces(
    judge: Judge,
    traces: Iterable[Trace],
    cases_by_id: dict[str, Case],
    *,
    only: set[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[dict[str, JudgeVerdict], list[str]]:
    """Score final replies. Degrades to partial coverage on quota errors."""
    verdicts: dict[str, JudgeVerdict] = {}
    notes: list[str] = []

    for trace in traces:
        if only is not None and trace.case_id not in only:
            continue
        case = cases_by_id.get(trace.case_id)
        if case is None or not (trace.final_output or "").strip():
            continue
        try:
            verdicts[trace.case_id] = judge.score(
                case_id=case.case_id,
                user_message=case.user_message,
                agent_reply=trace.final_output or "",
                expected_outcome=describe_expected(case),
            )
            if progress:
                progress(f"  judged {case.case_id}")
        except Exception as exc:
            notes.append(f"judge stopped at {case.case_id}: {type(exc).__name__}: {exc}")
            if progress:
                progress(f"  judge halted: {exc}")
            break
    return verdicts, notes


def run_repeated(
    cases: Sequence[Case],
    client,
    run_id: str,
    trials: int,
    *,
    traces_root: Path | str = "traces",
    concurrency: int = 2,
    max_turns: int = 10,
    resume: bool = False,
    progress: Callable[[str], None] | None = None,
) -> tuple[dict[str, list[Trace]], list[str]]:
    """Run every case `trials` times, for pass^k and flakiness.

    A single sweep reports pass@1, which answers "did it work?" but not
    "does it work *reliably*?" — and for an agent that must be right every
    time, the second question is the one that matters. tau-bench's pass^k
    ("all k attempts succeeded") exposes the gap: an agent passing 90% of
    individual attempts clears all 8 attempts only ~57% of the time.

    Trials are stored under `{run_id}/trial-{i}` so each is an ordinary
    run directory — the existing resume, replay and scoring paths work on
    them unchanged.
    """
    by_case: dict[str, list[Trace]] = {c.case_id: [] for c in cases}
    notes: list[str] = []

    for trial in range(1, trials + 1):
        if progress:
            progress(f"\ntrial {trial}/{trials}")
        trial_id = f"{run_id}/trial-{trial}"
        traces, trial_notes = run_sweep(
            cases,
            client,
            trial_id,
            traces_root=traces_root,
            concurrency=concurrency,
            max_turns=max_turns,
            resume=resume,
            progress=progress,
        )
        notes.extend(f"trial {trial}: {n}" for n in trial_notes)
        for trace in traces:
            by_case.setdefault(trace.case_id, []).append(trace)

        # A daily quota abort in one trial makes later trials pointless;
        # the partial data is still valid at lower k.
        if any("ABORTED" in n for n in trial_notes):
            notes.append(
                f"stopped after trial {trial}/{trials}; pass^k computed up to "
                f"the trials actually completed"
            )
            break

    return by_case, notes


def reliability_report(
    by_case: dict[str, list[Trace]], cases_by_id: dict[str, Case]
) -> dict[str, Any]:
    """pass^k and flakiness from repeated trials."""
    from aeh.evals.stats import flakiness, pass_hat_k

    outcomes: dict[str, list[bool]] = {}
    for case_id, traces in by_case.items():
        case = cases_by_id.get(case_id)
        if case is None or not traces:
            continue
        outcomes[case_id] = [run_checks(t, case).passed for t in traces]

    if not outcomes:
        return {}

    curve = pass_hat_k(outcomes)
    flake = flakiness(outcomes)
    return {
        "trials_per_case": min(len(v) for v in outcomes.values()),
        "pass_hat_k": [p.to_dict() for p in curve],
        "flakiness": flake,
        # The headline: how much apparent quality is really inconsistency.
        "consistency_gap_at_max_k": curve[-1].consistency_gap if curve else None,
    }


def build_result(
    run_id: str,
    started_at: str,
    traces: Sequence[Trace],
    cases_by_id: dict[str, Case],
    agent_model: str,
    judge_model: str | None = None,
    verdicts: dict[str, JudgeVerdict] | None = None,
    reliability: dict[str, Any] | None = None,
    notes: Sequence[str] = (),
) -> SweepResult:
    verdicts = verdicts or {}
    outcomes: list[CaseOutcome] = []
    classifications: list[Classification] = []

    for trace in sorted(traces, key=lambda t: t.case_id):
        case = cases_by_id.get(trace.case_id)
        if case is None:
            continue
        report: CheckReport = run_checks(trace, case)
        found = classify(trace, case, report)
        classifications.append(found)
        metrics = tool_call_metrics(trace, case)
        verdict = verdicts.get(case.case_id)

        outcomes.append(
            CaseOutcome(
                case_id=case.case_id,
                passed=report.passed,
                difficulty=case.difficulty,
                failure_mode_target=case.failure_mode,
                provenance=case.provenance,
                split=case.split,
                expected_action=case.expected_action,
                classification=found.category.value,
                classification_detail=found.detail,
                failed_checks=[r.name for r in report.critical_failures],
                tool_precision=metrics["precision"],
                tool_recall=metrics["recall"],
                turns=int(trace.metadata.get("turns_used", 0)),
                latency_ms=round(trace.latency_ms or 0.0, 1),
                cost_usd=trace.usage.cost_usd,
                input_tokens=trace.usage.input_tokens,
                output_tokens=trace.usage.output_tokens,
                stopped_because=str(trace.metadata.get("stopped_because", "")),
                judge_scores=verdict.scores if verdict else None,
                judge_mean=verdict.mean_score if verdict else None,
                error=trace.error,
            )
        )

    result = SweepResult(
        run_id=run_id,
        started_at=started_at,
        finished_at=_now(),
        agent_model=agent_model,
        judge_model=judge_model,
        n_cases=len(outcomes),
        outcomes=outcomes,
        reliability=reliability or {},
        notes=list(notes),
    )

    if verdicts:
        from aeh.evals.calibration import measure_judge_biases

        result.judge_biases = measure_judge_biases(list(verdicts.values()))
    return result


__all__ = [
    "CaseOutcome",
    "SweepResult",
    "build_result",
    "judge_traces",
    "run_sweep",
]
