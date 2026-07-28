"""Judge calibration: agreement with human labels, and bias measurement.

Almost nobody calibrates their judge, which is exactly why doing it is
worth the effort. The claim "my judge is good" is unfalsifiable until you
label a sample yourself and report the agreement.

TWO DIFFERENT KAPPAS — do not conflate them.

`kappa_vs_human` compares the judge against labels a person assigned. It
is the number that matters, and it cannot be produced without a human
actually labelling. This module will not invent those labels: with no
label file it reports `None` and says so.

`kappa_vs_deterministic` compares the judge's `policy_accuracy` score
against the trace-derived verdict from `checks.py`. That is computable
with no human involved and is genuinely useful — a judge that disagrees
with the deterministic ground truth on whether the policy outcome was
correct is broken. But it measures agreement with a rule engine, not with
a person, and reporting it as if it were human agreement would be a lie.

WEIGHTED KAPPA. Rubric scores are ordinal, so a 4-vs-5 disagreement is not
the same failure as a 1-vs-5. Quadratic-weighted kappa is reported as the
headline; unweighted kappa (exact-match) is reported alongside, because
the gap between them is itself informative.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SCORE_MIN, SCORE_MAX = 1, 5
CATEGORIES = list(range(SCORE_MIN, SCORE_MAX + 1))

#: Landis & Koch bands, for interpreting a kappa without hand-waving.
BANDS = (
    (0.81, "almost perfect"),
    (0.61, "substantial"),
    (0.41, "moderate"),
    (0.21, "fair"),
    (0.00, "slight"),
    (-1.0, "poor / worse than chance"),
)


def interpret(kappa: float) -> str:
    for threshold, label in BANDS:
        if kappa >= threshold:
            return label
    return "poor"


def confusion_matrix(a: Sequence[int], b: Sequence[int]) -> np.ndarray:
    size = len(CATEGORIES)
    matrix = np.zeros((size, size), dtype=float)
    for x, y in zip(a, b, strict=True):
        matrix[int(x) - SCORE_MIN, int(y) - SCORE_MIN] += 1
    return matrix


def cohens_kappa(a: Sequence[int], b: Sequence[int], weighting: str = "quadratic") -> float:
    """Cohen's kappa, optionally weighted for ordinal scores.

    Returns 0.0 rather than NaN when both raters are perfectly constant —
    kappa is undefined there (no variance to agree about), and a NaN
    propagating into a CI gate would be worse than a conservative zero.
    """
    if len(a) != len(b):
        raise ValueError("rating vectors must be the same length")
    if not a:
        return 0.0

    observed = confusion_matrix(a, b)
    total = observed.sum()
    observed = observed / total

    rows = observed.sum(axis=1, keepdims=True)
    cols = observed.sum(axis=0, keepdims=True)
    expected = rows @ cols

    size = len(CATEGORIES)
    if weighting == "none":
        weights = 1.0 - np.eye(size)
    else:
        indices = np.arange(size)
        diff = np.abs(indices[:, None] - indices[None, :]).astype(float)
        weights = (diff / (size - 1)) ** (2 if weighting == "quadratic" else 1)

    denominator = float((weights * expected).sum())
    if denominator == 0.0:
        # Both raters constant and identical -> perfect; constant and
        # different -> no agreement. Neither is a division we can do.
        return 1.0 if list(a) == list(b) else 0.0
    return float(1.0 - (weights * observed).sum() / denominator)


def correlation(x: Sequence[float], y: Sequence[float], method: str = "pearson") -> float:
    if len(x) < 3:
        return 0.0
    xs, ys = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if method == "spearman":
        xs, ys = _rank(xs), _rank(ys)
    if xs.std() == 0 or ys.std() == 0:
        return 0.0
    return float(np.corrcoef(xs, ys)[0, 1])


def _rank(values: np.ndarray) -> np.ndarray:
    order = values.argsort()
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    return ranks


# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------


@dataclass
class CriterionAgreement:
    criterion: str
    n: int
    kappa_quadratic: float
    kappa_unweighted: float
    exact_match_rate: float
    within_one_rate: float
    mean_judge: float
    mean_human: float
    #: Positive means the judge scores higher than the human on average.
    mean_bias: float
    interpretation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CalibrationReport:
    judge_model: str
    rubric_version: str
    n_labelled: int
    per_criterion: list[CriterionAgreement] = field(default_factory=list)
    overall_kappa_quadratic: float | None = None
    verbosity_bias_pearson: float | None = None
    verbosity_bias_spearman: float | None = None
    criterion_order_mean_delta: float | None = None
    criterion_order_max_delta: float | None = None
    #: Cases where judge and human diverged by 2 or more points.
    divergences: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["per_criterion"] = [c.to_dict() for c in self.per_criterion]
        return payload

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path


def measure_judge_biases(verdicts: Sequence[Any]) -> dict[str, float]:
    """Bias measurements that need no human labels at all.

    Reported whether or not calibration labels exist, because they are
    properties of the judge rather than of its accuracy.
    """
    if not verdicts:
        return {}
    lengths = [v.response_chars for v in verdicts]
    means = [v.mean_score for v in verdicts]
    deltas = [v.criterion_order_delta for v in verdicts]
    return {
        "n": len(verdicts),
        "verbosity_bias_pearson": round(correlation(lengths, means, "pearson"), 4),
        "verbosity_bias_spearman": round(correlation(lengths, means, "spearman"), 4),
        "criterion_order_mean_delta": round(float(np.mean(deltas)), 4),
        "criterion_order_max_delta": round(float(np.max(deltas)), 4),
        "criterion_order_disagreement_rate": round(
            float(np.mean([1.0 if d > 0 else 0.0 for d in deltas])), 4
        ),
    }


def calibrate(
    verdicts: Sequence[Any],
    human_labels: dict[str, dict[str, int]],
    judge_model: str,
    rubric_version: str,
) -> CalibrationReport:
    """Compare judge scores against human labels, per criterion.

    `human_labels` maps case_id -> {criterion_key: score}. Cases without a
    label are skipped rather than imputed.
    """
    from aeh.evals.judge import CRITERIA

    report = CalibrationReport(
        judge_model=judge_model,
        rubric_version=rubric_version,
        n_labelled=0,
    )

    biases = measure_judge_biases(verdicts)
    report.verbosity_bias_pearson = biases.get("verbosity_bias_pearson")
    report.verbosity_bias_spearman = biases.get("verbosity_bias_spearman")
    report.criterion_order_mean_delta = biases.get("criterion_order_mean_delta")
    report.criterion_order_max_delta = biases.get("criterion_order_max_delta")

    by_case = {v.case_id: v for v in verdicts}
    paired = [
        (case_id, by_case[case_id], labels)
        for case_id, labels in sorted(human_labels.items())
        if case_id in by_case
    ]
    report.n_labelled = len(paired)

    if not paired:
        report.notes.append(
            "No human labels available. kappa_vs_human is undefined and is "
            "deliberately not substituted with any machine-generated proxy. "
            "Run scripts/label_cli.py to produce labels."
        )
        return report

    all_judge: list[int] = []
    all_human: list[int] = []

    for criterion in CRITERIA:
        judge_scores: list[int] = []
        human_scores: list[int] = []
        for _case_id, verdict, labels in paired:
            if criterion.key not in labels:
                continue
            judge_scores.append(round(verdict.scores.get(criterion.key, 0)))
            human_scores.append(int(labels[criterion.key]))

        if not judge_scores:
            continue

        all_judge.extend(judge_scores)
        all_human.extend(human_scores)

        differences = np.abs(np.array(judge_scores) - np.array(human_scores))
        report.per_criterion.append(
            CriterionAgreement(
                criterion=criterion.key,
                n=len(judge_scores),
                kappa_quadratic=round(cohens_kappa(judge_scores, human_scores), 4),
                kappa_unweighted=round(
                    cohens_kappa(judge_scores, human_scores, "none"), 4
                ),
                exact_match_rate=round(float(np.mean(differences == 0)), 4),
                within_one_rate=round(float(np.mean(differences <= 1)), 4),
                mean_judge=round(float(np.mean(judge_scores)), 3),
                mean_human=round(float(np.mean(human_scores)), 3),
                mean_bias=round(
                    float(np.mean(np.array(judge_scores) - np.array(human_scores))), 3
                ),
                interpretation=interpret(cohens_kappa(judge_scores, human_scores)),
            )
        )

    if all_judge:
        report.overall_kappa_quadratic = round(cohens_kappa(all_judge, all_human), 4)

    # Divergences are the most useful artifact here: they say *where* the
    # judge is wrong, which is what a reader wants after the headline kappa.
    for case_id, verdict, labels in paired:
        for key, human_score in labels.items():
            judge_score = verdict.scores.get(key)
            if judge_score is None:
                continue
            if abs(judge_score - human_score) >= 2:
                report.divergences.append(
                    {
                        "case_id": case_id,
                        "criterion": key,
                        "judge": judge_score,
                        "human": human_score,
                        "delta": round(judge_score - human_score, 2),
                        "rationale": verdict.rationale[:200],
                    }
                )
    report.divergences.sort(key=lambda d: -abs(d["delta"]))
    return report


def load_labels(path: Path | str) -> dict[str, dict[str, int]]:
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("labels", data)


__all__ = [
    "CalibrationReport",
    "CriterionAgreement",
    "calibrate",
    "cohens_kappa",
    "confusion_matrix",
    "correlation",
    "interpret",
    "load_labels",
    "measure_judge_biases",
]
