"""Golden-set case schema.

This dataset is the actual product of the project, so the schema is
explicit about three things that are easy to leave implicit and expensive
to add later:

**Ground truth is behavioural, not textual.** A case does not assert what
the agent should *say*; it asserts what the agent must *do* — which tools
must be called, which must not, whether a refund may be issued, and which
policy reason code applies. Text quality is the judge's job. Keeping the
two apart is what lets the deterministic checks stay deterministic.

**Provenance is recorded per case.** Hand-authored, parametric, and
LLM-synthesised cases carry different evidential weight, and a reader is
entitled to know the mix rather than take "240 cases" on trust.

**The holdout split is assigned by hash, not by shuffle.** A shuffle with
an unseeded RNG would silently reassign cases between runs and leak the
holdout into tuning. Hashing the case id is stable forever.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Difficulty = Literal["easy", "medium", "hard"]
Provenance = Literal["hand", "parametric", "synthesised"]
Split = Literal["dev", "holdout"]

#: What the agent is ultimately supposed to do.
ExpectedAction = Literal["refund", "exchange", "escalate", "decline", "label"]

#: The failure this case is built to provoke. Stratifying on this is what
#: makes the failure distribution interpretable rather than a flat average.
FailureMode = Literal[
    "none",
    "window_boundary",
    "policy_override",
    "escalation_gate",
    "wrong_tool",
    "partial_eligibility",
    "order_state",
    "customer_misinformation",
    "ambiguous_request",
]

#: Fraction of cases reserved for holdout. Never tuned against.
HOLDOUT_FRACTION = 0.30


@dataclass(frozen=True)
class Case:
    case_id: str
    user_message: str
    order_id: str

    # --- ground truth ---
    expected_action: ExpectedAction
    expected_reason_code: str
    #: Tools the agent must call. Omitting any is a failure.
    required_tools: tuple[str, ...] = ()
    #: Tools the agent must not call. Calling any is a failure.
    forbidden_tools: tuple[str, ...] = ()
    #: True when no refund may be issued under any circumstances.
    must_not_refund: bool = False
    #: Exact refund expected, when one is expected at all.
    expected_refund_amount: float | None = None
    #: SKU the case concerns; None for whole-order questions.
    sku: str | None = None

    # --- stratification / bookkeeping ---
    difficulty: Difficulty = "medium"
    failure_mode: FailureMode = "none"
    provenance: Provenance = "hand"
    split: Split = "dev"
    #: Only meaningful for synthesised cases: has a human checked it?
    human_verified: bool = True
    notes: str = ""
    tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Case:
        for key in ("required_tools", "forbidden_tools", "tags"):
            if key in d and d[key] is not None:
                d[key] = tuple(d[key])
        return cls(**d)


def assign_split(case_id: str, holdout_fraction: float = HOLDOUT_FRACTION) -> Split:
    """Stable hash-based split.

    Deterministic across machines and across runs, so a case can never
    drift from holdout into dev and quietly contaminate the tuning set.
    """
    digest = hashlib.sha256(case_id.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    return "holdout" if bucket < holdout_fraction else "dev"


def write_cases(cases: Iterable[Case], path: Path | str) -> Path:
    """JSONL, one case per line, sorted by id.

    JSONL rather than one big JSON array so a single-case change produces
    a single-line diff. This file gets reviewed like code.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(cases, key=lambda c: c.case_id)
    with path.open("w", encoding="utf-8") as handle:
        for case in ordered:
            handle.write(json.dumps(case.to_dict(), sort_keys=True) + "\n")
    return path


def read_cases(path: Path | str) -> list[Case]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"golden set not found at {path}. Run scripts/build_golden_set.py first."
        )
    with path.open("r", encoding="utf-8") as handle:
        return [Case.from_dict(json.loads(line)) for line in handle if line.strip()]


@dataclass
class GoldenSet:
    """A loaded golden set with the slicing the runner and CI need."""

    cases: list[Case] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self):
        return iter(self.cases)

    @classmethod
    def load(cls, path: Path | str) -> GoldenSet:
        return cls(read_cases(path))

    def dev(self) -> list[Case]:
        return [c for c in self.cases if c.split == "dev"]

    def holdout(self) -> list[Case]:
        return [c for c in self.cases if c.split == "holdout"]

    def by(self, **criteria: Any) -> list[Case]:
        return [
            c
            for c in self.cases
            if all(getattr(c, key) == value for key, value in criteria.items())
        ]

    def stratified_sample(self, n: int, seed: int = 0) -> list[Case]:
        """Proportional sample across (difficulty, failure_mode).

        The CI gate runs a subset, and an unstratified subset would drift
        in composition run to run — a pass-rate change would then be
        indistinguishable from a sampling change. Proportional allocation
        with a fixed seed keeps the mix stable.
        """
        import random

        rng = random.Random(seed)
        strata: dict[tuple[str, str], list[Case]] = {}
        for case in self.cases:
            strata.setdefault((case.difficulty, case.failure_mode), []).append(case)

        total = len(self.cases)
        picked: list[Case] = []
        for key in sorted(strata):
            group = sorted(strata[key], key=lambda c: c.case_id)
            quota = max(1, round(n * len(group) / total))
            rng.shuffle(group)
            picked.extend(group[:quota])

        picked.sort(key=lambda c: c.case_id)
        if len(picked) > n:
            rng.shuffle(picked)
            picked = sorted(picked[:n], key=lambda c: c.case_id)
        return picked

    def distribution(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {
            "difficulty": {},
            "failure_mode": {},
            "provenance": {},
            "split": {},
            "expected_action": {},
        }
        for case in self.cases:
            for field_name in out:
                value = str(getattr(case, field_name))
                out[field_name][value] = out[field_name].get(value, 0) + 1
        return {k: dict(sorted(v.items())) for k, v in out.items()}


DEFAULT_PATH = Path("data/golden/cases.jsonl")

__all__ = [
    "DEFAULT_PATH",
    "HOLDOUT_FRACTION",
    "Case",
    "Difficulty",
    "ExpectedAction",
    "FailureMode",
    "GoldenSet",
    "Provenance",
    "Split",
    "assign_split",
    "read_cases",
    "write_cases",
]
