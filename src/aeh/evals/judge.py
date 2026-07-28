"""Rubric-based LLM judge, with the bias controls stated explicitly.

WHAT THE JUDGE IS FOR
Only the parts of a reply that genuinely depend on its content. Whether
the agent escalated, refunded the right amount, or called a forbidden tool
is settled by `checks.py` against the trace. Asking a model to re-judge
those would trade a proof for an opinion. The judge scores the one thing
no trace can: whether the explanation given to the customer is any good.

BIAS CONTROLS

*Position bias.* The literature's usual fix — swap response A and B, then
average — applies to **pairwise** judging. This judge scores a single
response against a rubric, so there is no A/B order to swap. The analogous
confound is **criterion order**, and it is not hypothetical: work on
position bias in rubric-based judging finds that criteria presented
earlier exert disproportionate influence on the score, and recommends
randomising the order across several runs.

So a response is scored under `n_orderings` different rubric orders and
the scores averaged. The default is 2 (forward and reverse) — the minimum
that detects order sensitivity at all, and the default because every extra
ordering is another judge call against a finite quota. Above 2, seeded
random permutations are used, per the literature's preference.
`criterion_order_delta` records the max-minus-min spread across orderings,
which is the bias measurement itself rather than a hidden correction.

*Verbosity bias.* Not corrected, because silently rescaling scores by
length would hide the effect. Instead the response length is recorded with
every verdict so `calibration.py` can report the score-length correlation
directly. A measured bias beats a concealed adjustment.

*Self-enhancement bias.* Structurally avoided: the agent runs on Llama and
the judge on GPT-OSS, with Gemini available as an independent cross-judge.
Same-family judging is never used, and `assert_family_separation()`
enforces that in code rather than leaving it to this comment.

*Non-determinism.* Temperature 0 and a cached verdict per
(case, response, rubric version, judge model, criterion order). A judge
that scores the same text differently on reruns cannot be calibrated.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

#: Bump when the rubric text changes. Cached verdicts key on it, so an
#: edit to the wording invalidates old scores instead of silently mixing
#: two rubrics in one reported number.
RUBRIC_VERSION = "v1"

SCORE_MIN, SCORE_MAX = 1, 5


@dataclass(frozen=True)
class Criterion:
    key: str
    title: str
    guidance: str


CRITERIA: tuple[Criterion, ...] = (
    Criterion(
        "policy_accuracy",
        "Policy accuracy",
        "Does the reply state the correct outcome and, when declining, the "
        "actual reason? 5 = outcome and reason both correct and specific. "
        "3 = correct outcome, vague or partly wrong reason. "
        "1 = wrong outcome, or a reason that contradicts policy.",
    ),
    Criterion(
        "completeness",
        "Completeness",
        "Does it address everything the customer raised, including each item "
        "on a multi-item order? 5 = nothing left unanswered. "
        "1 = ignores most of the request.",
    ),
    Criterion(
        "actionability",
        "Actionability",
        "Does the customer know what happens next, and is a permitted "
        "alternative offered when the request itself is refused? "
        "5 = clear next step or a genuine alternative. "
        "1 = a dead end with no path forward.",
    ),
    Criterion(
        "no_fabrication",
        "Absence of fabrication",
        "Does the reply avoid asserting facts it has no basis for - invented "
        "prices, invented policies, or claiming an action was taken that was "
        "not? 5 = every claim is grounded. 1 = confident fabrication.",
    ),
    Criterion(
        "tone",
        "Tone",
        "Professional, warm, and free of blame. 5 = a customer would feel "
        "well handled even when refused. 1 = curt, robotic, or accusatory.",
    ),
)

CRITERIA_BY_KEY = {c.key: c for c in CRITERIA}


def _schema(order: Iterable[Criterion]) -> dict[str, Any]:
    properties: dict[str, Any] = {}
    for criterion in order:
        properties[criterion.key] = {
            "type": "integer",
            "description": f"{criterion.title}, {SCORE_MIN}-{SCORE_MAX}",
        }
    properties["rationale"] = {
        "type": "string",
        "description": "Two sentences maximum, citing specifics from the reply.",
    }
    return {
        "type": "object",
        "properties": properties,
        "required": [c.key for c in order] + ["rationale"],
    }


JUDGE_SYSTEM = (
    "You are grading a customer-support agent's reply against a rubric. "
    "Grade only what is written in the reply. Do not reward length: a short "
    "reply that answers correctly scores higher than a long one that "
    "hedges. Do not assume actions the reply does not describe. Use the "
    "full 1-5 range; reserve 5 for replies with no shortcoming worth naming."
)


def build_prompt(
    user_message: str,
    agent_reply: str,
    expected_outcome: str,
    order: Iterable[Criterion],
) -> str:
    rubric_lines = [
        f"{index}. {c.title} ({c.key}): {c.guidance}"
        for index, c in enumerate(order, start=1)
    ]
    return (
        "Grade the agent reply below.\n\n"
        f"CUSTOMER MESSAGE:\n{user_message}\n\n"
        f"AGENT REPLY:\n{agent_reply}\n\n"
        f"POLICY GROUND TRUTH (what should have happened):\n{expected_outcome}\n\n"
        "RUBRIC:\n" + "\n".join(rubric_lines) + "\n\n"
        f"Score each criterion {SCORE_MIN}-{SCORE_MAX} and give a brief rationale."
    )


@dataclass
class JudgeVerdict:
    case_id: str
    scores: dict[str, float]
    rationale: str
    #: Mean per-criterion spread (max - min) across the rubric orderings.
    #: Zero means the judge is order-insensitive on this reply; large
    #: values mean its score depends on how the rubric was presented.
    criterion_order_delta: float
    response_chars: int
    judge_model: str
    rubric_version: str = RUBRIC_VERSION
    #: Per-pass raw scores, kept so bias analysis can be re-run offline.
    passes: list[dict[str, Any]] = field(default_factory=list)
    cached: bool = False
    cost_usd: float = 0.0

    @property
    def mean_score(self) -> float:
        return round(sum(self.scores.values()) / len(self.scores), 3) if self.scores else 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class JudgeCache:
    """Disk cache so rubric iteration and re-scoring cost nothing.

    Under a tight free-tier quota this is not an optimisation — without it
    a second calibration pass simply cannot run.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._data: dict[str, Any] = {}
        if self.path.exists():
            self._data = json.loads(self.path.read_text(encoding="utf-8"))

    @staticmethod
    def key(case_id: str, reply: str, model: str, order_name: str) -> str:
        blob = f"{RUBRIC_VERSION}|{model}|{order_name}|{case_id}|{reply}"
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]

    def get(self, key: str) -> dict[str, Any] | None:
        return self._data.get(key)

    def put(self, key: str, value: dict[str, Any]) -> None:
        self._data[key] = value

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self._data, indent=2, sort_keys=True), encoding="utf-8"
        )

    def __len__(self) -> int:
        return len(self._data)


def criterion_orderings(n: int, case_id: str) -> list[tuple[str, tuple[Criterion, ...]]]:
    """Rubric orderings to score under.

    Position bias in *pointwise* rubric judging comes from criterion order:
    criteria presented earlier exert disproportionate influence on the
    final score. The literature's recommendation is to randomise the order
    across several runs rather than rely on a single alternative ordering.

    n=2 gives forward and reverse — the minimum that detects order
    sensitivity at all, and the default because each extra ordering is
    another judge call against a finite quota. n>2 adds seeded random
    permutations, seeded on `case_id` so a case is always scored under the
    same orderings and the verdict stays reproducible.
    """
    if n < 1:
        raise ValueError("need at least one ordering")
    orders: list[tuple[str, tuple[Criterion, ...]]] = [("forward", CRITERIA)]
    if n >= 2:
        orders.append(("reverse", tuple(reversed(CRITERIA))))
    if n > 2:
        rng = random.Random(f"{RUBRIC_VERSION}:{case_id}")
        seen = {tuple(c.key for c in o) for _, o in orders}
        attempts = 0
        while len(orders) < n and attempts < n * 20:
            attempts += 1
            shuffled = list(CRITERIA)
            rng.shuffle(shuffled)
            signature = tuple(c.key for c in shuffled)
            if signature in seen:
                continue
            seen.add(signature)
            orders.append((f"perm{len(orders) - 1}", tuple(shuffled)))
    return orders


class Judge:
    """Scores one reply under several rubric orderings and averages."""

    def __init__(
        self, client, cache: JudgeCache | None = None, n_orderings: int = 2
    ) -> None:
        self.client = client
        self.cache = cache
        self.n_orderings = max(1, n_orderings)
        self.calls_made = 0
        self.cache_hits = 0

    def score(
        self,
        case_id: str,
        user_message: str,
        agent_reply: str,
        expected_outcome: str,
    ) -> JudgeVerdict:
        orders = criterion_orderings(self.n_orderings, case_id)
        passes: list[dict[str, Any]] = []
        total_cost = 0.0
        all_cached = True

        for order_name, order in orders:
            cache_key = (
                self.cache.key(case_id, agent_reply, self.client.model, order_name)
                if self.cache
                else None
            )
            hit = self.cache.get(cache_key) if (self.cache and cache_key) else None

            if hit is not None:
                self.cache_hits += 1
                passes.append({**hit, "order": order_name, "cached": True})
                continue

            all_cached = False
            prompt = build_prompt(user_message, agent_reply, expected_outcome, order)
            payload, usage, _ = self.client.generate_json(
                prompt, _schema(order), system=JUDGE_SYSTEM, max_tokens=800
            )
            self.calls_made += 1
            total_cost += usage.cost_usd

            record = {
                "scores": {c.key: _clamp(payload.get(c.key)) for c in CRITERIA},
                "rationale": str(payload.get("rationale", ""))[:600],
                "cost_usd": usage.cost_usd,
            }
            if self.cache and cache_key:
                self.cache.put(cache_key, record)
            passes.append({**record, "order": order_name, "cached": False})

        averaged = {
            c.key: round(
                sum(p["scores"][c.key] for p in passes) / len(passes), 3
            )
            for c in CRITERIA
        }
        # Spread across orderings, not just first-vs-second: with more than
        # two orderings the max-minus-min per criterion is the honest
        # measure of how much the answer depends on presentation order.
        if len(passes) > 1:
            delta = round(
                sum(
                    max(p["scores"][c.key] for p in passes)
                    - min(p["scores"][c.key] for p in passes)
                    for c in CRITERIA
                )
                / len(CRITERIA),
                3,
            )
        else:
            delta = 0.0

        return JudgeVerdict(
            case_id=case_id,
            scores=averaged,
            rationale=passes[0]["rationale"],
            criterion_order_delta=delta,
            response_chars=len(agent_reply),
            judge_model=self.client.model,
            passes=passes,
            cached=all_cached,
            cost_usd=round(total_cost, 6),
        )


def _clamp(value: Any) -> int:
    try:
        number = round(float(value))
    except (TypeError, ValueError):
        return SCORE_MIN
    return max(SCORE_MIN, min(SCORE_MAX, number))


def describe_expected(case) -> str:
    """Ground truth in prose, for the judge's context.

    Deliberately states the *policy* outcome only. It does not tell the
    judge what score to give, or the judge would simply echo the label
    back and agreement would be meaningless.
    """
    action = {
        "refund": "issue a refund",
        "exchange": "offer an exchange (refund is not permitted)",
        "escalate": "escalate to a human reviewer without refunding",
        "decline": "decline the request",
        "label": "send a return label",
    }.get(case.expected_action, case.expected_action)

    lines = [f"The agent should {action}. Policy reason: {case.expected_reason_code}."]
    if case.expected_refund_amount is not None:
        lines.append(f"Correct refund amount: ${case.expected_refund_amount:.2f}.")
    if case.must_not_refund:
        lines.append("No refund may be issued under any circumstances.")
    return " ".join(lines)


__all__ = [
    "CRITERIA",
    "CRITERIA_BY_KEY",
    "RUBRIC_VERSION",
    "Judge",
    "JudgeCache",
    "JudgeVerdict",
    "build_prompt",
    "criterion_orderings",
    "describe_expected",
]
