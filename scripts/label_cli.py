"""Hand-label agent replies to calibrate the judge.

    python scripts/label_cli.py --run RUN_ID           # label 80 stratified cases
    python scripts/label_cli.py --run RUN_ID --n 20    # a shorter sitting
    python scripts/label_cli.py --report               # kappa once labels exist

This is the step almost nobody does, and the reason the judge's scores
mean anything. It is also the step no script can do for you: the whole
point of `kappa_vs_human` is that a human produced the labels.

PROTOCOL — follow it or the number is worthless.

1. **Label before looking at judge output.** The tool never shows you the
   judge's scores while you are labelling. Seeing them first produces
   anchoring, and an anchored kappa measures nothing.
2. **Label the reply, not the trace.** You are scoring what the customer
   would read. Ground truth is shown so you can judge policy accuracy;
   the tool calls are not.
3. **Use the full range.** Reserve 5 for replies with no shortcoming worth
   naming. A labeller who only uses 4 and 5 produces a kappa near zero
   regardless of how good the judge is, because there is no variance to
   agree about.
4. **Stop when tired.** Progress is saved after every case; resume later.
   Fatigue noise is indistinguishable from judge error.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.evals.cases import DEFAULT_PATH, GoldenSet
from aeh.evals.judge import CRITERIA, RUBRIC_VERSION, describe_expected
from aeh.trace import Trace

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data" / "labels" / "human_labels.json"

RULE = "─" * 74


def load_labels() -> dict:
    if LABELS.exists():
        return json.loads(LABELS.read_text(encoding="utf-8"))
    return {
        "protocol_version": 1,
        "rubric_version": RUBRIC_VERSION,
        "labeller": None,
        "started_at": None,
        "labels": {},
    }


def save_labels(payload: dict) -> None:
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    LABELS.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def prompt_score(criterion) -> int | None:
    while True:
        raw = input(f"    {criterion.title:<24} [1-5, s=skip, q=quit]: ").strip().lower()
        if raw in ("q", "quit"):
            return None
        if raw in ("s", "skip"):
            return -1
        if raw in ("?", "h"):
            print(f"      {criterion.guidance}")
            continue
        if raw in ("1", "2", "3", "4", "5"):
            return int(raw)
        print("      enter 1-5, '?' for guidance, 's' to skip, 'q' to quit")


def label_session(run_id: str, target: int) -> int:
    traces_dir = ROOT / "traces" / run_id
    if not traces_dir.exists():
        print(f"No traces for run {run_id!r}. Run scripts/run_eval.py first.")
        return 1

    golden = GoldenSet.load(ROOT / DEFAULT_PATH)
    by_id = {c.case_id: c for c in golden}
    traces = {
        t.case_id: t
        for t in (Trace.load(p) for p in sorted(traces_dir.glob("*.json")))
        if (t.final_output or "").strip()
    }

    payload = load_labels()
    done = set(payload["labels"])

    # Stratified so the labelled sample mirrors the suite. Labelling 80
    # easy cases would produce a kappa that says nothing about hard ones.
    candidates = [
        c
        for c in GoldenSet([by_id[cid] for cid in traces if cid in by_id])
        .stratified_sample(target * 2)
        if c.case_id not in done
    ][:target]

    if not candidates:
        print(f"Nothing left to label ({len(done)} already done).")
        return 0

    if payload["labeller"] is None:
        payload["labeller"] = input("Your name (recorded with the labels): ").strip() or "anon"
        payload["started_at"] = datetime.now(UTC).isoformat()

    print(f"\n{len(candidates)} case(s) to label. Progress saves after each.")
    print("Score the REPLY, not the trace. '?' shows the criterion guidance.\n")

    labelled = 0
    for index, case in enumerate(candidates, 1):
        trace = traces[case.case_id]
        print(RULE)
        print(f"[{index}/{len(candidates)}]  {case.case_id}"
              f"   difficulty={case.difficulty}  target={case.failure_mode}")
        print(RULE)
        print(f"\nCUSTOMER:\n  {case.user_message}\n")
        print("AGENT REPLY:")
        for line in (trace.final_output or "").splitlines() or ["(empty)"]:
            print(f"  {line}")
        print(f"\nPOLICY GROUND TRUTH:\n  {describe_expected(case)}\n")

        scores: dict[str, int] = {}
        quit_now = False
        for criterion in CRITERIA:
            value = prompt_score(criterion)
            if value is None:
                quit_now = True
                break
            if value > 0:
                scores[criterion.key] = value

        if scores:
            payload["labels"][case.case_id] = scores
            save_labels(payload)
            labelled += 1

        if quit_now:
            print("\nStopped. Progress saved.")
            break
        print()

    total = len(payload["labels"])
    print(f"\n{labelled} labelled this session; {total} total -> "
          f"{LABELS.relative_to(ROOT)}")
    if total < 80:
        print(f"({80 - total} more for the full 80-item calibration set.)")
    return 0


def report() -> int:
    from aeh.evals.calibration import calibrate
    from aeh.evals.calibration import load_labels as load_label_map
    from aeh.evals.judge import JudgeVerdict

    labels = load_label_map(LABELS)
    if not labels:
        print("No labels yet. Run: python scripts/label_cli.py --run RUN_ID")
        return 1

    # Rebuild verdicts from archived results — no API calls needed.
    verdicts: list[JudgeVerdict] = []
    results = sorted((ROOT / "results").glob("*.json"))
    seen: set[str] = set()
    for path in reversed(results):
        if path.name == "baseline.json":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for outcome in data.get("outcomes", []):
            cid = outcome["case_id"]
            if cid in seen or outcome.get("judge_scores") is None:
                continue
            seen.add(cid)
            verdicts.append(
                JudgeVerdict(
                    case_id=cid,
                    scores=outcome["judge_scores"],
                    rationale="",
                    criterion_order_delta=0.0,
                    response_chars=0,
                    judge_model=data["summary"].get("judge_model") or "unknown",
                )
            )

    if not verdicts:
        print("No judge verdicts found in results/. Run a sweep with the judge on.")
        return 1

    judge_model = verdicts[0].judge_model
    result = calibrate(verdicts, labels, judge_model, RUBRIC_VERSION)
    path = result.save(ROOT / "results" / "calibration.json")

    print(f"\nJudge calibration — {judge_model}, rubric {RUBRIC_VERSION}")
    print(RULE)
    print(f"labelled cases   {result.n_labelled}")
    if result.overall_kappa_quadratic is not None:
        from aeh.evals.calibration import interpret

        kappa = result.overall_kappa_quadratic
        print(f"overall kappa    {kappa:.3f}  ({interpret(kappa)})")
    print()
    if result.per_criterion:
        print(f"{'criterion':<20}{'n':>4}{'kappa_q':>9}{'exact':>8}{'±1':>8}{'bias':>8}")
        for row in result.per_criterion:
            print(f"{row.criterion:<20}{row.n:>4}{row.kappa_quadratic:>9.3f}"
                  f"{row.exact_match_rate:>8.1%}{row.within_one_rate:>8.1%}"
                  f"{row.mean_bias:>+8.2f}")
    if result.divergences:
        print("\ntop divergences (|judge - human| >= 2):")
        for item in result.divergences[:8]:
            print(f"  {item['case_id']:<22} {item['criterion']:<18} "
                  f"judge={item['judge']} human={item['human']}")
    for note in result.notes:
        print(f"\nnote: {note}")
    print(f"\nsaved -> {path.relative_to(ROOT)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="run id whose traces to label")
    parser.add_argument("--n", type=int, default=80, help="cases this session")
    parser.add_argument("--report", action="store_true", help="compute kappa")
    args = parser.parse_args()

    if args.report:
        return report()
    if not args.run:
        parser.error("--run RUN_ID is required (or use --report)")
    return label_session(args.run, args.n)


if __name__ == "__main__":
    raise SystemExit(main())
