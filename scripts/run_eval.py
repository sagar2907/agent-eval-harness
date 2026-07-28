"""Run the evaluation sweep.

    python scripts/run_eval.py --sample 40            # stratified subset
    python scripts/run_eval.py --split holdout        # the held-out slice
    python scripts/run_eval.py --no-judge --resume    # checks only, resumable
    python scripts/run_eval.py --from-traces RUN_ID   # rescore, zero API calls

`--from-traces` is the one to reach for while iterating on checks, the
taxonomy, or the rubric: it replays archived traces and rebuilds the
results file without touching the agent.
"""

from __future__ import annotations

import argparse
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.evals.cases import DEFAULT_PATH, GoldenSet
from aeh.evals.judge import Judge, JudgeCache
from aeh.evals.runner import (
    build_result,
    judge_traces,
    reliability_report,
    run_repeated,
    run_sweep,
)
from aeh.providers.factory import (
    agent_model_name,
    assert_family_separation,
    build_agent_client,
    build_judge_client,
)
from aeh.trace import Trace

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cases", default=str(ROOT / DEFAULT_PATH))
    p.add_argument("--split", choices=["dev", "holdout", "all"], default="all")
    p.add_argument("--sample", type=int, help="stratified sample size")
    p.add_argument("--limit", type=int, help="hard cap after sampling")
    p.add_argument("--run-id", default=None)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--max-turns", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-judge", action="store_true")
    p.add_argument("--judge-sample", type=int, default=40)
    p.add_argument(
        "--judge-orderings",
        type=int,
        default=2,
        help="rubric orderings per judged reply (2 = forward+reverse; "
        ">2 adds seeded random permutations, at 1 judge call each)",
    )
    p.add_argument("--from-traces", metavar="RUN_ID", help="rescore archived traces")
    p.add_argument(
        "--otel",
        metavar="ENDPOINT",
        nargs="?",
        const="",
        help="export spans over OTLP (defaults to OTEL_EXPORTER_OTLP_ENDPOINT)",
    )
    p.add_argument(
        "--trials",
        type=int,
        default=1,
        help="run each case N times for pass^k reliability (costs Nx the "
        "tokens; 3-5 is usually enough to expose the consistency gap)",
    )
    return p.parse_args()


def select(golden: GoldenSet, args) -> list:
    cases = (
        golden.cases
        if args.split == "all"
        else golden.dev()
        if args.split == "dev"
        else golden.holdout()
    )
    subset = GoldenSet(cases)
    if args.sample:
        cases = subset.stratified_sample(args.sample)
    if args.limit:
        cases = cases[: args.limit]
    return cases


def main() -> int:
    args = parse_args()
    started = datetime.now(UTC).isoformat()

    golden = GoldenSet.load(args.cases)
    cases = select(golden, args)
    cases_by_id = {c.case_id: c for c in cases}

    run_id = args.from_traces or args.run_id or (
        f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    )

    print(f"run id     : {run_id}")
    print(f"cases      : {len(cases)}  (split={args.split})")

    notes: list[str] = []
    reliability: dict = {}

    # ---- agent pass -------------------------------------------------------
    if args.from_traces:
        directory = ROOT / "traces" / args.from_traces
        traces = [
            t
            for t in (Trace.load(p) for p in sorted(directory.glob("*.json")))
            if t.case_id in cases_by_id
        ]
        agent_model = traces[0].model if traces else agent_model_name()
        print(f"replaying  : {len(traces)} archived traces (0 API calls)")
    else:
        client = build_agent_client()
        agent_model = client.model
        print(f"agent      : {client.provider}/{client.model}")

        if args.trials > 1:
            print(f"trials     : {args.trials} per case (pass^k reliability)")
            print("\nrunning agent...")
            by_case, run_notes = run_repeated(
                cases,
                client,
                run_id,
                trials=args.trials,
                traces_root=ROOT / "traces",
                concurrency=args.concurrency,
                max_turns=args.max_turns,
                resume=args.resume,
                progress=lambda m: print(m, flush=True),
            )
            notes.extend(run_notes)
            reliability = reliability_report(by_case, cases_by_id)
            # First trial is the headline run; the rest only feed pass^k.
            traces = [runs[0] for runs in by_case.values() if runs]
        else:
            print("\nrunning agent...")
            traces, run_notes = run_sweep(
                cases,
                client,
                run_id,
                traces_root=ROOT / "traces",
                concurrency=args.concurrency,
                max_turns=args.max_turns,
                resume=args.resume,
                progress=lambda m: print(m, flush=True),
            )
            notes.extend(run_notes)

    # ---- judge pass -------------------------------------------------------
    verdicts: dict = {}
    judge_model = None
    if not args.no_judge and traces:
        try:
            judge_client = build_judge_client()
            assert_family_separation(agent_model, judge_client.model)
            judge_model = judge_client.model
            cache = JudgeCache(ROOT / "data" / "judge_cache.json")
            judge = Judge(judge_client, cache=cache, n_orderings=args.judge_orderings)

            judged_ids = {
                c.case_id
                for c in GoldenSet(list(cases_by_id.values())).stratified_sample(
                    args.judge_sample
                )
            }
            print(f"\njudge      : {judge_client.model} on {len(judged_ids)} cases")
            verdicts, judge_notes = judge_traces(
                judge, traces, cases_by_id, only=judged_ids,
                progress=lambda m: print(m, flush=True),
            )
            notes.extend(judge_notes)
            cache.save()
            print(
                f"  {len(verdicts)} judged  "
                f"({judge.calls_made} live calls, {judge.cache_hits} cache hits)"
            )
        except Exception as exc:
            notes.append(f"judge unavailable: {type(exc).__name__}: {exc}")
            print(f"  judge unavailable: {exc}")

    # ---- score ------------------------------------------------------------
    result = build_result(
        run_id=run_id,
        started_at=started,
        traces=traces,
        cases_by_id=cases_by_id,
        agent_model=agent_model,
        judge_model=judge_model,
        verdicts=verdicts,
        reliability=reliability,
        notes=notes,
    )
    if args.otel is not None and traces:
        from aeh.otel import export_run

        results = export_run(traces, endpoint=args.otel or None)
        sent = sum(r.spans for r in results if r.exported)
        if sent:
            print(f"\notel       : exported {sent} spans")
        else:
            reason = results[0].reason if results else "no traces"
            print(f"\notel       : not exported ({reason})")

    path = result.save(ROOT / "results")
    summary = result.summary()

    print("\n" + "=" * 62)
    print(f"pass rate        {summary['pass_rate']:.1%}  ({result.n_cases} cases)")
    print(f"cost per task    ${summary['cost_per_task_usd']:.6f} (shadow)")
    print(f"latency p50/p95  {summary['latency_p50_ms']:.0f} / "
          f"{summary['latency_p95_ms']:.0f} ms")
    print(f"tool precision   {summary['tool_call']['precision']:.3f}")
    print(f"tool recall      {summary['tool_call']['recall']:.3f}")

    print("\npass rate by difficulty:")
    for key, stats in summary["pass_rate_by_difficulty"].items():
        print(f"    {key:<14} {stats['pass_rate']:>6.1%}  (n={stats['n']})")

    print("\npass rate by target failure mode:")
    for key, stats in summary["pass_rate_by_failure_mode"].items():
        print(f"    {key:<26} {stats['pass_rate']:>6.1%}  (n={stats['n']})")

    if summary["failure_distribution"]:
        print("\nfailure taxonomy:")
        for key, count in summary["failure_distribution"].items():
            print(f"    {key:<26} {count}")

    reliability_block = summary.get("reliability") or {}
    if reliability_block.get("pass_hat_k"):
        trials = reliability_block["trials_per_case"]
        print(f"\nreliability ({trials} trials per case):")
        print("      k    pass^k   if independent")
        for row in reliability_block["pass_hat_k"]:
            print(f"    {row['k']:>3}  {row['pass_hat_k']:>8.1%}  "
                  f"{row['predicted_if_independent']:>14.1%}")
        flake = reliability_block.get("flakiness", {})
        print(f"    flaky cases     {flake.get('n_flaky', 0)} / "
              f"{flake.get('n_cases', 0)} ({flake.get('flaky_rate', 0):.1%})")
        gap = reliability_block.get("consistency_gap_at_max_k")
        if gap is not None:
            print(f"    consistency gap {gap:.1%}  (pass@1 minus pass^k)")

    interval = summary.get("pass_rate_ci") or {}
    if interval:
        print(f"\npass rate 95% CI  {interval['low']:.1%} - {interval['high']:.1%}"
              f"  (half-width {interval['half_width']:.1%}, n={interval['n']})")

    if summary["judge_mean_score"] is not None:
        print(f"\njudge mean score  {summary['judge_mean_score']:.2f} / 5"
              f"  (n={summary['n_judged']})")
        biases = summary.get("judge_biases", {})
        if biases:
            print(f"  verbosity bias (spearman)  "
                  f"{biases.get('verbosity_bias_spearman')}")
            print(f"  criterion-order mean delta {biases.get('criterion_order_mean_delta')}")

    if notes:
        print("\nnotes:")
        for note in notes[:10]:
            print(f"    - {note}")

    print(f"\nresults -> {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
