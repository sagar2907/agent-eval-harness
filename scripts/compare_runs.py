"""Regression gate: compare a run against the committed baseline.

    python scripts/compare_runs.py results/run-x.json --baseline results/baseline.json
    python scripts/compare_runs.py results/run-x.json --markdown pr_comment.md

Exit code 1 means the gate failed and the pull request should be blocked.

WHY THE GATE IS STATISTICAL, NOT A FIXED DELTA

This gate originally fired when pass rate dropped more than 2 percentage
points. That was wrong, and the project's own power analysis says so: on
a 40-case stratified sample the minimum detectable effect is about **24
percentage points**. Detecting a genuine 2pp regression at 80% power would
need roughly **5,900 cases**. The old threshold was more than ten times
below the noise floor, so it fired on sampling variation as readily as on
a real regression — and a gate that cries wolf gets disabled.

What replaces it:

1. **McNemar's exact test** on the cases present in both runs. Before and
   after run the same golden set, so the comparison is paired. Only the
   discordant cases — passed then failed, or the reverse — carry
   information, and the test asks whether that split is more lopsided than
   chance. This also catches churn that a delta cannot see: six cases
   breaking and six fixing leaves pass rate unchanged while telling you
   something important happened.

2. **A material-effect floor.** Statistical significance is not
   importance. With a large sample a 1pp drop can be significant and
   irrelevant, so the drop must also exceed `MATERIAL_DROP`.

3. **Cost is still gated on a raw ratio**, because cost per task is
   measured, not sampled — the same cases cost roughly the same every
   run, so its variance is tiny and a ratio test is appropriate.

The comment always prints the minimum detectable effect, so a reader can
see what the gate is and is not capable of noticing at this sample size.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.evals.stats import (
    bootstrap_proportion_ci,
    mcnemar_exact,
    power_analysis,
)

ROOT = Path(__file__).resolve().parents[1]

#: Significance level for the paired test.
ALPHA = 0.05
#: A drop must be at least this large to matter, even if significant.
MATERIAL_DROP = 0.05
#: Cost is measured rather than sampled, so a ratio test is fine here.
COST_RISE_LIMIT = 0.15


def load_full(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def summary_of(payload: dict[str, Any]) -> dict[str, Any]:
    return payload["summary"] if "summary" in payload else payload


def outcomes_of(payload: dict[str, Any]) -> dict[str, bool]:
    """case_id -> passed. Empty for a summary-only baseline."""
    return {o["case_id"]: bool(o["passed"]) for o in payload.get("outcomes", [])}


def _pct(value: float) -> str:
    return f"{value:.1%}"


def compare(
    current: dict[str, Any], baseline: dict[str, Any] | None
) -> dict[str, Any]:
    current_summary = summary_of(current)
    if baseline is None:
        return {
            "gate_passed": True,
            "reasons": [],
            "warnings": ["No baseline found — recording this run as the baseline."],
            "first_run": True,
            "current": current_summary,
        }

    baseline_summary = summary_of(baseline)
    reasons: list[str] = []
    warnings: list[str] = []

    # --- confidence intervals ---------------------------------------------
    current_outcomes = outcomes_of(current)
    baseline_outcomes = outcomes_of(baseline)

    current_ci = (
        bootstrap_proportion_ci(list(current_outcomes.values()))
        if current_outcomes
        else None
    )
    baseline_ci = (
        bootstrap_proportion_ci(list(baseline_outcomes.values()))
        if baseline_outcomes
        else None
    )

    # --- paired test on the shared cases -----------------------------------
    shared = sorted(set(current_outcomes) & set(baseline_outcomes))
    paired = None
    if len(shared) >= 5:
        paired = mcnemar_exact(
            [baseline_outcomes[c] for c in shared],
            [current_outcomes[c] for c in shared],
            alpha=ALPHA,
        )

    pass_delta = current_summary["pass_rate"] - baseline_summary["pass_rate"]
    analysis = power_analysis(
        n=current_summary.get("n_cases", 0) or 1,
        baseline_rate=baseline_summary["pass_rate"],
    )

    if paired is not None:
        if (
            paired.direction == "regression"
            and paired.significant
            and abs(pass_delta) >= MATERIAL_DROP
        ):
            reasons.append(
                f"significant paired regression: {paired.broke} case(s) broke and "
                f"{paired.fixed} were fixed across {paired.n_pairs} shared cases "
                f"(McNemar p={paired.p_value:.4f}); pass rate "
                f"{_pct(baseline_summary['pass_rate'])} → "
                f"{_pct(current_summary['pass_rate'])}"
            )
        elif paired.direction == "regression" and paired.significant:
            warnings.append(
                f"statistically significant but small regression "
                f"({paired.broke} broke, p={paired.p_value:.4f}, "
                f"Δ={_pct(pass_delta)} < {_pct(MATERIAL_DROP)} material floor)"
            )
        elif paired.broke and not paired.significant:
            warnings.append(
                f"{paired.broke} case(s) broke and {paired.fixed} were fixed, but "
                f"the split is within chance (p={paired.p_value:.4f}) — "
                f"not blocking"
            )
        if paired.broke and paired.fixed and abs(pass_delta) < 0.01:
            warnings.append(
                f"churn hidden by a flat pass rate: {paired.broke} broke and "
                f"{paired.fixed} fixed with almost no net change"
            )
    elif pass_delta < -MATERIAL_DROP:
        # No per-case data to pair on — fall back to the blunt instrument
        # and say so, rather than pretending the comparison is rigorous.
        reasons.append(
            f"pass rate fell {_pct(abs(pass_delta))} with no per-case data to "
            f"pair on (unpaired comparison, weaker evidence)"
        )

    # --- cost --------------------------------------------------------------
    base_cost = baseline_summary.get("cost_per_task_usd", 0.0)
    cost_ratio = (
        (current_summary["cost_per_task_usd"] - base_cost) / base_cost
        if base_cost
        else 0.0
    )
    if cost_ratio > COST_RISE_LIMIT:
        reasons.append(
            f"cost per task rose {cost_ratio:.1%} "
            f"(${base_cost:.6f} → ${current_summary['cost_per_task_usd']:.6f}), "
            f"limit {COST_RISE_LIMIT:.0%}"
        )

    # --- diagnostics -------------------------------------------------------
    base_modes = set(baseline_summary.get("failure_distribution", {}))
    new_modes = sorted(set(current_summary.get("failure_distribution", {})) - base_modes)
    if new_modes:
        warnings.append(f"new failure categories: {', '.join(new_modes)}")

    for stratum in ("pass_rate_by_difficulty", "pass_rate_by_failure_mode"):
        for key, stats in current_summary.get(stratum, {}).items():
            prior = baseline_summary.get(stratum, {}).get(key)
            if not prior or stats["n"] < 5:
                continue
            drop = prior["pass_rate"] - stats["pass_rate"]
            if drop > 0.25:
                warnings.append(
                    f"{key}: {_pct(prior['pass_rate'])} → {_pct(stats['pass_rate'])} "
                    f"(n={stats['n']})"
                )

    return {
        "gate_passed": not reasons,
        "reasons": reasons,
        "warnings": warnings,
        "first_run": False,
        "pass_rate_delta": round(pass_delta, 4),
        "cost_delta_ratio": round(cost_ratio, 4),
        "new_failure_modes": new_modes,
        "paired": paired.to_dict() if paired else None,
        "current_ci": current_ci.to_dict() if current_ci else None,
        "baseline_ci": baseline_ci.to_dict() if baseline_ci else None,
        "power": analysis.to_dict(),
        "n_shared_cases": len(shared),
        "current": current_summary,
        "baseline": baseline_summary,
    }


def to_markdown(verdict: dict[str, Any]) -> str:
    current = verdict["current"]
    status = (
        "✅ **Quality gate passed**"
        if verdict["gate_passed"]
        else "❌ **Quality gate failed**"
    )
    lines = [f"## Agent eval — {status}", ""]

    if verdict.get("first_run"):
        lines += [
            "_No baseline to compare against; this run becomes the baseline._",
            "",
            f"- Pass rate: **{_pct(current['pass_rate'])}** ({current['n_cases']} cases)",
            f"- Cost per task: `${current['cost_per_task_usd']:.6f}`",
            f"- Latency p50 / p95: `{current['latency_p50_ms']:.0f}` / "
            f"`{current['latency_p95_ms']:.0f}` ms",
        ]
        return "\n".join(lines)

    baseline = verdict["baseline"]
    current_ci = verdict.get("current_ci")
    baseline_ci = verdict.get("baseline_ci")

    def ci_cell(ci: dict | None, point: float) -> str:
        if not ci:
            return _pct(point)
        return f"{_pct(point)}<br><sub>95% CI {_pct(ci['low'])}–{_pct(ci['high'])}</sub>"

    lines += [
        "| Metric | Baseline | This run | Δ |",
        "|---|---:|---:|---:|",
        f"| Pass rate | {ci_cell(baseline_ci, baseline['pass_rate'])} | "
        f"{ci_cell(current_ci, current['pass_rate'])} | "
        f"{verdict['pass_rate_delta']:+.1%} |",
        f"| Cost / task | `${baseline['cost_per_task_usd']:.6f}` | "
        f"`${current['cost_per_task_usd']:.6f}` | {verdict['cost_delta_ratio']:+.1%} |",
        f"| Latency p95 | {baseline['latency_p95_ms']:.0f} ms | "
        f"{current['latency_p95_ms']:.0f} ms | |",
        f"| Cases | {baseline['n_cases']} | {current['n_cases']} | |",
        "",
    ]

    paired = verdict.get("paired")
    if paired:
        lines += [
            "### Paired comparison (McNemar exact)",
            "",
            f"- **{paired['broke']}** case(s) broke, **{paired['fixed']}** fixed, "
            f"{paired['unchanged']} unchanged across {paired['n_pairs']} shared cases",
            f"- p = `{paired['p_value']:.4f}` "
            f"({'significant' if paired['significant'] else 'not significant'} "
            f"at α={paired['alpha']})",
            "",
        ]

    if verdict["reasons"]:
        lines += ["### Blocking", ""] + [f"- {r}" for r in verdict["reasons"]] + [""]

    if verdict["warnings"]:
        lines += (
            ["### Warnings (not blocking)", ""]
            + [f"- {w}" for w in verdict["warnings"]]
            + [""]
        )

    power = verdict.get("power")
    if power:
        lines += [
            "<details><summary>What this sample can detect</summary>",
            "",
            f"At n={power['n']} the minimum detectable effect is "
            f"**{power['minimum_detectable_effect']:.1%}** "
            f"(α={power['alpha']}, power={power['power']}). Regressions smaller "
            f"than that are indistinguishable from sampling noise here — which "
            f"is why this gate tests for a *significant paired change* rather "
            f"than a fixed percentage-point delta.",
            "",
            "</details>",
            "",
        ]

    distribution = current.get("failure_distribution", {})
    if distribution:
        lines += [
            "<details><summary>Failure taxonomy</summary>",
            "",
            "| Category | Count |",
            "|---|---:|",
        ]
        for key, count in distribution.items():
            was = baseline.get("failure_distribution", {}).get(key, 0)
            mark = " 🆕" if was == 0 else ""
            lines.append(f"| `{key}`{mark} | {count} |")
        lines += ["", "</details>"]

    if current.get("judge_mean_score") is not None:
        lines += [
            "",
            f"_Judge mean {current['judge_mean_score']:.2f}/5 over "
            f"{current['n_judged']} cases (reported, not gated)._",
        ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("current")
    parser.add_argument("--baseline", default=str(ROOT / "results" / "baseline.json"))
    parser.add_argument("--markdown", help="write the PR comment here")
    parser.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args()

    current = load_full(args.current)
    baseline_path = Path(args.baseline)
    baseline = load_full(baseline_path) if baseline_path.exists() else None

    verdict = compare(current, baseline)
    report = to_markdown(verdict)
    print(report)

    if args.markdown:
        Path(args.markdown).write_text(report, encoding="utf-8")

    if args.update_baseline and verdict["gate_passed"]:
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        # Keep per-case outcomes: without them the next run cannot pair.
        baseline_path.write_text(json.dumps(current, indent=2), encoding="utf-8")
        print(f"\nbaseline updated -> {baseline_path}")

    return 0 if verdict["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
