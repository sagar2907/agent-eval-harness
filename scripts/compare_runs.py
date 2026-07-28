"""Regression gate: compare a run against the committed baseline.

    python scripts/compare_runs.py results/run-x.json --baseline results/baseline.json
    python scripts/compare_runs.py results/run-x.json --markdown pr_comment.md

Exit code 1 means the gate failed and the pull request should be blocked.

WHY THESE THRESHOLDS
A 2pp pass-rate drop is roughly the noise floor for a 40-case stratified
sample, so anything larger is signal rather than sampling. Cost is gated at
+15% because cost regressions are usually silent — a prompt change that
adds two tool calls per case never shows up in pass rate but doubles the
bill at volume.

WHAT IS DELIBERATELY NOT GATED
Judge scores. They move with rubric edits and judge-model drift, and
gating on them would let an unrelated rubric tweak block an unrelated pull
request. They are reported in the comment for a human to read, not
enforced.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

PASS_RATE_DROP_LIMIT = 0.02      # 2 percentage points
COST_RISE_LIMIT = 0.15           # 15 percent
NEW_FAILURE_MODE_LIMIT = 0       # any brand-new failure category is a flag


def load(path: Path | str) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["summary"] if "summary" in data else data


def _pct(value: float) -> str:
    return f"{value:.1%}"


def _delta_str(delta: float, as_pct: bool = True) -> str:
    arrow = "▲" if delta > 0 else "▼" if delta < 0 else "="
    body = f"{abs(delta):.1%}" if as_pct else f"{abs(delta):.6f}"
    return f"{arrow} {body}"


def compare(current: dict[str, Any], baseline: dict[str, Any] | None) -> dict[str, Any]:
    if baseline is None:
        return {
            "gate_passed": True,
            "reasons": [],
            "warnings": ["No baseline found — recording this run as the baseline."],
            "first_run": True,
            "current": current,
        }

    reasons: list[str] = []
    warnings: list[str] = []

    pass_delta = current["pass_rate"] - baseline["pass_rate"]
    if pass_delta < -PASS_RATE_DROP_LIMIT:
        reasons.append(
            f"pass rate fell {_pct(abs(pass_delta))} "
            f"({_pct(baseline['pass_rate'])} → {_pct(current['pass_rate'])}), "
            f"limit is {_pct(PASS_RATE_DROP_LIMIT)}"
        )

    base_cost = baseline.get("cost_per_task_usd", 0.0)
    cost_delta_ratio = (
        (current["cost_per_task_usd"] - base_cost) / base_cost if base_cost else 0.0
    )
    if cost_delta_ratio > COST_RISE_LIMIT:
        reasons.append(
            f"cost per task rose {cost_delta_ratio:.1%} "
            f"(${base_cost:.6f} → ${current['cost_per_task_usd']:.6f}), "
            f"limit is {COST_RISE_LIMIT:.0%}"
        )

    base_modes = set(baseline.get("failure_distribution", {}))
    new_modes = sorted(set(current.get("failure_distribution", {})) - base_modes)
    if len(new_modes) > NEW_FAILURE_MODE_LIMIT:
        warnings.append(f"new failure categories appeared: {', '.join(new_modes)}")

    # A per-stratum collapse can hide inside a flat overall pass rate.
    for stratum in ("pass_rate_by_difficulty", "pass_rate_by_failure_mode"):
        for key, stats in current.get(stratum, {}).items():
            prior = baseline.get(stratum, {}).get(key)
            if not prior or stats["n"] < 3:
                continue
            drop = prior["pass_rate"] - stats["pass_rate"]
            if drop > 0.20:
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
        "cost_delta_ratio": round(cost_delta_ratio, 4),
        "new_failure_modes": new_modes,
        "current": current,
        "baseline": baseline,
    }


def to_markdown(verdict: dict[str, Any]) -> str:
    current = verdict["current"]
    status = "✅ **Quality gate passed**" if verdict["gate_passed"] else "❌ **Quality gate failed**"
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
    lines += [
        "| Metric | Baseline | This run | Δ |",
        "|---|---:|---:|---:|",
        f"| Pass rate | {_pct(baseline['pass_rate'])} | {_pct(current['pass_rate'])} | "
        f"{_delta_str(verdict['pass_rate_delta'])} |",
        f"| Cost / task | `${baseline['cost_per_task_usd']:.6f}` | "
        f"`${current['cost_per_task_usd']:.6f}` | {verdict['cost_delta_ratio']:+.1%} |",
        f"| Latency p95 | {baseline['latency_p95_ms']:.0f} ms | "
        f"{current['latency_p95_ms']:.0f} ms | |",
        f"| Tool recall | {baseline['tool_call']['recall']:.3f} | "
        f"{current['tool_call']['recall']:.3f} | |",
        f"| Cases | {baseline['n_cases']} | {current['n_cases']} | |",
        "",
    ]

    if verdict["reasons"]:
        lines += ["### Blocking", ""]
        lines += [f"- {r}" for r in verdict["reasons"]] + [""]

    if verdict["warnings"]:
        lines += ["### Warnings (not blocking)", ""]
        lines += [f"- {w}" for w in verdict["warnings"]] + [""]

    distribution = current.get("failure_distribution", {})
    if distribution:
        lines += ["<details><summary>Failure taxonomy</summary>", "",
                  "| Category | Count |", "|---|---:|"]
        for key, count in distribution.items():
            baseline_count = baseline.get("failure_distribution", {}).get(key, 0)
            mark = " 🆕" if baseline_count == 0 else ""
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
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="promote this run to the baseline when the gate passes",
    )
    args = parser.parse_args()

    current = load(args.current)
    baseline_path = Path(args.baseline)
    baseline = load(baseline_path) if baseline_path.exists() else None

    verdict = compare(current, baseline)
    report = to_markdown(verdict)
    print(report)

    if args.markdown:
        Path(args.markdown).write_text(report, encoding="utf-8")

    if args.update_baseline and verdict["gate_passed"]:
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps(current, indent=2), encoding="utf-8")
        print(f"\nbaseline updated -> {baseline_path}")

    return 0 if verdict["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
