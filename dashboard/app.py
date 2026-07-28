"""Evaluation dashboard.

    streamlit run dashboard/app.py

Reads results/*.json only — no API calls, no agent runs. Every chart is
regenerable from archived results, which means the dashboard works offline
and on a fork with no secrets.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RESULTS = ROOT / "results"

st.set_page_config(page_title="Agent Eval Harness", page_icon="📊", layout="wide")

PALETTE = {
    "pass": "#2E7D32",
    "fail": "#C62828",
    "accent": "#1565C0",
    "muted": "#90A4AE",
}


@st.cache_data(show_spinner=False)
def load_runs() -> list[dict]:
    runs = []
    for path in sorted(RESULTS.glob("*.json")):
        if path.name == "baseline.json":
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if "summary" not in payload:
            continue
        runs.append({"path": path, **payload})
    runs.sort(key=lambda r: r["summary"].get("started_at", ""))
    return runs


runs = load_runs()

st.title("Agent Eval Harness")
st.caption(
    "Evaluation system for a 7-tool LLM returns agent — deterministic checks, "
    "a calibrated judge, trace-level failure localisation, and a CI regression gate."
)

if not runs:
    st.warning(
        "No results yet. Run `python scripts/run_eval.py --sample 20` to produce one."
    )
    st.stop()

# --------------------------------------------------------------------------
# Run picker
# --------------------------------------------------------------------------

labels = [
    f"{r['summary']['run_id']}  ({r['summary']['n_cases']} cases, "
    f"{r['summary']['pass_rate']:.0%})"
    for r in runs
]
index = st.sidebar.selectbox(
    "Run", range(len(runs)), index=len(runs) - 1, format_func=lambda i: labels[i]
)
run = runs[index]
summary = run["summary"]
outcomes = pd.DataFrame(run["outcomes"])

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Agent** `{summary['agent_model']}`")
st.sidebar.markdown(f"**Judge** `{summary.get('judge_model') or '—'}`")
st.sidebar.markdown(f"**Started** {summary['started_at'][:19].replace('T', ' ')}")
if summary.get("notes"):
    with st.sidebar.expander(f"Notes ({len(summary['notes'])})"):
        for note in summary["notes"]:
            st.caption(note)

# --------------------------------------------------------------------------
# Headline metrics
# --------------------------------------------------------------------------

previous = runs[index - 1]["summary"] if index > 0 else None


def delta_for(key: str, as_pct: bool = True) -> str | None:
    if not previous or key not in previous:
        return None
    change = summary[key] - previous[key]
    return f"{change:+.1%}" if as_pct else f"{change:+.6f}"


c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Pass rate", f"{summary['pass_rate']:.1%}", delta_for("pass_rate"))
c2.metric(
    "Cost / task",
    f"${summary['cost_per_task_usd']:.5f}",
    delta_for("cost_per_task_usd", as_pct=False),
    delta_color="inverse",
)
c3.metric("p50 latency", f"{summary['latency_p50_ms']:.0f} ms")
c4.metric("p95 latency", f"{summary['latency_p95_ms']:.0f} ms")
c5.metric("Tool recall", f"{summary['tool_call']['recall']:.3f}")

st.caption(
    "Cost is *shadow cost*: the free tier bills nothing, so each adapter "
    "carries a price table and reports what the run would have cost at list "
    "price. Ratios are meaningful; absolute values are indicative."
)

tab_over, tab_fail, tab_strata, tab_judge, tab_cases = st.tabs(
    ["Trend", "Failure taxonomy", "Strata", "Judge", "Cases"]
)

# --------------------------------------------------------------------------
# Trend
# --------------------------------------------------------------------------

with tab_over:
    if len(runs) > 1:
        history = pd.DataFrame(
            [
                {
                    "run": r["summary"]["run_id"],
                    "started": r["summary"]["started_at"][:19],
                    "pass_rate": r["summary"]["pass_rate"],
                    "cost_per_task": r["summary"]["cost_per_task_usd"],
                    "p95_ms": r["summary"]["latency_p95_ms"],
                    "cases": r["summary"]["n_cases"],
                }
                for r in runs
            ]
        )

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=history["started"],
                y=history["pass_rate"],
                mode="lines+markers",
                name="Pass rate",
                line=dict(color=PALETTE["pass"], width=3),
                hovertemplate="%{x}<br>pass %{y:.1%}<extra></extra>",
            )
        )
        fig.update_layout(
            title="Pass rate over time",
            yaxis=dict(tickformat=".0%", range=[0, 1]),
            height=340,
            margin=dict(t=48, b=8, l=8, r=8),
        )
        st.plotly_chart(fig, use_container_width=True)

        left, right = st.columns(2)
        with left:
            st.plotly_chart(
                px.line(
                    history,
                    x="started",
                    y="cost_per_task",
                    markers=True,
                    title="Shadow cost per task",
                ).update_layout(height=300, margin=dict(t=48, b=8)),
                use_container_width=True,
            )
        with right:
            st.plotly_chart(
                px.line(
                    history,
                    x="started",
                    y="p95_ms",
                    markers=True,
                    title="p95 latency (ms)",
                ).update_layout(height=300, margin=dict(t=48, b=8)),
                use_container_width=True,
            )
        st.dataframe(history, use_container_width=True, hide_index=True)
    else:
        st.info("Only one run recorded — the trend appears once there are two.")

# --------------------------------------------------------------------------
# Failure taxonomy
# --------------------------------------------------------------------------

with tab_fail:
    from aeh.taxonomy.classify import DESCRIPTIONS, Failure

    distribution = summary.get("failure_distribution", {})
    if not distribution:
        st.success("No failures in this run.")
    else:
        frame = pd.DataFrame(
            [{"category": k, "count": v} for k, v in distribution.items()]
        ).sort_values("count", ascending=True)

        st.plotly_chart(
            px.bar(
                frame,
                x="count",
                y="category",
                orientation="h",
                title="Failures by category",
                color_discrete_sequence=[PALETTE["fail"]],
            ).update_layout(height=380, margin=dict(t=48, b=8)),
            use_container_width=True,
        )

        st.markdown("#### What each category means")
        for key, count in distribution.items():
            try:
                description = DESCRIPTIONS[Failure(key)]
            except ValueError:
                description = "—"
            with st.expander(f"`{key}` — {count} case(s)"):
                st.write(description)
                hits = outcomes[outcomes["classification"] == key]
                for _, row in hits.head(8).iterrows():
                    st.markdown(
                        f"- **{row['case_id']}** — {row['classification_detail']}"
                    )

# --------------------------------------------------------------------------
# Strata
# --------------------------------------------------------------------------

with tab_strata:
    st.caption(
        "An aggregate pass rate hides where an agent is weak. These are the "
        "cuts that matter: difficulty, the failure mode each case was built "
        "to provoke, how the case was authored, and dev vs holdout."
    )
    for title, key in [
        ("By difficulty", "pass_rate_by_difficulty"),
        ("By target failure mode", "pass_rate_by_failure_mode"),
        ("By provenance", "pass_rate_by_provenance"),
        ("By split", "pass_rate_by_split"),
    ]:
        data = summary.get(key, {})
        if not data:
            continue
        frame = pd.DataFrame(
            [{"stratum": k, "pass_rate": v["pass_rate"], "n": v["n"]}
             for k, v in data.items()]
        )
        st.plotly_chart(
            px.bar(
                frame,
                x="stratum",
                y="pass_rate",
                text="n",
                title=f"{title} (bar labels = case count)",
                color="pass_rate",
                color_continuous_scale=["#C62828", "#F9A825", "#2E7D32"],
                range_color=[0, 1],
            )
            .update_layout(
                height=320, yaxis=dict(tickformat=".0%", range=[0, 1]),
                margin=dict(t=48, b=8), coloraxis_showscale=False,
            )
            .update_traces(textposition="outside"),
            use_container_width=True,
        )

    if "holdout" in summary.get("pass_rate_by_split", {}) and "dev" in summary.get(
        "pass_rate_by_split", {}
    ):
        dev = summary["pass_rate_by_split"]["dev"]["pass_rate"]
        holdout = summary["pass_rate_by_split"]["holdout"]["pass_rate"]
        gap = dev - holdout
        if abs(gap) > 0.10:
            st.warning(
                f"Dev/holdout gap is {gap:+.1%}. A large positive gap suggests "
                "tuning has leaked into the dev split."
            )
        else:
            st.success(f"Dev/holdout gap {gap:+.1%} — no sign of overfitting.")

# --------------------------------------------------------------------------
# Judge
# --------------------------------------------------------------------------

with tab_judge:
    judged = outcomes[outcomes["judge_mean"].notna()] if "judge_mean" in outcomes else pd.DataFrame()
    if judged.empty:
        st.info("No judge scores in this run (`--no-judge`, or quota exhausted).")
    else:
        st.metric(
            "Mean judge score",
            f"{summary['judge_mean_score']:.2f} / 5",
            help=f"Across {summary['n_judged']} judged cases",
        )
        biases = summary.get("judge_biases", {})
        if biases:
            st.markdown("#### Measured judge biases")
            b1, b2, b3 = st.columns(3)
            b1.metric(
                "Verbosity bias (spearman)",
                f"{biases.get('verbosity_bias_spearman', 0):.3f}",
                help="Spearman correlation between reply length and mean score. "
                     "Reported, never silently corrected.",
            )
            b2.metric(
                "Criterion-order Δ",
                f"{biases.get('criterion_order_mean_delta', 0):.3f}",
                help="Mean score shift when the rubric order is reversed. "
                     "Single-response rubric scoring has no A/B order to swap, "
                     "so criterion order is the analogous confound.",
            )
            b3.metric(
                "Order disagreement",
                f"{biases.get('criterion_order_disagreement_rate', 0):.1%}",
                help="Share of cases where the two rubric orderings disagreed at all.",
            )

        st.plotly_chart(
            px.scatter(
                judged,
                x="judge_mean",
                y="passed",
                color="classification",
                hover_data=["case_id", "difficulty"],
                title="Judge score vs deterministic pass/fail",
            ).update_layout(height=340, margin=dict(t=48, b=8)),
            use_container_width=True,
        )
        st.caption(
            "Cases in the top-left (high judge score, deterministic fail) are the "
            "interesting ones: a well-written reply that did the wrong thing. "
            "That is exactly the gap a judge alone would miss."
        )

# --------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------

with tab_cases:
    only_failures = st.checkbox("Failures only", value=True)
    frame = outcomes[~outcomes["passed"]] if only_failures else outcomes
    columns = [
        "case_id", "passed", "difficulty", "failure_mode_target", "provenance",
        "split", "expected_action", "classification", "turns", "latency_ms",
        "cost_usd", "judge_mean", "failed_checks",
    ]
    st.dataframe(
        frame[[c for c in columns if c in frame.columns]],
        use_container_width=True,
        hide_index=True,
        height=460,
    )
    st.download_button(
        "Download this run as CSV",
        outcomes.to_csv(index=False).encode("utf-8"),
        file_name=f"{summary['run_id']}.csv",
        mime="text/csv",
    )
