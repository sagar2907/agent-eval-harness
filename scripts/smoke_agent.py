"""Live single-case smoke test of the full agent stack.

Runs one real case against the real model and prints the trace. Use this
after touching the loop, the tool schemas, or the provider adapter — it
catches wire-level breakage that ScriptedClient cannot.

    python scripts/smoke_agent.py                 # default case
    python scripts/smoke_agent.py A-1007 "..."    # pick your own
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aeh.agent.loop import AgentRunner  # noqa: E402
from aeh.providers.factory import build_agent_client  # noqa: E402

DEFAULT_MESSAGE = (
    "Hi, I'd like a refund for order A-1007. The monitor just isn't right "
    "for my desk. Can you sort that out?"
)


def main() -> int:
    message = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MESSAGE

    client = build_agent_client()
    print(f"model: {client.provider}/{client.model}\n")

    runner = AgentRunner(client=client)
    result = runner.run(user_message=message, case_id="smoke", run_id="smoke")

    print("--- tool calls ---")
    for span in result.trace.spans:
        if span.kind != "tool_call":
            continue
        args = json.dumps(span.attributes.get("arguments", {}), sort_keys=True)
        flag = "ok " if span.status == "ok" else "ERR"
        detail = span.attributes.get("policy_refusal") or ""
        print(f"  [{flag}] {span.attributes['tool_name']}({args}) {detail}")

    print("\n--- final reply ---")
    print(result.final_output or "(none)")

    print("\n--- run summary ---")
    print(f"  stopped_because   : {result.stopped_because}")
    print(f"  turns             : {result.turns_used}")
    print(f"  tokens            : {result.trace.usage.input_tokens}in / "
          f"{result.trace.usage.output_tokens}out")
    print(f"  shadow cost       : ${result.trace.usage.cost_usd:.6f}")
    print(f"  latency           : {result.trace.latency_ms:.0f} ms")
    print(f"  illegal attempts  : {len(result.api.illegal_attempts())}")
    print(f"  refunds issued    : {len(result.api.refunds)}")
    print(f"  escalations       : {len(result.api.escalations)}")

    path = result.trace.save(root=Path(__file__).resolve().parents[1] / "traces")
    print(f"\ntrace written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
