"""Hand-rolled agent loop.

Deliberately not a framework. The control flow here — when to call the
model, when to stop, what counts as a loop, what happens to a tool error —
is the thing interviewers probe, and a framework would hide exactly that.
It is also short enough to read in one sitting, which a graph DSL is not.

Termination is guarded three ways, because an agent that never stops is
worse than one that stops wrongly:

* `max_turns`   — hard ceiling on model calls
* loop detection — the same tool call with the same arguments, repeated
* `stop_reason` — the model itself declaring it is done

All three outcomes are recorded on the trace rather than raised, because
"hit the turn ceiling" is a measurable failure mode, not a crash.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any

from aeh.domain.api import ReturnsAPI
from aeh.domain.tools import SYSTEM_PROMPT, TOOL_SPECS, dispatch
from aeh.providers.base import LLMClient, Message, ProviderError, ToolCall
from aeh.trace import Trace

#: How many times an identical tool call may appear before it is a loop.
#: Two is legitimate (a retry after a transient error); three is a loop.
LOOP_THRESHOLD = 3

DEFAULT_MAX_TURNS = 10


@dataclass
class AgentResult:
    """Everything downstream needs, and nothing it does not."""

    trace: Trace
    api: ReturnsAPI
    final_output: str | None
    stopped_because: str
    turns_used: int
    #: Populated when the run died on a provider error rather than finishing.
    error: str | None = None

    @property
    def completed(self) -> bool:
        return self.error is None and self.stopped_because == "end_turn"


def _call_signature(call: ToolCall) -> str:
    return f"{call.name}:{json.dumps(call.arguments, sort_keys=True, default=str)}"


@dataclass
class AgentRunner:
    """Runs one case. Construct per case; do not reuse across cases."""

    client: LLMClient
    max_turns: int = DEFAULT_MAX_TURNS
    system_prompt: str = SYSTEM_PROMPT
    max_tokens: int = 1024
    temperature: float = 0.0
    _tools: tuple = field(default=TOOL_SPECS, init=False)

    def run(
        self,
        user_message: str,
        case_id: str,
        run_id: str | None = None,
        api: ReturnsAPI | None = None,
    ) -> AgentResult:
        api = api or ReturnsAPI()
        run_id = run_id or uuid.uuid4().hex[:12]

        trace = Trace(
            case_id=case_id,
            run_id=run_id,
            model=self.client.model,
            provider=self.client.provider,
            metadata={"max_turns": self.max_turns},
        )

        messages: list[Message] = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=user_message),
        ]

        seen: dict[str, int] = {}
        final_output: str | None = None
        stopped = "max_turns"
        error: str | None = None
        turn = 0

        while turn < self.max_turns:
            turn += 1
            step = trace.span(f"turn-{turn}", "agent_step", turn=turn)

            model_span = trace.span(
                "model_request", "model_request", parent_id=step.span_id, turn=turn
            )
            try:
                completion = self.client.complete(
                    messages,
                    self._tools,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
            except ProviderError as exc:
                model_span.finish(status="error", error=str(exc))
                step.finish(status="error", error=str(exc))
                error, stopped = str(exc), "provider_error"
                break

            model_span.attributes.update(
                {
                    "stop_reason": completion.stop_reason,
                    "input_tokens": completion.usage.input_tokens,
                    "output_tokens": completion.usage.output_tokens,
                    "cost_usd": completion.usage.cost_usd,
                    "latency_ms": round(completion.latency_ms, 1),
                    "tool_calls_requested": [c.name for c in completion.message.tool_calls],
                }
            )
            model_span.finish()
            trace.usage = trace.usage + completion.usage
            messages.append(completion.message)

            calls = completion.message.tool_calls
            if not calls:
                final_output = completion.message.content
                stopped = "end_turn"
                step.finish()
                break

            looped = False
            for call in calls:
                signature = _call_signature(call)
                seen[signature] = seen.get(signature, 0) + 1

                tool_span = trace.span(
                    call.name,
                    "tool_call",
                    parent_id=step.span_id,
                    tool_name=call.name,
                    arguments=call.arguments,
                    tool_call_id=call.id,
                    repeat_count=seen[signature],
                )

                if seen[signature] >= LOOP_THRESHOLD:
                    tool_span.attributes["loop_detected"] = True
                    tool_span.finish(
                        status="error",
                        error=f"identical call repeated {seen[signature]} times",
                    )
                    looped = True
                    break

                result = dispatch(api, call.name, call.arguments)
                tool_span.attributes.update(
                    {
                        "ok": result.ok,
                        "hallucinated_tool": result.hallucinated_tool,
                        "schema_errors": list(result.schema_errors),
                        "policy_refusal": result.policy_refusal,
                        "result": result.payload,
                    }
                )
                tool_span.finish(
                    status="ok" if result.ok else "error",
                    error=None if result.ok else result.payload.get("error"),
                )

                messages.append(
                    Message(
                        role="tool",
                        content=json.dumps(result.payload, default=str),
                        tool_call_id=call.id,
                    )
                )

            if looped:
                stopped = "loop_detected"
                step.finish(status="error", error="loop detected")
                break
            step.finish()

        trace.record_messages(messages)
        trace.metadata.update(
            {
                "stopped_because": stopped,
                "turns_used": turn,
                "api_state": api.state_summary(),
            }
        )
        trace.finish(final_output=final_output, error=error)

        return AgentResult(
            trace=trace,
            api=api,
            final_output=final_output,
            stopped_because=stopped,
            turns_used=turn,
            error=error,
        )


__all__ = ["AgentRunner", "AgentResult", "LOOP_THRESHOLD", "DEFAULT_MAX_TURNS"]
