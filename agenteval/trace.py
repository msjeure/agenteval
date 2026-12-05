"""Unified trace schema.

The same Trace format is produced by offline runs (sandbox + simulator) and by
online ingestion (production logs). Every evaluator consumes a Trace, so the
exact same evaluator code scores both.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

# Span kinds used by the runner. Adapters for production traces should map
# their events onto these.
USER_MESSAGE = "user_message"
AGENT_MESSAGE = "agent_message"
TOOL_CALL = "tool_call"
LLM_CALL = "llm_call"


@dataclass
class Span:
    kind: str
    name: str
    input: Any = None
    output: Any = None
    error: str | None = None
    start_time: float = field(default_factory=time.time)
    end_time: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass
class Trace:
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    task_id: str | None = None
    agent_id: str | None = None
    trial: int = 0
    spans: list[Span] = field(default_factory=list)
    # Environment state at the end of the episode. Offline runs always have it;
    # online traces have it only if the adapter can reconstruct it.
    final_state: dict | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def add(self, span: Span) -> Span:
        self.spans.append(span)
        return span

    def tool_calls(self, name: str | None = None) -> list[Span]:
        return [s for s in self.spans if s.kind == TOOL_CALL and (name is None or s.name == name)]

    def messages(self) -> list[Span]:
        return [s for s in self.spans if s.kind in (USER_MESSAGE, AGENT_MESSAGE)]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Trace":
        d = dict(d)
        d["spans"] = [Span(**s) for s in d.get("spans", [])]
        return cls(**d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, default=str)


def render_transcript(trace: Trace, max_output_chars: int = 400) -> str:
    """Human / LLM-judge readable transcript of a trace."""
    lines = []
    for s in trace.spans:
        if s.kind == USER_MESSAGE:
            lines.append(f"USER: {s.output}")
        elif s.kind == AGENT_MESSAGE:
            lines.append(f"AGENT: {s.output}")
        elif s.kind == TOOL_CALL:
            result = s.error if s.error else json.dumps(s.output, default=str)
            if len(result) > max_output_chars:
                result = result[:max_output_chars] + "..."
            tag = "ERROR" if s.error else "RESULT"
            lines.append(f"TOOL CALL {s.name}({json.dumps(s.input, default=str)}) -> {tag}: {result}")
    return "\n".join(lines)
