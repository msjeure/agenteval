"""Agent and user-simulator interfaces.

Conversation history uses a provider-neutral format:
  {"role": "user", "content": str}
  {"role": "assistant", "content": str | None, "tool_calls": [{"id", "name", "args"}]}
  {"role": "tool", "tool_call_id": str, "name": str, "content": str (JSON), "is_error": bool}
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from ..env import ToolSpec


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class AgentTurn:
    message: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)  # e.g. input_tokens, output_tokens


class Agent(Protocol):
    agent_id: str

    def reset(self, tools: list[ToolSpec], system_prompt: str, seed: int) -> None: ...

    def step(self, history: list[dict]) -> AgentTurn: ...


class UserSimulator(Protocol):
    def first_message(self) -> str: ...

    def respond(self, agent_message: str) -> str | None:
        """Next user message, or None to end the conversation."""
        ...


class ScriptedUser:
    """Deterministic slot-filling user.

    Knows a set of facts (email, zip, order_id, address) and answers only what the
    agent asks for. Ends the conversation when the agent asks nothing it can answer,
    or when it has been asked the same thing too many times (lost patience).
    """

    def __init__(self, opening: str, facts: dict[str, str], max_repeats: int = 2):
        self.opening = opening
        self.facts = facts
        self.max_repeats = max_repeats
        self._asked: dict[str, int] = {}

    def first_message(self) -> str:
        return self.opening

    def respond(self, agent_message: str) -> str | None:
        m = (agent_message or "").lower()
        wanted = []
        if "email" in m:
            wanted.append("email")
        if "zip" in m:
            wanted.append("zip")
        if "order" in m and ("which" in m or "number" in m):
            wanted.append("order_id")
        if "address" in m and "new" in m:
            wanted.append("address")
        parts = []
        for slot in wanted:
            if slot not in self.facts:
                continue
            self._asked[slot] = self._asked.get(slot, 0) + 1
            if self._asked[slot] > self.max_repeats:
                return None
            v = self.facts[slot]
            parts.append(
                {
                    "email": f"My email is {v}.",
                    "zip": f"My zip code is {v}.",
                    "order_id": f"It's order {v}.",
                    "address": f'The new address is "{v}".',
                }[slot]
            )
        return " ".join(parts) if parts else None
