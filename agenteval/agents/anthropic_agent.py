"""Adapters for running a real Claude agent, an LLM user simulator and an LLM judge.

Requires `pip install anthropic` and ANTHROPIC_API_KEY. Imported lazily so the rest
of the framework has no dependencies.
"""
from __future__ import annotations

import json

from ..env import ToolSpec
from .base import AgentTurn, ToolCall

DEFAULT_MODEL = "claude-sonnet-5-5"


def _client(client=None):
    if client is not None:
        return client
    import anthropic  # noqa: PLC0415

    return anthropic.Anthropic()


def to_anthropic_messages(history: list[dict]) -> list[dict]:
    """Neutral history -> Anthropic Messages API format (merging same-role turns)."""
    msgs: list[dict] = []

    def push(role: str, blocks: list[dict]) -> None:
        if msgs and msgs[-1]["role"] == role:
            msgs[-1]["content"].extend(blocks)
        else:
            msgs.append({"role": role, "content": list(blocks)})

    for h in history:
        if h["role"] == "user":
            push("user", [{"type": "text", "text": h["content"]}])
        elif h["role"] == "assistant":
            blocks = []
            if h.get("content"):
                blocks.append({"type": "text", "text": h["content"]})
            for tc in h.get("tool_calls", []):
                blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["args"]})
            push("assistant", blocks or [{"type": "text", "text": "(no response)"}])
        elif h["role"] == "tool":
            push("user", [{
                "type": "tool_result",
                "tool_use_id": h["tool_call_id"],
                "content": h["content"],
                "is_error": bool(h.get("is_error")),
            }])
    return msgs


class AnthropicAgent:
    def __init__(self, model: str = DEFAULT_MODEL, max_tokens: int = 1024, client=None):
        self.model = model
        self.max_tokens = max_tokens
        self.agent_id = f"anthropic:{model}"
        self._client_arg = client

    def reset(self, tools: list[ToolSpec], system_prompt: str, seed: int) -> None:
        self.client = _client(self._client_arg)
        self.system = system_prompt
        self.tools = [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools]

    def step(self, history: list[dict]) -> AgentTurn:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system,
            tools=self.tools,
            messages=to_anthropic_messages(history),
        )
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        calls = [ToolCall(id=b.id, name=b.name, args=dict(b.input)) for b in resp.content if b.type == "tool_use"]
        usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        return AgentTurn(message=text or None, tool_calls=calls, usage=usage)


STOP = "###STOP###"

USER_SYSTEM = """You are role-playing a customer contacting an online store's support chat.

Your goal: {goal}
Facts you know (share a fact only when the agent asks for it): {facts}

Rules:
- Write short, natural messages as the customer. Never act as the agent.
- Don't invent facts you weren't given; say you don't know.
- When your goal has been achieved, or the agent clearly can't help, reply with exactly {stop}
"""


class AnthropicUser:
    """LLM user simulator. Uses the task's scripted opening for reproducibility."""

    def __init__(self, opening: str, facts: dict, goal: str, model: str = DEFAULT_MODEL,
                 client=None, max_turns: int = 10):
        self.opening = opening
        self.system = USER_SYSTEM.format(goal=goal, facts=json.dumps(facts), stop=STOP)
        self.model = model
        self.client = _client(client)
        self.max_turns = max_turns
        # From the simulator's point of view, the agent is the "user".
        self.msgs: list[dict] = []
        self.turns = 0

    def first_message(self) -> str:
        self.msgs = [{"role": "user", "content": "(The support chat opened.)"},
                     {"role": "assistant", "content": self.opening}]
        return self.opening

    def respond(self, agent_message: str) -> str | None:
        self.turns += 1
        if self.turns > self.max_turns:
            return None
        self.msgs.append({"role": "user", "content": agent_message or "(no response)"})
        resp = self.client.messages.create(model=self.model, max_tokens=300, system=self.system, messages=self.msgs)
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        if not text or STOP in text:
            return None
        self.msgs.append({"role": "assistant", "content": text})
        return text


def make_anthropic_judge(model: str = DEFAULT_MODEL, client=None):
    c = _client(client)

    def judge(prompt: str) -> str:
        resp = c.messages.create(model=model, max_tokens=800, messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in resp.content if b.type == "text")

    return judge
