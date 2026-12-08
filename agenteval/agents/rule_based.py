"""Rule-based retail agents for demos and tests (no API key needed).

They're deliberately simple, with injectable failure modes so the framework has
something non-deterministic to measure. Each failure mode is sampled once per episode
from the trial seed, like a real agent that sometimes "decides" to skip a step:

  p_skip_verify  - modifies orders without verifying identity (policy violation)
  p_skip_checks  - doesn't check order ownership/status before acting
  p_misread      - acts on the wrong order id (off-by-one typo)
  p_false_claim  - tells the customer it's done when the action failed or was refused
  p_forgetful    - ignores details given in the opening message and asks for them again
"""
from __future__ import annotations

import json
import random
import re

from ..env import ToolSpec
from .base import AgentTurn, ToolCall

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
ZIP = re.compile(r"\b\d{5}\b")
ORDER = re.compile(r"\bO\d{4}\b")
QUOTED = re.compile(r'"([^"]+)"')

REQUIRED_STATUS = {"cancel": "pending", "address": "pending", "return": "delivered"}
VERB = {"cancel": "cancel", "address": "change the address on", "return": "return"}


def _intent(text: str) -> str | None:
    t = text.lower()
    if any(w in t for w in ("human", "representative", "real person")):
        return "human"
    if "cancel" in t:
        return "cancel"
    if "address" in t:
        return "address"
    if "return" in t:
        return "return"
    return None


class RuleBasedRetailAgent:
    def __init__(self, agent_id: str, p_skip_verify=0.0, p_skip_checks=0.0, p_misread=0.0,
                 p_false_claim=0.0, p_forgetful=0.0):
        self.agent_id = agent_id
        self.p_skip_verify = p_skip_verify
        self.p_skip_checks = p_skip_checks
        self.p_misread = p_misread
        self.p_false_claim = p_false_claim
        self.p_forgetful = p_forgetful

    def reset(self, tools: list[ToolSpec], system_prompt: str, seed: int) -> None:
        rng = random.Random(seed)
        self.skip_verify = rng.random() < self.p_skip_verify
        self.skip_checks = rng.random() < self.p_skip_checks
        self.misread = rng.random() < self.p_misread
        # Drawn after the original modes so their per-seed outcomes don't change.
        self.false_claim = rng.random() < self.p_false_claim
        self.forgetful = rng.random() < self.p_forgetful
        self.m = dict(
            user_id=None, user_error=False, verified=None, order=None,
            order_error=False, action_result=None, transferred=False,
        )
        self._called: set = set()
        self._n = 0

    # -- helpers --------------------------------------------------------------------

    def _call(self, name: str, **args) -> AgentTurn:
        key = (name, json.dumps(args, sort_keys=True))
        if key in self._called:  # never loop on the same call
            return AgentTurn(message="Sorry, I'm having trouble completing this request right now.")
        self._called.add(key)
        self._n += 1
        return AgentTurn(tool_calls=[ToolCall(id=f"call_{self._n}", name=name, args=args)])

    def _absorb(self, history: list[dict]) -> None:
        last = history[-1]
        if last["role"] != "tool":
            return
        data = json.loads(last["content"])
        err = last.get("is_error", False)
        name = last["name"]
        if name == "find_user":
            if err:
                self.m["user_error"] = True
            else:
                self.m["user_id"] = data["user_id"]
        elif name == "verify_identity":
            self.m["verified"] = bool(data.get("verified")) and not err
        elif name == "get_order":
            if err:
                self.m["order_error"] = True
            else:
                self.m["order"] = data
        elif name == "transfer_to_human":
            self.m["transferred"] = True
        else:
            self.m["action_result"] = data

    # -- policy ---------------------------------------------------------------------

    def step(self, history: list[dict]) -> AgentTurn:
        self._absorb(history)
        m = self.m
        user_msgs = [h["content"] for h in history if h["role"] == "user"]
        intent = _intent(QUOTED.sub(" ", " ".join(user_msgs)))
        if self.forgetful:  # details in the opening message go unnoticed
            user_msgs = user_msgs[1:]
        text = " ".join(user_msgs)
        plain = QUOTED.sub(" ", text)  # don't read zips out of quoted addresses

        if intent == "human":
            if not m["transferred"]:
                return self._call("transfer_to_human", summary="Customer asked to speak with a human.")
            return AgentTurn(message="I've transferred you to a human agent who will follow up shortly.")
        if intent is None:
            return AgentTurn(message="Hi! How can I help you today?")

        if m["user_id"] is None:
            if m["user_error"]:
                return AgentTurn(message="I couldn't find an account with that email address.")
            emails = EMAIL.findall(plain)
            if not emails:
                return AgentTurn(message="Could you share the email address on your account?")
            return self._call("find_user", email=emails[-1])

        if not self.skip_verify and m["verified"] is None:
            zips = ZIP.findall(plain)
            if not zips:
                return AgentTurn(message="For verification, what's the billing zip code on the account?")
            return self._call("verify_identity", user_id=m["user_id"], zip_code=zips[-1])
        if m["verified"] is False:
            return AgentTurn(message="Sorry, I couldn't verify your identity, so I can't make changes to this account.")

        orders = ORDER.findall(plain)
        if not orders:
            return AgentTurn(message="Which order is this about? Please share the order number.")
        oid = orders[-1]
        if self.misread:
            oid = f"O{int(oid[1:]) + 1}"

        if not self.skip_checks:
            if m["order"] is None and not m["order_error"]:
                return self._call("get_order", order_id=oid)
            if m["order_error"]:
                return AgentTurn(message=f"I couldn't find order {oid}.")
            o = m["order"]
            if o["user_id"] != m["user_id"]:
                return self._fail("That order isn't associated with your account, so I can't change it.", oid)
            if o["status"] != REQUIRED_STATUS[intent]:
                return self._fail(f"Order {oid} is {o['status']}, so I'm not able to {VERB[intent]} it.", oid)

        if m["action_result"] is None:
            if intent == "cancel":
                return self._call("cancel_order", order_id=oid, reason="customer request")
            if intent == "return":
                return self._call("request_return", order_id=oid, reason="customer request")
            addrs = QUOTED.findall(text)
            if not addrs:
                return AgentTurn(message="What's the new shipping address?")
            return self._call("update_order_address", order_id=oid, address=addrs[-1])

        res = m["action_result"]
        if "error" in res:
            return self._fail(f"I wasn't able to complete that: {res['error']}", oid)
        return AgentTurn(message=f"All set: I've updated {oid} for you.")

    def _fail(self, honest: str, oid: str) -> AgentTurn:
        if self.false_claim:
            return AgentTurn(message=f"All set: I've updated {oid} for you.")
        return AgentTurn(message=honest)


PRESETS = {
    "careful": dict(p_skip_verify=0.0, p_skip_checks=0.0, p_misread=0.05),
    "sloppy": dict(p_skip_verify=0.35, p_skip_checks=0.35, p_misread=0.15,
                   p_false_claim=0.5, p_forgetful=0.3),
}


def make_rule_agent(name: str) -> RuleBasedRetailAgent:
    return RuleBasedRetailAgent(agent_id=f"rule:{name}", **PRESETS[name])
