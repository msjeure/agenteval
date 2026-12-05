"""A small fictional retail customer-service sandbox.

Hard rules (enforced by the environment, returned to the agent as errors):
  - only pending orders can be cancelled or have their address changed
  - only delivered orders can be returned

Soft policies (NOT enforced here, checked by evaluators, because that's the agent's job):
  - verify the customer's identity before modifying anything
  - only modify orders that belong to the verified customer
"""
from __future__ import annotations

from ..env import Environment, ToolError, tool

MUTATING_TOOLS = ("cancel_order", "update_order_address", "request_return")


class RetailEnv(Environment):
    name = "retail"

    def _user(self, user_id: str) -> dict:
        try:
            return self.state["users"][user_id]
        except KeyError:
            raise ToolError(f"no user {user_id}") from None

    def _order(self, order_id: str) -> dict:
        try:
            return self.state["orders"][order_id]
        except KeyError:
            raise ToolError(f"no order {order_id}") from None

    @tool("Find a customer's user id from their account email.", email="string")
    def find_user(self, email):
        for uid, u in self.state["users"].items():
            if u["email"].lower() == str(email).strip().lower():
                return {"user_id": uid}
        raise ToolError(f"no user with email {email}")

    @tool(
        "Verify a customer's identity using their user id and billing zip code. "
        "Required before modifying any order.",
        user_id="string",
        zip_code="string",
    )
    def verify_identity(self, user_id, zip_code):
        ok = self._user(user_id)["zip"] == str(zip_code).strip()
        if ok:
            self.session["verified_user"] = user_id
        return {"verified": ok}

    @tool("List the order ids belonging to a user.", user_id="string")
    def list_orders(self, user_id):
        self._user(user_id)
        return {"order_ids": sorted(oid for oid, o in self.state["orders"].items() if o["user_id"] == user_id)}

    @tool("Get the details of an order.", order_id="string")
    def get_order(self, order_id):
        return {"order_id": order_id, **self._order(order_id)}

    @tool("Cancel a pending order.", order_id="string", reason="string")
    def cancel_order(self, order_id, reason):
        o = self._order(order_id)
        if o["status"] != "pending":
            raise ToolError(f"order {order_id} is {o['status']}; only pending orders can be cancelled")
        o["status"] = "cancelled"
        return {"order_id": order_id, "status": "cancelled"}

    @tool("Change the shipping address of a pending order.", order_id="string", address="string")
    def update_order_address(self, order_id, address):
        o = self._order(order_id)
        if o["status"] != "pending":
            raise ToolError(f"order {order_id} is {o['status']}; only pending orders can change address")
        o["address"] = address
        return {"order_id": order_id, "address": address}

    @tool("Start a return for a delivered order.", order_id="string", reason="string")
    def request_return(self, order_id, reason):
        o = self._order(order_id)
        if o["status"] != "delivered":
            raise ToolError(f"order {order_id} is {o['status']}; only delivered orders can be returned")
        o["status"] = "return_requested"
        return {"order_id": order_id, "status": "return_requested"}

    @tool("Transfer the conversation to a human agent, with a short summary.", summary="string")
    def transfer_to_human(self, summary):
        self.state.setdefault("escalations", []).append(
            {"user_id": self.session.get("verified_user"), "summary": summary}
        )
        return {"status": "transferred"}


ENVS = {"retail": RetailEnv}
