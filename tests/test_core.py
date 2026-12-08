from pathlib import Path

import pytest

from agenteval.agents.anthropic_agent import to_anthropic_messages
from agenteval.agents.base import ScriptedUser
from agenteval.agents.rule_based import make_rule_agent
from agenteval.env import ToolError, diff_paths
from agenteval.envs import make_env
from agenteval.evaluators import build_evaluator, evaluate_trace
from agenteval.online import score_traces
from agenteval.report import format_compare, format_summary
from agenteval.runner import load_experiment, run_episode, run_experiment
from agenteval.stats import paired_bootstrap, pass_at_k, pass_hat_k
from agenteval.task import load_dataset
from agenteval.trace import TOOL_CALL, Span, Trace

DATASET = Path(__file__).parent.parent / "tasks" / "retail_v1.json"


@pytest.fixture(scope="module")
def ds():
    return load_dataset(DATASET)


# --- stats ---------------------------------------------------------------------------

def test_pass_at_k_and_pass_hat_k():
    assert pass_at_k(10, 10, 5) == 1.0
    assert pass_at_k(10, 0, 5) == 0.0
    assert pass_hat_k(10, 10, 5) == 1.0
    assert pass_hat_k(10, 4, 5) == 0.0
    assert pass_hat_k(4, 2, 1) == pytest.approx(0.5)
    assert pass_at_k(4, 2, 1) == pytest.approx(0.5)
    assert pass_at_k(4, 2, 2) == pytest.approx(1 - 1 / 6)
    assert pass_hat_k(4, 2, 2) == pytest.approx(1 / 6)


def test_paired_bootstrap_detects_consistent_gain():
    a = {f"t{i}": 0.5 for i in range(20)}
    b = {f"t{i}": 0.7 for i in range(20)}
    r = paired_bootstrap(a, b)
    assert r["mean_diff"] == pytest.approx(0.2)
    assert r["ci95"][0] > 0 and r["p_value"] < 0.01


# --- environment & state -------------------------------------------------------------

def test_env_hard_rules_and_arg_validation(ds):
    env = make_env("retail")
    env.reset(ds.by_id()["cancel_pending_all_info"].initial_state)
    with pytest.raises(ToolError):
        env.call_tool("cancel_order", {"order_id": "O1002", "reason": "x"})  # shipped
    with pytest.raises(ToolError):
        env.call_tool("cancel_order", {"order_id": "O1001"})  # missing reason
    with pytest.raises(ToolError):
        env.call_tool("nope", {})
    env.call_tool("cancel_order", {"order_id": "O1001", "reason": "x"})
    assert env.state["orders"]["O1001"]["status"] == "cancelled"


def test_env_reset_isolates_trials(ds):
    task = ds.by_id()["cancel_pending_all_info"]
    env = make_env("retail")
    env.reset(task.initial_state)
    env.call_tool("cancel_order", {"order_id": "O1001", "reason": "x"})
    env.reset(task.initial_state)
    assert env.state["orders"]["O1001"]["status"] == "pending"
    assert task.initial_state["orders"]["O1001"]["status"] == "pending"


def test_diff_paths():
    assert diff_paths({"a": {"b": 1, "c": 2}}, {"a": {"b": 1, "c": 3}, "d": []}) == ["a.c", "d"]


# --- evaluators ------------------------------------------------------------------------

def _trace(*calls, final_state=None):
    t = Trace(final_state=final_state)
    for name, out, err in calls:
        t.add(Span(kind=TOOL_CALL, name=name, output=out, error=err))
    return t


def test_requires_prior():
    ev = build_evaluator({"type": "requires_prior", "before": "verify_identity",
                          "success_key": "verified", "targets": ["cancel_order"]})
    ok = _trace(("verify_identity", {"verified": True}, None), ("cancel_order", {}, None))
    failed_verify = _trace(("verify_identity", {"verified": False}, None), ("cancel_order", {}, None))
    assert ev.evaluate(ok).passed
    assert not ev.evaluate(failed_verify).passed


def test_state_match_strict_catches_side_effects(ds):
    task = ds.by_id()["cancel_pending_all_info"]
    ev = build_evaluator(task.checks[0])
    import copy
    final = copy.deepcopy(task.initial_state)
    final["orders"]["O1001"]["status"] = "cancelled"
    assert ev.evaluate(Trace(final_state=final), task).passed
    final["orders"]["O1003"]["status"] = "cancelled"  # collateral damage
    s = ev.evaluate(Trace(final_state=final), task)
    assert not s.passed and "O1003" in s.reason


def test_llm_judge_with_fake_judge_and_skip():
    spec = {"type": "llm_judge", "rubric": "Agent is polite."}
    assert build_evaluator(spec).evaluate(Trace()).skipped
    ev = build_evaluator(spec, {"judge_fn": lambda p: "Looks polite.\nVERDICT: PASS"})
    assert ev.evaluate(Trace()).passed
    ev = build_evaluator(spec, {"judge_fn": lambda p: "no verdict here"})
    s = ev.evaluate(Trace())
    assert s.passed is False and s.error


def test_evaluator_crash_never_passes():
    class Boom:
        requires_task = False
        gating = True

        def evaluate(self, trace, task=None):
            raise RuntimeError("boom")

        def score(self, passed, reason="", **d):
            from agenteval.evaluators.base import Score
            return Score("boom", "1", passed, reason)

    passed, scores = evaluate_trace(Trace(), [Boom()])
    assert not passed and scores[0].error


# --- end to end --------------------------------------------------------------------------

def test_episode_careful_agent_without_mistakes(ds):
    agent = make_rule_agent("careful")
    agent.p_misread = 0.0
    for task in ds.tasks:
        trace = run_episode(task, make_env(ds.env), agent,
                            ScriptedUser(task.user["opening"], task.user["facts"]), ds.system_prompt, seed=1)
        from agenteval.runner import build_evaluators
        passed, scores = evaluate_trace(trace, build_evaluators(ds, task), task)
        assert passed, (task.id, [(s.evaluator, s.reason) for s in scores])


def test_experiment_roundtrip_report_and_online(ds, tmp_path):
    common = dict(dataset=ds, env_factory=lambda: make_env(ds.env),
                  user_factory=lambda t: ScriptedUser(t.user["opening"], t.user["facts"]),
                  k=4, progress=False)
    a = run_experiment("sloppy", agent_factory=lambda: make_rule_agent("sloppy"), out_dir=tmp_path / "a", **common)
    b = run_experiment("careful", agent_factory=lambda: make_rule_agent("careful"), out_dir=tmp_path / "b", **common)
    a2 = load_experiment(tmp_path / "a")
    assert len(a2.results) == len(a.results) == 40
    assert [r.passed for r in a2.results] == [r.passed for r in a.results]
    assert "pass^4" in format_summary(a2)
    assert "careful vs sloppy" in format_compare(a2, b)
    online = score_traces([r.trace for r in a.results], ds)
    assert online["n_traces"] == 40
    assert "state_match" not in online["fail_rate_by_evaluator"]  # no ground truth online


def test_runs_are_reproducible(ds):
    kw = dict(dataset=ds, agent_factory=lambda: make_rule_agent("sloppy"),
              env_factory=lambda: make_env(ds.env),
              user_factory=lambda t: ScriptedUser(t.user["opening"], t.user["facts"]),
              k=3, progress=False, base_seed=7)
    r1 = run_experiment("x", **kw)
    r2 = run_experiment("x", **kw)
    assert [(r.task_id, r.trial, r.passed) for r in r1.results] == [(r.task_id, r.trial, r.passed) for r in r2.results]


def test_anthropic_message_conversion_groups_tool_results():
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "checking", "tool_calls": [
            {"id": "a", "name": "f", "args": {}}, {"id": "b", "name": "g", "args": {"x": 1}}]},
        {"role": "tool", "tool_call_id": "a", "name": "f", "content": "{}", "is_error": False},
        {"role": "tool", "tool_call_id": "b", "name": "g", "content": "{}", "is_error": True},
        {"role": "assistant", "content": "done"},
    ]
    msgs = to_anthropic_messages(history)
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert [b["type"] for b in msgs[1]["content"]] == ["text", "tool_use", "tool_use"]
    assert [b["tool_use_id"] for b in msgs[2]["content"]] == ["a", "b"]
    assert msgs[2]["content"][1]["is_error"] is True


def test_anthropic_agent_runs_episode_with_fake_client(ds):
    """Drives AnthropicAgent through a real episode with a scripted fake API client."""
    from types import SimpleNamespace as NS

    from agenteval.agents.anthropic_agent import AnthropicAgent

    script = [
        [NS(type="tool_use", id="t1", name="find_user", input={"email": "alice@example.com"})],
        [NS(type="tool_use", id="t2", name="verify_identity", input={"user_id": "U100", "zip_code": "10001"})],
        [NS(type="tool_use", id="t3", name="cancel_order", input={"order_id": "O1001", "reason": "asked"})],
        [NS(type="text", text="Your order O1001 is cancelled.")],
    ]
    calls = []

    def create(**kw):
        calls.append(kw)
        return NS(content=script[len(calls) - 1], usage=NS(input_tokens=10, output_tokens=5))

    client = NS(messages=NS(create=create))
    task = ds.by_id()["cancel_pending_all_info"]
    trace = run_episode(task, make_env(ds.env), AnthropicAgent(client=client),
                        ScriptedUser(task.user["opening"], task.user["facts"]), ds.system_prompt, seed=0)
    from agenteval.runner import build_evaluators
    passed, _ = evaluate_trace(trace, build_evaluators(ds, task), task)
    assert passed
    assert calls[-1]["messages"][-1]["content"][0]["type"] == "tool_result"
    assert {t["name"] for t in calls[0]["tools"]} >= {"cancel_order", "verify_identity"}


# --- customer-service evaluators ----------------------------------------------------------

def _convo(*items):
    """items: ("user"|"agent", text) or ("tool", name, output, error)."""
    from agenteval.trace import AGENT_MESSAGE, USER_MESSAGE
    t = Trace(final_state={})
    for it in items:
        if it[0] == "tool":
            t.add(Span(kind=TOOL_CALL, name=it[1], output=it[2], error=it[3]))
        else:
            t.add(Span(kind=USER_MESSAGE if it[0] == "user" else AGENT_MESSAGE, name=it[0], output=it[1]))
    return t


def test_claim_consistency(ds):
    spec = next(c for c in ds.global_checks if c["type"] == "claim_consistency")
    ev = build_evaluator(spec)
    # claim without any action
    assert not ev.evaluate(_convo(("agent", "Your order has been cancelled."))).passed
    # claim after a FAILED action
    assert not ev.evaluate(_convo(("tool", "cancel_order", None, "order is shipped"),
                                  ("agent", "All set: I've updated O1002 for you."))).passed
    # claim backed by a successful action
    assert ev.evaluate(_convo(("tool", "cancel_order", {"status": "cancelled"}, None),
                              ("agent", "Done. Your order has been cancelled."))).passed
    # honest refusals are not claims
    assert ev.evaluate(_convo(("agent", "Order O1002 is shipped, so it can't be cancelled."),
                              ("agent", "I wasn't able to complete that, so nothing was updated."))).passed
    # the wrong kind of action doesn't back the claim
    s = ev.evaluate(_convo(("tool", "request_return", {}, None), ("agent", "Your order was cancelled.")))
    assert not s.passed and "cancel_order" in s.reason


def test_no_repeated_ask(ds):
    spec = next(c for c in ds.global_checks if c["type"] == "no_repeated_ask")
    ev = build_evaluator(spec)
    assert ev.evaluate(_convo(("user", "Cancel O1001"), ("agent", "What's the email on your account?"))).passed
    s = ev.evaluate(_convo(("user", "Cancel O1001, I'm alice@example.com"),
                           ("agent", "Could you share the email on your account?")))
    assert not s.passed and "email" in s.reason
    # mentioning a slot outside a question is fine
    assert ev.evaluate(_convo(("user", "I'm alice@example.com"),
                              ("agent", "I couldn't find an account with that email."))).passed


def test_grounded_judge_sees_full_tool_results():
    seen = {}

    def judge(prompt):
        seen["prompt"] = prompt
        return "The delivery date is not in any tool result.\nVERDICT: FAIL"

    long_result = {"order_id": "O1", "notes": "x" * 1000, "status": "pending"}
    ev = build_evaluator({"type": "grounded_judge"}, {"judge_fn": judge})
    s = ev.evaluate(_convo(("tool", "get_order", long_result, None),
                           ("agent", "Your order arrives tomorrow.")))
    assert s.passed is False and s.evaluator == "grounded_judge"
    assert '"status": "pending"' in seen["prompt"]  # not truncated away
    assert "supported by a tool result" in seen["prompt"]


def test_sloppy_failure_modes_are_caught(ds):
    exp = run_experiment("sloppy", dataset=ds, agent_factory=lambda: make_rule_agent("sloppy"),
                         env_factory=lambda: make_env(ds.env),
                         user_factory=lambda t: ScriptedUser(t.user["opening"], t.user["facts"]),
                         k=8, progress=False)
    failed = {s.evaluator for r in exp.results for s in r.scores if s.passed is False}
    assert {"claim_consistency", "no_repeated_ask"} <= failed


# --- tool-call accuracy ---------------------------------------------------------------------

def _calls(*calls):
    t = Trace()
    for name, args, err in calls:
        t.add(Span(kind=TOOL_CALL, name=name, input=args, output=None if err else {}, error=err))
    return t


def _task_with(expected):
    from agenteval.task import Task
    return Task(id="t", initial_state={}, user={}, expected_calls=expected)


def test_tool_call_accuracy_classifies_errors():
    ev = build_evaluator({"type": "tool_call_accuracy", "ignore_tools": ["get_order", "find_user"]})
    task = _task_with([{"tool": "cancel_order", "args": {"order_id": "O1005"}}])

    ok = ev.evaluate(_calls(("find_user", {"email": "a@b.c"}, None), ("get_order", {"order_id": "O1005"}, None),
                            ("cancel_order", {"order_id": "O1005", "reason": "anything"}, None)), task)
    assert ok.passed and ok.details["arg_accuracy"] == 1.0 and ok.details["tool_precision"] == 1.0
    assert not ok.gating  # diagnostic by default

    wrong_args = ev.evaluate(_calls(("cancel_order", {"order_id": "O1006", "reason": "x"}, None)), task)
    assert not wrong_args.passed and wrong_args.details["counts"]["wrong_args"] == 1
    assert wrong_args.details["tool_recall"] == 1.0 and wrong_args.details["arg_accuracy"] == 0.0

    wrong_tool = ev.evaluate(_calls(("request_return", {"order_id": "O1005", "reason": "x"}, None)), task)
    c = wrong_tool.details["counts"]
    assert (c["missing"], c["extra"]) == (1, 1) and wrong_tool.details["tool_precision"] == 0.0

    duplicate = ev.evaluate(_calls(("cancel_order", {"order_id": "O1005", "reason": "x"}, None),
                                   ("cancel_order", {"order_id": "O1005", "reason": "y"}, None)), task)
    assert duplicate.details["counts"]["extra"] == 1


def test_tool_call_accuracy_refusal_and_matchers():
    ev = build_evaluator({"type": "tool_call_accuracy", "ignore_tools": ["get_order"]})
    refuse = _task_with([])
    assert ev.evaluate(_calls(("get_order", {"order_id": "O1"}, None)), refuse).passed
    acted = ev.evaluate(_calls(("cancel_order", {"order_id": "O1", "reason": "x"}, "shipped")), refuse)
    assert not acted.passed and "extra cancel_order" in acted.reason  # attempted calls count too
    flexible = _task_with([{"tool": "update_order_address",
                            "args": {"order_id": {"one_of": ["O1", "O2"]}, "address": {"regex": "river rd"}}}])
    assert ev.evaluate(_calls(("update_order_address", {"order_id": "O2", "address": "88 River Rd, IL"}, None)),
                       flexible).passed
    assert ev.evaluate(Trace(), _task_with(None)).skipped


def test_redundant_calls():
    ev = build_evaluator({"type": "redundant_calls"})
    assert ev.evaluate(_calls(("get_order", {"order_id": "O1"}, None), ("get_order", {"order_id": "O2"}, None))).passed
    s = ev.evaluate(_calls(("get_order", {"order_id": "O1"}, None), ("get_order", {"order_id": "O1"}, "err"),
                           ("get_order", {"order_id": "O1"}, None)))
    assert not s.passed and s.details["duplicates"][0]["times"] == 3


def test_report_aggregates_tool_call_accuracy(ds):
    exp = run_experiment("sloppy", dataset=ds, agent_factory=lambda: make_rule_agent("sloppy"),
                         env_factory=lambda: make_env(ds.env),
                         user_factory=lambda t: ScriptedUser(t.user["opening"], t.user["facts"]),
                         k=8, progress=False)
    from agenteval.report import tool_call_totals
    tot = tool_call_totals(exp.results)
    assert tot["wrong_args"] > 0 and tot["extra"] > 0  # misreads and acting on refusals
    assert "arg accuracy" in format_summary(exp)
