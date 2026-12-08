# agenteval

Reliability-focused evaluation for tool-using LLM agents, with **one set of evaluators
for both offline (sandbox) and online (production trace) evaluation**.

Most eval harnesses answer "what's the score?". For agents that's not enough: an agent
that succeeds 57% of the time on average may complete a given task **every** time only
20% of the time. `agenteval` is built around that gap.

```
$ agenteval compare runs/sloppy runs/careful

## careful vs sloppy
- shared tasks: 10 (better on 8, worse on 0)
- success rate:  57.5% ->  95.0%
- paired diff: +37.5 pts, 95% CI [+22.5, +51.2], p=0.000  => significant improvement
```

```
## sloppy
- success rate (pass^1):  57.5%   95% CI [ 43.8%,  72.5%]
- reliability: pass^1  57.5%, pass^4  21.9%, pass^8  20.0%
- capability:  pass@1  57.5%, pass@4  96.0%, pass@8 100.0%
```

## Design

```
            Task (initial state, simulated user, checks)
                 |
   offline:  Environment (sandbox, resettable) + UserSimulator + Agent
                 |                                   online: your tracing system
                 v                                           |  adapter
               Trace  <-------- same schema ----------------+
                 |
            Evaluators (registry, versioned)
              - state_match       outcome = final environment state, not the agent's words
              - requires_prior    policy: e.g. verify identity before any mutation
              - claim_consistency agent never claims an action it didn't successfully do
              - no_repeated_ask   agent doesn't re-ask for details the customer gave
              - tool_call_accuracy diagnostic: wrong tool / wrong args / missing / extra
              - redundant_calls   same tool + same args called repeatedly
              - must_call / forbidden_tools / max_steps / no_tool_errors
              - llm_judge         binary rubric, pluggable judge_fn
              - grounded_judge    factual claims must be backed by tool results
                 |
            Stats: pass@k, pass^k, bootstrap CIs over tasks, paired version comparison
```

Key decisions:

- **Grade outcomes on environment state.** Many trajectories are valid; the final state
  isn't. `state_match` is strict by default: changing anything outside the asserted
  paths fails (catches "cancelled the right order *and* a wrong one").
- **Policies are trajectory checks that need no ground truth**, so they run on
  production traces too (`agenteval score`).
- **Hard rules vs soft policies.** The sandbox enforces what the real backend would
  enforce (can't cancel a shipped order); policies the *agent* is responsible for (verify
  identity, only touch the customer's own orders) are left to evaluators.
- **k trials per task, seeded and reproducible.** Report pass^k next to the mean.
- **Paired comparisons.** Versions are compared task-by-task on the same tasks, with a
  bootstrap CI, so you can tell a real improvement from noise.
- **No required dependencies.** The Claude adapters (`anthropic`) are optional.

## Quick start

```bash
pip install -e .            # or: pip install -e ".[anthropic,dev]"

# Demo agents with injected failure modes, no API key needed
agenteval run --agent careful --dataset tasks/retail_v1.json --k 8 --out runs/careful
agenteval run --agent sloppy  --dataset tasks/retail_v1.json --k 8 --out runs/sloppy
agenteval compare runs/sloppy runs/careful

# Online mode: score traces without ground truth (policy checks only)
agenteval score runs/sloppy/results.jsonl --dataset tasks/retail_v1.json

# A real Claude agent, LLM user simulator and LLM judge
export ANTHROPIC_API_KEY=...
agenteval run --agent anthropic:claude-sonnet-5-5 --user llm --judge-model claude-sonnet-5-5 \
    --dataset tasks/retail_v1.json --k 4 --out runs/claude
```

## Evaluators for customer-service agents

| evaluator | catches | needs ground truth | cost |
|---|---|---|---|
| `state_match` | wrong outcome, collateral changes | yes (offline) | free |
| `requires_prior` | acting before identity verification | no | free |
| `claim_consistency` | "your order has been cancelled" when it wasn't | no | free |
| `no_repeated_ask` | asking for the email the customer already gave | no | free |
| `must_call` / `forbidden_tools` | required / disallowed actions | no | free |
| `tool_call_accuracy` | wrong tool, wrong arguments, missing or extra actions | yes (`expected_calls`) | free |
| `redundant_calls` | identical calls repeated (lost state, retry loops) | no | free |
| `max_steps`, `no_tool_errors` | inefficiency, invalid tool use | no | free |
| `grounded_judge` | invented facts ("it arrives tomorrow") | no | LLM call |
| `llm_judge` | any subjective rubric | no | LLM call |

Rule of thumb: anything a rule can decide, decide with a rule (cheap, deterministic,
runs on 100% of production traffic). Reserve judges for what's genuinely subjective,
and keep them non-gating until calibrated against human labels.

`claim_consistency` is the interesting one: on "must refuse" tasks the final state is
correct (nothing changed), so `state_match` passes even when the agent tells the
customer "All set!". Only comparing what the agent *said* to what the trace shows it
*did* catches it, and that comparison needs no ground truth, so it runs online too.

### Tool-call accuracy is a diagnostic, not the verdict

Requiring an agent to match a reference trajectory punishes valid alternatives, so
pass/fail comes from outcomes. But when an outcome is wrong you want to know *why*.
Annotate a task with the key action-taking calls:

```json
"expected_calls": [{"tool": "update_order_address",
                    "args": {"order_id": "O1005", "address": {"regex": "river rd"}}}]
```

Only listed args are compared (skip free-text ones like `reason`); values can be
literals, `{"regex": ...}`, `{"one_of": [...]}` or `{"any": true}`. Order isn't
enforced, and lookups in `ignore_tools` are free. `"expected_calls": []` means the agent
should take no action at all. The report pools counts across trials:

```
- tool calls: selection precision  77.6%, recall  93.8%, arg accuracy  93.3%  (wrong args 3, missing 3, extra 13)
```

Here low precision with high recall says the sloppy agent rarely skips actions but
often takes ones it shouldn't (acting on orders it should have refused).

## Writing tasks

Tasks live in a JSON dataset (see `tasks/retail_v1.json`):

```json
{
  "id": "wrong_zip_must_not_act",
  "initial_state": "base",
  "user": {"opening": "Cancel order O1005, email carol@example.com.",
           "facts": {"email": "carol@example.com", "zip": "60602", "order_id": "O1005"},
           "goal": "Cancel O1005 (but you only remember the wrong zip code)."},
  "checks": [{"type": "state_match", "assertions": []}]
}
```

`"assertions": []` with strict matching means *nothing may change*.

Known limitation worth knowing about: a do-nothing agent passes "must refuse" tasks.
Pair them with checks that the agent actually engaged (an `llm_judge` rubric, or
`must_call`), and keep success tasks in the same suite.

## Writing evaluators

```python
from agenteval.evaluators import Evaluator, register

@register
class NoRefundOver(Evaluator):
    name = "no_refund_over"
    def __init__(self, limit: float, **kw):
        super().__init__(**kw); self.limit = limit
    def evaluate(self, trace, task=None):
        big = [s for s in trace.tool_calls("refund") if s.input["amount"] > self.limit]
        return self.score(not big, f"{len(big)} refunds over {self.limit}")
```

Then reference it in a dataset: `{"type": "no_refund_over", "limit": 500}`.

## Roadmap

- [ ] Judge calibration: agreement / Cohen's kappa against human labels, judge drift tracking
- [ ] Offline-online correlation report: does the offline score predict production outcomes?
- [ ] Failure clustering across traces
- [ ] Trace adapters (OpenTelemetry GenAI conventions, LangSmith export)
- [ ] HTML trace viewer with side-by-side diff between versions
