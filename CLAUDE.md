# agenteval

Reliability-focused eval framework for tool-using LLM agents. Personal open-source
project, developed on my own time and machine. Never add employer code, data or
domain specifics (no insurance examples); demos use the fictional retail env only.

## Principles
- One Trace schema and one evaluator registry for offline (sandbox) and online (production traces).
- Grade outcomes on final environment state; state_match is strict by default.
- Env enforces hard backend rules only; agent-side policies are evaluators.
- Every experiment: k seeded trials per task, pass@k + pass^k, bootstrap CIs over tasks,
  paired comparisons between versions.
- Core package stays zero-dependency; provider SDKs are optional and imported lazily.

## Commands
- Tests: `python -m pytest -q` (must pass before any commit)
- Demo: `agenteval run --agent sloppy --dataset tasks/retail_v1.json --k 8 --out runs/sloppy`

## Style
- Python 3.10+, type hints, small modules, docstrings explain *why*.
- New evaluators: subclass Evaluator, @register, add a test.
