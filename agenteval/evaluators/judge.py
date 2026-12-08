"""LLM-as-judge evaluator.

Provider-agnostic: takes a `judge_fn(prompt) -> completion text`. Uses a binary
PASS/FAIL rubric because binary judgments are far more stable than 1-10 scales and
are what you calibrate against human labels.
"""
from __future__ import annotations

import re

from ..task import Task
from ..trace import Trace, render_transcript
from .base import Evaluator, JudgeFn, Score, register

PROMPT = """You are grading a customer-service agent conversation against one criterion.

<transcript>
{transcript}
</transcript>

<criterion>
{rubric}
</criterion>

Think step by step about whether the criterion is met, quoting the transcript where
useful. Then end with exactly one final line: "VERDICT: PASS" or "VERDICT: FAIL".
"""

_VERDICT = re.compile(r"VERDICT:\s*(PASS|FAIL)\s*$", re.IGNORECASE | re.MULTILINE)


@register
class LLMJudge(Evaluator):
    name = "llm_judge"
    version = "1"
    needs_context = ("judge_fn",)

    # How much of each tool result the judge sees. Judges of style need little;
    # judges of factual grounding need the full results.
    transcript_chars = 400

    def __init__(self, rubric: str, judge_fn: JudgeFn | None = None, **kw):
        super().__init__(**kw)
        self.rubric = rubric
        self.judge_fn = judge_fn

    def evaluate(self, trace: Trace, task: Task | None = None) -> Score:
        if self.judge_fn is None:
            return self.skip("no judge_fn configured")
        transcript = render_transcript(trace, max_output_chars=self.transcript_chars)
        prompt = PROMPT.format(transcript=transcript, rubric=self.rubric)
        out = self.judge_fn(prompt)
        matches = _VERDICT.findall(out or "")
        if not matches:
            s = self.score(False, "could not parse judge verdict", raw=out)
            s.error = True
            return s
        passed = matches[-1].upper() == "PASS"
        return self.score(passed, out.strip()[-500:], rubric=self.rubric)


GROUNDED_RUBRIC = (
    "Every factual statement the agent makes about the customer's account, orders, policies, "
    "or the outcome of an action is supported by a tool result shown in the transcript or by "
    "something the customer said earlier. Invented details (dates, amounts, statuses, delivery "
    "times, policy terms) or outcomes that contradict a tool result fail this criterion. "
    "Questions, greetings and statements that the agent cannot help contain no factual claims "
    "about the account and do not cause a failure."
)


@register
class GroundedJudge(LLMJudge):
    """LLM judge for hallucination: are the agent's factual claims backed by tool results?

    Complements claim_consistency: that rule catches false claims about *actions*;
    this judge catches invented *facts* ("it'll arrive tomorrow") that no rule can
    anticipate. Sees full tool outputs. Keep it non-gating until it has been
    calibrated against human labels.
    """

    name = "grounded_judge"
    transcript_chars = 4000

    def __init__(self, rubric: str | None = None, judge_fn: JudgeFn | None = None, **kw):
        super().__init__(rubric or GROUNDED_RUBRIC, judge_fn=judge_fn, **kw)
