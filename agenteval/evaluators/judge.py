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

    def __init__(self, rubric: str, judge_fn: JudgeFn | None = None, **kw):
        super().__init__(**kw)
        self.rubric = rubric
        self.judge_fn = judge_fn

    def evaluate(self, trace: Trace, task: Task | None = None) -> Score:
        if self.judge_fn is None:
            return self.skip("no judge_fn configured")
        prompt = PROMPT.format(transcript=render_transcript(trace), rubric=self.rubric)
        out = self.judge_fn(prompt)
        matches = _VERDICT.findall(out or "")
        if not matches:
            s = self.score(False, "could not parse judge verdict", raw=out)
            s.error = True
            return s
        passed = matches[-1].upper() == "PASS"
        return self.score(passed, out.strip()[-500:], rubric=self.rubric)
