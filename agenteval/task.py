"""Tasks and datasets.

A dataset file is JSON:

{
  "name": "retail_v1",
  "env": "retail",
  "system_prompt": "...",
  "fixtures": {"base": {...initial state...}},
  "global_checks": [ {"type": "requires_prior", ...} ],   # applied to every trace, also online
  "tasks": [
    {
      "id": "cancel_pending",
      "initial_state": "base",          # fixture name or an inline dict
      "user": {"opening": "...", "facts": {...}, "goal": "..."},
      "checks": [ {"type": "state_match", "assertions": [...]} ],
      "tags": ["cancel"]
    }
  ]
}
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Task:
    id: str
    initial_state: dict
    user: dict
    checks: list[dict] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    # Key tool calls a correct agent makes (diagnostic reference, not a required
    # trajectory). None = not annotated; [] = no action-taking calls expected.
    expected_calls: list[dict] | None = None


@dataclass
class Dataset:
    name: str
    env: str
    system_prompt: str
    tasks: list[Task]
    global_checks: list[dict] = field(default_factory=list)
    version_hash: str = ""

    def by_id(self) -> dict[str, Task]:
        return {t.id: t for t in self.tasks}


def load_dataset(path: str | Path) -> Dataset:
    raw_text = Path(path).read_text()
    raw = json.loads(raw_text)
    fixtures = raw.get("fixtures", {})
    tasks = []
    seen = set()
    for t in raw["tasks"]:
        if t["id"] in seen:
            raise ValueError(f"duplicate task id: {t['id']}")
        seen.add(t["id"])
        state = t["initial_state"]
        if isinstance(state, str):
            if state not in fixtures:
                raise ValueError(f"task {t['id']}: unknown fixture {state!r}")
            state = fixtures[state]
        tasks.append(
            Task(
                id=t["id"],
                initial_state=copy.deepcopy(state),
                user=t["user"],
                checks=t.get("checks", []),
                tags=t.get("tags", []),
                metadata=t.get("metadata", {}),
                expected_calls=t.get("expected_calls"),
            )
        )
    return Dataset(
        name=raw["name"],
        env=raw["env"],
        system_prompt=raw.get("system_prompt", ""),
        tasks=tasks,
        global_checks=raw.get("global_checks", []),
        version_hash=hashlib.sha256(raw_text.encode()).hexdigest()[:12],
    )
