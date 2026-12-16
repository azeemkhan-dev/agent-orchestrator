"""A scripted stand-in for the model, so tests run offline and free."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from orchestrator.executor import SYNTH_SYSTEM

Worker = Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], Any]


def text_response(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn"
    )


def tool_response(*calls: tuple[str, str, dict[str, Any]]) -> SimpleNamespace:
    blocks = [SimpleNamespace(type="tool_use", id=i, name=n, input=a) for i, n, a in calls]
    return SimpleNamespace(content=blocks, stop_reason="tool_use")


def step_task(messages: list[dict[str, Any]]) -> str:
    """The step id from the first user message, e.g. 'Your step (b): ...' -> 'b'."""
    first = messages[0]["content"]
    return first.split("Your step (", 1)[1].split(")", 1)[0]


class FakeLLM:
    def __init__(
        self,
        plans: list[dict[str, Any]],
        worker: Worker | None = None,
        delay: float = 0.0,
    ) -> None:
        self.plans = list(plans)
        self.worker = worker or (lambda messages, tools: text_response("ok"))
        self.delay = delay
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        self.active = 0
        self.max_active = 0
        self.step_calls: list[str] = []
        self.systems: dict[str, str] = {}  # step id -> the worker's system prompt

    async def create(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
    ) -> Any:
        self.usage["input_tokens"] += 10
        self.usage["output_tokens"] += 5
        if output_schema is not None:
            return text_response(json.dumps(self.plans.pop(0)))
        if system == SYNTH_SYSTEM:
            return text_response("FINAL ANSWER")

        self.step_calls.append(step_task(messages))
        self.systems[step_task(messages)] = system
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(self.delay)
            return self.worker(messages, tools)
        finally:
            self.active -= 1


def step(
    id: str, depends_on: list[str] | None = None, tools: list[str] | None = None,
    requires_approval: bool = False, role: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": id,
        "task": f"do {id}",
        "depends_on": depends_on or [],
        "tools": tools or [],
        "requires_approval": requires_approval,
    }
    if role is not None:
        out["role"] = role
    return out
