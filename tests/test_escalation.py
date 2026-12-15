"""Escalation to a human: the ask_human tool, and asking for guidance when a step keeps failing."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fakes import FakeLLM, step, step_task, text_response, tool_response

from orchestrator.approval import AutoApprover
from orchestrator.checkpoint import FileCheckpointStore, StepStatus
from orchestrator.config import Settings
from orchestrator.executor import ASK_HUMAN, Orchestrator
from orchestrator.tools import build_default_registry


def make(
    tmp_path: Path, llm: FakeLLM, approver: AutoApprover, **settings: Any
) -> Orchestrator:
    options: dict[str, Any] = {"step_max_retries": 0, "step_timeout_s": 5, **settings}
    return Orchestrator(
        llm=llm,
        tools=build_default_registry(tmp_path / "ws"),
        store=FileCheckpointStore(tmp_path / "ckpt"),
        approver=approver,
        settings=Settings(**options),
    )


def asks_once(question: str) -> Any:
    """A worker that asks the human once, then answers with the tool result it got."""

    def worker(messages: list[dict[str, Any]], tools: Any) -> Any:
        if len(messages) == 1:
            return tool_response(("q1", ASK_HUMAN, {"question": question}))
        return text_response("result: " + messages[-1]["content"][0]["content"])

    return worker


class SlowApprover(AutoApprover):
    """Takes `delay` seconds to answer, like a person reading the question."""

    def __init__(self, delay: float, answer: str) -> None:
        super().__init__(True, answer)
        self.delay = delay

    async def ask(self, question: str) -> str:
        await asyncio.sleep(self.delay)
        return await super().ask(question)


async def test_ask_human_returns_the_answer_to_the_agent(tmp_path: Path) -> None:
    approver = AutoApprover(answer="Use snake_case names.")
    llm = FakeLLM([{"steps": [step("a")]}], worker=asks_once("Which naming style?"))
    state = await make(tmp_path, llm, approver).run("goal")

    assert state.status == "done"
    assert state.steps["a"].result == "result: The human answered: Use snake_case names."
    assert approver.questions == ["Step 'a' asks: Which naming style?"]
    [exchange] = state.steps["a"].escalations
    assert (exchange.kind, exchange.answer) == ("question", "Use snake_case names.")

    saved = await FileCheckpointStore(tmp_path / "ckpt").load(state.run_id)
    assert saved is not None and saved.steps["a"].escalations[0].answer == exchange.answer


async def test_no_answer_lets_the_agent_continue_on_its_own(tmp_path: Path) -> None:
    llm = FakeLLM([{"steps": [step("a")]}], worker=asks_once("Which naming style?"))
    state = await make(tmp_path, llm, AutoApprover(answer="")).run("goal")

    assert state.steps["a"].status is StepStatus.DONE
    assert "No answer from the human" in (state.steps["a"].result or "")
    assert state.steps["a"].escalations[0].answer == ""


async def test_ask_human_is_offered_after_the_planned_tools(tmp_path: Path) -> None:
    offered: dict[str, list[str]] = {}

    def worker(messages: list[dict[str, Any]], tools: Any) -> Any:
        offered[step_task(messages)] = [t["name"] for t in tools or []]
        return text_response("ok")

    plan = {"steps": [step("calc", tools=["calculator"]), step("write")]}
    await make(tmp_path, FakeLLM([plan], worker=worker), AutoApprover()).run("goal")
    assert offered == {"calc": ["calculator", ASK_HUMAN], "write": [ASK_HUMAN]}

    offered.clear()
    plan = {"steps": [step("calc", tools=["calculator"]), step("write")]}
    llm = FakeLLM([plan], worker=worker)
    await make(tmp_path, llm, AutoApprover(), ask_human=False).run("goal")
    assert offered == {"calc": ["calculator"], "write": []}


async def test_waiting_for_the_human_does_not_count_against_the_step_timeout(
    tmp_path: Path,
) -> None:
    # The step may run for 0.3 s; the human takes 0.6 s to answer.
    approver = SlowApprover(delay=0.6, answer="blue")
    llm = FakeLLM([{"steps": [step("a")]}], worker=asks_once("Which colour?"))
    state = await make(tmp_path, llm, approver, step_timeout_s=0.3).run("goal")

    assert state.steps["a"].status is StepStatus.DONE, state.steps["a"].error
    assert state.steps["a"].result == "result: The human answered: blue"


async def test_the_timeout_still_applies_to_the_agent_itself(tmp_path: Path) -> None:
    llm = FakeLLM([{"steps": [step("a")]}], delay=0.5)
    state = await make(
        tmp_path, llm, AutoApprover(), step_timeout_s=0.1, escalate_on_failure=False
    ).run("goal")
    assert state.steps["a"].status is StepStatus.FAILED
    assert "timed out" in (state.steps["a"].error or "")


def fails_until_guided(seen: list[str]) -> Any:
    def worker(messages: list[dict[str, Any]], tools: Any) -> Any:
        prompt = messages[0]["content"]
        seen.append(prompt)
        if "guidance: use the v2 endpoint" not in prompt:
            raise RuntimeError("endpoint not found")
        return text_response("fixed with v2")

    return worker


async def test_failed_step_asks_the_human_and_retries_with_their_guidance(
    tmp_path: Path,
) -> None:
    prompts: list[str] = []
    approver = AutoApprover(answer="use the v2 endpoint")
    llm = FakeLLM([{"steps": [step("a")]}], worker=fails_until_guided(prompts))
    state = await make(tmp_path, llm, approver, step_max_retries=1).run("goal")

    record = state.steps["a"]
    assert record.status is StepStatus.DONE and record.result == "fixed with v2"
    assert record.attempts == 3  # two normal attempts, then one with the guidance
    assert len(prompts) == 3
    [exchange] = record.escalations
    assert exchange.kind == "failure" and "endpoint not found" in exchange.question
    assert approver.questions[0].startswith("Step 'a' failed after 2 attempt(s)")


async def test_failed_step_with_no_answer_fails_as_before(tmp_path: Path) -> None:
    approver = AutoApprover(answer="")
    llm = FakeLLM([{"steps": [step("a"), step("b", ["a"])]}], worker=fails_until_guided([]))
    state = await make(tmp_path, llm, approver).run("goal")

    assert state.steps["a"].status is StepStatus.FAILED
    assert state.steps["a"].error == "RuntimeError: endpoint not found"
    assert state.steps["b"].status is StepStatus.SKIPPED
    assert len(approver.questions) == 1


async def test_guidance_is_asked_for_only_once(tmp_path: Path) -> None:
    def always_fails(messages: list[dict[str, Any]], tools: Any) -> Any:
        raise RuntimeError("still broken")

    approver = AutoApprover(answer="try harder")
    llm = FakeLLM([{"steps": [step("a")]}], worker=always_fails)
    state = await make(tmp_path, llm, approver).run("goal")

    assert state.steps["a"].status is StepStatus.FAILED
    assert len(approver.questions) == 1
    assert state.steps["a"].attempts == 2


async def test_failure_escalation_can_be_turned_off(tmp_path: Path) -> None:
    approver = AutoApprover(answer="use the v2 endpoint")
    llm = FakeLLM([{"steps": [step("a")]}], worker=fails_until_guided([]))
    state = await make(tmp_path, llm, approver, escalate_on_failure=False).run("goal")

    assert state.steps["a"].status is StepStatus.FAILED
    assert approver.questions == []
