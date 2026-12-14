from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fakes import FakeLLM, step, step_task, text_response, tool_response

from orchestrator.approval import AutoApprover
from orchestrator.checkpoint import FileCheckpointStore, StepStatus
from orchestrator.config import Settings
from orchestrator.executor import Orchestrator
from orchestrator.planner import PlanningError
from orchestrator.tools import build_default_registry

SETTINGS = Settings(step_max_retries=0, step_timeout_s=5)


def make(tmp_path: Path, llm: FakeLLM, approve: bool = True) -> Orchestrator:
    return Orchestrator(
        llm=llm,
        tools=build_default_registry(tmp_path / "ws"),
        store=FileCheckpointStore(tmp_path / "ckpt"),
        approver=AutoApprover(approve),
        settings=SETTINGS,
    )


async def test_independent_steps_run_in_parallel(tmp_path: Path) -> None:
    llm = FakeLLM([{"steps": [step("a"), step("b"), step("c", ["a", "b"])]}], delay=0.05)
    state = await make(tmp_path, llm).run("goal")
    assert state.status == "done"
    assert llm.max_active == 2  # a and b overlapped
    assert llm.step_calls[-1] == "c"  # c waited for both
    assert state.final_answer == "FINAL ANSWER"


async def test_dependency_results_are_passed_downstream(tmp_path: Path) -> None:
    seen: dict[str, str] = {}

    def worker(messages: list[dict[str, Any]], tools: Any) -> Any:
        sid = step_task(messages)
        seen[sid] = messages[0]["content"]
        return text_response(f"result-of-{sid}")

    llm = FakeLLM([{"steps": [step("a"), step("b", ["a"])]}], worker=worker)
    await make(tmp_path, llm).run("goal")
    assert "result-of-a" in seen["b"]


async def test_tool_loop_returns_results_to_the_model(tmp_path: Path) -> None:
    def worker(messages: list[dict[str, Any]], tools: Any) -> Any:
        if len(messages) == 1:
            assert tools and tools[0]["name"] == "calculator"
            return tool_response(("t1", "calculator", {"expression": "2+2"}))
        tool_result = messages[-1]["content"][0]
        return text_response(f"answer is {tool_result['content']}")

    llm = FakeLLM([{"steps": [step("a", tools=["calculator"])]}], worker=worker)
    state = await make(tmp_path, llm).run("goal")
    assert state.steps["a"].result == "answer is 4"


async def test_failed_step_skips_dependents_and_resume_reruns_only_unfinished(
    tmp_path: Path,
) -> None:
    broken = {"b": True}

    def worker(messages: list[dict[str, Any]], tools: Any) -> Any:
        sid = step_task(messages)
        if broken.get(sid):
            raise RuntimeError("boom")
        return text_response(f"ok-{sid}")

    llm = FakeLLM([{"steps": [step("a"), step("b"), step("c", ["b"])]}], worker=worker)
    orch = make(tmp_path, llm)
    state = await orch.run("goal")
    assert state.status == "partial"
    assert state.steps["b"].status is StepStatus.FAILED
    assert state.steps["c"].status is StepStatus.SKIPPED

    broken["b"] = False
    llm.step_calls.clear()
    resumed = await orch.resume(state.run_id)
    assert resumed.status == "done"
    assert sorted(llm.step_calls) == ["b", "c"]  # 'a' was not run again


async def test_declined_approval_skips_step(tmp_path: Path) -> None:
    llm = FakeLLM([{"steps": [step("a", requires_approval=True), step("b")]}])
    state = await make(tmp_path, llm, approve=False).run("goal")
    assert state.steps["a"].status is StepStatus.SKIPPED
    assert state.steps["b"].status is StepStatus.DONE
    assert state.status == "partial"


async def test_side_effect_tool_is_blocked_when_declined(tmp_path: Path) -> None:
    def worker(messages: list[dict[str, Any]], tools: Any) -> Any:
        if len(messages) == 1:
            return tool_response(("t1", "write_file", {"path": "x.txt", "content": "hi"}))
        tool_result = messages[-1]["content"][0]
        assert tool_result["is_error"] is True
        return text_response("could not write")

    llm = FakeLLM([{"steps": [step("a", tools=["write_file"])]}], worker=worker)
    state = await make(tmp_path, llm, approve=False).run("goal")
    assert state.steps["a"].status is StepStatus.DONE
    assert not (tmp_path / "ws" / "x.txt").exists()


async def test_approved_step_does_not_ask_again_for_its_tools(tmp_path: Path) -> None:
    def worker(messages: list[dict[str, Any]], tools: Any) -> Any:
        if len(messages) == 1:
            return tool_response(("t1", "write_file", {"path": "x.txt", "content": "hi"}))
        return text_response("saved")

    llm = FakeLLM(
        [{"steps": [step("save", tools=["write_file"], requires_approval=True)]}], worker=worker
    )
    orch = make(tmp_path, llm)
    state = await orch.run("goal")
    assert state.steps["save"].status is StepStatus.DONE
    assert len(orch.approver.requests) == 1  # type: ignore[attr-defined]
    assert (tmp_path / "ws" / "x.txt").read_text() == "hi"


async def test_planner_self_corrects_an_invalid_plan(tmp_path: Path) -> None:
    cyclic = {"steps": [step("a", ["b"]), step("b", ["a"])]}
    llm = FakeLLM([cyclic, {"steps": [step("a")]}])
    state = await make(tmp_path, llm).run("goal")
    assert state.status == "done"


async def test_planner_gives_up_after_repeated_invalid_plans(tmp_path: Path) -> None:
    bad = {"steps": [step("a", tools=["no_such_tool"])]}
    llm = FakeLLM([bad, bad])
    with pytest.raises(PlanningError):
        await make(tmp_path, llm).run("goal")
