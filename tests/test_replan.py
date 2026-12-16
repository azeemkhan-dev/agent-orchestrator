"""Re-planning: a step that fails for good is replaced, with its dependents, by new steps."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fakes import FakeLLM, step, step_task, text_response

from orchestrator.approval import AutoApprover
from orchestrator.checkpoint import FileCheckpointStore, RunState, StepStatus
from orchestrator.config import Settings
from orchestrator.executor import Orchestrator
from orchestrator.planner import REPLAN_RULES
from orchestrator.tools import build_default_registry


class PlannerLog(FakeLLM):
    """FakeLLM that also keeps every planner call's system prompt and first message."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.planner_calls: list[tuple[str, str]] = []

    async def create(self, **kwargs: Any) -> Any:
        if kwargs.get("output_schema") is not None:
            self.planner_calls.append((kwargs["system"], kwargs["messages"][0]["content"]))
        return await super().create(**kwargs)


def failing(*bad: str) -> Any:
    """A worker that fails every attempt of the given steps and answers 'ok <id>' otherwise."""

    def worker(messages: list[dict[str, Any]], tools: Any) -> Any:
        step_id = step_task(messages)
        if step_id in bad:
            raise RuntimeError(f"{step_id} is broken")
        return text_response(f"ok {step_id}")

    return worker


def make(
    tmp_path: Path, llm: FakeLLM, approver: AutoApprover | None = None, **settings: Any
) -> Orchestrator:
    return Orchestrator(
        llm=llm,
        tools=build_default_registry(tmp_path / "ws"),
        store=FileCheckpointStore(tmp_path / "ckpt"),
        approver=approver or AutoApprover(),
        settings=Settings(**{"step_max_retries": 0, "step_timeout_s": 5, **settings}),
    )


# fetch ─┬─> parse (fails) ──> report
#        └─> count
PLAN = {"steps": [step("fetch"), step("parse", ["fetch"]), step("report", ["parse"]),
                  step("count", ["fetch"])]}


async def test_a_failed_step_and_its_dependents_are_replaced(tmp_path: Path) -> None:
    repair = {"steps": [step("parse_simple", ["fetch"]), step("report_2", ["parse_simple"])]}
    llm = PlannerLog([PLAN, repair], failing("parse"))
    state = await make(tmp_path, llm).run("goal")

    assert state.status == "done"
    assert state.plan is not None
    assert [s.id for s in state.plan.steps] == ["fetch", "count", "parse_simple", "report_2"]
    assert all(r.status is StepStatus.DONE for r in state.steps.values())
    assert llm.step_calls.count("fetch") == 1  # finished work is not redone
    assert "report" not in llm.step_calls  # removed before it could start

    [replan] = state.replans
    assert replan.failed_step == "parse"
    assert replan.error == "RuntimeError: parse is broken"
    assert [s.id for s in replan.removed] == ["parse", "report"]
    assert replan.records["parse"].status is StepStatus.FAILED
    assert replan.added == ["parse_simple", "report_2"]

    system, situation = llm.planner_calls[1]
    assert system.endswith(REPLAN_RULES)
    assert "Failed step: parse" in situation and "parse is broken" in situation
    assert "- fetch (general): do fetch\n  Result: ok fetch" in situation
    assert "Removed with it, because they depended on it:\n- report" in situation


async def test_the_planner_sees_the_guidance_that_was_tried(tmp_path: Path) -> None:
    llm = PlannerLog([PLAN, {"steps": []}], failing("parse"))
    await make(tmp_path, llm, AutoApprover(answer="try the XML parser")).run("goal")
    assert "guidance, which was tried too: try the XML parser" in llm.planner_calls[1][1]


async def test_when_the_planner_gives_up_dependents_are_skipped(tmp_path: Path) -> None:
    llm = FakeLLM([PLAN, {"steps": []}], failing("parse"))
    state = await make(tmp_path, llm).run("goal")
    assert state.status == "partial"
    assert state.steps["parse"].status is StepStatus.FAILED
    assert state.steps["report"].status is StepStatus.SKIPPED
    assert state.steps["count"].status is StepStatus.DONE
    assert state.replans[0].added == []
    assert state.replans[0].note == "the planner found no other way to do this"


async def test_a_planner_error_leaves_the_plan_as_it_was(tmp_path: Path) -> None:
    llm = FakeLLM([PLAN], failing("parse"))  # no second plan: the re-planning call raises
    state = await make(tmp_path, llm).run("goal")
    assert state.status == "partial"
    assert state.steps["report"].status is StepStatus.SKIPPED
    assert state.replans[0].note.startswith("re-planning failed")


async def test_replans_are_capped_per_run(tmp_path: Path) -> None:
    # The replacement fails too; with the default cap of 1 there is no second repair.
    llm = FakeLLM([PLAN, {"steps": [step("parse_2", ["fetch"])]}, {"steps": []}],
                  failing("parse", "parse_2"))
    state = await make(tmp_path, llm).run("goal")
    assert len(state.replans) == 1
    assert state.steps["parse_2"].status is StepStatus.FAILED
    assert len(llm.plans) == 1  # the third plan was never asked for


async def test_replanning_can_be_turned_off(tmp_path: Path) -> None:
    llm = FakeLLM([PLAN, {"steps": [step("parse_2", ["fetch"])]}], failing("parse"))
    state = await make(tmp_path, llm, max_replans=0).run("goal")
    assert state.replans == []
    assert state.steps["report"].status is StepStatus.SKIPPED
    assert len(llm.plans) == 1


async def test_an_invalid_replacement_goes_back_for_correction(tmp_path: Path) -> None:
    reuses_removed = {"steps": [step("report", ["parse"])]}  # removed id and removed dependency
    llm = PlannerLog([PLAN, reuses_removed, {"steps": [step("report_2", ["fetch"])]}],
                     failing("parse"))
    state = await make(tmp_path, llm).run("goal")
    assert state.status == "done"
    assert state.replans[0].added == ["report_2"]


async def test_other_branches_keep_running_while_the_planner_works(tmp_path: Path) -> None:
    # "slow" starts with "parse" and is still running when the re-planning call is made.
    plan = {"steps": [step("parse"), step("slow"), step("after", ["parse"])]}
    finished_before_replan: list[bool] = []

    class SlowPlanner(PlannerLog):
        async def create(self, **kwargs: Any) -> Any:
            if kwargs.get("output_schema") is not None and self.planner_calls:
                finished_before_replan.append("slow" in self.step_calls and self.active == 0)
            return await super().create(**kwargs)

    def worker(messages: list[dict[str, Any]], tools: Any) -> Any:
        if step_task(messages) == "parse":
            raise RuntimeError("broken")
        return text_response("ok")

    llm = SlowPlanner([plan, {"steps": [step("after_2")]}], worker)
    orch = make(tmp_path, llm)
    original = llm.create

    async def slow_steps(**kwargs: Any) -> Any:
        if kwargs.get("output_schema") is None and "Your step (slow)" in str(kwargs["messages"]):
            await asyncio.sleep(0.3)
        return await original(**kwargs)

    llm.create = slow_steps  # type: ignore[method-assign]
    state = await orch.run("goal")
    assert state.status == "done"
    assert finished_before_replan == [False]  # the planner ran while "slow" was still going


async def test_old_checkpoints_without_replans_still_load() -> None:
    state = RunState.model_validate({"run_id": "r1", "goal": "g"})
    assert state.replans == []
