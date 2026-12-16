"""Worker roles: the planner assigns specialists, and each role limits the step's tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fakes import FakeLLM, step, text_response

from orchestrator.approval import AutoApprover
from orchestrator.checkpoint import FileCheckpointStore
from orchestrator.config import Settings
from orchestrator.dag import Plan
from orchestrator.executor import ASK_HUMAN, STEP_SYSTEM, Orchestrator
from orchestrator.planner import PLAN_SCHEMA
from orchestrator.roles import ROLES, allowed_tools, check_roles, role_catalog
from orchestrator.tools import build_default_registry

TOOLS = {"calculator", "python_syntax_check", "read_file", "write_file", "list_files"}


def make(tmp_path: Path, llm: FakeLLM) -> Orchestrator:
    return Orchestrator(
        llm=llm,
        tools=build_default_registry(tmp_path / "ws"),
        store=FileCheckpointStore(tmp_path / "ckpt"),
        approver=AutoApprover(True),
        settings=Settings(step_max_retries=0, step_timeout_s=5),
    )


def test_a_step_without_a_role_is_general() -> None:
    # Plans checkpointed before roles existed must still load and resume.
    plan = Plan.model_validate({"steps": [step("a")]})
    assert plan.steps[0].role == "general"
    assert check_roles(plan, TOOLS) == []


def test_the_plan_schema_requires_a_known_role() -> None:
    item = PLAN_SCHEMA["properties"]["steps"]["items"]
    assert "role" in item["required"]
    assert item["properties"]["role"]["enum"] == list(ROLES)


def test_a_reviewer_may_not_write_files() -> None:
    plan = Plan.model_validate(
        {"steps": [step("review", tools=["read_file", "write_file"], role="reviewer")]}
    )
    errors = check_roles(plan, TOOLS)
    assert len(errors) == 1
    assert "'review' is a reviewer and may not use 'write_file'" in errors[0]


def test_an_unknown_role_is_reported() -> None:
    plan = Plan.model_validate({"steps": [step("a", role="manager")]})
    assert "unknown role 'manager'" in check_roles(plan, TOOLS)[0]


def test_role_tools_are_limited_to_registered_tools() -> None:
    # search_docs only exists when a document index was ingested.
    assert "search_docs" not in allowed_tools("researcher", TOOLS)
    assert "search_docs" in allowed_tools("researcher", TOOLS | {"search_docs"})
    assert allowed_tools("general", TOOLS) == TOOLS
    catalog = role_catalog(TOOLS)
    assert "search_docs" not in catalog
    reviewer_line = next(line for line in catalog.splitlines() if line.startswith("- reviewer:"))
    assert "read_file" in reviewer_line and "write_file" not in reviewer_line


async def test_a_role_violation_goes_back_to_the_planner(tmp_path: Path) -> None:
    bad = {"steps": [step("code", role="coder"),
                     step("review", ["code"], tools=["write_file"], role="reviewer")]}
    good = {"steps": [step("code", tools=["write_file"], role="coder"),
                      step("review", ["code"], tools=["read_file"], role="reviewer")]}
    llm = FakeLLM([bad, good])
    state = await make(tmp_path, llm).run("write and review a function")
    assert state.status == "done"
    assert state.plan is not None
    assert [(s.id, s.role) for s in state.plan.steps] == [("code", "coder"), ("review", "reviewer")]


async def test_each_worker_gets_its_role_instructions(tmp_path: Path) -> None:
    plan = {"steps": [step("code", role="coder"), step("review", ["code"], role="reviewer"),
                      step("misc")]}
    llm = FakeLLM([plan])
    await make(tmp_path, llm).run("goal")
    assert llm.systems["code"].startswith(STEP_SYSTEM)
    assert "Your role: coder." in llm.systems["code"]
    assert "Your role: reviewer." in llm.systems["review"]
    assert llm.systems["misc"] == STEP_SYSTEM  # general adds nothing


async def test_every_role_keeps_ask_human(tmp_path: Path) -> None:
    offered: dict[str, list[str]] = {}

    def worker(messages: list[dict[str, Any]], tools: Any) -> Any:
        step_id = messages[0]["content"].split("Your step (", 1)[1].split(")", 1)[0]
        offered[step_id] = [t["name"] for t in tools or []]
        return text_response("ok")

    plan = {"steps": [step("review", tools=["read_file"], role="reviewer"),
                      step("write", role="writer")]}
    await make(tmp_path, FakeLLM([plan], worker)).run("goal")
    assert offered["review"] == ["read_file", ASK_HUMAN]
    assert offered["write"] == [ASK_HUMAN]


async def test_the_role_is_in_the_plan_event_and_the_trace(tmp_path: Path) -> None:
    events: list[tuple[str, str, str]] = []
    orch = make(tmp_path, FakeLLM([{"steps": [step("code", role="coder")]}]))
    orch._on_event = lambda *e: events.append(e)
    state = await orch.run("goal")
    assert ("plan", "code", "[coder] do code") in events
    spans = [s for s in state.trace if s.kind == "step"]
    assert spans[0].attrs["role"] == "coder"
