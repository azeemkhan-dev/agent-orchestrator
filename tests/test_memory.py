"""Long-term memory: runs and human answers are saved, and later runs recall them."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from fakes import FakeLLM, step, step_task, text_response, tool_response

from orchestrator.approval import AutoApprover
from orchestrator.checkpoint import FileCheckpointStore
from orchestrator.config import Settings
from orchestrator.executor import ASK_HUMAN, RECALL_MEMORY, Orchestrator
from orchestrator.memory import MAX_TEXT_CHARS, MemoryEntry, MemoryStore
from orchestrator.tools import build_default_registry


class RecordingLLM(FakeLLM):
    """FakeLLM that also keeps the planner's first message and every worker's first message."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.planner_prompts: list[str] = []
        self.worker_prompts: dict[str, str] = {}

    async def create(self, **kwargs: Any) -> Any:
        messages = kwargs["messages"]
        if kwargs.get("output_schema") is not None:
            self.planner_prompts.append(messages[0]["content"])
        elif "Your step (" in str(messages[0]["content"]):
            self.worker_prompts.setdefault(step_task(messages), messages[0]["content"])
        return await super().create(**kwargs)


def make(
    tmp_path: Path, llm: FakeLLM, memory: Any, approver: AutoApprover | None = None,
    **settings: Any,
) -> Orchestrator:
    return Orchestrator(
        llm=llm,
        tools=build_default_registry(tmp_path / "ws"),
        store=FileCheckpointStore(tmp_path / "ckpt"),
        approver=approver or AutoApprover(),
        settings=Settings(**{"step_max_retries": 0, "step_timeout_s": 5, **settings}),
        memory=memory,
    )


def entry(id: str, title: str, text: str, kind: Any = "run") -> MemoryEntry:
    return MemoryEntry(id=id, kind=kind, title=title, text=text, run_id=id)


# --- the store --------------------------------------------------------------------------


async def test_store_adds_replaces_searches_and_forgets(tmp_path: Path) -> None:
    memory = MemoryStore(tmp_path / "mem")
    assert await memory.search("anything") == []

    await memory.add(entry("r1", "Write an LRU cache in Python", "Used OrderedDict."))
    await memory.add(entry("r2", "Compare sorting algorithms", "Merge sort is O(n log n)."))
    await memory.add(entry("r1", "Write an LRU cache in Python", "Used a dict + linked list."))

    entries = await memory.all()
    assert [e.id for e in entries] == ["r2", "r1"]  # r1 was replaced, not duplicated
    assert entries[1].text == "Used a dict + linked list."

    found = await memory.search("LRU cache", k=1)
    assert [e.id for e in found] == ["r1"]

    assert await memory.forget("r1") is True
    assert await memory.forget("r1") is False
    assert await MemoryStore(tmp_path / "mem").search("LRU cache") == []  # read from disk
    assert await memory.clear() == 1


async def test_long_text_is_cut(tmp_path: Path) -> None:
    memory = MemoryStore(tmp_path / "mem")
    await memory.add(entry("r1", "goal", "x" * (MAX_TEXT_CHARS * 3)))
    [saved] = await memory.all()
    assert len(saved.text) <= MAX_TEXT_CHARS and saved.text.endswith("[truncated]")


def test_memory_does_not_need_the_rag_extra() -> None:
    # Importing memory loads BM25 from orchestrator.rag, which must not pull in Qdrant.
    code = "import sys, orchestrator.memory; print('qdrant_client' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# --- memory in runs ---------------------------------------------------------------------


async def test_a_finished_run_is_recalled_by_a_later_run(tmp_path: Path) -> None:
    memory = MemoryStore(tmp_path / "mem")
    first = await make(tmp_path, FakeLLM([{"steps": [step("a")]}]), memory).run(
        "Write a token bucket rate limiter"
    )
    [saved] = await memory.all()
    assert (saved.id, saved.kind, saved.text) == (first.run_id, "run", "FINAL ANSWER")

    llm = RecordingLLM([{"steps": [step("b")]}])
    second = await make(tmp_path, llm, memory).run("Add tests for the token bucket rate limiter")
    assert "Notes from earlier runs" in llm.planner_prompts[0]
    assert "Write a token bucket rate limiter" in llm.planner_prompts[0]
    assert "Write a token bucket rate limiter" in llm.worker_prompts["b"]
    assert "Write a token bucket rate limiter" in second.memory_notes


async def test_unrelated_memory_is_not_recalled(tmp_path: Path) -> None:
    memory = MemoryStore(tmp_path / "mem")
    await memory.add(entry("old", "Bake sourdough bread", "Proof overnight."))
    llm = RecordingLLM([{"steps": [step("a")]}])
    await make(tmp_path, llm, memory).run("Compute 2 + 2")
    assert "Notes from earlier runs" not in llm.planner_prompts[0]


async def test_human_answers_are_remembered(tmp_path: Path) -> None:
    memory = MemoryStore(tmp_path / "mem")

    def worker(messages: list[dict[str, Any]], tools: Any) -> Any:
        if len(messages) == 1:
            return tool_response(("q", ASK_HUMAN, {"question": "Which Python version?"}))
        return text_response("ok")

    approver = AutoApprover(answer="Python 3.12, with type hints")
    state = await make(tmp_path, FakeLLM([{"steps": [step("a")]}], worker=worker), memory,
                       approver).run("Write a CSV parser")
    answers = [e for e in await memory.all() if e.kind == "answer"]
    assert [(e.title, e.text, e.run_id) for e in answers] == [
        ("Which Python version?", "Python 3.12, with type hints", state.run_id)
    ]


async def test_recall_memory_tool(tmp_path: Path) -> None:
    memory = MemoryStore(tmp_path / "mem")
    await memory.add(entry("q1", "Which Python version?", "Python 3.12", kind="answer"))
    offered: list[str] = []

    def worker(messages: list[dict[str, Any]], tools: Any) -> Any:
        if len(messages) == 1:
            offered.extend(t["name"] for t in tools)
            return tool_response(("m", RECALL_MEMORY, {"query": "python version"}))
        return text_response(messages[-1]["content"][0]["content"])

    state = await make(tmp_path, FakeLLM([{"steps": [step("a")]}], worker=worker), memory).run(
        "Write a CSV parser"
    )
    assert offered == [RECALL_MEMORY, ASK_HUMAN]
    assert "Q: Which Python version?\nA: Python 3.12" in (state.steps["a"].result or "")


async def test_only_finished_runs_are_remembered(tmp_path: Path) -> None:
    memory = MemoryStore(tmp_path / "mem")
    broken = {"b": True}

    def worker(messages: list[dict[str, Any]], tools: Any) -> Any:
        if broken.get(step_task(messages)):
            raise RuntimeError("boom")
        return text_response("ok")

    llm = FakeLLM([{"steps": [step("a"), step("b")]}], worker=worker)
    orch = make(tmp_path, llm, memory, escalate_on_failure=False)
    state = await orch.run("goal")
    assert state.status == "partial"
    assert await memory.all() == []  # partial runs are not remembered
    broken["b"] = False
    state = await orch.resume(state.run_id)
    assert state.status == "done"
    assert [e.id for e in await memory.all()] == [state.run_id]


class BrokenMemory(MemoryStore):
    async def add(self, entry: MemoryEntry) -> None:
        raise OSError("disk full")


async def test_a_memory_failure_does_not_fail_the_run(tmp_path: Path) -> None:
    events: list[tuple[str, str]] = []
    orch = make(tmp_path, FakeLLM([{"steps": [step("a")]}]), BrokenMemory(tmp_path / "mem"))
    orch._on_event = lambda kind, subject, detail: events.append((kind, detail))
    state = await orch.run("goal")
    assert state.status == "done"
    assert ("memory", "could not save to memory: OSError: disk full") in events


async def test_without_a_memory_store_nothing_is_saved_or_offered(tmp_path: Path) -> None:
    offered: list[str] = []

    def worker(messages: list[dict[str, Any]], tools: Any) -> Any:
        offered.extend(t["name"] for t in tools or [])
        return text_response("ok")

    state = await make(tmp_path, FakeLLM([{"steps": [step("a")]}], worker=worker), None).run("g")
    assert state.status == "done" and state.memory_notes == ""
    assert RECALL_MEMORY not in offered
    assert not (tmp_path / "mem").exists()


async def test_recall_needs_more_than_one_shared_word(tmp_path: Path) -> None:
    memory = MemoryStore(tmp_path / "mem")
    await memory.add(entry("cache", "Write an LRU cache in Python", "Used OrderedDict."))
    assert await memory.search("Write a sorting function", min_shared=2) == []
    found = await memory.search("Write a thread-safe LRU cache", min_shared=2)
    assert [e.id for e in found] == ["cache"]
    assert [e.id for e in await memory.search("Write a sorting function")] == ["cache"]
