"""Tracing: the span tree of a run, timing, errors, persistence, and the exports."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fakes import FakeLLM, step, step_task, text_response, tool_response

from orchestrator.approval import AutoApprover
from orchestrator.checkpoint import FileCheckpointStore
from orchestrator.config import Settings
from orchestrator.executor import Orchestrator
from orchestrator.tools import build_default_registry
from orchestrator.tracing import (
    Span,
    Tracer,
    format_tree,
    span,
    summarize,
    to_chrome_trace,
    usage_of,
    use_tracer,
)


def with_usage(response: SimpleNamespace, tokens_in: int, tokens_out: int) -> SimpleNamespace:
    response.usage = SimpleNamespace(input_tokens=tokens_in, output_tokens=tokens_out)
    return response


def worker(messages: list[dict[str, Any]], tools: Any) -> Any:
    """Step 'c' calls the calculator once; every other call just answers."""
    sid = step_task(messages)
    if sid == "c" and len(messages) == 1:
        return with_usage(tool_response(("t1", "calculator", {"expression": "6*7"})), 30, 8)
    if sid == "boom":
        raise RuntimeError("kaput")
    return with_usage(text_response(f"ok-{sid}"), 20, 4)


def orchestrator(tmp_path: Path, llm: FakeLLM, **settings: Any) -> Orchestrator:
    return Orchestrator(
        llm=llm,
        tools=build_default_registry(tmp_path / "ws"),
        store=FileCheckpointStore(tmp_path / "ckpt"),
        approver=AutoApprover(True),
        settings=Settings(**{"step_max_retries": 0, "step_timeout_s": 5, **settings}),
    )


def one(spans: list[Span], kind: str, name: str | None = None) -> Span:
    found = [s for s in spans if s.kind == kind and (name is None or s.name == name)]
    assert len(found) == 1, (kind, name, [s.name for s in found])
    return found[0]


PLAN = {"steps": [step("a"), step("b"), step("c", ["a", "b"], tools=["calculator"])]}


async def test_span_tree_of_a_run(tmp_path: Path) -> None:
    state = await orchestrator(tmp_path, FakeLLM([PLAN], worker=worker, delay=0.05)).run("goal")
    trace = state.trace
    assert all(s.end is not None and s.end >= s.start for s in trace)

    run = one(trace, "run")
    assert run.parent_id is None and run.attrs["status"] == "done"
    plan = one(trace, "plan")
    assert plan.parent_id == run.id and plan.attrs["steps"] == 3
    assert [s.kind for s in trace if s.parent_id == plan.id] == ["llm"]  # the planning call

    steps = {s.name: s for s in trace if s.kind == "step"}
    assert set(steps) == {"a", "b", "c"}
    assert all(s.parent_id == run.id and s.attrs["status"] == "done" for s in steps.values())
    # a and b ran in parallel; c started only after both finished.
    a, b, c = steps["a"], steps["b"], steps["c"]
    assert a.start < b.end and b.start < a.end
    assert c.start >= max(a.end or 0, b.end or 0)

    attempt = next(s for s in trace if s.kind == "attempt" and s.parent_id == c.id)
    calls = [s for s in trace if s.parent_id == attempt.id]
    assert [s.kind for s in sorted(calls, key=lambda s: s.start)] == ["llm", "tool", "llm"]
    tool = one(trace, "tool", "calculator")
    assert tool.attrs["is_error"] is False and "6*7" in tool.attrs["args"]
    first_llm = min((s for s in calls if s.kind == "llm"), key=lambda s: s.start)
    assert (first_llm.attrs["input_tokens"], first_llm.attrs["output_tokens"]) == (30, 8)
    assert first_llm.attrs["stop_reason"] == "tool_use"

    assert one(trace, "synthesis").parent_id == run.id


async def test_failed_step_and_timeout_are_marked(tmp_path: Path) -> None:
    async def slow(messages: list[dict[str, Any]], tools: Any) -> Any:
        await asyncio.sleep(10)

    def mixed(messages: list[dict[str, Any]], tools: Any) -> Any:
        if step_task(messages) == "slow":
            return slow(messages, tools)
        return worker(messages, tools)

    class AwaitingLLM(FakeLLM):
        async def create(self, **kwargs: Any) -> Any:
            response = await super().create(**kwargs)
            return await response if asyncio.iscoroutine(response) else response

    llm = AwaitingLLM([{"steps": [step("boom"), step("slow"), step("ok")]}], worker=mixed)
    state = await orchestrator(tmp_path, llm, step_timeout_s=0.2).run("goal")
    trace = state.trace

    boom = one(trace, "step", "boom")
    assert boom.status == "error" and "kaput" in (boom.error or "")
    slow_step = one(trace, "step", "slow")
    assert slow_step.status == "error" and "timed out" in (slow_step.error or "")
    slow_attempt = next(s for s in trace if s.kind == "attempt" and s.parent_id == slow_step.id)
    assert slow_attempt.status == "error" and "TimeoutError" in (slow_attempt.error or "")
    assert any(s.kind == "llm" and s.status == "cancelled" for s in trace)
    assert one(trace, "step", "ok").status == "ok"
    assert summarize(trace)["errors"] >= 2


async def test_trace_is_checkpointed_and_resume_adds_to_it(tmp_path: Path) -> None:
    broken = {"b": True}

    def flaky(messages: list[dict[str, Any]], tools: Any) -> Any:
        if broken.get(step_task(messages)):
            raise RuntimeError("boom")
        return text_response("ok")

    plan = {"steps": [step("a"), step("b")]}
    first = await orchestrator(tmp_path, FakeLLM([plan], worker=flaky)).run("goal")
    saved = await FileCheckpointStore(tmp_path / "ckpt").load(first.run_id)
    assert saved is not None and saved.trace == first.trace
    assert one(saved.trace, "run").end is not None  # the closed root span was saved

    broken["b"] = False
    resumed = await orchestrator(tmp_path, FakeLLM([], worker=flaky)).resume(first.run_id)
    roots = [s for s in resumed.trace if s.parent_id is None]
    assert [r.name for r in roots] == ["run", "resume"]
    b_steps = [s for s in resumed.trace if s.kind == "step" and s.name == "b"]
    assert [s.status for s in b_steps] == ["error", "ok"]
    rerun = [s.name for s in resumed.trace if s.kind == "step" and s.start > roots[1].start]
    assert rerun == ["b"]  # 'a' was already done, so the resume did not run it again


async def test_spans_without_a_tracer_record_nothing() -> None:
    async with span("loose", "tool") as s:
        pass
    assert s.end is not None  # still timed, just not collected

    collected: list[Span] = []
    ended: list[str] = []
    async with use_tracer(Tracer(collected, on_end=lambda sp: ended.append(sp.name))):
        async with span("outer", "step"):
            async with span("inner", "tool"):
                pass
    assert [s.name for s in collected] == ["outer", "inner"]
    assert collected[1].parent_id == collected[0].id
    assert ended == ["inner", "outer"]


def test_usage_of_reads_sdk_objects_and_plain_dicts() -> None:
    sdk = SimpleNamespace(usage=SimpleNamespace(input_tokens=12, output_tokens=3))
    assert usage_of(sdk) == {"input_tokens": 12, "output_tokens": 3}
    assert usage_of(SimpleNamespace(usage={"input_tokens": 5, "output_tokens": 1})) == {
        "input_tokens": 5, "output_tokens": 1,
    }
    assert usage_of(SimpleNamespace()) == {}


async def test_exports(tmp_path: Path) -> None:
    state = await orchestrator(tmp_path, FakeLLM([PLAN], worker=worker)).run("goal")

    chrome = json.loads(json.dumps(to_chrome_trace(state.trace, "demo")))
    lanes = {e["args"]["name"] for e in chrome["traceEvents"] if e.get("name") == "thread_name"}
    assert lanes == {"orchestrator", "a", "b", "c"}
    spans = [e for e in chrome["traceEvents"] if e["ph"] == "X"]
    assert len(spans) == len(state.trace)
    assert all(e["ts"] >= 0 and e["dur"] >= 0 for e in spans)

    tree = format_tree(state.trace)
    assert tree.splitlines()[0].split()[-1] == "run"
    assert "tool: calculator" in tree and "step: c" in tree and "30 in / 8 out" in tree

    totals = summarize(state.trace)
    assert totals["tool_calls"] == 1 and totals["llm_calls"] == len(
        [s for s in state.trace if s.kind == "llm"]
    )
    assert totals["input_tokens"] >= 30 + 20 * 3


async def test_trace_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                         capsys: pytest.CaptureFixture[str]) -> None:
    from orchestrator.cli import main

    state = await orchestrator(tmp_path, FakeLLM([PLAN], worker=worker)).run("goal")
    monkeypatch.setenv("ORCH_CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.delenv("ORCH_REDIS_URL", raising=False)
    out = tmp_path / "trace.json"

    assert await asyncio.to_thread(main, ["trace", state.run_id, "--chrome", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "LLM calls" in printed and "calculator" in printed
    assert json.loads(out.read_text(encoding="utf-8"))["traceEvents"]
    assert await asyncio.to_thread(main, ["trace", "nosuchrun"]) == 1


def test_trace_endpoint(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from test_web import read_events

    from orchestrator.web import create_app

    settings = Settings(step_max_retries=0, checkpoint_dir=tmp_path / "ckpt",
                        memory_dir=tmp_path / "mem")
    llm = FakeLLM([PLAN], worker=worker)
    with TestClient(create_app(settings, tmp_path / "ws", llm_factory=lambda s: llm)) as client:
        assert client.get("/").headers["cache-control"] == "no-cache"  # never a stale page
        run_id = client.post("/api/runs", json={"goal": "build it"}).json()["run_id"]
        events = read_events(client, run_id)
        assert any(e["kind"] == "span" for e in events)
        trace = client.get(f"/api/runs/{run_id}/trace")
        assert trace.status_code == 200
        assert any(e.get("cat") == "tool" for e in trace.json()["traceEvents"])
        assert client.get("/api/runs/nosuchrun/trace").status_code == 404
        assert client.get("/api/runs/bad..id/trace").status_code == 404
