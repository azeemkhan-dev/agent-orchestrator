"""Gemini adapter tests against a fake google-genai client (offline, no key needed)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors as genai_errors
from google.genai import types

from orchestrator.approval import AutoApprover
from orchestrator.checkpoint import FileCheckpointStore
from orchestrator.config import Settings
from orchestrator.executor import Orchestrator
from orchestrator.gemini import Block, GeminiClient, to_gemini_contents
from orchestrator.llm import RefusalError
from orchestrator.tools import build_default_registry

SETTINGS = Settings(provider="gemini", model="gemini-test", step_max_retries=0)


def reply(*parts: types.Part, finish: types.FinishReason = types.FinishReason.STOP) -> Any:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=list(parts)), finish_reason=finish
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=10, candidates_token_count=5
        ),
    )


class FakeGenai:
    """Mimics `client.aio.models.generate_content`, replaying scripted results."""

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=self._generate))

    async def _generate(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def client(script: list[Any]) -> tuple[GeminiClient, FakeGenai]:
    fake = FakeGenai(script)
    return GeminiClient(SETTINGS, client=fake, backoff_s=0), fake  # type: ignore[arg-type]


async def test_tool_call_round_trip_keeps_call_ids_and_names() -> None:
    llm, fake = client([
        reply(types.Part(function_call=types.FunctionCall(
            id="g1", name="calculator", args={"expression": "2+2"}))),
        reply(types.Part.from_text(text="4")),
    ])
    tools = build_default_registry(Path(".")).api_schemas(["calculator"])
    first = await llm.create(system="s", messages=[{"role": "user", "content": "hi"}], tools=tools)
    assert first.stop_reason == "tool_use"
    call = first.content[0]
    assert (call.type, call.name, call.input) == ("tool_use", "calculator", {"expression": "2+2"})

    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": first.content},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call.id, "content": "4"}]},
    ]
    second = await llm.create(system="s", messages=messages, tools=tools)
    assert second.stop_reason == "end_turn" and second.content[0].text == "4"

    sent = fake.calls[1]["contents"]
    assert [c.role for c in sent] == ["user", "model", "user"]
    response = sent[2].parts[0].function_response
    assert (response.name, response.id, response.response) == ("calculator", "g1", {"output": "4"})
    assert fake.calls[1]["config"].tools[0].function_declarations[0].name == "calculator"
    assert llm.usage == {"input_tokens": 20, "output_tokens": 10}


def test_error_results_and_plain_text_translate() -> None:
    raw = types.Part(function_call=types.FunctionCall(name="write_file", args={}))
    call = Block(type="tool_use", raw=raw, id="call_1", name="write_file")
    contents = to_gemini_contents([
        {"role": "user", "content": "plan this"},
        {"role": "assistant", "content": [call]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_1", "content": "declined",
             "is_error": True}]},
    ])
    assert contents[0].parts[0].text == "plan this"
    response = contents[2].parts[0].function_response
    assert (response.name, response.id, response.response) == (
        "write_file", None, {"error": "declined"})


async def test_structured_output_sets_json_schema() -> None:
    llm, fake = client([reply(types.Part.from_text(text='{"steps": []}'))])
    schema = {"type": "object"}
    await llm.create(system="s", messages=[{"role": "user", "content": "x"}], output_schema=schema)
    config = fake.calls[0]["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == schema


async def test_rate_limit_is_retried() -> None:
    limited = genai_errors.ClientError(429, {"error": {"message": "quota", "status": "RESOURCE"}})
    llm, fake = client([limited, limited, reply(types.Part.from_text(text="ok"))])
    result = await llm.create(system="s", messages=[{"role": "user", "content": "x"}])
    assert result.content[0].text == "ok" and len(fake.calls) == 3


async def test_non_retryable_error_is_raised() -> None:
    bad = genai_errors.ClientError(400, {"error": {"message": "bad", "status": "INVALID"}})
    llm, _ = client([bad])
    with pytest.raises(genai_errors.ClientError):
        await llm.create(system="s", messages=[{"role": "user", "content": "x"}])


async def test_safety_block_becomes_refusal() -> None:
    llm, _ = client([reply(types.Part.from_text(text=""), finish=types.FinishReason.SAFETY)])
    with pytest.raises(RefusalError):
        await llm.create(system="s", messages=[{"role": "user", "content": "x"}])


async def test_thought_parts_are_kept_but_not_treated_as_text() -> None:
    llm, _ = client([
        reply(types.Part(text="thinking...", thought=True), types.Part.from_text(text="answer"))
    ])
    result = await llm.create(system="s", messages=[{"role": "user", "content": "x"}])
    assert [b.type for b in result.content] == ["thinking", "text"]


async def test_full_orchestrator_run_on_gemini(tmp_path: Path) -> None:
    plan = '{"steps": [{"id": "calc", "task": "add", "depends_on": [], ' \
           '"tools": ["calculator"], "requires_approval": false}]}'
    llm, _ = client([
        reply(types.Part.from_text(text=plan)),
        reply(types.Part(function_call=types.FunctionCall(
            name="calculator", args={"expression": "40+2"}))),
        reply(types.Part.from_text(text="The sum is 42")),
        reply(types.Part.from_text(text="Final: 42")),
    ])
    orch = Orchestrator(
        llm=llm,
        tools=build_default_registry(tmp_path / "ws"),
        store=FileCheckpointStore(tmp_path / "ckpt"),
        approver=AutoApprover(True),
        settings=SETTINGS,
    )
    state = await orch.run("what is 40+2")
    assert state.status == "done"
    assert state.steps["calc"].result == "The sum is 42"
    assert state.final_answer == "Final: 42"
