"""ClaudeClient against a mocked Messages API.

The real Anthropic SDK is used end to end: it builds and sends the HTTP request, and parses
the response, but the transport is an in-process fake server (httpx2.MockTransport). So these
tests catch request parameters the SDK rejects or serializes differently, response shapes it
parses differently, and content blocks that don't survive being sent back to the API.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anthropic
import httpx2  # the HTTP client the Anthropic SDK is built on
import pytest

from orchestrator.approval import AutoApprover
from orchestrator.checkpoint import FileCheckpointStore
from orchestrator.config import Settings
from orchestrator.executor import SYNTH_SYSTEM, Orchestrator
from orchestrator.llm import FALLBACK_BETA, ClaudeClient, RefusalError
from orchestrator.tools import build_default_registry

Reply = Callable[[dict[str, Any]], dict[str, Any] | httpx2.Response]


class FakeMessagesAPI:
    """Records each request body and answers with whatever `reply` returns."""

    def __init__(self, reply: Reply) -> None:
        self.reply = reply
        self.requests: list[dict[str, Any]] = []
        self.headers: list[httpx2.Headers] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/messages"
        body = json.loads(request.content)
        self.requests.append(body)
        self.headers.append(request.headers)
        out = self.reply(body)
        return out if isinstance(out, httpx2.Response) else httpx2.Response(200, json=out)

    def client(self, **settings: Any) -> ClaudeClient:
        sdk = anthropic.AsyncAnthropic(
            api_key="test-key",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle)),
        )
        return ClaudeClient(Settings(**settings), client=sdk)


def message(content: list[dict[str, Any]], stop_reason: str = "end_turn",
            tokens: tuple[int, int] = (10, 5), **extra: Any) -> dict[str, Any]:
    return {
        "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": content, "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": tokens[0], "output_tokens": tokens[1]}, **extra,
    }


def text(t: str) -> dict[str, Any]:
    return {"type": "text", "text": t}


SCHEMA = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
TOOL = {"name": "calculator", "description": "Arithmetic.",
        "input_schema": {"type": "object", "properties": {"expression": {"type": "string"}}}}


async def test_request_carries_model_effort_schema_tools_and_fallback() -> None:
    api = FakeMessagesAPI(lambda body: message([text('{"x": 1}')]))
    llm = api.client(model="claude-opus-5-5", effort="medium", max_tokens=1234)

    response = await llm.create(
        system="be brief", messages=[{"role": "user", "content": "hi"}],
        tools=[TOOL], output_schema=SCHEMA,
    )
    assert response.content[0].text == '{"x": 1}'

    body = api.requests[0]
    assert body["model"] == "claude-opus-5-5"
    assert body["max_tokens"] == 1234
    assert body["system"] == "be brief"
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert body["output_config"] == {
        "effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA},
    }
    assert body["tools"] == [TOOL]
    assert body["fallbacks"] == "default"
    assert FALLBACK_BETA in api.headers[0]["anthropic-beta"]
    # The key goes in a header (which one depends on the SDK version), never in the body.
    sent = api.headers[0]
    bearer = sent.get("authorization", "").removeprefix("Bearer ")
    assert "test-key" in (sent.get("x-api-key"), bearer)
    assert "test-key" not in json.dumps(body)


async def test_optional_fields_are_left_out() -> None:
    api = FakeMessagesAPI(lambda body: message([text("ok")]))
    await api.client().create(system="s", messages=[{"role": "user", "content": "hi"}])
    body = api.requests[0]
    assert "tools" not in body
    assert body["output_config"] == {"effort": "high"}  # no format without a schema


async def test_usage_adds_up_across_calls() -> None:
    sizes = iter([(100, 20), (40, 7)])
    api = FakeMessagesAPI(lambda body: message([text("ok")], tokens=next(sizes)))
    llm = api.client()
    for _ in range(2):
        await llm.create(system="s", messages=[{"role": "user", "content": "hi"}])
    assert llm.usage == {"input_tokens": 140, "output_tokens": 27}


async def test_refusal_raises_with_its_category() -> None:
    api = FakeMessagesAPI(lambda body: message(
        [], stop_reason="refusal", stop_details={"type": "refusal", "category": "cyber"},
    ))
    llm = api.client()
    with pytest.raises(RefusalError, match="cyber"):
        await llm.create(system="s", messages=[{"role": "user", "content": "hi"}])
    assert llm.usage["input_tokens"] == 10  # a refused call still costs tokens


@pytest.mark.parametrize(("status", "error"), [
    (401, anthropic.AuthenticationError),  # the CLI turns this into a sign-in hint
    (529, anthropic.APIStatusError),
])
async def test_api_errors_reach_the_caller(status: int, error: type[Exception]) -> None:
    api = FakeMessagesAPI(lambda body: httpx2.Response(
        status, json={"type": "error", "error": {"type": "error", "message": "nope"}},
    ))
    with pytest.raises(error):
        await api.client().create(system="s", messages=[{"role": "user", "content": "hi"}])


async def test_full_run_through_the_messages_api(tmp_path: Path) -> None:
    """Plan, a step that thinks and calls a tool, a second step, and the final synthesis,
    all with Claude-shaped responses. The thinking block (with its signature) and the
    tool call must be sent back to the API unchanged on the next turn."""
    plan = {"steps": [
        {"id": "calc", "task": "Work out 6*7.", "depends_on": [], "tools": ["calculator"],
         "requires_approval": False},
        {"id": "report", "task": "Report the result.", "depends_on": ["calc"], "tools": [],
         "requires_approval": False},
    ]}

    def reply(body: dict[str, Any]) -> dict[str, Any]:
        if "format" in body["output_config"]:
            return message([text(json.dumps(plan))])
        if body["system"] == SYNTH_SYSTEM:
            return message([text("The answer is 42.")])
        first = body["messages"][0]["content"]
        if "Your step (calc)" in first and len(body["messages"]) == 1:
            return message([
                {"type": "thinking", "thinking": "Use the calculator.", "signature": "sig-123"},
                {"type": "tool_use", "id": "toolu_1", "name": "calculator",
                 "input": {"expression": "6*7"}},
            ], stop_reason="tool_use")
        if "Your step (calc)" in first:
            return message([text("6*7 = 42")])
        return message([text("Result: 42")])

    api = FakeMessagesAPI(reply)
    orch = Orchestrator(
        llm=api.client(),
        tools=build_default_registry(tmp_path / "ws"),
        store=FileCheckpointStore(tmp_path / "ckpt"),
        approver=AutoApprover(True),
        settings=Settings(step_max_retries=0, step_timeout_s=10),
    )
    state = await orch.run("What is 6*7?")

    assert state.status == "done"
    assert state.final_answer == "The answer is 42."
    assert state.steps["calc"].result == "6*7 = 42"
    assert len(api.requests) == 5  # plan, calc x2, report, synthesis
    assert state.usage == {"input_tokens": 50, "output_tokens": 25}

    # The second calc request replays the assistant turn and adds the tool result.
    follow_up = next(r for r in api.requests if len(r["messages"]) == 3)
    assistant, tool_result = follow_up["messages"][1], follow_up["messages"][2]
    assert assistant["role"] == "assistant"
    thinking, tool_use = assistant["content"]
    assert thinking == {"type": "thinking", "thinking": "Use the calculator.",
                        "signature": "sig-123"}
    assert tool_use == {"type": "tool_use", "id": "toolu_1", "name": "calculator",
                        "input": {"expression": "6*7"}}
    assert tool_result == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "42"},
    ]}
    assert follow_up["tools"][0]["name"] == "calculator"

    # The dependent step saw the earlier result; the trace counted Claude's tokens.
    report = next(r for r in api.requests if "Your step (report)" in r["messages"][0]["content"])
    assert "6*7 = 42" in report["messages"][0]["content"]
    llm_spans = [s for s in state.trace if s.kind == "llm"]
    assert len(llm_spans) == 5
    assert all(s.attrs["model"] == "claude-opus-5-5" for s in llm_spans)
    assert sum(s.attrs["input_tokens"] for s in llm_spans) == 50
