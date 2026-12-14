"""Gemini adapter: implements the same `LLM` protocol as `ClaudeClient`.

The orchestrator speaks one message format (content blocks: `text`, `tool_use`,
`tool_result`). This adapter translates that format to Gemini `Content`
objects on the way in, and Gemini responses back to content blocks on the way out,
so the planner and executor work unchanged with either provider.
"""

from __future__ import annotations

import asyncio
import itertools
import random
from dataclasses import dataclass, field
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from orchestrator.config import Settings
from orchestrator.llm import RefusalError

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_REFUSAL_REASONS = {
    types.FinishReason.SAFETY,
    types.FinishReason.PROHIBITED_CONTENT,
    types.FinishReason.BLOCKLIST,
    types.FinishReason.SPII,
    types.FinishReason.RECITATION,
}


@dataclass
class Block:
    """A content block in the orchestrator's format. `raw` keeps the original Gemini part,
    which is sent back unchanged (Gemini requires thought signatures to round-trip)."""

    type: str  # "text" | "tool_use" | "thinking"
    raw: types.Part
    text: str = ""
    id: str = ""
    name: str = ""
    input: dict[str, Any] = field(default_factory=dict)


@dataclass
class Response:
    content: list[Block]
    stop_reason: str  # "end_turn" | "tool_use" | "max_tokens"
    usage: dict[str, int] = field(default_factory=dict)  # this call's tokens, for tracing


class GeminiClient:
    def __init__(
        self,
        settings: Settings,
        client: genai.Client | None = None,
        max_attempts: int = 6,
        backoff_s: float = 2.0,
    ) -> None:
        self._settings = settings
        # Zero-arg client reads GEMINI_API_KEY (or GOOGLE_API_KEY) from the environment.
        self._client = client or genai.Client()
        self._max_attempts = max_attempts
        self._backoff_s = backoff_s
        self._ids = itertools.count(1)
        self.usage: dict[str, int] = {"input_tokens": 0, "output_tokens": 0}

    async def create(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
    ) -> Response:
        config = types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=self._settings.max_tokens,
        )
        if tools:
            config.tools = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t["name"],
                            description=t["description"],
                            parameters_json_schema=t["input_schema"],
                        )
                        for t in tools
                    ]
                )
            ]
            config.automatic_function_calling = types.AutomaticFunctionCallingConfig(disable=True)
        if output_schema is not None:
            config.response_mime_type = "application/json"
            config.response_json_schema = output_schema

        response = await self._generate(to_gemini_contents(messages), config)

        usage = response.usage_metadata
        call_usage = {"input_tokens": 0, "output_tokens": 0}
        if usage is not None:
            call_usage["input_tokens"] = usage.prompt_token_count or 0
            call_usage["output_tokens"] = (usage.candidates_token_count or 0) + (
                usage.thoughts_token_count or 0
            )
        for key, value in call_usage.items():
            self.usage[key] += value

        if not response.candidates:
            feedback = response.prompt_feedback
            reason = feedback.block_reason if feedback else None
            raise RefusalError(f"Gemini blocked the prompt (reason: {reason})")
        candidate = response.candidates[0]
        if candidate.finish_reason in _REFUSAL_REASONS:
            raise RefusalError(f"Gemini declined (finish reason: {candidate.finish_reason})")

        parts = candidate.content.parts if candidate.content and candidate.content.parts else []
        blocks = [self._to_block(p) for p in parts]
        if any(b.type == "tool_use" for b in blocks):
            stop_reason = "tool_use"
        elif candidate.finish_reason == types.FinishReason.MAX_TOKENS:
            stop_reason = "max_tokens"
        else:
            stop_reason = "end_turn"
        return Response(content=blocks, stop_reason=stop_reason, usage=call_usage)

    async def _generate(
        self, contents: list[types.Content], config: types.GenerateContentConfig
    ) -> types.GenerateContentResponse:
        """Call Gemini, retrying rate limits and server errors with exponential backoff."""
        for attempt in range(1, self._max_attempts + 1):
            try:
                return await self._client.aio.models.generate_content(
                    model=self._settings.model, contents=contents, config=config
                )
            except genai_errors.APIError as exc:
                if exc.code not in _RETRYABLE_STATUS or attempt == self._max_attempts:
                    raise
                # Free-tier limits are per minute, so back off generously.
                delay = min(60.0, self._backoff_s * 2 ** (attempt - 1))
                await asyncio.sleep(delay + random.uniform(0, self._backoff_s / 2))
        raise AssertionError("unreachable")

    def _to_block(self, part: types.Part) -> Block:
        if part.function_call is not None:
            call = part.function_call
            return Block(
                type="tool_use",
                raw=part,
                id=call.id or f"call_{next(self._ids)}",
                name=call.name or "",
                input=dict(call.args or {}),
            )
        if part.thought:
            return Block(type="thinking", raw=part)
        return Block(type="text", raw=part, text=part.text or "")


def to_gemini_contents(messages: list[dict[str, Any]]) -> list[types.Content]:
    """Translate orchestrator messages (content blocks) into Gemini contents."""
    # tool_use id -> (tool name, Gemini's own call id if it sent one)
    calls: dict[str, tuple[str, str | None]] = {}
    contents: list[types.Content] = []

    for message in messages:
        content = message["content"]
        if message["role"] == "assistant":
            parts: list[types.Part] = []
            for block in content:
                parts.append(block.raw)
                if block.type == "tool_use":
                    raw_call = block.raw.function_call
                    calls[block.id] = (block.name, raw_call.id if raw_call else None)
            contents.append(types.Content(role="model", parts=parts))
        elif isinstance(content, str):
            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=content)]))
        else:
            parts = []
            for item in content:
                if item.get("type") == "tool_result":
                    key = "error" if item.get("is_error") else "output"
                    name, call_id = calls.get(item["tool_use_id"], ("unknown_tool", None))
                    parts.append(
                        types.Part.from_function_response(
                            name=name, response={key: item["content"]}, id=call_id
                        )
                    )
                elif item.get("type") == "text":
                    parts.append(types.Part.from_text(text=item["text"]))
            contents.append(types.Content(role="user", parts=parts))
    return contents
