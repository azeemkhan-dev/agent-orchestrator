"""The `LLM` interface, and the client for the default provider.

Every model call goes through `LLM.create`, so the orchestrator can be tested with a
fake that implements the same protocol (see tests/fakes.py), and other providers plug in
the same way (see gemini.py).
"""

from __future__ import annotations

from typing import Any, Protocol, cast

import anthropic

from orchestrator.config import Settings

# Server-side refusal fallback: if a safety classifier declines a request, the API
# re-runs it on the provider's recommended fallback model inside the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class RefusalError(RuntimeError):
    """The model (and its fallback) declined the request."""


class LLM(Protocol):
    usage: dict[str, int]

    async def create(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
    ) -> Any: ...


def make_llm(settings: Settings) -> LLM:
    """Build the client for the configured provider."""
    if settings.provider == "gemini":
        try:
            from orchestrator.gemini import GeminiClient
        except ImportError as exc:
            raise RuntimeError(
                "Gemini support needs the extra dependency: pip install -e \".[gemini]\""
            ) from exc
        return GeminiClient(settings)
    return ClaudeClient(settings)


class ClaudeClient:
    """Async Claude client with adaptive thinking, effort control and refusal fallback."""

    def __init__(self, settings: Settings, client: anthropic.AsyncAnthropic | None = None) -> None:
        self._settings = settings
        # Zero-arg client reads ANTHROPIC_API_KEY or an `ant auth login` profile.
        self._client = client or anthropic.AsyncAnthropic()
        self.usage: dict[str, int] = {"input_tokens": 0, "output_tokens": 0}

    async def create(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
    ) -> Any:
        output_config: dict[str, Any] = {"effort": self._settings.effort}
        if output_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": output_schema}

        # Claude Opus 5.5 always thinks adaptively; depth is controlled with `effort`.
        response = await self._client.beta.messages.create(
            model=self._settings.model,
            max_tokens=self._settings.max_tokens,
            system=system,
            # Plain dicts are valid request params; cast so mypy accepts them as the SDK's
            # TypedDicts (the API still validates the shape).
            messages=cast(Any, messages),
            output_config=cast(Any, output_config),
            tools=cast(Any, tools) if tools else anthropic.omit,
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )

        self.usage["input_tokens"] += response.usage.input_tokens or 0
        self.usage["output_tokens"] += response.usage.output_tokens or 0

        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise RefusalError(f"request declined (category: {category})")
        return response
