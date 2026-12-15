"""Tracing: a timed span for each unit of work in a run.

A run produces a tree of spans: the run, planning, each step, each attempt of a step, every
LLM call (with its token counts) and tool call, approval waits, questions to the human and
the final synthesis. The
design follows OpenTelemetry: the current tracer and parent span live in context variables,
so steps started with `asyncio.create_task` and tools run with `asyncio.gather` attach to the
right parent without passing anything around.

Spans are stored in the run's checkpoint (`RunState.trace`), so a resumed run keeps adding to
the same trace and both checkpoint stores keep it. `to_chrome_trace` exports the Trace Event
Format that Perfetto (ui.perfetto.dev) and chrome://tracing open, and `format_tree` prints
a plain-text timing tree.
"""

from __future__ import annotations

import asyncio
import contextvars
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any, Literal

from pydantic import BaseModel, Field

# time.time() can tick as coarsely as 15.6 ms (Windows), which would flatten short tool
# calls to zero. Span times use the high-resolution performance counter instead, anchored
# once to the wall clock so they are still Unix timestamps.
_WALL_ANCHOR = time.time()
_PERF_ANCHOR = time.perf_counter()


def now() -> float:
    """Unix time in seconds with sub-millisecond resolution."""
    return _WALL_ANCHOR + (time.perf_counter() - _PERF_ANCHOR)


SpanKind = Literal[
    "run", "plan", "step", "attempt", "llm", "tool", "approval", "human", "synthesis"
]


class Span(BaseModel):
    id: str
    parent_id: str | None = None
    name: str
    kind: SpanKind
    start: float  # Unix time, seconds
    end: float | None = None
    status: Literal["ok", "error", "cancelled"] = "ok"
    error: str | None = None
    attrs: dict[str, Any] = Field(default_factory=dict)

    @property
    def duration_ms(self) -> float | None:
        return None if self.end is None else (self.end - self.start) * 1000


class Tracer:
    """Collects the spans of one run into `spans` (usually `RunState.trace`)."""

    def __init__(self, spans: list[Span], on_end: Callable[[Span], None] | None = None) -> None:
        self.spans = spans
        self.on_end = on_end


_tracer: contextvars.ContextVar[Tracer | None] = contextvars.ContextVar("tracer", default=None)
_parent: contextvars.ContextVar[str | None] = contextvars.ContextVar("span", default=None)


@asynccontextmanager
async def use_tracer(tracer: Tracer) -> AsyncIterator[Tracer]:
    """Make `tracer` the current one for this task and every task it starts."""
    token = _tracer.set(tracer)
    try:
        yield tracer
    finally:
        _tracer.reset(token)


@asynccontextmanager
async def span(name: str, kind: SpanKind, **attrs: Any) -> AsyncIterator[Span]:
    """Time the body as a child of the current span. Without a tracer it records nothing."""
    tracer = _tracer.get()
    current = Span(
        id=uuid.uuid4().hex[:12], parent_id=_parent.get(), name=name, kind=kind,
        start=now(), attrs=attrs,
    )
    if tracer is not None:
        tracer.spans.append(current)
    token = _parent.set(current.id)
    try:
        yield current
    except asyncio.CancelledError:
        current.status = "cancelled"
        raise
    except BaseException as exc:
        current.status = "error"
        current.error = f"{type(exc).__name__}: {exc}"[:500]
        raise
    finally:
        current.end = now()
        _parent.reset(token)
        if tracer is not None and tracer.on_end is not None:
            tracer.on_end(current)


def usage_of(response: Any) -> dict[str, int]:
    """Token counts of one response: an SDK `usage` object or a plain dict (Gemini)."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    if isinstance(usage, dict):
        return {k: int(v) for k, v in usage.items() if isinstance(v, int)}
    return {
        k: int(v)
        for k in ("input_tokens", "output_tokens")
        if isinstance(v := getattr(usage, k, None), int)
    }


class TracedLLM:
    """Wraps an LLM client so every call becomes an `llm` span with its token counts."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    @property
    def usage(self) -> dict[str, int]:
        usage: dict[str, int] = self.inner.usage
        return usage

    @usage.setter
    def usage(self, value: dict[str, int]) -> None:
        self.inner.usage = value

    async def create(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
    ) -> Any:
        model = getattr(getattr(self.inner, "_settings", None), "model", None)
        attrs: dict[str, Any] = {"messages": len(messages), "tools": len(tools or [])}
        if model:
            attrs["model"] = model
        async with span("llm", "llm", **attrs) as current:
            response = await self.inner.create(
                system=system, messages=messages, tools=tools, output_schema=output_schema
            )
            current.attrs.update(usage_of(response))
            current.attrs["stop_reason"] = getattr(response, "stop_reason", None)
            return response


# --- views ---------------------------------------------------------------------------------


def _lanes(spans: list[Span]) -> dict[str, str]:
    """Lane (timeline row) of each span: its step's name, or "orchestrator"."""
    by_id = {s.id: s for s in spans}
    lanes: dict[str, str] = {}

    def lane(s: Span) -> str:
        if s.id not in lanes:
            if s.kind == "step":
                lanes[s.id] = s.name
            elif s.parent_id in by_id:
                lanes[s.id] = lane(by_id[s.parent_id])
            else:
                lanes[s.id] = "orchestrator"
        return lanes[s.id]

    for s in spans:
        lane(s)
    return lanes


def to_chrome_trace(spans: list[Span], title: str = "run") -> dict[str, Any]:
    """Trace Event Format: open the JSON in ui.perfetto.dev or chrome://tracing."""
    lanes = _lanes(spans)
    order = ["orchestrator"] + sorted({v for v in lanes.values()} - {"orchestrator"})
    tid = {name: n for n, name in enumerate(order, start=1)}
    t0 = min((s.start for s in spans), default=0.0)
    events: list[dict[str, Any]] = [
        {"ph": "M", "pid": 1, "name": "process_name", "args": {"name": title}},
    ]
    for name, n in tid.items():
        events.append({"ph": "M", "pid": 1, "tid": n, "name": "thread_name",
                       "args": {"name": name}})
        events.append({"ph": "M", "pid": 1, "tid": n, "name": "thread_sort_index",
                       "args": {"sort_index": n}})
    for s in spans:
        end = s.end if s.end is not None else s.start
        events.append({
            "ph": "X", "pid": 1, "tid": tid[lanes[s.id]], "cat": s.kind,
            "name": s.name if s.kind != "llm" else f"llm {s.attrs.get('stop_reason') or ''}",
            "ts": round((s.start - t0) * 1e6), "dur": round((end - s.start) * 1e6),
            "args": {**s.attrs, "status": s.status, **({"error": s.error} if s.error else {})},
        })
    return {"traceEvents": events, "displayTimeUnit": "ms"}


def format_tree(spans: list[Span]) -> str:
    """Indented timing tree, children in start order, with tokens on LLM spans."""
    children: dict[str | None, list[Span]] = {}
    ids = {s.id for s in spans}
    for s in sorted(spans, key=lambda s: s.start):
        children.setdefault(s.parent_id if s.parent_id in ids else None, []).append(s)
    t0 = min((s.start for s in spans), default=0.0)
    lines: list[str] = []

    def walk(parent: str | None, depth: int) -> None:
        for s in children.get(parent, []):
            ms = s.duration_ms
            took = f"{ms / 1000:7.2f}s" if ms is not None else "   open "
            extra = []
            if "input_tokens" in s.attrs:
                tokens_in, tokens_out = s.attrs["input_tokens"], s.attrs.get("output_tokens", 0)
                extra.append(f"{tokens_in} in / {tokens_out} out")
            if s.status != "ok":
                extra.append(s.status + (f": {s.error}" if s.error else ""))
            note = f"  ({'; '.join(extra)})" if extra else ""
            label = s.name if s.name.startswith(s.kind) else f"{s.kind}: {s.name}"
            lines.append(f"+{s.start - t0:6.2f}s {took}  {'  ' * depth}{label}{note}")
            walk(s.id, depth + 1)

    walk(None, 0)
    return "\n".join(lines)


def summarize(spans: list[Span]) -> dict[str, Any]:
    """Totals for a quick overview: wall time, LLM calls, tokens, tool calls, time saved
    by running steps in parallel."""
    runs = [s for s in spans if s.kind == "run" and s.end is not None]
    steps = [s for s in spans if s.kind == "step" and s.end is not None]
    llm = [s for s in spans if s.kind == "llm"]
    wall = sum(s.end - s.start for s in runs if s.end is not None)
    step_time = sum(s.end - s.start for s in steps if s.end is not None)
    return {
        "wall_s": round(wall, 2),
        "llm_calls": len(llm),
        "input_tokens": sum(int(s.attrs.get("input_tokens", 0)) for s in llm),
        "output_tokens": sum(int(s.attrs.get("output_tokens", 0)) for s in llm),
        "tool_calls": sum(1 for s in spans if s.kind == "tool"),
        "step_time_s": round(step_time, 2),
        "errors": sum(1 for s in spans if s.status == "error"),
    }
