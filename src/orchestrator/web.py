"""Web service: start runs over HTTP and watch them live (Server-Sent Events).

POST /api/runs                         start a run        -> {"run_id": ...}
GET  /api/runs/{run_id}/events         live event stream (replays history on connect)
POST /api/runs/{run_id}/approvals/{id} answer a human-in-the-loop approval
POST /api/runs/{run_id}/questions/{id} answer a question an agent escalated to the human
GET  /api/memory                       long-term memory entries, newest first
GET  /                                 the demo dashboard
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from orchestrator.checkpoint import make_checkpoint_store
from orchestrator.config import Settings
from orchestrator.executor import Orchestrator
from orchestrator.llm import LLM, make_llm
from orchestrator.memory import MemoryStore
from orchestrator.tools import build_default_registry, reranker_factory

STATIC_DIR = Path(__file__).parent / "static"
_STEP_IN_REQUEST = re.compile(r"[Ss]tep '([^']+)'")


class RunRequest(BaseModel):
    goal: str = Field(min_length=3, max_length=4000)
    auto_approve: bool = False


class Decision(BaseModel):
    approve: bool


class Answer(BaseModel):
    answer: str = Field(default="", max_length=4000)  # "" = skip the question


@dataclass
class LiveRun:
    """Event history plus live subscribers for one run."""

    run_id: str
    history: list[dict[str, Any]] = field(default_factory=list)
    listeners: set[asyncio.Queue[dict[str, Any]]] = field(default_factory=set)
    approvals: dict[str, asyncio.Future[bool]] = field(default_factory=dict)
    questions: dict[str, asyncio.Future[str]] = field(default_factory=dict)

    def publish(self, kind: str, subject: str, detail: str) -> None:
        event = {
            "seq": len(self.history) + 1,
            "ts": time.time(),
            "kind": kind,
            "subject": subject,
            "detail": detail,
        }
        self.history.append(event)
        for queue in self.listeners:
            queue.put_nowait(event)


class WebApprover:
    """Approval gate answered from the browser instead of the terminal."""

    def __init__(self, run: LiveRun, auto_approve: bool) -> None:
        self.run = run
        self.auto_approve = auto_approve

    async def approve(self, request: str) -> bool:
        match = _STEP_IN_REQUEST.search(request)
        step_id = match.group(1) if match else ""
        if self.auto_approve:
            self.run.publish("approval_auto", step_id, request)
            return True
        approval_id = uuid.uuid4().hex[:8]
        future: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self.run.approvals[approval_id] = future
        self.run.publish("approval", step_id, json.dumps({"id": approval_id, "request": request}))
        try:
            decision = await future
        finally:
            self.run.approvals.pop(approval_id, None)
        self.run.publish("approval_resolved", step_id, "approved" if decision else "declined")
        return decision

    async def ask(self, question: str) -> str:
        match = _STEP_IN_REQUEST.search(question)
        step_id = match.group(1) if match else ""
        if self.auto_approve:  # unattended run: nobody is there to answer
            self.run.publish("question_auto", step_id, question)
            return ""
        question_id = uuid.uuid4().hex[:8]
        future: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self.run.questions[question_id] = future
        self.run.publish("question", step_id, json.dumps({"id": question_id, "request": question}))
        try:
            answer = await future
        finally:
            self.run.questions.pop(question_id, None)
        self.run.publish("question_resolved", step_id, "answered" if answer else "skipped")
        return answer


def create_app(
    settings: Settings | None = None,
    workspace: Path = Path("workspace"),
    llm_factory: Callable[[Settings], LLM] = make_llm,
) -> FastAPI:
    settings = settings or Settings.from_env()
    from orchestrator import __author__, __email__, __version__

    app = FastAPI(
        title="Agent Orchestrator",
        version=__version__,
        contact={"name": __author__, "url": f"mailto:{__email__}"},
    )
    runs: dict[str, LiveRun] = {}
    background: set[asyncio.Task[None]] = set()
    store = make_checkpoint_store(settings)  # shared by every run (one Redis connection pool)
    memory = MemoryStore(settings.memory_dir) if settings.memory_dir else None

    async def drive(run: LiveRun, request: RunRequest) -> None:
        try:
            orchestrator = Orchestrator(
                llm=llm_factory(settings),
                tools=build_default_registry(
                    workspace, settings.rag_index,
                    reranker_factory=reranker_factory(settings.rag_rerank),
                ),
                store=store,
                approver=WebApprover(run, request.auto_approve),
                settings=settings,
                on_event=run.publish,
                memory=memory,
            )
            state = await orchestrator.run(request.goal, run_id=run.run_id)
            run.publish(
                "final",
                run.run_id,
                state.model_dump_json(include={"status", "final_answer", "error", "usage"}),
            )
        except Exception as exc:  # report any failure to the browser
            run.publish("error", run.run_id, f"{type(exc).__name__}: {exc}")
        finally:
            run.publish("end", run.run_id, "")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        # no-cache: browsers revalidate, so an updated dashboard is never served stale.
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        """Liveness plus a check that the checkpoint store answers (Docker health check)."""
        ping = getattr(store, "ping", None)
        if ping is not None:
            try:
                await asyncio.wait_for(ping(), timeout=2)
            except Exception as exc:  # report, don't crash: the orchestrator is up, Redis isn't
                raise HTTPException(
                    status_code=503,
                    detail=f"checkpoint store unreachable: {type(exc).__name__}",
                ) from exc
        return {"status": "ok", "store": type(store).__name__, "version": __version__}

    @app.get("/api/config")
    async def config() -> dict[str, Any]:
        return {
            "provider": settings.provider,
            "model": settings.model,
            "max_parallel": settings.max_parallel,
        }

    @app.post("/api/runs")
    async def start_run(request: RunRequest) -> dict[str, str]:
        run = LiveRun(run_id=uuid.uuid4().hex[:12])
        runs[run.run_id] = run
        task = asyncio.create_task(drive(run, request))
        background.add(task)
        task.add_done_callback(background.discard)
        return {"run_id": run.run_id}

    @app.get("/api/runs/{run_id}/events")
    async def events(run_id: str) -> StreamingResponse:
        run = runs.get(run_id)
        if run is None:
            raise HTTPException(404, "unknown run")

        async def stream() -> AsyncIterator[str]:
            queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            backlog = list(run.history)  # snapshot and subscribe with no await in between,
            run.listeners.add(queue)  # so no event is missed or sent twice
            try:
                for event in backlog:
                    yield f"data: {json.dumps(event)}\n\n"
                    if event["kind"] == "end":
                        return
                while True:
                    event = await queue.get()
                    yield f"data: {json.dumps(event)}\n\n"
                    if event["kind"] == "end":
                        return
            finally:
                run.listeners.discard(queue)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/runs/{run_id}/trace")
    async def trace(run_id: str) -> dict[str, Any]:
        """The run's spans in Trace Event Format, for ui.perfetto.dev or chrome://tracing."""
        from orchestrator.tracing import to_chrome_trace

        try:
            state = await store.load(run_id)
        except ValueError:
            state = None
        if state is None:
            raise HTTPException(status_code=404, detail="unknown run")
        return to_chrome_trace(state.trace, f"run {run_id}")

    @app.post("/api/runs/{run_id}/approvals/{approval_id}")
    async def answer(run_id: str, approval_id: str, decision: Decision) -> dict[str, bool]:
        run = runs.get(run_id)
        future = run.approvals.get(approval_id) if run else None
        if future is None or future.done():
            raise HTTPException(404, "no pending approval with that id")
        future.set_result(decision.approve)
        return {"ok": True}

    @app.post("/api/runs/{run_id}/questions/{question_id}")
    async def reply(run_id: str, question_id: str, answer: Answer) -> dict[str, bool]:
        run = runs.get(run_id)
        future = run.questions.get(question_id) if run else None
        if future is None or future.done():
            raise HTTPException(404, "no pending question with that id")
        future.set_result(answer.answer.strip())
        return {"ok": True}

    @app.get("/api/memory")
    async def list_memory() -> dict[str, Any]:
        """Long-term memory entries, newest first."""
        if memory is None:
            return {"enabled": False, "entries": []}
        entries = await memory.all()
        return {"enabled": True, "entries": [e.model_dump() for e in reversed(entries)]}

    return app
