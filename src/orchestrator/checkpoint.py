"""Run state and checkpoint storage.

State is saved after every step transition, so a crashed or interrupted run can be
resumed: finished steps keep their results and only unfinished steps run again.

Two stores implement the same interface: `FileCheckpointStore` (one JSON file per run, the
default) and `RedisCheckpointStore` (one key per run, so several processes or machines can
share runs). `make_checkpoint_store` picks one from the settings.
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic import BaseModel, Field

from orchestrator.dag import Plan, Step
from orchestrator.tracing import Span

if TYPE_CHECKING:
    from orchestrator.config import Settings


class StepStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    AWAITING_INPUT = "awaiting_input"  # an agent asked the human a question
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


class HumanExchange(BaseModel):
    """One escalation: what the step asked the human, and the answer ("" = no answer)."""

    kind: Literal["question", "failure"]  # the agent asked, or the step ran out of retries
    question: str
    answer: str = ""
    asked_at: float = Field(default_factory=time.time)


class StepRecord(BaseModel):
    status: StepStatus = StepStatus.PENDING
    result: str | None = None
    error: str | None = None
    attempts: int = 0
    started_at: float | None = None
    finished_at: float | None = None
    escalations: list[HumanExchange] = Field(default_factory=list)


class Replan(BaseModel):
    """One repair of the plan: a step failed for good and was replaced (see make_replan)."""

    failed_step: str
    error: str
    removed: list[Step]  # the failed step first, then the steps that depended on it
    records: dict[str, StepRecord]  # their records at the time they were removed
    added: list[str] = Field(default_factory=list)  # ids of the replacement steps
    note: str = ""  # why nothing was added, when the planner gave up or failed
    at: float = Field(default_factory=time.time)


RunStatus = Literal["planning", "running", "done", "partial", "failed"]


class RunState(BaseModel):
    run_id: str
    goal: str
    created_at: float = Field(default_factory=time.time)
    status: RunStatus = "planning"
    plan: Plan | None = None
    steps: dict[str, StepRecord] = Field(default_factory=dict)
    final_answer: str | None = None
    error: str | None = None
    usage: dict[str, int] = Field(default_factory=dict)
    memory_notes: str = ""  # entries recalled from long-term memory for this run
    replans: list[Replan] = Field(default_factory=list)
    trace: list[Span] = Field(default_factory=list)  # see orchestrator.tracing

    @classmethod
    def new(cls, goal: str, run_id: str | None = None) -> RunState:
        return cls(run_id=run_id or uuid.uuid4().hex[:12], goal=goal)


class CheckpointStore(Protocol):
    async def save(self, state: RunState) -> None: ...

    async def load(self, run_id: str) -> RunState | None: ...


class FileCheckpointStore:
    """One JSON file per run, written atomically (temp file + rename)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = asyncio.Lock()

    def _path(self, run_id: str) -> Path:
        return self.root / f"{_check_run_id(run_id)}.json"

    async def save(self, state: RunState) -> None:
        path = self._path(state.run_id)
        async with self._lock:
            data = state.model_dump_json(indent=2)  # snapshot on the event loop thread

            def write() -> None:
                self.root.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(data, encoding="utf-8")
                os.replace(tmp, path)

            await asyncio.to_thread(write)

    async def load(self, run_id: str) -> RunState | None:
        path = self._path(run_id)

        def read() -> str | None:
            return path.read_text(encoding="utf-8") if path.exists() else None

        data = await asyncio.to_thread(read)
        return RunState.model_validate_json(data) if data is not None else None


def _check_run_id(run_id: str) -> str:
    if not run_id.isalnum():
        raise ValueError(f"invalid run id {run_id!r}")
    return run_id


class RedisCheckpointStore:
    """One Redis string per run, holding the run state as JSON.

    A Redis SET replaces the whole value at once, so a reader never sees a half-written
    checkpoint, and any process connected to the same Redis can resume the run. With
    `ttl_s`, runs that have finished (done, partial or failed) expire after that many
    seconds; runs still in progress never expire.
    """

    FINISHED: frozenset[str] = frozenset({"done", "partial", "failed"})

    def __init__(self, client: Any, prefix: str = "orch:run:", ttl_s: int | None = None) -> None:
        self.client = client  # a redis.asyncio.Redis (or a compatible fake in tests)
        self.prefix = prefix
        self.ttl_s = ttl_s

    @classmethod
    def from_url(cls, url: str, prefix: str = "orch:run:", ttl_s: int | None = None
                 ) -> RedisCheckpointStore:
        from redis.asyncio import Redis  # optional dependency: pip install -e ".[redis]"

        return cls(Redis.from_url(url), prefix=prefix, ttl_s=ttl_s)

    def _key(self, run_id: str) -> str:
        return self.prefix + _check_run_id(run_id)

    async def save(self, state: RunState) -> None:
        data = state.model_dump_json()  # snapshot before awaiting
        expire = self.ttl_s if self.ttl_s and state.status in self.FINISHED else None
        await self.client.set(self._key(state.run_id), data, ex=expire)

    async def ping(self) -> None:
        """Raise if Redis is unreachable (used by the health check)."""
        await self.client.ping()

    async def load(self, run_id: str) -> RunState | None:
        data = await self.client.get(self._key(run_id))
        return RunState.model_validate_json(data) if data is not None else None


def make_checkpoint_store(settings: Settings) -> CheckpointStore:
    """Redis when `ORCH_REDIS_URL` is set, otherwise JSON files in `checkpoint_dir`."""
    if settings.redis_url:
        return RedisCheckpointStore.from_url(settings.redis_url, ttl_s=settings.redis_ttl_s)
    return FileCheckpointStore(settings.checkpoint_dir)
