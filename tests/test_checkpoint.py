"""Checkpoint stores. The same tests run against the file store and the Redis store
(fakeredis in memory). When REDIS_URL is set, as in CI, they also run against a real Redis."""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import fakeredis
import pytest
from fakes import FakeLLM, step, step_task, text_response

from orchestrator.approval import AutoApprover
from orchestrator.checkpoint import (
    CheckpointStore,
    FileCheckpointStore,
    RedisCheckpointStore,
    RunState,
    StepRecord,
    StepStatus,
    make_checkpoint_store,
)
from orchestrator.config import Settings
from orchestrator.executor import Orchestrator
from orchestrator.tools import build_default_registry

REDIS_URL = os.getenv("REDIS_URL")
BACKENDS = ["file", "fakeredis"] + (["redis"] if REDIS_URL else [])

StoreFactory = Callable[[], CheckpointStore]


@pytest.fixture(params=BACKENDS)
async def new_store(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[StoreFactory]:
    """Makes stores that all see the same data, like separate processes would."""
    clients: list[Any] = []
    prefix = f"test:{uuid.uuid4().hex[:8]}:"  # keeps runs apart on a shared real Redis

    def factory() -> CheckpointStore:
        if request.param == "file":
            return FileCheckpointStore(tmp_path / "ckpt")
        if request.param == "fakeredis":
            client: Any = fakeredis.FakeAsyncRedis(server=server)
        else:
            from redis.asyncio import Redis

            client = Redis.from_url(REDIS_URL or "")
        clients.append(client)
        return RedisCheckpointStore(client, prefix=prefix)

    server = fakeredis.FakeServer()
    yield factory
    for client in clients:
        if request.param == "redis":
            keys = await client.keys(prefix + "*")
            if keys:
                await client.delete(*keys)
        await client.aclose()


def sample_state() -> RunState:
    state = RunState.new("write a merge sort")
    state.status = "running"
    state.steps["a"] = StepRecord(status=StepStatus.DONE, result="def merge_sort(): ...")
    state.steps["b"] = StepRecord(status=StepStatus.FAILED, error="boom", attempts=2)
    state.usage = {"input_tokens": 120, "output_tokens": 45}
    return state


async def test_round_trip(new_store: StoreFactory) -> None:
    state = sample_state()
    await new_store().save(state)
    loaded = await new_store().load(state.run_id)  # a different store instance reads it
    assert loaded == state


async def test_missing_run_is_none(new_store: StoreFactory) -> None:
    assert await new_store().load("doesnotexist") is None


async def test_latest_save_wins(new_store: StoreFactory) -> None:
    store = new_store()
    state = sample_state()
    await store.save(state)
    state.status = "done"
    state.final_answer = "all good"
    await store.save(state)
    loaded = await store.load(state.run_id)
    assert loaded is not None
    assert (loaded.status, loaded.final_answer) == ("done", "all good")


async def test_concurrent_saves_leave_a_valid_state(new_store: StoreFactory) -> None:
    store = new_store()
    state = sample_state()

    async def save_as(n: int) -> None:
        snapshot = state.model_copy(deep=True)
        snapshot.usage = {"input_tokens": n}
        await store.save(snapshot)

    await asyncio.gather(*(save_as(n) for n in range(20)))
    loaded = await store.load(state.run_id)
    assert loaded is not None and loaded.usage["input_tokens"] in range(20)


@pytest.mark.parametrize("bad", ["../etc/passwd", "a b", "", "x:y"])
async def test_run_ids_are_validated(new_store: StoreFactory, bad: str) -> None:
    with pytest.raises(ValueError):
        await new_store().load(bad)


async def test_resume_in_a_new_process(new_store: StoreFactory, tmp_path: Path) -> None:
    """A run fails part-way; a fresh orchestrator with a fresh store connection resumes it."""
    broken = {"b": True}

    def worker(messages: list[dict[str, Any]], tools: Any) -> Any:
        sid = step_task(messages)
        if broken.get(sid):
            raise RuntimeError("boom")
        return text_response(f"ok-{sid}")

    def orchestrator(llm: FakeLLM) -> Orchestrator:
        return Orchestrator(
            llm=llm,
            tools=build_default_registry(tmp_path / "ws"),
            store=new_store(),
            approver=AutoApprover(True),
            settings=Settings(step_max_retries=0, step_timeout_s=5),
        )

    plan = {"steps": [step("a"), step("b"), step("c", ["b"])]}
    first = await orchestrator(FakeLLM([plan], worker=worker)).run("goal")
    assert first.status == "partial"

    broken["b"] = False
    llm = FakeLLM([], worker=worker)  # the plan comes from the checkpoint, not the model
    resumed = await orchestrator(llm).resume(first.run_id)
    assert resumed.status == "done"
    assert sorted(llm.step_calls) == ["b", "c"]  # 'a' kept its checkpointed result
    assert resumed.steps["a"].result == "ok-a"


async def test_redis_ttl_applies_only_to_finished_runs() -> None:
    client = fakeredis.FakeAsyncRedis()
    store = RedisCheckpointStore(client, ttl_s=3600)
    state = sample_state()  # status "running"
    await store.save(state)
    assert await client.ttl(store._key(state.run_id)) == -1  # no expiry while in progress
    state.status = "done"
    await store.save(state)
    assert 3500 < await client.ttl(store._key(state.run_id)) <= 3600
    await client.aclose()


def test_settings_choose_the_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert isinstance(make_checkpoint_store(Settings(checkpoint_dir=tmp_path)), FileCheckpointStore)

    monkeypatch.setenv("ORCH_REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.setenv("ORCH_REDIS_TTL_S", "600")
    settings = Settings.from_env()
    assert (settings.redis_url, settings.redis_ttl_s) == ("redis://localhost:6379/0", 600)
    store = make_checkpoint_store(settings)  # connects lazily, so no server is needed here
    assert isinstance(store, RedisCheckpointStore) and store.ttl_s == 600
