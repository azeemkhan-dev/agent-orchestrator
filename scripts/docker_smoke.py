"""Checkpoint round trip for the Docker Compose stack, run inside the app container:

    docker compose exec -T app python - write < scripts/docker_smoke.py
    docker compose restart redis app
    docker compose exec -T app python - read < scripts/docker_smoke.py

`write` saves a run (with a trace) through the configured checkpoint store; `read` loads it
back, which after the restart proves the state lives in Redis, on its persistent volume.
"""

from __future__ import annotations

import asyncio
import sys

from orchestrator.checkpoint import (
    RedisCheckpointStore,
    RunState,
    StepRecord,
    StepStatus,
    make_checkpoint_store,
)
from orchestrator.config import Settings
from orchestrator.tracing import Span

RUN_ID = "dockersmoke1"


def expected() -> RunState:
    state = RunState(run_id=RUN_ID, goal="docker smoke test", created_at=1.0, status="partial")
    state.steps["a"] = StepRecord(status=StepStatus.DONE, result="ok")
    state.steps["b"] = StepRecord(status=StepStatus.FAILED, error="boom")
    state.trace = [Span(id="s1", name="run", kind="run", start=1.0, end=2.5)]
    return state


async def main(mode: str) -> int:
    store = make_checkpoint_store(Settings.from_env())
    if not isinstance(store, RedisCheckpointStore):
        print(f"expected the Redis store, got {type(store).__name__} (is ORCH_REDIS_URL set?)")
        return 1
    if mode == "write":
        await store.save(expected())
        print(f"saved run {RUN_ID}")
        return 0
    loaded = await store.load(RUN_ID)
    if loaded != expected():
        print(f"run {RUN_ID} did not survive: {loaded!r}")
        return 1
    print(f"run {RUN_ID} survived the restart: {loaded.status}, {len(loaded.trace)} span(s)")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("write", "read"):
        sys.exit(__doc__)
    sys.exit(asyncio.run(main(sys.argv[1])))
