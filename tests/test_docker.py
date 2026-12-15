"""Docker setup checks that run without Docker: the health endpoint, the smoke script, and
consistency between docker-compose.yml, the Dockerfile and the app. CI also builds the image
and runs the stack for real (see the `docker` job in .github/workflows/ci.yml)."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

import fakeredis
import pytest
import yaml
from fakes import FakeLLM
from fastapi.testclient import TestClient

from orchestrator.checkpoint import RedisCheckpointStore
from orchestrator.config import Settings
from orchestrator.web import create_app

ROOT = Path(__file__).resolve().parent.parent


def client_with(monkeypatch: pytest.MonkeyPatch, store: Any, tmp_path: Path) -> TestClient:
    monkeypatch.setattr("orchestrator.web.make_checkpoint_store", lambda settings: store)
    app = create_app(Settings(checkpoint_dir=tmp_path, memory_dir=tmp_path / "m"), tmp_path / "w",
                     llm_factory=lambda s: FakeLLM([]))
    return TestClient(app)


def test_health_with_file_store(tmp_path: Path) -> None:
    app = create_app(Settings(checkpoint_dir=tmp_path, memory_dir=tmp_path / "m"), tmp_path / "w",
                     llm_factory=lambda s: FakeLLM([]))
    body = TestClient(app).get("/api/health").json()
    assert body["status"] == "ok" and body["store"] == "FileCheckpointStore"


def test_health_with_redis(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store = RedisCheckpointStore(fakeredis.FakeAsyncRedis())
    response = client_with(monkeypatch, store, tmp_path).get("/api/health")
    assert response.status_code == 200 and response.json()["store"] == "RedisCheckpointStore"


def test_health_reports_redis_down(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class DownRedis:
        async def ping(self) -> None:
            raise ConnectionError("connection refused")

    response = client_with(monkeypatch, RedisCheckpointStore(DownRedis()), tmp_path).get(
        "/api/health"
    )
    assert response.status_code == 503
    assert "ConnectionError" in response.json()["detail"]


async def test_smoke_script_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location("docker_smoke", ROOT / "scripts/docker_smoke.py")
    assert spec and spec.loader
    smoke = importlib.util.module_from_spec(spec)
    sys.modules["docker_smoke"] = smoke
    spec.loader.exec_module(smoke)

    server = fakeredis.FakeServer()  # one "Redis", reached by two separate clients
    monkeypatch.setattr(smoke, "make_checkpoint_store", lambda settings: RedisCheckpointStore(
        fakeredis.FakeAsyncRedis(server=server)))
    assert await smoke.main("read") == 1  # nothing saved yet
    assert await smoke.main("write") == 0
    assert await smoke.main("read") == 0


def test_compose_dockerfile_and_app_agree() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    app, redis = compose["services"]["app"], compose["services"]["redis"]

    # The app reaches Redis by its service name, and only starts once Redis is healthy.
    host = re.match(r"redis://([^:/]+)", app["environment"]["ORCH_REDIS_URL"])
    assert host and host.group(1) == "redis"
    assert app["depends_on"]["redis"]["condition"] == "service_healthy"
    assert "healthcheck" in redis and "--appendonly" in redis["command"]

    # The published port is the one the server listens on, bound to localhost only.
    cmd = re.search(r'CMD \["orchestrator", "serve", "--host", "0.0.0.0", "--port", "(\d+)"\]',
                    dockerfile)
    assert cmd and app["ports"] == [f"127.0.0.1:{cmd.group(1)}:{cmd.group(1)}"]

    # The health check calls a route that exists, and the workspace volume is the folder
    # the Dockerfile prepared for the non-root user.
    assert "/api/health" in dockerfile
    paths = {route.path for route in create_app(Settings()).routes}  # type: ignore[attr-defined]
    assert "/api/health" in paths
    assert "workspace:/home/app/workspace" in app["volumes"]
    assert "mkdir /home/app/workspace" in dockerfile and "USER app" in dockerfile
    # Long-term memory lives in its own volume, in a folder the app user owns.
    assert "memory:/home/app/.memory" in app["volumes"]
    assert "/home/app/.memory" in dockerfile and "memory" in compose["volumes"]

    # Secrets stay out of the image.
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    assert ".env" in ignored and "COPY . " not in dockerfile
