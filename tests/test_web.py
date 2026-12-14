"""Web service tests: start a run over HTTP and read its live event stream."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fakes import FakeLLM, step
from fastapi.testclient import TestClient

from orchestrator.config import Settings
from orchestrator.web import create_app


def app_with(tmp_path: Path, llm: FakeLLM) -> TestClient:
    settings = Settings(step_max_retries=0, checkpoint_dir=tmp_path / "ckpt")
    return TestClient(create_app(settings, tmp_path / "ws", llm_factory=lambda s: llm))


def read_events(client: TestClient, run_id: str, until: str = "end") -> list[dict[str, Any]]:
    events = []
    with client.stream("GET", f"/api/runs/{run_id}/events") as response:
        assert response.status_code == 200
        for line in response.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
                if events[-1]["kind"] == until:
                    break
    return events


def test_run_streams_plan_steps_and_final_answer(tmp_path: Path) -> None:
    llm = FakeLLM([{"steps": [step("a"), step("b"), step("c", ["a", "b"])]}])
    with app_with(tmp_path, llm) as client:
        assert client.get("/").status_code == 200
        run_id = client.post("/api/runs", json={"goal": "do things"}).json()["run_id"]
        events = read_events(client, run_id)

    kinds = [e["kind"] for e in events]
    assert kinds[0] == "run" and kinds[-1] == "end"
    plan = json.loads(next(e for e in events if e["kind"] == "plan_ready")["detail"])
    assert [s["id"] for s in plan["steps"]] == ["a", "b", "c"]
    final = json.loads(next(e for e in events if e["kind"] == "final")["detail"])
    assert final["status"] == "done" and final["final_answer"] == "FINAL ANSWER"
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))


def test_approval_is_answered_from_the_browser(tmp_path: Path) -> None:
    llm = FakeLLM([{"steps": [step("risky", requires_approval=True)]}])
    with app_with(tmp_path, llm) as client:
        run_id = client.post("/api/runs", json={"goal": "do it"}).json()["run_id"]
        pending = read_events(client, run_id, until="approval")[-1]
        assert pending["subject"] == "risky"
        approval_id = json.loads(pending["detail"])["id"]

        answer = client.post(f"/api/runs/{run_id}/approvals/{approval_id}", json={"approve": True})
        assert answer.status_code == 200
        events = read_events(client, run_id)  # reconnect: history is replayed, then live

    kinds = [e["kind"] for e in events]
    assert "approval_resolved" in kinds and "done" in kinds
    final = json.loads(next(e for e in events if e["kind"] == "final")["detail"])
    assert final["status"] == "done"


def test_unknown_run_and_approval_return_404(tmp_path: Path) -> None:
    with app_with(tmp_path, FakeLLM([])) as client:
        assert client.get("/api/runs/nope/events").status_code == 404
        assert client.post("/api/runs/nope/approvals/x", json={"approve": True}).status_code == 404
