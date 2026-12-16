"""Run the dashboard with one step forced to fail, to show re-planning on demand.

A real step rarely fails on cue, so this wraps the model client: every model call made by
the first worker step that is allowed to write files raises an error, as if that worker's
provider were down. Planning, re-planning, every other step and the final answer are real
model calls. Used to record docs/replan.gif; never part of a normal run.

Usage:
    python scripts/serve_with_failure.py --port 8001 --workspace demo_ws
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import uvicorn

from orchestrator.config import Settings
from orchestrator.llm import LLM, make_llm
from orchestrator.web import create_app


class FailOneStep:
    """Passes every call through, except those of the first step that may write files."""

    def __init__(self, inner: LLM) -> None:
        self.inner = inner
        self.target: str | None = None

    @property
    def usage(self) -> dict[str, int]:
        return self.inner.usage

    async def create(self, **kwargs: Any) -> Any:
        first = str(kwargs["messages"][0]["content"])
        if kwargs.get("output_schema") is None and "Your step (" in first:
            step_id = first.split("Your step (", 1)[1].split(")", 1)[0]
            tools = kwargs.get("tools") or []
            if self.target is None and any(t["name"] == "write_file" for t in tools):
                self.target = step_id
            if step_id == self.target:
                raise RuntimeError("forced failure for the re-planning demo")
        return await self.inner.create(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--workspace", default="workspace")
    args = parser.parse_args()
    settings = Settings.from_env()
    app = create_app(
        settings, workspace=Path(args.workspace),
        llm_factory=lambda s: FailOneStep(make_llm(s)),
    )
    print(f"Open http://{args.host}:{args.port} (one step will be forced to fail)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
