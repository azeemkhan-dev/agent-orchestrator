"""The orchestrator: plans a goal, runs the DAG in parallel, checkpoints, then synthesizes."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from typing import Any

from orchestrator.approval import Approver
from orchestrator.checkpoint import CheckpointStore, RunState, StepRecord, StepStatus
from orchestrator.config import Settings
from orchestrator.dag import Plan, Step
from orchestrator.llm import LLM, RefusalError
from orchestrator.planner import make_plan
from orchestrator.tools import ToolRegistry
from orchestrator.tracing import Span, TracedLLM, Tracer, span, use_tracer

STEP_SYSTEM = """You are a worker agent executing one step of a larger plan. Complete only \
the step you are given, using the tools provided when they help. Results from earlier steps \
are included as context: build on them instead of redoing their work. Finish with a concise, \
self-contained result that later steps can use directly."""

SYNTH_SYSTEM = """You write the final answer for a multi-step task. You receive the user's \
goal and the result of each step, with a note for any step that failed or was skipped. \
Answer the goal directly using the step results. If something is missing because a step \
failed or was skipped, say what is missing."""

EventHandler = Callable[[str, str, str], None]  # (kind, subject, detail)


class StepFailed(RuntimeError):
    pass


class Orchestrator:
    def __init__(
        self,
        llm: LLM,
        tools: ToolRegistry,
        store: CheckpointStore,
        approver: Approver,
        settings: Settings | None = None,
        on_event: EventHandler | None = None,
    ) -> None:
        self.llm = TracedLLM(llm)  # every model call becomes an `llm` span
        self.tools = tools
        self.store = store
        self.approver = approver
        self.settings = settings or Settings()
        self._on_event = on_event

    # --- public API ---------------------------------------------------------------------

    async def run(self, goal: str, run_id: str | None = None) -> RunState:
        state = RunState.new(goal, run_id)
        try:
            async with use_tracer(self._tracer(state)), span("run", "run", goal=goal) as root:
                await self._save(state)
                self._emit("run", state.run_id, goal)
                await self._plan(state)
                await self._execute(state)
                root.attrs["status"] = state.status
        finally:
            await self._save(state)  # the checkpoint now includes the closed run span
        return state

    async def resume(self, run_id: str) -> RunState:
        state = await self.store.load(run_id)
        if state is None:
            raise KeyError(f"no checkpoint for run {run_id!r}")
        if state.status == "done":
            return state
        try:
            async with use_tracer(self._tracer(state)), span("resume", "run") as root:
                self._emit("resume", state.run_id, state.goal)
                if state.plan is None:
                    await self._plan(state)
                # Anything not finished runs again: interrupted, failed and skipped steps.
                for record in state.steps.values():
                    if record.status is not StepStatus.DONE:
                        record.status = StepStatus.PENDING
                        record.error = None
                state.status = "running"
                state.error = None
                await self._execute(state)
                root.attrs["status"] = state.status
        finally:
            await self._save(state)
        return state

    # --- planning -----------------------------------------------------------------------

    async def _plan(self, state: RunState) -> None:
        try:
            async with span("plan", "plan") as current:
                plan = await make_plan(self.llm, state.goal, self.tools)
                current.attrs["steps"] = len(plan.steps)
        except Exception as exc:
            state.status = "failed"
            state.error = f"planning failed: {exc}"
            await self._save(state)
            raise
        state.plan = plan
        state.steps = {s.id: StepRecord() for s in plan.steps}
        state.status = "running"
        await self._save(state)
        # Machine-readable plan for UIs; the CLI prints the per-step "plan" events instead.
        self._emit("plan_ready", state.run_id, plan.model_dump_json())
        for step in plan.steps:
            deps = f" (after {', '.join(step.depends_on)})" if step.depends_on else ""
            self._emit("plan", step.id, step.task + deps)

    # --- DAG execution ------------------------------------------------------------------

    async def _execute(self, state: RunState) -> RunState:
        plan = state.plan
        assert plan is not None
        semaphore = asyncio.Semaphore(self.settings.max_parallel)
        running: dict[asyncio.Task[None], str] = {}

        while True:
            self._skip_blocked(plan, state)
            launched = set(running.values())
            for step in plan.steps:
                record = state.steps[step.id]
                if (
                    step.id not in launched
                    and record.status is StepStatus.PENDING
                    and all(state.steps[d].status is StepStatus.DONE for d in step.depends_on)
                ):
                    task = asyncio.create_task(self._run_step(state, step, semaphore))
                    running[task] = step.id
            if not running:
                break
            done, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                running.pop(task)
                task.result()  # _run_step handles its own errors; re-raise only real bugs
            await self._save(state)

        statuses = [r.status for r in state.steps.values()]
        if all(s is StepStatus.DONE for s in statuses):
            state.status = "done"
        elif any(s is StepStatus.DONE for s in statuses):
            state.status = "partial"
        else:
            state.status = "failed"
            state.error = "no step completed"
            await self._save(state)
            return state

        await self._save(state)
        try:
            state.final_answer = await self._synthesize(state)
        except Exception as exc:
            state.status = "partial"
            state.error = f"final synthesis failed: {exc}"
        await self._save(state)
        self._emit("finish", state.run_id, state.status)
        return state

    def _skip_blocked(self, plan: Plan, state: RunState) -> None:
        """Skip pending steps whose dependencies failed or were skipped (transitively)."""
        changed = True
        while changed:
            changed = False
            for step in plan.steps:
                record = state.steps[step.id]
                if record.status is not StepStatus.PENDING:
                    continue
                blocked = [
                    d
                    for d in step.depends_on
                    if state.steps[d].status in (StepStatus.FAILED, StepStatus.SKIPPED)
                ]
                if blocked:
                    record.status = StepStatus.SKIPPED
                    record.error = f"blocked: dependency {', '.join(blocked)} did not complete"
                    self._emit("skip", step.id, record.error)
                    changed = True

    async def _run_step(self, state: RunState, step: Step, semaphore: asyncio.Semaphore) -> None:
        async with span(step.id, "step", task=step.task, depends_on=step.depends_on) as current:
            try:
                await self._run_step_body(state, step, semaphore)
            finally:
                record = state.steps[step.id]
                current.attrs["status"] = record.status.value
                current.attrs["attempts"] = record.attempts
                if record.status is StepStatus.FAILED:
                    current.status, current.error = "error", record.error

    async def _run_step_body(
        self, state: RunState, step: Step, semaphore: asyncio.Semaphore
    ) -> None:
        record = state.steps[step.id]

        # Approval happens before taking a worker slot, so waiting on a human
        # does not block other steps.
        if step.requires_approval:
            record.status = StepStatus.AWAITING_APPROVAL
            await self._save(state)
            if not await self._approve(f"Run step {step.id!r}: {step.task}"):
                record.status = StepStatus.SKIPPED
                record.error = "declined by the human reviewer"
                self._emit("skip", step.id, record.error)
                return

        async with semaphore:
            record.status = StepStatus.RUNNING
            record.started_at = time.time()
            self._emit("start", step.id, step.task)
            last_error = ""
            for attempt in range(1, self.settings.step_max_retries + 2):
                record.attempts = attempt
                try:
                    async with span(f"attempt {attempt}", "attempt"):
                        result = await asyncio.wait_for(
                            self._agent_loop(state, step), timeout=self.settings.step_timeout_s
                        )
                except RefusalError as exc:
                    last_error = str(exc)
                    break  # retrying the same request will not change a refusal
                except TimeoutError:
                    last_error = f"timed out after {self.settings.step_timeout_s:.0f}s"
                except Exception as exc:  # step boundary: record any failure, keep the run alive
                    last_error = f"{type(exc).__name__}: {exc}"
                else:
                    record.status = StepStatus.DONE
                    record.result = result
                    record.finished_at = time.time()
                    self._emit("done", step.id, _preview(result))
                    return
                if attempt <= self.settings.step_max_retries:
                    self._emit("retry", step.id, last_error)

            record.status = StepStatus.FAILED
            record.error = last_error
            record.finished_at = time.time()
            self._emit("fail", step.id, last_error)

    async def _agent_loop(self, state: RunState, step: Step) -> str:
        """One worker agent: call the model, run requested tools in parallel, repeat."""
        content = f"Overall goal: {state.goal}\n\nYour step ({step.id}): {step.task}"
        context = self._dependency_context(state, step)
        if context:
            content += f"\n\nResults from earlier steps:\n\n{context}"
        messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
        tools = self.tools.api_schemas(step.tools) if step.tools else None

        for _ in range(self.settings.max_tool_turns):
            response = await self.llm.create(system=STEP_SYSTEM, messages=messages, tools=tools)
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "pause_turn":
                continue
            if response.stop_reason == "max_tokens":
                raise StepFailed("the response hit max_tokens")

            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if response.stop_reason != "tool_use" or not tool_uses:
                text = "\n".join(b.text for b in response.content if b.type == "text").strip()
                if not text:
                    raise StepFailed("the model returned no text")
                return text

            # Parallel tool execution; all results go back in one user message.
            results = await asyncio.gather(*(self._call_tool(step, b) for b in tool_uses))
            messages.append({"role": "user", "content": list(results)})

        raise StepFailed(f"exceeded {self.settings.max_tool_turns} tool turns")

    async def _call_tool(self, step: Step, block: Any) -> dict[str, Any]:
        def result(text: str, is_error: bool = False) -> dict[str, Any]:
            out: dict[str, Any] = {"type": "tool_result", "tool_use_id": block.id, "content": text}
            if is_error:
                out["is_error"] = True
            return out

        if block.name not in step.tools:
            return result(f"Tool {block.name!r} is not available in this step.", is_error=True)
        args = dict(block.input)
        async with span(block.name, "tool", args=_preview(json.dumps(args), 200)) as current:
            out = await self._run_tool(step, block, args, result)
            current.attrs["is_error"] = bool(out.get("is_error"))
            return out

    async def _run_tool(
        self, step: Step, block: Any, args: dict[str, Any],
        result: Callable[..., dict[str, Any]],
    ) -> dict[str, Any]:
        tool = self.tools.get(block.name)
        self._emit("tool", step.id, f"{block.name} {_preview(json.dumps(args), 120)}")

        # A step the reviewer already approved as a whole doesn't ask again per tool call.
        needs_approval = tool.side_effects and not step.requires_approval
        if needs_approval and not await self._approve(
            f"Step {step.id!r} wants to call {block.name} with {_preview(json.dumps(args), 500)}"
        ):
            return result(
                "The human reviewer declined this action. Continue without it, "
                "or explain what could not be done.",
                is_error=True,
            )
        try:
            return result(await tool.fn(args))
        except Exception as exc:  # tool boundary: errors go back to the model
            return result(f"{type(exc).__name__}: {exc}", is_error=True)

    async def _synthesize(self, state: RunState) -> str:
        assert state.plan is not None
        parts = []
        for step in state.plan.steps:
            record = state.steps[step.id]
            body = record.result if record.status is StepStatus.DONE else (
                f"[{record.status.value}: {record.error}]"
            )
            parts.append(f"## {step.id}: {step.task}\n{body}")
        async with span("synthesis", "synthesis"):
            response = await self.llm.create(
                system=SYNTH_SYSTEM,
                messages=[
                    {
                        "role": "user",
                        "content": f"Goal: {state.goal}\n\nStep results:\n\n"
                        + "\n\n".join(parts),
                    }
                ],
            )
        return "\n".join(b.text for b in response.content if b.type == "text").strip()

    # --- helpers ------------------------------------------------------------------------

    @staticmethod
    def _dependency_context(state: RunState, step: Step) -> str:
        return "\n\n".join(
            f"[{dep}]\n{state.steps[dep].result}" for dep in step.depends_on
        )

    async def _approve(self, request: str) -> bool:
        async with span("approval", "approval", request=_preview(request, 200)) as current:
            approved = await self.approver.approve(request)
            current.attrs["approved"] = approved
            return approved

    def _tracer(self, state: RunState) -> Tracer:
        def on_end(finished: Span) -> None:
            self._emit("span", finished.name, finished.model_dump_json())

        return Tracer(state.trace, on_end)

    async def _save(self, state: RunState) -> None:
        state.usage = dict(self.llm.usage)
        await self.store.save(state)

    def _emit(self, kind: str, subject: str, detail: str) -> None:
        if self._on_event:
            self._on_event(kind, subject, detail)


def _preview(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."
