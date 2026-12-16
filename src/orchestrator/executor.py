"""The orchestrator: plans a goal, runs the DAG in parallel, checkpoints, then synthesizes."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any, Literal

from orchestrator.approval import Approver
from orchestrator.checkpoint import (
    CheckpointStore,
    HumanExchange,
    Replan,
    RunState,
    StepRecord,
    StepStatus,
)
from orchestrator.config import Settings
from orchestrator.dag import Plan, Step
from orchestrator.llm import LLM, RefusalError
from orchestrator.memory import MemoryEntry, MemoryStore, format_notes
from orchestrator.planner import make_plan, make_replan
from orchestrator.roles import ROLES
from orchestrator.tools import ToolRegistry, object_schema
from orchestrator.tracing import Span, TracedLLM, Tracer, span, use_tracer

STEP_SYSTEM = """You are a worker agent executing one step of a larger plan. Complete only \
the step you are given, using the tools provided when they help. Results from earlier steps \
are included as context: build on them instead of redoing their work. Finish with a concise, \
self-contained result that later steps can use directly."""

SYNTH_SYSTEM = """You write the final answer for a multi-step task. You receive the user's \
goal and the result of each step, with a note for any step that failed or was skipped. \
Answer the goal directly using the step results. If something is missing because a step \
failed or was skipped, say what is missing."""

NOTES_INTRO = "Notes from earlier runs (background only, possibly out of date):"

# Tools the orchestrator itself provides to every worker, next to the planned tools.
ASK_HUMAN = "ask_human"
RECALL_MEMORY = "recall_memory"
ASK_HUMAN_TOOL: dict[str, Any] = {
    "name": ASK_HUMAN,
    "description": "Ask the human operator a question and wait for the answer. Use it only "
    "when you cannot finish the step well without information or a decision that only they "
    "have, such as a missing requirement or a choice between options that changes the "
    "result. Ask one clear, specific question. File writes are approved separately, so never "
    "ask permission for them. If no answer comes back, continue with your best judgment and "
    "state the assumption you made.",
    "input_schema": object_schema({"question": {"type": "string"}}),
    "strict": True,
}
RECALL_MEMORY_TOOL: dict[str, Any] = {
    "name": RECALL_MEMORY,
    "description": "Search notes from earlier runs: past goals with their results, and "
    "answers the human gave to earlier questions. Returns up to 5 notes. Check it before "
    "asking the human something they may have answered already.",
    "input_schema": object_schema({"query": {"type": "string"}}),
    "strict": True,
}

EventHandler = Callable[[str, str, str], None]  # (kind, subject, detail)


class _Deadline:
    """A step's timeout that stops counting while the step waits for a human.

    Several tool calls of one step can wait at the same time, so pauses are counted and the
    clock restarts only when the last one returns.
    """

    def __init__(self, timeout: asyncio.Timeout) -> None:
        self.timeout = timeout
        self.paused = 0
        self.remaining: float | None = None

    def pause(self) -> None:
        if self.paused == 0:
            when = self.timeout.when()
            if when is not None:
                self.remaining = max(when - asyncio.get_running_loop().time(), 0.0)
                self.timeout.reschedule(None)
        self.paused += 1

    def resume(self) -> None:
        self.paused -= 1
        if self.paused == 0 and self.remaining is not None:
            self.timeout.reschedule(asyncio.get_running_loop().time() + self.remaining)
            self.remaining = None


_deadline: ContextVar[_Deadline | None] = ContextVar("step_deadline", default=None)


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
        memory: MemoryStore | None = None,
    ) -> None:
        self.llm = TracedLLM(llm)  # every model call becomes an `llm` span
        self.tools = tools
        self.store = store
        self.approver = approver
        self.settings = settings or Settings()
        self._on_event = on_event
        self.memory = memory  # long-term memory across runs; None = off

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
            await self._recall(state)
            async with span("plan", "plan") as current:
                plan = await make_plan(
                    self.llm, state.goal, self.tools, notes=state.memory_notes
                )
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
            self._emit("plan", step.id, f"[{step.role}] {step.task}{deps}")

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
                step_id = running.pop(task)
                task.result()  # _run_step handles its own errors; re-raise only real bugs
                if state.steps[step_id].status is StepStatus.FAILED:
                    # Other steps keep running while the planner works on a replacement.
                    await self._replan(state, step_id)
            plan = state.plan
            assert plan is not None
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
        await self._remember_run(state)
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
        async with span(
            step.id, "step", task=step.task, role=step.role, depends_on=step.depends_on
        ) as current:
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

        guidance = ""
        attempts = self.settings.step_max_retries + 1
        while True:
            async with semaphore:
                record.status = StepStatus.RUNNING
                record.started_at = record.started_at or time.time()
                self._emit("start", step.id, step.task)
                last_error = await self._attempt_step(state, step, attempts, guidance)
                if last_error is None:
                    return
            # Out of retries. Before giving up, ask the human once (outside the worker slot,
            # so waiting for them doesn't hold up other steps). An empty answer = fail as usual.
            if guidance or not (self.settings.escalate_on_failure and self.settings.ask_human):
                break
            guidance = await self._escalate(
                state, step, "failure",
                f"Step {step.id!r} failed after {record.attempts} attempt(s): {last_error}\n"
                f"Task: {step.task}\n"
                "Reply with guidance to try once more (a missing detail, a simpler approach), "
                "or leave it empty to mark the step failed.",
            )
            if not guidance:
                break
            attempts = 1
            self._emit("retry", step.id, "retrying with the human's guidance")

        record.status = StepStatus.FAILED
        record.error = last_error
        record.finished_at = time.time()
        self._emit("fail", step.id, last_error)

    async def _attempt_step(
        self, state: RunState, step: Step, attempts: int, guidance: str
    ) -> str | None:
        """Run up to `attempts` attempts. Returns None on success, else the last error."""
        record = state.steps[step.id]
        last_error = ""
        for n in range(1, attempts + 1):
            record.attempts += 1
            try:
                async with span(f"attempt {record.attempts}", "attempt"):
                    async with asyncio.timeout(self.settings.step_timeout_s) as timeout:
                        token = _deadline.set(_Deadline(timeout))
                        try:
                            result = await self._agent_loop(state, step, guidance)
                        finally:
                            _deadline.reset(token)
            except RefusalError as exc:
                return str(exc)  # retrying the same request will not change a refusal
            except TimeoutError:
                last_error = f"timed out after {self.settings.step_timeout_s:.0f}s"
            except Exception as exc:  # step boundary: record any failure, keep the run alive
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                record.status = StepStatus.DONE
                record.result = result
                record.error = None
                record.finished_at = time.time()
                self._emit("done", step.id, _preview(result))
                return None
            if n < attempts:
                self._emit("retry", step.id, last_error)
        return last_error

    async def _agent_loop(self, state: RunState, step: Step, guidance: str = "") -> str:
        """One worker agent: call the model, run requested tools in parallel, repeat."""
        content = f"Overall goal: {state.goal}\n\nYour step ({step.id}): {step.task}"
        context = self._dependency_context(state, step)
        if context:
            content += f"\n\nResults from earlier steps:\n\n{context}"
        if state.memory_notes:
            content += f"\n\n{NOTES_INTRO}\n\n{state.memory_notes}"
        if guidance:
            content += (
                "\n\nEarlier attempts at this step failed. The human operator's guidance: "
                + guidance
            )
        messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
        tools = self._step_tools(step) or None
        system = _worker_system(step.role)

        for _ in range(self.settings.max_tool_turns):
            response = await self.llm.create(system=system, messages=messages, tools=tools)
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
            results = await asyncio.gather(*(self._call_tool(state, step, b) for b in tool_uses))
            messages.append({"role": "user", "content": list(results)})

        raise StepFailed(f"exceeded {self.settings.max_tool_turns} tool turns")

    def _step_tools(self, step: Step) -> list[dict[str, Any]]:
        """The step's planned tools, then the orchestrator's own (after, so order is stable)."""
        schemas = self.tools.api_schemas(step.tools) if step.tools else []
        if self.memory is not None:
            schemas.append(RECALL_MEMORY_TOOL)
        if self.settings.ask_human:
            schemas.append(ASK_HUMAN_TOOL)
        return schemas

    async def _call_tool(self, state: RunState, step: Step, block: Any) -> dict[str, Any]:
        def result(text: str, is_error: bool = False) -> dict[str, Any]:
            out: dict[str, Any] = {"type": "tool_result", "tool_use_id": block.id, "content": text}
            if is_error:
                out["is_error"] = True
            return out

        builtin = (block.name == ASK_HUMAN and self.settings.ask_human) or (
            block.name == RECALL_MEMORY and self.memory is not None
        )
        if builtin:
            args = dict(block.input)
            self._emit("tool", step.id, f"{block.name} {_preview(json.dumps(args), 120)}")
            async with span(block.name, "tool", args=_preview(json.dumps(args), 200)) as current:
                out = result(await self._builtin_tool(state, step, block.name, args))
                current.attrs["is_error"] = False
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

    async def _builtin_tool(
        self, state: RunState, step: Step, name: str, args: dict[str, Any]
    ) -> str:
        if name == RECALL_MEMORY:
            assert self.memory is not None
            entries = await self.memory.search(str(args.get("query", "")), k=5)
            return format_notes(entries) if entries else "No matching notes from earlier runs."
        question = str(args.get("question", "")).strip()
        if not question:
            return "The question was empty, so nothing was asked."
        answer = await self._escalate(state, step, "question", question)
        if not answer:
            return (
                "No answer from the human. Continue with your best judgment and state the "
                "assumption you made."
            )
        return f"The human answered: {answer}"

    async def _escalate(
        self, state: RunState, step: Step, kind: Literal["question", "failure"], question: str
    ) -> str:
        """Ask the human, pausing the step's timeout while they think. Returns "" for none."""
        record = state.steps[step.id]
        exchange = HumanExchange(kind=kind, question=question)
        record.escalations.append(exchange)
        previous = record.status
        record.status = StepStatus.AWAITING_INPUT
        await self._save(state)
        request = question if kind == "failure" else f"Step {step.id!r} asks: {question}"
        self._emit("ask", step.id, question)

        ask = getattr(self.approver, "ask", None)
        deadline = _deadline.get()
        if deadline is not None:
            deadline.pause()
        try:
            async with span("human", "human", reason=kind, question=_preview(question, 200)) as cur:
                answer = (await ask(request)).strip() if ask is not None else ""
                cur.attrs["answered"] = bool(answer)
        finally:
            if deadline is not None:
                deadline.resume()

        exchange.answer = answer
        record.status = previous
        await self._save(state)
        self._emit("answer", step.id, _preview(answer) if answer else "(no answer)")
        if answer and kind == "question" and self.memory is not None:
            entry = MemoryEntry(
                id=f"{state.run_id}-{step.id}-{len(record.escalations)}",
                kind="answer", title=question, text=answer, run_id=state.run_id,
            )
            await self._memory_write(self.memory.add(entry))
        return answer

    # --- re-planning --------------------------------------------------------------------

    async def _replan(self, state: RunState, failed_id: str) -> None:
        """Replace a step that failed for good, and its dependents, with new planned steps.

        Steps that don't depend on the failed one are untouched and may still be running.
        If the planner gives up or fails, the plan stays as it was and the dependents are
        skipped as usual.
        """
        if len(state.replans) >= self.settings.max_replans:
            return
        plan = state.plan
        assert plan is not None
        removed_ids = _dependents(plan, failed_id) | {failed_id}
        kept = [s for s in plan.steps if s.id not in removed_ids]
        removed = [plan.get(failed_id)] + [
            s for s in plan.steps if s.id in removed_ids and s.id != failed_id
        ]
        failed = state.steps[failed_id]
        replan = Replan(
            failed_step=failed_id,
            error=failed.error or "unknown error",
            removed=removed,
            records={s.id: state.steps[s.id].model_copy(deep=True) for s in removed},
        )
        self._emit("replan", failed_id, "step failed for good; asking the planner to "
                   f"replace {', '.join(s.id for s in removed)}")
        new_steps: list[Step] = []
        try:
            async with span("replan", "plan", failed_step=failed_id) as current:
                new_steps = await make_replan(
                    self.llm, state.goal, self.tools, kept=kept, removed=removed_ids,
                    situation=self._replan_situation(state, kept, removed),
                )
                current.attrs["added"] = [s.id for s in new_steps]
        except Exception as exc:  # the run carries on as if there were no re-planning
            replan.note = f"re-planning failed: {exc}"
        else:
            if not new_steps:
                replan.note = "the planner found no other way to do this"
        state.replans.append(replan)
        if not new_steps:
            self._emit("replan", failed_id, replan.note)
            await self._save(state)
            return

        replan.added = [s.id for s in new_steps]
        state.plan = Plan(steps=[*kept, *new_steps])
        for step_id in removed_ids:
            del state.steps[step_id]
        for step in new_steps:
            state.steps[step.id] = StepRecord()
        await self._save(state)
        self._emit("replan", failed_id, "replaced by " + ", ".join(replan.added))
        self._emit("plan_ready", state.run_id, state.plan.model_dump_json())
        for step in new_steps:
            deps = f" (after {', '.join(step.depends_on)})" if step.depends_on else ""
            self._emit("plan", step.id, f"[{step.role}] {step.task}{deps}")

    @staticmethod
    def _replan_situation(state: RunState, kept: list[Step], removed: list[Step]) -> str:
        lines = [f"Goal: {state.goal}", "", "Finished steps (use their results, don't redo them):"]
        for step in kept:
            record = state.steps[step.id]
            if record.status is StepStatus.DONE:
                lines.append(f"- {step.id} ({step.role}): {step.task}\n  Result: "
                             + _preview(record.result or "", 600))
        others = [s for s in kept if state.steps[s.id].status is not StepStatus.DONE]
        if others:
            lines += ["", "Other steps still in the plan (not finished yet):"]
            lines += [f"- {s.id} ({s.role}): {s.task}" for s in others]
        failed, *dependents = removed
        record = state.steps[failed.id]
        lines += ["", f"Failed step: {failed.id} ({failed.role}): {failed.task}",
                  f"Tools it had: {', '.join(failed.tools) or 'none'}",
                  f"Error after {record.attempts} attempt(s): {record.error}"]
        guidance = [e.answer for e in record.escalations if e.kind == "failure" and e.answer]
        if guidance:
            lines.append("The human's guidance, which was tried too: " + " / ".join(guidance))
        if dependents:
            lines += ["", "Removed with it, because they depended on it:"]
            lines += [f"- {s.id} ({s.role}): {s.task}" for s in dependents]
        return "\n".join(lines)

    # --- long-term memory ---------------------------------------------------------------

    async def _recall(self, state: RunState) -> None:
        if self.memory is None or self.settings.memory_recall_k <= 0:
            return
        try:
            # Two shared terms at least: recall should be about the same subject, not just
            # another goal that also starts with "write".
            entries = await self.memory.search(
                state.goal, k=self.settings.memory_recall_k, min_shared=2
            )
        except Exception as exc:  # memory is a help, never a reason to fail the run
            self._emit("memory", state.run_id, f"recall failed: {type(exc).__name__}: {exc}")
            return
        state.memory_notes = format_notes(entries)
        if entries:
            self._emit("memory", state.run_id,
                       f"recalled {len(entries)}: " + ", ".join(e.id for e in entries))

    async def _remember_run(self, state: RunState) -> None:
        # Only finished runs: a partial answer ("step X was declined") would mislead later
        # runs. A partial run that is resumed and finishes is saved then.
        if self.memory is None or state.status != "done" or not state.final_answer:
            return
        entry = MemoryEntry(
            id=state.run_id, kind="run", title=state.goal, text=state.final_answer,
            run_id=state.run_id,
        )
        if await self._memory_write(self.memory.add(entry)):
            self._emit("memory", state.run_id, "saved this run to long-term memory")

    async def _memory_write(self, write: Any) -> bool:
        try:
            await write
        except Exception as exc:
            self._emit("memory", "", f"could not save to memory: {type(exc).__name__}: {exc}")
            return False
        return True

    async def _synthesize(self, state: RunState) -> str:
        assert state.plan is not None
        parts = []
        for step in state.plan.steps:
            record = state.steps[step.id]
            body = record.result if record.status is StepStatus.DONE else (
                f"[{record.status.value}: {record.error}]"
            )
            parts.append(f"## {step.id}: {step.task}\n{body}")
        for r in state.replans:
            outcome = f"replaced by {', '.join(r.added)}" if r.added else r.note
            parts.append(f"## note: step {r.failed_step} failed ({r.error}); {outcome}")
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


def _dependents(plan: Plan, step_id: str) -> set[str]:
    """Every step that depends on `step_id`, directly or through other steps."""
    found: set[str] = set()
    frontier = {step_id}
    while frontier:
        frontier = {
            s.id for s in plan.steps
            if s.id not in found and frontier.intersection(s.depends_on)
        }
        found |= frontier
    return found


def _worker_system(role: str) -> str:
    """The worker prompt plus the role's own instructions (none for `general`)."""
    known = ROLES.get(role)
    extra = known.instructions if known else ""
    return f"{STEP_SYSTEM}\n\n{extra}" if extra else STEP_SYSTEM


def _preview(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."
