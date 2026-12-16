"""Planner: turns a goal into a validated DAG of steps, with one self-correction round."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from orchestrator.dag import Plan, Step
from orchestrator.llm import LLM
from orchestrator.roles import ROLES, check_roles, role_catalog
from orchestrator.tools import ToolRegistry

PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "task": {"type": "string"},
                    "depends_on": {"type": "array", "items": {"type": "string"}},
                    "tools": {"type": "array", "items": {"type": "string"}},
                    "requires_approval": {"type": "boolean"},
                    "role": {"type": "string", "enum": list(ROLES)},
                },
                "required": ["id", "task", "depends_on", "tools", "requires_approval", "role"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["steps"],
    "additionalProperties": False,
}

PLANNER_SYSTEM = """You are the planning component of a multi-agent orchestrator. Turn the \
user's goal into a plan: a directed acyclic graph of steps that worker agents will execute.

Guidelines:
- Use between 1 and {max_steps} steps. Prefer a few meaningful steps over many tiny ones.
- Give each step a short snake_case id and a task description that a worker can complete \
without seeing the other steps' instructions.
- depends_on lists the ids of the steps whose results this step needs. Steps with no \
dependency between them run in parallel, so add a dependency only when the result is needed.
- tools lists the tools the step may use, chosen only from the catalog below. Leave it empty \
for steps that only need reasoning or writing.
- Set requires_approval to true for a step whose purpose is to change files or take another \
action with side effects.
- Give each step the role that fits its work. A role limits the tools the step may use, so \
choose tools from that role's list. When the goal involves code or other work that must be \
correct, add a reviewer step that depends on the step it checks.

Roles:
{roles}

Tool catalog:
{catalog}"""


class PlanningError(RuntimeError):
    pass


async def make_plan(
    llm: LLM,
    goal: str,
    tools: ToolRegistry,
    *,
    max_steps: int = 8,
    max_attempts: int = 2,
    notes: str = "",
) -> Plan:
    """`notes` are recalled memories from earlier runs, shown as background only."""
    content = f"Goal: {goal}"
    if notes:
        content += (
            "\n\nNotes from earlier runs (background only, possibly out of date; use them "
            "where they help, for example to follow an answer the human gave before):\n\n"
            + notes
        )

    def check(plan: Plan) -> list[str]:
        errors = plan.validate_dag(tools.names) + check_roles(plan, tools.names)
        if len(plan.steps) > max_steps:
            errors.append(f"the plan has {len(plan.steps)} steps; the limit is {max_steps}")
        return errors

    return await _ask_for_plan(
        llm, _system(tools, max_steps), content, check, max_attempts,
        "could not produce a valid plan",
    )


REPLAN_RULES = """

Re-planning: you are now repairing a plan that is already running. One step failed even \
after retries, and it was removed together with the steps that depended on it. Return only \
the NEW steps that replace them and reach the same outcome another way (a different \
approach, smaller pieces, other tools). New steps may depend on the finished steps and the \
other steps still in the plan, by id, and on each other. Do not redo finished work. Give \
every new step an id that is not used yet. If there is no sensible other way, return an \
empty steps list."""


async def make_replan(
    llm: LLM,
    goal: str,
    tools: ToolRegistry,
    *,
    kept: list[Step],
    removed: set[str],
    situation: str,
    max_steps: int = 8,
    max_attempts: int = 2,
) -> list[Step]:
    """Replacement steps for a failed part of a running plan; [] means give up.

    `kept` are the steps that stay in the plan, `removed` the ids taken out (the failed step
    and its dependents), and `situation` describes what finished and what failed.
    """
    reserved = {s.id for s in kept} | removed

    def check(plan: Plan) -> list[str]:
        if not plan.steps:
            return []
        merged = Plan(steps=[*kept, *plan.steps])
        errors = merged.validate_dag(tools.names) + check_roles(plan, tools.names)
        errors += [
            f"step id {s.id!r} belongs to a removed step; choose a new id"
            for s in plan.steps if s.id in removed
        ]
        errors += [
            f"step {s.id!r} depends on removed step {d!r}"
            for s in plan.steps for d in s.depends_on if d in removed
        ]
        if len(plan.steps) > max_steps:
            errors.append(f"{len(plan.steps)} new steps; the limit is {max_steps}")
        return errors

    content = situation + f"\n\nIds already used (do not reuse): {', '.join(sorted(reserved))}"
    plan = await _ask_for_plan(
        llm, _system(tools, max_steps) + REPLAN_RULES, content, check, max_attempts,
        "could not produce a valid replacement",
    )
    return plan.steps


def _system(tools: ToolRegistry, max_steps: int) -> str:
    return PLANNER_SYSTEM.format(
        max_steps=max_steps,
        roles=role_catalog(tools.names),
        catalog=tools.catalog() or "(no tools available)",
    )


async def _ask_for_plan(
    llm: LLM,
    system: str,
    content: str,
    check: Callable[[Plan], list[str]],
    max_attempts: int,
    failure: str,
) -> Plan:
    """Ask for a plan; if `check` finds problems, show them to the model and ask again."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
    errors: list[str] = []
    for _ in range(max_attempts):
        response = await llm.create(system=system, messages=messages, output_schema=PLAN_SCHEMA)
        text = "".join(b.text for b in response.content if b.type == "text")
        try:
            plan = Plan.model_validate_json(text)
        except ValidationError as exc:
            errors = [f"the plan is not valid JSON for the schema: {exc}"]
        else:
            errors = check(plan)
            if not errors:
                return plan

        # Self-correction: show the model what was wrong and ask again.
        messages.append({"role": "assistant", "content": response.content})
        messages.append(
            {
                "role": "user",
                "content": "That plan is invalid:\n- "
                + "\n- ".join(errors)
                + "\nReturn a corrected plan.",
            }
        )

    raise PlanningError(f"{failure}: " + "; ".join(errors))
