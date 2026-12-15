"""Planner: turns a goal into a validated DAG of steps, with one self-correction round."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from orchestrator.dag import Plan
from orchestrator.llm import LLM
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
                },
                "required": ["id", "task", "depends_on", "tools", "requires_approval"],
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
    system = PLANNER_SYSTEM.format(
        max_steps=max_steps, catalog=tools.catalog() or "(no tools available)"
    )
    content = f"Goal: {goal}"
    if notes:
        content += (
            "\n\nNotes from earlier runs (background only, possibly out of date; use them "
            "where they help, for example to follow an answer the human gave before):\n\n"
            + notes
        )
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
            errors = plan.validate_dag(tools.names)
            if len(plan.steps) > max_steps:
                errors.append(f"the plan has {len(plan.steps)} steps; the limit is {max_steps}")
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

    raise PlanningError("could not produce a valid plan: " + "; ".join(errors))
