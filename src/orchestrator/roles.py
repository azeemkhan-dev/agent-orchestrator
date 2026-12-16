"""Worker roles: the planner assigns each step to a specialist.

A role adds its own instructions to the worker's system prompt and limits which tools the
planner may give the step. A reviewer, for example, can read files and check syntax but
can't write files, so checking work and changing it stay separate. `ask_human` and
`recall_memory` are the orchestrator's own tools and stay available in every role.

`general` has no tool limit. Plans saved before roles existed load with it, so old
checkpoints still resume.
"""

from __future__ import annotations

from dataclasses import dataclass

from orchestrator.dag import Plan


@dataclass(frozen=True)
class Role:
    name: str
    summary: str  # one line for the planner's role catalog
    instructions: str  # added to the worker's system prompt
    tools: frozenset[str] | None  # None = any tool


ROLES: dict[str, Role] = {
    role.name: role
    for role in (
        Role(
            "researcher",
            "gathers facts: searches documents, reads files, does arithmetic",
            "Your role: researcher. Find the facts the step needs and report them with "
            "where each one came from (a document, a file, a calculation). Say plainly "
            "when something could not be found instead of guessing.",
            frozenset({"search_docs", "read_file", "list_files", "calculator"}),
        ),
        Role(
            "coder",
            "writes or changes code, checks that it parses, saves files",
            "Your role: coder. Write complete, working code with type hints and short "
            "docstrings. Check it with python_syntax_check when that tool is available, "
            "and fix any error before you finish. Return the final code.",
            frozenset(
                {"python_syntax_check", "read_file", "list_files", "write_file", "calculator"}
            ),
        ),
        Role(
            "reviewer",
            "checks earlier steps' work for bugs and missed requirements; never edits",
            "Your role: reviewer. Check the work from earlier steps against the goal. Look "
            "for bugs, unhandled edge cases and requirements that were missed. You do not "
            "change files. Start your result with 'Verdict: pass' or 'Verdict: needs "
            "changes', then list each issue with a concrete fix.",
            frozenset({"python_syntax_check", "read_file", "list_files", "calculator"}),
        ),
        Role(
            "writer",
            "writes prose from earlier results: explanations, comparisons, summaries",
            "Your role: writer. Turn the results you are given into clear prose for the "
            "reader the goal implies. Use only facts from those results.",
            frozenset({"read_file", "list_files"}),
        ),
        Role(
            "general",
            "anything that fits none of the roles above",
            "",
            None,
        ),
    )
}

DEFAULT_ROLE = "general"


def allowed_tools(role: str, available: set[str]) -> set[str]:
    """The tools a step with this role may use, out of those registered."""
    limit = ROLES[role].tools
    return set(available) if limit is None else set(limit) & available


def role_catalog(available: set[str]) -> str:
    """The roles section of the planner prompt, listing only tools that exist."""
    lines = []
    for role in ROLES.values():
        tools = sorted(allowed_tools(role.name, available))
        if role.tools is None:
            shown = "any tool"
        else:
            shown = ", ".join(tools) if tools else "no tools"
        lines.append(f"- {role.name}: {role.summary} (tools: {shown})")
    return "\n".join(lines)


def check_roles(plan: Plan, available: set[str]) -> list[str]:
    """Every role problem in the plan: unknown roles and tools the role may not use."""
    errors: list[str] = []
    for step in plan.steps:
        if step.role not in ROLES:
            errors.append(
                f"step {step.id!r} has unknown role {step.role!r}; "
                f"use one of: {', '.join(ROLES)}"
            )
            continue
        allowed = allowed_tools(step.role, available)
        for tool in step.tools:
            if tool in available and tool not in allowed:
                errors.append(
                    f"step {step.id!r} is a {step.role} and may not use {tool!r}; "
                    "give it another role or move that work to another step"
                )
    return errors
