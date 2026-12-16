"""Plan model: a directed acyclic graph of steps."""

from __future__ import annotations

from collections import deque

from pydantic import BaseModel, Field


class Step(BaseModel):
    id: str
    task: str
    depends_on: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)
    requires_approval: bool = False
    role: str = "general"  # see orchestrator.roles; old plans without a role load as general


class Plan(BaseModel):
    steps: list[Step]

    def get(self, step_id: str) -> Step:
        for step in self.steps:
            if step.id == step_id:
                return step
        raise KeyError(step_id)

    def validate_dag(self, known_tools: set[str]) -> list[str]:
        """Return every problem with the plan; an empty list means it is a valid DAG."""
        errors: list[str] = []
        if not self.steps:
            errors.append("the plan has no steps")

        ids: set[str] = set()
        for step in self.steps:
            if step.id in ids:
                errors.append(f"duplicate step id {step.id!r}")
            ids.add(step.id)

        for step in self.steps:
            for dep in step.depends_on:
                if dep == step.id:
                    errors.append(f"step {step.id!r} depends on itself")
                elif dep not in ids:
                    errors.append(f"step {step.id!r} depends on unknown step {dep!r}")
            for tool in step.tools:
                if tool not in known_tools:
                    errors.append(f"step {step.id!r} uses unknown tool {tool!r}")

        if not errors and self.topological_order() is None:
            errors.append("the dependencies contain a cycle")
        return errors

    def topological_order(self) -> list[str] | None:
        """Kahn's algorithm. Returns None when the graph has a cycle."""
        indegree = {s.id: len(set(s.depends_on)) for s in self.steps}
        children: dict[str, list[str]] = {s.id: [] for s in self.steps}
        for step in self.steps:
            for dep in set(step.depends_on):
                children[dep].append(step.id)

        queue = deque(step_id for step_id, n in indegree.items() if n == 0)
        order: list[str] = []
        while queue:
            node = queue.popleft()
            order.append(node)
            for child in children[node]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)
        return order if len(order) == len(self.steps) else None
