"""Human-in-the-loop: approval gates and questions from the agents.

`approve` answers yes or no to an action with side effects. `ask` lets an agent escalate to a
person: it asks a question in plain text and gets a plain-text answer back. An empty answer
means "no answer"; the agent then carries on with its own judgment, or the step fails.
"""

from __future__ import annotations

import asyncio
from typing import Protocol


class Approver(Protocol):
    async def approve(self, request: str) -> bool: ...

    async def ask(self, question: str) -> str: ...


class AutoApprover:
    """Answers every request the same way. For tests and unattended runs."""

    def __init__(self, decision: bool = True, answer: str = "") -> None:
        self.decision = decision
        self.answer = answer
        self.requests: list[str] = []
        self.questions: list[str] = []

    async def approve(self, request: str) -> bool:
        self.requests.append(request)
        return self.decision

    async def ask(self, question: str) -> str:
        self.questions.append(question)
        return self.answer


class ConsoleApprover:
    """Asks on the terminal. A lock keeps prompts from parallel steps from interleaving."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()

    async def _prompt(self, text: str) -> str:
        async with self._lock:
            try:
                return await asyncio.to_thread(input, text)
            except EOFError:  # no interactive terminal: treat as no answer
                return ""

    async def approve(self, request: str) -> bool:
        answer = await self._prompt(f"\n[approval needed] {request}\nApprove? [y/N] ")
        return answer.strip().lower() in {"y", "yes"}

    async def ask(self, question: str) -> str:
        return (await self._prompt(f"\n[question] {question}\nYour answer (Enter to skip): "))\
            .strip()
