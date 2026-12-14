"""Human-in-the-loop approval gates."""

from __future__ import annotations

import asyncio
from typing import Protocol


class Approver(Protocol):
    async def approve(self, request: str) -> bool: ...


class AutoApprover:
    """Answers every request the same way. For tests and unattended runs."""

    def __init__(self, decision: bool = True) -> None:
        self.decision = decision
        self.requests: list[str] = []

    async def approve(self, request: str) -> bool:
        self.requests.append(request)
        return self.decision


class ConsoleApprover:
    """Asks on the terminal. A lock keeps prompts from parallel steps from interleaving."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()

    async def approve(self, request: str) -> bool:
        async with self._lock:
            try:
                answer = await asyncio.to_thread(
                    input, f"\n[approval needed] {request}\nApprove? [y/N] "
                )
            except EOFError:  # no interactive terminal: treat as "no"
                return False
        return answer.strip().lower() in {"y", "yes"}
