"""Long-term memory: what earlier runs found out, searchable by later runs.

Two kinds of entries are kept:

- `run`: the goal and final answer of every run that finished with status `done`. A run
  that is resumed and finishes again replaces its entry instead of adding a second one.
- `answer`: a question an agent asked the human and the answer it got. Saving these means
  the next run can find "use type hints" or "the API base URL is ..." without asking again.

Entries live in one JSON file, written atomically, and are found with BM25 keyword search
(the same scorer the document search uses), so memory needs no extra packages or models.
Recalled entries are shown to the planner and the workers as notes from past runs that may be
out of date, never as instructions.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from orchestrator.rag.bm25 import BM25Index
from orchestrator.rag.text import tokenize

MemoryKind = Literal["run", "answer"]
MAX_TEXT_CHARS = 2000  # per entry; long answers are cut so prompts stay small
MAX_ENTRIES = 1000  # oldest entries are dropped beyond this


class MemoryEntry(BaseModel):
    id: str
    kind: MemoryKind
    title: str  # the goal (run) or the question (answer)
    text: str  # the final answer (run) or the human's answer (answer)
    run_id: str
    created_at: float = Field(default_factory=time.time)

    def as_note(self) -> str:
        when = time.strftime("%Y-%m-%d", time.localtime(self.created_at))
        if self.kind == "answer":
            head = f"[{self.id}] {when}, the human answered a question from run {self.run_id}"
            return f"{head}\nQ: {self.title}\nA: {self.text}"
        return f"[{self.id}] {when}, past run goal: {self.title}\nResult: {self.text}"


class MemoryStore:
    """All entries in one JSON file. Small enough to load per search; writes are atomic."""

    def __init__(self, root: Path) -> None:
        self.path = root / "memory.json"
        self._lock = asyncio.Lock()

    # --- reading -------------------------------------------------------------------------

    def _read(self) -> list[MemoryEntry]:
        if not self.path.exists():
            return []
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return [MemoryEntry.model_validate(item) for item in data.get("entries", [])]

    async def all(self) -> list[MemoryEntry]:
        return await asyncio.to_thread(self._read)

    async def search(self, query: str, k: int = 3, min_shared: int = 1) -> list[MemoryEntry]:
        """BM25 search. `min_shared` drops entries that share fewer distinct terms with the
        query (stopwords never count), so one common word like "write" isn't a match."""
        entries = await self.all()
        terms = set(tokenize(query))
        if not entries or not terms:
            return []
        texts = {e.id: f"{e.title}\n{e.text}" for e in entries}
        index = BM25Index()
        index.add(list(texts), list(texts.values()))
        by_id = {e.id: e for e in entries}
        needed = min(min_shared, len(terms))
        return [
            by_id[entry_id]
            for entry_id, _ in index.search(query, len(entries))
            if len(terms & set(tokenize(texts[entry_id]))) >= needed
        ][:k]

    # --- writing -------------------------------------------------------------------------

    def _write(self, entries: list[MemoryEntry]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        payload = {"entries": [e.model_dump() for e in entries[-MAX_ENTRIES:]]}
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    async def add(self, entry: MemoryEntry) -> None:
        """Insert, or replace the entry with the same id."""
        entry = entry.model_copy(update={"text": _cap(entry.text), "title": _cap(entry.title)})
        async with self._lock:

            def update() -> None:
                entries = [e for e in self._read() if e.id != entry.id]
                entries.append(entry)
                self._write(entries)

            await asyncio.to_thread(update)

    async def forget(self, entry_id: str) -> bool:
        async with self._lock:

            def remove() -> bool:
                entries = self._read()
                kept = [e for e in entries if e.id != entry_id]
                if len(kept) == len(entries):
                    return False
                self._write(kept)
                return True

            return await asyncio.to_thread(remove)

    async def clear(self) -> int:
        async with self._lock:

            def wipe() -> int:
                count = len(self._read())
                self._write([])
                return count

            return await asyncio.to_thread(wipe)


def format_notes(entries: list[MemoryEntry]) -> str:
    return "\n\n".join(e.as_note() for e in entries)


def _cap(text: str) -> str:
    text = text.strip()
    return text if len(text) <= MAX_TEXT_CHARS else text[: MAX_TEXT_CHARS - 12] + " [truncated]"
