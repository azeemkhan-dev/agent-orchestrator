from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Provider = Literal["claude", "gemini"]

DEFAULT_MODELS: dict[str, str] = {
    "claude": "claude-opus-5-5",
    "gemini": "gemini-3.5-flash-lite",
}
# Gemini's free tier has low per-minute limits, so run fewer steps at once by default.
DEFAULT_PARALLEL: dict[str, int] = {"claude": 4, "gemini": 2}


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Every field can be overridden with an ORCH_* environment variable."""

    provider: Provider = "claude"
    model: str = DEFAULT_MODELS["claude"]
    effort: str = "high"  # Claude only: low | medium | high | xhigh | max
    max_tokens: int = 16000
    max_parallel: int = 4  # steps running at the same time
    step_timeout_s: float = 300.0
    step_max_retries: int = 1  # extra attempts after the first failure
    max_tool_turns: int = 12  # tool round-trips allowed inside one step
    checkpoint_dir: Path = Path(".checkpoints")
    # Store checkpoints in Redis instead of files, e.g. redis://localhost:6379/0.
    redis_url: str = ""
    redis_ttl_s: int | None = None  # finished runs expire after this many seconds
    rag_index: Path = Path(".rag_index")  # built by `orchestrator ingest`; enables search_docs
    # Cross-encoder that re-ranks search_docs results, e.g. Xenova/ms-marco-MiniLM-L-6-v2.
    # Empty = off (the model is a download, so it is opt-in).
    rag_rerank: str = ""
    # Escalation: workers get an ask_human tool, and a step that runs out of retries asks
    # the human for guidance before it is marked failed.
    ask_human: bool = True
    escalate_on_failure: bool = True
    # Long-term memory across runs (see orchestrator.memory). Empty memory_dir = off.
    memory_dir: Path | None = Path(".memory")
    memory_recall_k: int = 3  # past entries shown to the planner and workers
    # Re-planning: a step that still fails after retries and guidance is replaced, together
    # with the steps that depend on it, by new steps from the planner. 0 = off.
    max_replans: int = 1  # per run

    @classmethod
    def from_env(cls) -> Settings:
        provider = os.getenv("ORCH_PROVIDER", "claude").strip().lower()
        if provider not in DEFAULT_MODELS:
            raise ValueError(f"ORCH_PROVIDER must be 'claude' or 'gemini', not {provider!r}")
        return cls(
            provider=provider,  # type: ignore[arg-type]  # checked just above
            model=os.getenv("ORCH_MODEL", DEFAULT_MODELS[provider]),
            effort=os.getenv("ORCH_EFFORT", cls.effort),
            max_tokens=int(os.getenv("ORCH_MAX_TOKENS", cls.max_tokens)),
            max_parallel=int(os.getenv("ORCH_MAX_PARALLEL", DEFAULT_PARALLEL[provider])),
            step_timeout_s=float(os.getenv("ORCH_STEP_TIMEOUT_S", cls.step_timeout_s)),
            step_max_retries=int(os.getenv("ORCH_STEP_MAX_RETRIES", cls.step_max_retries)),
            max_tool_turns=int(os.getenv("ORCH_MAX_TOOL_TURNS", cls.max_tool_turns)),
            checkpoint_dir=Path(os.getenv("ORCH_CHECKPOINT_DIR", str(cls.checkpoint_dir))),
            redis_url=os.getenv("ORCH_REDIS_URL", cls.redis_url).strip(),
            redis_ttl_s=int(ttl) if (ttl := os.getenv("ORCH_REDIS_TTL_S")) else None,
            rag_index=Path(os.getenv("ORCH_RAG_INDEX", str(cls.rag_index))),
            rag_rerank=os.getenv("ORCH_RAG_RERANK", cls.rag_rerank).strip(),
            ask_human=_flag("ORCH_ASK_HUMAN", cls.ask_human),
            escalate_on_failure=_flag("ORCH_ESCALATE_ON_FAILURE", cls.escalate_on_failure),
            memory_dir=Path(mem) if (mem := os.getenv("ORCH_MEMORY_DIR", ".memory").strip())
            else None,
            memory_recall_k=int(os.getenv("ORCH_MEMORY_RECALL_K", cls.memory_recall_k)),
            max_replans=int(os.getenv("ORCH_MAX_REPLANS", cls.max_replans)),
        )


def _flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}
