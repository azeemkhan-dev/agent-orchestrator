"""Command line: `orchestrator run "goal"`, `orchestrator resume RUN_ID`,
`orchestrator trace RUN_ID`, `orchestrator ingest FOLDER`, `orchestrator memory ...` and
`orchestrator serve`."""

from __future__ import annotations

import argparse
import asyncio
import io
import sys
from pathlib import Path

import anthropic

from orchestrator.approval import Approver, AutoApprover, ConsoleApprover
from orchestrator.checkpoint import RunState, make_checkpoint_store
from orchestrator.config import Settings
from orchestrator.executor import Orchestrator
from orchestrator.llm import RefusalError, make_llm
from orchestrator.memory import MemoryStore, format_notes
from orchestrator.planner import PlanningError
from orchestrator.tools import build_default_registry, reranker_factory


def _print_event(kind: str, subject: str, detail: str) -> None:
    if kind in ("plan_ready", "span"):  # JSON for UIs; see `orchestrator trace` for spans
        return
    # ASCII only: the default Windows console encoding cannot print every symbol.
    print(f"[{kind:<6}] {subject}: {detail}", flush=True)


def _serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from orchestrator.web import create_app
    except ImportError:
        print('The web demo needs extra packages: pip install -e ".[web]"')
        return 1
    settings = Settings.from_env()
    app = create_app(settings, workspace=Path(args.workspace))
    print(f"[config] provider={settings.provider} model={settings.model}")
    print(f"Open http://{args.host}:{args.port} in your browser. Press Ctrl+C to stop.")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def _ingest(args: argparse.Namespace) -> int:
    try:
        from orchestrator.rag.embeddings import FastEmbedder
        from orchestrator.rag.ingest import build_index
    except ImportError:
        print('Document search needs extra packages: pip install -e ".[rag]"')
        return 1
    settings = Settings.from_env()
    folder = Path(args.folder)
    if not folder.is_dir():
        print(f"Not a folder: {folder}")
        return 1
    print(f"Loading embedding model {args.model} ...", flush=True)
    embedder = FastEmbedder(args.model)
    index = build_index(
        folder, settings.rag_index, embedder,
        on_skip=lambda path, why: print(f"[skip  ] {path.name}: {why}"),
    )
    print(f"Indexed {len(index)} documents ({len(index.chunk_text)} chunks) "
          f"into {settings.rag_index}. Agents can now use the search_docs tool.")
    return 0


def _trace(args: argparse.Namespace) -> int:
    import json

    from orchestrator.tracing import format_tree, summarize, to_chrome_trace

    async def load() -> RunState | None:
        return await make_checkpoint_store(Settings.from_env()).load(args.run_id)

    try:
        state = asyncio.run(load())
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1
    if state is None:
        print(f"No checkpoint for run {args.run_id!r}.")
        return 1
    if not state.trace:
        print(f"Run {state.run_id} has no trace (it was recorded before tracing existed).")
        return 1
    totals = summarize(state.trace)
    print(f"Run {state.run_id}: {state.status} | {state.goal}")
    print(
        f"{totals['wall_s']}s wall clock, {totals['step_time_s']}s of step work, "
        f"{totals['llm_calls']} LLM calls ({totals['input_tokens']:,} in / "
        f"{totals['output_tokens']:,} out tokens), {totals['tool_calls']} tool calls, "
        f"{totals['errors']} errors\n"
    )
    print(format_tree(state.trace))
    if args.chrome:
        out = Path(args.chrome)
        out.write_text(json.dumps(to_chrome_trace(state.trace, f"run {state.run_id}")),
                       encoding="utf-8")
        print(f"\nWrote {out}. Open it at https://ui.perfetto.dev (or chrome://tracing).")
    return 0


def _memory(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    if settings.memory_dir is None:
        print("Long-term memory is off (ORCH_MEMORY_DIR is empty).")
        return 1
    memory = MemoryStore(settings.memory_dir)
    if args.action == "list":
        entries = asyncio.run(memory.all())
        for e in reversed(entries):
            print(f"{e.id:<28} {e.kind:<6} {e.title[:80]}")
        print(f"\n{len(entries)} entries in {memory.path}")
    elif args.action == "search":
        found = asyncio.run(memory.search(" ".join(args.text), k=5))
        print(format_notes(found) if found else "No matching entries.")
    elif args.action == "forget":
        if not args.text:
            print("Give the id of the entry to forget (see `orchestrator memory list`).")
            return 1
        removed = asyncio.run(memory.forget(args.text[0]))
        print("Forgotten." if removed else f"No entry with id {args.text[0]!r}.")
        return 0 if removed else 1
    else:  # clear
        print(f"Removed {asyncio.run(memory.clear())} entries.")
    return 0


def _report(state: RunState) -> None:
    print(f"\nRun {state.run_id}: {state.status}")
    if state.error:
        print(f"Error: {state.error}")
    if state.final_answer:
        print("\n" + state.final_answer)
    if state.usage:
        print(
            f"\nTokens: {state.usage.get('input_tokens', 0):,} in, "
            f"{state.usage.get('output_tokens', 0):,} out"
        )
    if state.status != "done":
        print(f"Resume with: orchestrator resume {state.run_id}")
    print(f"Timing trace: orchestrator trace {state.run_id}")


async def _main(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    approver: Approver = AutoApprover(True) if args.auto_approve else ConsoleApprover()
    print(f"[config] provider={settings.provider} model={settings.model} "
          f"parallel={settings.max_parallel}")
    try:
        orchestrator = Orchestrator(
            llm=make_llm(settings),
            tools=build_default_registry(
                Path(args.workspace), settings.rag_index,
                reranker_factory=reranker_factory(settings.rag_rerank),
            ),
            store=make_checkpoint_store(settings),
            approver=approver,
            settings=settings,
            on_event=_print_event,
            memory=MemoryStore(settings.memory_dir) if settings.memory_dir else None,
        )
        if args.command == "run":
            state = await orchestrator.run(args.goal)
        else:
            state = await orchestrator.resume(args.run_id)
    except anthropic.AuthenticationError:
        print("Not signed in to Claude: run `ant auth login` or set ANTHROPIC_API_KEY.")
        return 2
    except (PlanningError, RefusalError, KeyError) as exc:
        print(f"Error: {exc}")
        return 1
    except Exception as exc:  # top-level boundary: show a readable message, not a traceback
        print(f"Error ({type(exc).__name__}): {exc}")
        return 1
    _report(state)
    return 0 if state.status == "done" else 1


def main(argv: list[str] | None = None) -> int:
    from orchestrator import __author__, __email__, __version__

    parser = argparse.ArgumentParser(
        prog="orchestrator", description=__doc__, epilog=f"Made by {__author__} ({__email__})."
    )
    parser.add_argument(
        "--version", action="version",
        version=f"agent-orchestrator {__version__} by {__author__} <{__email__}>",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="plan and run a new goal")
    run_p.add_argument("goal")
    resume_p = sub.add_parser("resume", help="resume an interrupted or partial run")
    resume_p.add_argument("run_id")
    ingest_p = sub.add_parser("ingest", help="index a folder of .txt/.md/.pdf for search_docs")
    ingest_p.add_argument("folder")
    ingest_p.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    trace_p = sub.add_parser("trace", help="show where a run spent its time")
    trace_p.add_argument("run_id")
    trace_p.add_argument("--chrome", metavar="FILE",
                         help="also write the trace as JSON for ui.perfetto.dev")
    memory_p = sub.add_parser("memory", help="list, search or forget long-term memory")
    memory_p.add_argument("action", choices=["list", "search", "forget", "clear"])
    memory_p.add_argument("text", nargs="*", help="search words, or the id to forget")
    serve_p = sub.add_parser("serve", help="start the live web dashboard")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)
    for p in (run_p, resume_p, serve_p):
        p.add_argument("--workspace", default="workspace", help="folder the file tools may use")
    for p in (run_p, resume_p):
        p.add_argument(
            "--auto-approve", action="store_true", help="approve every gated action (no prompts)"
        )
    args = parser.parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")  # model output may contain any character
    if args.command == "serve":
        return _serve(args)
    if args.command == "ingest":
        return _ingest(args)
    if args.command == "trace":
        return _trace(args)
    if args.command == "memory":
        return _memory(args)
    try:
        return asyncio.run(_main(args))
    except KeyboardInterrupt:
        print("\nInterrupted. The last checkpoint is saved; resume with `orchestrator resume`.")
        return 130
