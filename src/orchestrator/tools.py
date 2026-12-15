"""Tool registry and built-in tools.

Tools are async functions that take the model's validated input and return text.
`side_effects=True` tools pass through the human approval gate before they run.
"""

from __future__ import annotations

import ast
import asyncio
import operator
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ToolFn = Callable[[dict[str, Any]], Awaitable[str]]

MAX_FILE_CHARS = 50_000
MAX_LISTED_FILES = 200


class ToolError(Exception):
    """A tool could not complete; the message is returned to the model as an error result."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    fn: ToolFn
    side_effects: bool = False

    def to_api(self) -> dict[str, Any]:
        # strict: the API guarantees the tool input matches input_schema.
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "strict": True,
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolError(f"unknown tool {name!r}") from None

    @property
    def names(self) -> set[str]:
        return set(self._tools)

    def catalog(self) -> str:
        tools = sorted(self._tools.values(), key=lambda t: t.name)
        return "\n".join(f"- {t.name}: {t.description}" for t in tools)

    def api_schemas(self, names: list[str]) -> list[dict[str, Any]]:
        # Sorted, so the same tool set always serializes identically (prompt-cache friendly).
        return [self.get(n).to_api() for n in sorted(set(names))]


def object_schema(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


# --- calculator: evaluates arithmetic by walking the AST, never with eval() ---------------

_BINARY_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
MAX_EXPONENT = 100


def safe_eval(expression: str) -> int | float:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"not a valid expression: {exc.msg}") from None

    def ev(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int | float)
            and not isinstance(node.value, bool)
        ):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
                raise ToolError(f"exponent larger than {MAX_EXPONENT} is not allowed")
            try:
                result: int | float = _BINARY_OPS[type(node.op)](left, right)
            except ZeroDivisionError:
                raise ToolError("division by zero") from None
            return result
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            value: int | float = _UNARY_OPS[type(node.op)](ev(node.operand))
            return value
        raise ToolError(f"unsupported element in expression: {type(node).__name__}")

    return ev(tree)


async def _calculator(args: dict[str, Any]) -> str:
    return str(safe_eval(args["expression"]))


async def _python_syntax_check(args: dict[str, Any]) -> str:
    """AST-based validation of generated Python code (parses, never executes)."""
    code = args["code"]
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError at line {exc.lineno}, column {exc.offset}: {exc.msg}"
    names = [
        f"{type(node).__name__.replace('Def', '').lower()} {node.name}"
        for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
    ]
    summary = ", ".join(names) if names else "no top-level functions or classes"
    return f"OK: valid Python ({len(code.splitlines())} lines; defines {summary})"


# --- workspace file tools: confined to one directory ---------------------------------------


def _workspace_tools(workspace: Path) -> list[Tool]:
    root = workspace.resolve()

    def resolve(relative: str) -> Path:
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ToolError("path is outside the workspace")
        return path

    async def read_file(args: dict[str, Any]) -> str:
        path = resolve(args["path"])
        if not path.is_file():
            raise ToolError(f"no such file: {args['path']}")
        text = await asyncio.to_thread(path.read_text, encoding="utf-8", errors="replace")
        if len(text) > MAX_FILE_CHARS:
            return (
                text[:MAX_FILE_CHARS]
                + f"\n[truncated: showing the first {MAX_FILE_CHARS} of {len(text)} characters]"
            )
        return text

    async def write_file(args: dict[str, Any]) -> str:
        path = resolve(args["path"])

        def write() -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(args["content"], encoding="utf-8")

        await asyncio.to_thread(write)
        return f"wrote {len(args['content'])} characters to {path.relative_to(root)}"

    async def list_files(args: dict[str, Any]) -> str:
        def walk() -> list[str]:
            if not root.exists():
                return []
            return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())

        files = await asyncio.to_thread(walk)
        if not files:
            return "(workspace is empty)"
        shown = files[:MAX_LISTED_FILES]
        more = len(files) - len(shown)
        return "\n".join(shown) + (f"\n[{more} more files not shown]" if more else "")

    return [
        Tool(
            "read_file",
            "Read a UTF-8 text file from the workspace. Path is relative to the workspace.",
            object_schema({"path": {"type": "string"}}),
            read_file,
        ),
        Tool(
            "write_file",
            "Create or overwrite a text file in the workspace. Needs human approval.",
            object_schema({"path": {"type": "string"}, "content": {"type": "string"}}),
            write_file,
            side_effects=True,
        ),
        Tool(
            "list_files",
            "List all files in the workspace.",
            object_schema({}),
            list_files,
        ),
    ]


def build_default_registry(
    workspace: Path,
    rag_index: Path | None = None,
    embedder_factory: Callable[[], Any] | None = None,
    reranker_factory: Callable[[], Any] | None = None,
) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        Tool(
            "calculator",
            "Evaluate an arithmetic expression (+ - * / // % ** and parentheses).",
            object_schema({"expression": {"type": "string"}}),
            _calculator,
        )
    )
    registry.register(
        Tool(
            "python_syntax_check",
            "Check that Python source code parses, without running it. "
            "Use it to validate code before presenting or saving it.",
            object_schema({"code": {"type": "string"}}),
            _python_syntax_check,
        )
    )
    for tool in _workspace_tools(workspace):
        registry.register(tool)
    if rag_index is not None and (rag_index / "index.json").exists():
        registry.register(search_docs_tool(rag_index, embedder_factory, reranker_factory))
    return registry


def search_docs_tool(
    index_dir: Path,
    embedder_factory: Callable[[], Any] | None = None,
    reranker_factory: Callable[[], Any] | None = None,
) -> Tool:
    """Hybrid (BM25 + dense, RRF) search over an ingested document index, optionally
    re-ranked by a cross-encoder when `reranker_factory` is given.

    Only registered when an index exists, so the planner never plans searches over nothing.
    The index (and models) load on first use, then stay in memory.
    """
    state: dict[str, Any] = {}
    lock = asyncio.Lock()

    async def load() -> Any:
        async with lock:
            if "index" not in state:
                from orchestrator.rag.embeddings import FastEmbedder
                from orchestrator.rag.index import HybridIndex

                factory = embedder_factory or FastEmbedder
                state["index"] = await asyncio.to_thread(
                    lambda: HybridIndex.load(index_dir, factory())
                )
                state["reranker"] = (
                    await asyncio.to_thread(reranker_factory) if reranker_factory else None
                )
            return state["index"]

    async def search_docs(args: dict[str, Any]) -> str:
        index = await load()
        hits = await asyncio.to_thread(
            index.search, args["query"], 5, reranker=state["reranker"]
        )
        if not hits:
            return "No matching passages."
        return "\n\n".join(
            f"[{n}] {hit.meta.get('source', hit.doc_id)} (score {hit.score:.4f})\n"
            + (hit.text[:1200] + (" [...]" if len(hit.text) > 1200 else ""))
            for n, hit in enumerate(hits, start=1)
        )

    return Tool(
        "search_docs",
        "Search the ingested document collection (hybrid keyword + semantic search). "
        "Returns the 5 most relevant passages with their source file. Cite sources by name.",
        object_schema({"query": {"type": "string"}}),
        search_docs,
    )


def reranker_factory(model: str) -> Callable[[], Any] | None:
    """Factory for the search_docs re-ranker named in settings, or None when it is off."""
    if not model:
        return None

    def make() -> Any:
        from orchestrator.rag.rerank import CrossEncoderReranker

        return CrossEncoderReranker(model)

    return make
