from pathlib import Path

import pytest

from orchestrator.tools import ToolError, build_default_registry, safe_eval


def test_calculator_evaluates_arithmetic() -> None:
    assert safe_eval("2 + 3 * (4 - 1)") == 11
    assert safe_eval("-2 ** 3") == -8
    assert safe_eval("7 // 2 + 7 % 2") == 4


@pytest.mark.parametrize(
    "expression",
    ["__import__('os').system('echo hi')", "x + 1", "[1, 2]", "True + 1", "2 ** 1000", "1 / 0"],
)
def test_calculator_rejects_unsafe_or_invalid_input(expression: str) -> None:
    with pytest.raises(ToolError):
        safe_eval(expression)


async def test_python_syntax_check(tmp_path: Path) -> None:
    check = build_default_registry(tmp_path).get("python_syntax_check").fn
    assert (await check({"code": "def f():\n    return 1\n"})).startswith("OK")
    assert "SyntaxError" in await check({"code": "def f(:\n"})


async def test_file_tools_stay_inside_workspace(tmp_path: Path) -> None:
    registry = build_default_registry(tmp_path / "ws")
    write, read = registry.get("write_file").fn, registry.get("read_file").fn
    await write({"path": "notes/a.txt", "content": "hello"})
    assert await read({"path": "notes/a.txt"}) == "hello"
    with pytest.raises(ToolError):
        await read({"path": "../outside.txt"})
    assert registry.get("write_file").side_effects is True
