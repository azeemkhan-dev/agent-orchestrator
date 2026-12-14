from orchestrator.dag import Plan, Step


def plan(*steps: Step) -> Plan:
    return Plan(steps=list(steps))


def test_valid_dag_has_topological_order() -> None:
    p = plan(Step(id="a", task="x"), Step(id="b", task="x"), Step(id="c", task="x",
             depends_on=["a", "b"]))
    assert p.validate_dag(set()) == []
    order = p.topological_order()
    assert order is not None and order.index("c") > order.index("a")


def test_cycle_is_rejected() -> None:
    p = plan(Step(id="a", task="x", depends_on=["b"]), Step(id="b", task="x", depends_on=["a"]))
    assert p.validate_dag(set()) == ["the dependencies contain a cycle"]


def test_unknown_dependency_self_dependency_duplicate_and_unknown_tool() -> None:
    p = plan(
        Step(id="a", task="x", depends_on=["a"]),
        Step(id="a", task="x"),
        Step(id="b", task="x", depends_on=["zzz"], tools=["nope"]),
    )
    errors = p.validate_dag({"calculator"})
    assert "duplicate step id 'a'" in errors
    assert "step 'a' depends on itself" in errors
    assert "step 'b' depends on unknown step 'zzz'" in errors
    assert "step 'b' uses unknown tool 'nope'" in errors


def test_empty_plan_is_rejected() -> None:
    assert plan().validate_dag(set()) == ["the plan has no steps"]
