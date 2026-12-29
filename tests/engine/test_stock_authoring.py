# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The checked SDK extension point retains the stock declarations and release contract."""

from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import pytest

import anonymizer as a
from anonymizer import graph as g


def _source() -> a.BoundInput:
    return a.bind([{"id": 1, "note": "Ada"}, {"id": 2, "note": "Bea"}], fields=["note"])


def _gate(**kwargs: Any) -> g.Assessment:
    return kwargs["assess"](True)


def test_inspect_stock_reads_without_effects() -> None:
    sdk = a.Anonymizer()
    detector, proposer = Mock(), Mock()
    source = _source()
    detected = source.detect(a.Detect(entity_labels=["email"]), detector=detector)
    plan = detected.replace(a.Substitute(), proposer=proposer)
    recipe = sdk.stock(plan)
    assert plan.detect.entity_labels is not None
    plan.detect.entity_labels.append("phone")
    assert recipe.plan.detect.entity_labels == ["email"]
    gate = g.Operation.verifier(
        "final", _gate, (g.TEXT, g.SOURCE, g.MENTIONS, g.TARGET), checks=("safe",), subject=(g.TEXT,)
    )
    dependency = g.Dependency(source.datum(1, "note"), source.datum(2, "note"))
    authored = recipe.depend(dependency).verify(gate)
    session = g.Session(stable_replacements=True)
    before = session.snapshot().to_bytes()
    inspection = authored.inspect(session=session)
    assert inspection == authored.inspect(session=session)
    assert inspection.name == "substitute" and inspection.release == "protected"
    assert inspection.session_mode == session.mode and inspection.records == source.graph.records
    assert inspection.dependencies == (dependency,) and not recipe.inspect().dependencies
    assert inspection.requires == ("replacements_applied", "admitted_matches_covered", "safe")
    assert inspection.planned.value is None and inspection.planned.bound == "unknown"
    assert inspection.limits.max_operations == len(inspection.steps)
    steps = {step.name: step for step in inspection.steps}
    assert steps["substitute-map"].sources["mentions"] == "detect"
    assert steps["replace"].sources["uses"] == "substitute-map"
    assert g.DECISIONS in steps["replace"].outputs
    assert g.DECISIONS not in next(step for step in recipe.inspect().steps if step.name == "replace").outputs
    final = steps["final"]
    assert final.inputs == gate.inputs and final.outputs == gate.outputs and final.covers_final
    assert "verify-patches" in final.after and "verify-placeholder-in-text" in final.after
    assert final.sources == {"text": "replace", "source": None, "mentions": "detect", "target": None, "assess": None}
    assert session.snapshot().to_bytes() == before
    detector.assert_not_called()
    proposer.assert_not_called()


def test_rewrite_metrics_and_text_share_the_same_producer() -> None:
    source = _source().detect(a.Detect())
    inspected = (
        a.Anonymizer()
        .stock(source.rewrite(a.Rewrite()))
        .verify(g.Operation.verifier("review", _gate, checks=("safe",), subject=(g.TEXT,)))
        .inspect()
    )
    by_name = {step.name: step for step in inspected.steps}
    assert by_name["assess-high_leak"].sources["metrics"] == by_name["review"].sources["text"] == "rewrite"
    assert by_name["assess-high_leak"].covers_final and by_name["review"].covers_final
    assert "high_leak" in inspected.requires and "safe" in inspected.requires


@pytest.mark.parametrize("port", [g.CONTEXT, g.RECORD, g.SESSION, g.IDENTITIES, g.REMAINING])
def test_verifier_cannot_expand_its_inputs(port: g.OperationIO[Any]) -> None:
    recipe = a.Anonymizer().stock(_source().detect(a.Detect()).replace(a.Redact()))
    operation = g.Operation.verifier("lookup", _gate, (g.TEXT, port), checks=("safe",), subject=(g.TEXT,))
    with pytest.raises(g.GraphRejection, match="invalid_stock_verifier"):
        recipe.verify(operation)


@pytest.mark.parametrize("check", ["replacements_applied", "no_detected_value_added", "undetected_value_kept"])
def test_rejected_collision_never_calls_detector_or_changes_session(check: str) -> None:
    sdk = a.Anonymizer()
    detector = Mock(return_value=())
    recipe = sdk.stock(_source().detect(a.Detect(), detector=detector).replace(a.Redact()))
    session = g.Session(stable_replacements=True)
    before = session.snapshot().to_bytes()
    with pytest.raises(g.GraphRejection, match="invalid_stock_verifier"):
        sdk.execute(
            recipe.verify(g.Operation.verifier("extra", _gate, checks=(check,), subject=(g.TEXT,))), session=session
        )
    detector.assert_not_called()
    assert before == session.snapshot().to_bytes()


def test_verifier_is_a_required_synchronous_target_check() -> None:
    async def asynchronous(**kwargs: Any) -> g.Assessment:
        return _gate(**kwargs)

    recipe = a.Anonymizer().stock(_source().detect(a.Detect()).replace(a.Redact()))
    for operation in (
        g.Operation("write", _gate),
        g.Operation.verifier("phase", _gate, checks=("safe",), subject=(g.TEXT,), scope="phase_scoped"),
        g.Operation.verifier("wrong", _gate, (g.TEXT, g.SOURCE), checks=("safe",), subject=(g.SOURCE,)),
        g.Operation.verifier("async", asynchronous, checks=("safe",), subject=(g.TEXT,)),
        g.Operation.verifier("empty", _gate, subject=(g.TEXT,)),
    ):
        with pytest.raises(g.GraphRejection, match="invalid_stock_verifier"):
            recipe.verify(operation)


def test_foreign_and_cyclic_release_dependencies_rejected() -> None:
    source = _source()
    recipe = a.Anonymizer().stock(source.detect(a.Detect()).replace(a.Redact()))
    one, two = source.datum(1, "note"), source.datum(2, "note")
    with pytest.raises(g.GraphRejection, match="foreign_datum"):
        recipe.depend(g.Dependency(one, _source().datum(2, "note")))
    with pytest.raises(g.GraphRejection, match="dependency_cycle"):
        recipe.depend(g.Dependency(one, two)).depend(g.Dependency(two, one))


@pytest.mark.parametrize(
    ("strategy", "stable"),
    [
        (a.Redact(), False),
        (a.Redact(), True),
        (a.Hash(key="stock-parity-test"), True),
        (a.Substitute(), False),
        (a.Substitute(), True),
        (a.Substitute(consistency="session"), False),
        (a.Rewrite(), False),
        (a.Rewrite(evaluator=lambda view: view.finding(True)), False),
    ],
)
def test_inspection_equals_the_exact_executed_declaration(
    monkeypatch: pytest.MonkeyPatch,
    strategy: a.Redact | a.Hash | a.Substitute | a.Rewrite,
    stable: bool,
) -> None:
    """Compare typed reads, check coverage, dependencies, Session mode and limits on the live plan."""
    from anonymizer.engine.graph_core.stock import _inspect
    from anonymizer.engine.ndd import backend

    sdk = a.Anonymizer()
    session = g.Session(stable_replacements=True) if stable else None
    source = _source()
    calls: list[str] = []

    def detect(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        calls.append("detect")
        if isinstance(strategy, a.Rewrite):
            return ()  # Exercise the passthrough path and final review without a provider.
        return (a.DetectedSpan(0, len(field.text), "first_name", field.text),)

    def propose(request: a.Proposal) -> dict[str, str]:
        calls.append("propose")
        return {entry.alias: {"Ada": "Maya", "Bea": "Cora"}[entry.value] for entry in request.entries}

    detected = source.detect(a.Detect(entity_labels=["first_name"], builtin_regexes=False), detector=detect)
    if isinstance(strategy, a.Rewrite):
        plan = detected.rewrite(strategy)
    else:
        plan = detected.replace(strategy, proposer=propose if isinstance(strategy, a.Substitute) else None)
    checked = sdk.stock(plan).verify(g.Operation.verifier("extra", _gate, checks=("safe",), subject=(g.TEXT,)))
    recipe = checked.depend(g.Dependency(source.datum(2, "note"), source.datum(1, "note")))
    expected = recipe.inspect(session=session)
    assert not calls
    observed: list[g.StockInspection] = []
    run = backend.run_prepared

    def record(prepared: g.PreparedProtection, **kwargs: Any) -> g.ProtectionResult:
        observed.append(_inspect(prepared))
        return run(prepared, **kwargs)

    monkeypatch.setattr(backend, "run_prepared", record)
    assert set(sdk.execute(recipe, session=session).released) == {1, 2}
    assert observed == [expected]
    assert calls.count("detect") == 2
    assert calls.count("propose") == (2 if isinstance(strategy, a.Substitute) else 0)
