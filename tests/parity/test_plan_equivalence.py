# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare a bound task, its composition, a full preview and the same operations run directly."""

from __future__ import annotations

from collections.abc import Callable
from unittest.mock import patch

import pytest

import anonymizer as a
from anonymizer import graph as g
from anonymizer.engine.graph_core import execution


def _direct(task: Callable[[], a.BoundResult], session: g.Session) -> g.ProtectionResult:
    """Capture the stock declaration before any operation runs, then submit it through the graph API."""

    class Captured(Exception):
        pass

    def stop(prepared: g.PreparedProtection, owner: g.Session) -> g.ProtectionResult:
        assert owner is session
        raise Captured(prepared)

    with patch.object(execution, "_protect", stop), pytest.raises(Captured) as caught:
        task()
    (stock,) = caught.value.args
    prepared = g.prepare(
        stock.graph,
        stock.workflow,
        session=session,
        limits=stock.limits,
        capabilities=tuple(stock.capabilities),
        partial_release=stock.partial_release,
    )
    assert prepared.plan == stock.plan
    return g.protect(prepared, session=session)


def _run(
    sdk: a.Anonymizer,
    data: a.BoundInput,
    route: str,
    session: g.Session,
) -> tuple[g.ProtectionResult, list[a.DetectorInput], list[a.Proposal]]:
    reads: list[a.DetectorInput] = []
    requests: list[a.Proposal] = []
    names = {"Alice": "Maya", "Bob": "Noah", "Carol": "Helen"}

    def detect(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        reads.append(view)
        return (a.DetectedSpan(0, len(view.text), "first_name", view.text),)

    def propose(request: a.Proposal) -> dict[str, str]:
        requests.append(request)
        return {e.alias: names[e.value] for e in request.entries}

    labels = a.Detect(entity_labels=["first_name"], builtin_regexes=False)
    strategy = a.Substitute(consistency="session")
    config = a.AnonymizerConfig(detect=labels, replace=strategy)
    plan = data.detect(labels, detector=detect).replace(strategy, proposer=propose)

    def task() -> a.BoundResult:
        return sdk.execute(plan, session=session)

    if route == "graph":
        return _direct(task, session), reads, requests

    graphs: list[g.ProtectionResult] = []
    protect = execution._protect

    def record(prepared: g.PreparedProtection, owner: g.Session) -> g.ProtectionResult:
        result = protect(prepared, owner)
        graphs.append(result)
        return result

    with patch.object(execution, "_protect", record):
        if route == "task":
            output = sdk.run(config=config, data=data, session=session, detector=detect, proposer=propose)
        elif route == "preview":
            output = sdk.preview(
                config=config, data=data, num_records=2, session=session, detector=detect, proposer=propose
            )
        else:
            output = task()
    (graph,) = graphs
    assert graph.protected == {
        data.datum(row, name): text for row, fields in output.released.items() for name, text in fields.items()
    }
    for target, field in zip(graph.targets, output.fields, strict=True):
        assert target == data.datum(field.source.row_id, field.source.name)
        assert field.record == data.graph.record_of(target).ref
        assert field.coverage == "complete"
        assert field.outcome == graph.outcome(target)
        assert field.mentions == graph.value(target, g.MENTIONS)
    return graph, reads, requests


@pytest.mark.parametrize("ambiguous", [False, True])
def test_bound_operations_and_session_publication(ambiguous: bool) -> None:
    sdk = a.Anonymizer()
    data = a.bind(
        [
            {"id": 1, "subject": "Alice", "body": "Bob", "customer": 1},
            {"id": 2, "subject": "Carol", "body": "Carol", "customer": 2},
        ],
        fields=["subject", "body"],
        about="customer",
    )
    if ambiguous:
        data = data.resolve(directory={1: {"name": "Bob"}, 2: {"name": "Bob"}})
    released = {data.datum(2, name): "Helen" for name in ("subject", "body")}
    if not ambiguous:
        released.update({data.datum(1, "subject"): "Maya", data.datum(1, "body"): "Noah"})

    snapshots: dict[str, bytes] = {}
    fresh = ["Alice", "Carol"] if ambiguous else ["Alice", "Bob", "Carol"]
    for restored in (False, True):
        evidence = {}
        for route in ("task", "composition", "preview", "graph"):
            session = (
                g.Session.restore(g.SessionSnapshot.from_bytes(snapshots[route]))
                if restored
                else g.Session(stable_replacements=True)
            )
            graph, reads, proposals = _run(sdk, data, route, session)
            assert graph.targets == data.graph.targets
            assert graph.protected == released
            assert [read.text for read in reads] == [d.text for d in data.graph.targets]
            expected = ["Alice"] if ambiguous and route != "graph" else []
            assert [e.value for p in proposals for e in p.entries] == (expected if restored else fresh)
            assert graph.prepared.workflow.requires == ("replacements_applied", "admitted_matches_covered")
            operations = dict(graph.prepared.workflow.flatten())
            assert g.DECISIONS in operations["replace"].outputs
            assert all("uses" in {port.name for port in op.inputs} for op in operations.values() if op.is_verifier)
            if ambiguous:
                assert graph.outcomes[0].withheld_by == (data.datum(1, "body"),)
                assert graph.outcomes[1].terminal == "failed"
            if ambiguous and route == "graph":
                # Generic protect accepts available uses. A projected call accepts only released dependencies.
                assert session.size == 2
            else:
                assert session.size == (1 if ambiguous else 3)
            if restored:
                assert session.snapshot().to_bytes() == snapshots[route]
            snapshots[route] = session.snapshot().to_bytes()
            evidence[route] = (
                graph.prepared.workflow,
                graph.prepared.plan,
                graph.prepared.covering_verifiers,
                [(e.unit, e.node, e.status, e.reason, type(e.error), e.observed_requests) for e in graph.state.entries],
                [row.outputs for row in graph.state.rows],
                graph.outcomes,
                reads,
                proposals,
            )
        assert snapshots["task"] == snapshots["composition"] == snapshots["preview"]
        assert evidence["task"] == evidence["composition"] == evidence["preview"]
        if not ambiguous:
            assert snapshots["task"] == snapshots["graph"]
        if not (ambiguous and restored):
            assert evidence["task"] == evidence["graph"]
