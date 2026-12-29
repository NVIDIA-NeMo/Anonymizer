# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replace keeps candidate evidence private and verifies the exact version it received."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from anonymizer.config.replace_strategies import Annotate, Hash, Redact, Substitute
from anonymizer.engine.constants import COL_FINAL_ENTITIES, COL_REPLACED_TEXT, COL_REPLACEMENT_MAP, COL_TEXT
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.graph_core.authoring import GraphScope, Mention, ProtectionGraph
from anonymizer.engine.replace import edit_evidence, route
from anonymizer.engine.replace.edit_evidence import EditEvidence
from anonymizer.engine.spans import Span
from anonymizer.engine.value_matching import FoldedValues
from tests.engine.test_substitute_record_route import FN, _frame, _run


def _one() -> ProtectionGraph:
    return route._lower(_frame(("Alice", [("Alice", FN)])), COL_TEXT, COL_FINAL_ENTITIES)


def _answer(value: str, label: str = FN) -> dict[str, str]:
    return {"original": "Alice", "label": label, "synthetic": value}


@pytest.mark.parametrize("strategy", [Redact(), Hash(key="sample"), Annotate()])
def test_local_edits_keep_same_site_labels_while_excluding_nested_ones(strategy: Redact | Hash | Annotate) -> None:
    row = ("Alice", [("Alice", FN, 0), ("Alice", "employee", 0), ("Ali", "other", 0)])
    frame = _frame(row, row)
    with (
        patch.object(edit_evidence, "_parse_replacements", wraps=edit_evidence._parse_replacements) as parse,
        patch.object(edit_evidence, "count_values", wraps=edit_evidence.count_values) as count,
        patch.object(route, "assess_leftovers", wraps=route.assess_leftovers) as assess,
    ):
        result = route.run_replace_pipeline(
            frame,
            detect=lambda _: DetectionFrame(frame, []),
            replace_method=strategy,
            llm_workflow=None,
            map_arguments={},
        )
    assert result.failed_records == []
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [strategy.replace("Alice", FN)] * 2
    assert parse.call_count == 2
    if isinstance(strategy, Annotate):
        assert count.call_count == assess.call_count == 0
        return
    assert count.call_count == 2
    evidence = [call.args[0] for call in assess.call_args_list]
    assert len(evidence) == 4 and len(set(evidence)) == 2
    for item in evidence:
        (site,) = item.occurrences
        assert site.observed_labels == (FN, "employee") and site.label == FN
        assert site.patch == strategy.replace("Alice", FN)
        assert site.basis == type(strategy).__name__.lower()


@pytest.mark.parametrize("stable", [False, True])
def test_slot_projection_is_decoded_once_per_target_and_keeps_its_producer(stable: bool) -> None:
    row = ("Alice met Alice", [("Alice", FN), ("Alice", FN)])
    frame = _frame(row, row)
    with (
        patch.object(route, "_record_plan", wraps=route._record_plan) as decode,
        patch.object(edit_evidence, "_parse_replacements", side_effect=AssertionError("lossy map")) as parse,
        patch.object(edit_evidence, "count_values", wraps=edit_evidence.count_values) as scan,
        patch.object(route, "assess_leftovers", wraps=route.assess_leftovers) as assess,
    ):
        result, _ = _run(frame, {"Alice": "Maya"}, method=Substitute(consistency="session" if stable else "record"))
    assert result.outcomes and all(o.protected for o in result.outcomes)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Maya met Maya"] * 2
    assert result.dataframe[COL_REPLACEMENT_MAP].tolist() == [{"replacements": [_answer("Maya")]}] * 2
    assert decode.call_count == scan.call_count == 2 and parse.call_count == 0
    evidence: set[EditEvidence] = {call.args[0] for call in assess.call_args_list}
    assert len(evidence) == 2
    producers = set()
    for item in evidence:
        first, second = item.occurrences
        assert first.producer == second.producer and first.producer is not None
        assert first.producer[1:] == (0, "c1")
        producers.add(first.producer)
    assert len(producers) == (1 if stable else 2)


def test_guard_revision_alone_invalidates_counts() -> None:
    graph = _one()
    guard = route._Guard(FoldedValues(()))
    scan = edit_evidence.count_values

    def changed(*args, **kwargs):
        nonlocal guard
        guard = route._Guard(FoldedValues(("unrelated",)))
        return scan(*args, **kwargs)

    with (
        patch.object(edit_evidence, "count_values", side_effect=changed) as calls,
        patch.object(edit_evidence, "_parse_replacements", wraps=edit_evidence._parse_replacements) as parse,
    ):
        result = route._protect_rows(
            graph, "redact", lambda *_: {"replacements": [_answer("Maya")]}, False, guard=lambda: guard
        )
    assert result.outcome(graph.targets[0]).protected
    assert parse.call_count == 1
    assert calls.call_count == 2


def test_an_external_map_cannot_supply_a_missing_mention_value() -> None:
    scope = GraphScope()
    target = scope.datum("Alice")
    graph = ProtectionGraph(scope, (target,), (Mention(target, Span(0, 5), FN),))
    result = route._protect_rows(graph, "custom", lambda *_: {"replacements": [_answer("Maya")]}, False)
    assert result.value(target) == "Alice"
    report = result.value(target, route.REPLACEMENT_APPLICATION)
    assert report and report["skipped_span_count"] == 1
    assert [r.cause for r in result.outcome(target).reasons] == ["reconstruction_mismatch"]


def test_changed_map_is_readmitted_before_verification_and_subsequent_advisories() -> None:
    graph = _one()
    raw = {"replacements": [_answer("Maya")]}
    render = route._apply_uses

    def mutate(text, edits):
        raw["replacements"][0]["synthetic"] = "Other"
        return render(text, edits)

    with (
        patch.object(route, "_apply_uses", side_effect=mutate) as dispatched,
        patch.object(edit_evidence, "_parse_replacements", wraps=edit_evidence._parse_replacements) as parse,
        patch.object(edit_evidence, "count_values", wraps=edit_evidence.count_values) as scans,
    ):
        result = route._protect_rows(graph, "redact", lambda *_: raw, False)
    (target,) = graph.targets
    assert result.value(target) == "Maya" and result.value(target, route.REPLACEMENT_MAP) == raw
    assert [r.cause for r in result.outcome(target).reasons] == ["reconstruction_mismatch"]
    assert dispatched.call_count == scans.call_count == 1 and parse.call_count == 2


@pytest.mark.parametrize(
    "value,rendered,protected",
    [(b"yes", "b'yes'", False), (np.int64(4), "4", True), (np.array([7]), "[7]", True)],
)
def test_custom_values_are_verified_against_the_map_admitted_by_the_graph(
    value: object, rendered: str, protected: bool
) -> None:
    graph = _one()
    raw = {"replacements": [{**_answer(""), "synthetic": value}]}
    with patch.object(edit_evidence, "_parse_replacements", wraps=edit_evidence._parse_replacements) as parse:
        result = route._protect_rows(graph, "custom", lambda *_: raw, False)
    (target,) = graph.targets
    assert parse.call_count == 2
    assert result.value(target) == rendered
    assert result.outcome(target).protected is protected


@pytest.mark.parametrize("cyclic", [True, False], ids=["cycle", "deep"])
def test_unrepresentable_map_metadata_never_authorizes_reuse_or_bypasses_graph_admission(cyclic: bool) -> None:
    metadata: dict[str, object] = {}
    if cyclic:
        metadata["items"] = [metadata]
    else:
        for _ in range(1_200):
            metadata = {"items": [metadata]}
    raw = {"replacements": [_answer("Maya")], "extra": metadata}
    assert route._version(raw) != route._version(raw)
    with pytest.raises(TypeError, match="has no plain Python form"):
        route._protect_rows(_one(), "custom", lambda *_: raw, False)


def test_acyclic_repeated_metadata_keeps_the_normal_map_version() -> None:
    shared = {"note": "same"}
    raw = {"replacements": [_answer("Maya")], "extra": [shared, shared]}
    graph = _one()
    with patch.object(edit_evidence, "_parse_replacements", wraps=edit_evidence._parse_replacements) as parse:
        result = route._protect_rows(graph, "custom", lambda *_: raw, False)
    assert parse.call_count == 1 and result.outcome(graph.targets[0]).protected


@pytest.mark.parametrize(
    "entries,rendered,reason",
    [
        ([_answer("Maya", "other")], "Maya", "unpatched_mention"),
        ([_answer("Maya"), _answer("Iris")], "Iris", "reconstruction_mismatch"),
        ([_answer("Maya")], "MayaMaya", "reconstruction_mismatch"),
    ],
)
def test_renderer_cannot_certify_missing_ambiguous_or_doubled_patches(
    entries: list[dict[str, str]], rendered: str, reason: str
) -> None:
    graph = _one()
    with patch.object(route, "_apply_uses", return_value=rendered) as applied:
        result = route._protect_rows(graph, "custom", lambda *_: {"replacements": entries}, False)
    (target,) = graph.targets
    outcome = result.outcome(target)
    assert applied.call_count == 1 and result.value(target) == rendered
    assert not outcome.protected and [r.cause for r in outcome.reasons] == [reason]
