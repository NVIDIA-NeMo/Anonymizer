# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One source of detection evidence across inspection, assessment and protection."""

from __future__ import annotations

import pickle
import re
from dataclasses import replace
from types import MappingProxyType

import pandas as pd
import pytest

import anonymizer as a
from anonymizer import graph as g
from anonymizer.engine.constants import RECORD_ID_COLUMN

_POLICY = a.Detect(entity_labels=["full_name", "first_name"], builtin_regexes=False)


@pytest.mark.parametrize("reuse", [True, False])
def test_callbacks_and_results_retain_the_original_scored_spans(reuse: bool) -> None:
    sdk = a.Anonymizer()
    data = a.bind([{"id": 42, "a": "Dana Lee", "b": "clear"}], fields=["a", "b"])
    first = a.DetectedSpan(0, 4, "first_name", "Dana", 0.85, "first")
    full = a.DetectedSpan(0, 8, "full_name", "Dana Lee", 0.75, "full")
    reads: list[str] = []
    seen: dict[str, a.ObservedField] = {}

    def detect(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        reads.append(view.text)
        return (first, full) if view.source.name == "a" else ()

    def assess(view: a.AssessmentInput) -> str:
        seen[view.source.name] = view.observation
        assert view.source == view.observation.source
        assert view.coverage == view.observation.coverage
        assert view.mentions == view.observation.mentions
        assert view.text == data.datum(view.source.row_id, view.source.name).text
        return view.observation.status

    plan = data.detect(_POLICY, detector=detect)
    evidence = sdk.observe(data=data, detect=_POLICY, detector=detect) if reuse else None
    report = sdk.execute(plan.assess(assess), observation=evidence)
    result = sdk.execute(plan.replace(a.Redact()), observation=evidence)
    assert reads == ["Dana Lee", "clear"] * (1 if reuse else 2)
    assert report.released == {}
    for key, status in (("a", "answered"), ("b", "answered_empty")):
        field = report.field(42, key)
        assert field.assessment == status
        assert field.observation == seen[key] == result.field(42, key).observation
        if evidence:
            assert evidence.field(42, key) == field.observation
    restored = pickle.loads(pickle.dumps(result))
    assert restored.released == result.released
    assert restored.field(42, "a").observation == seen["a"]
    assert seen["a"].detected == (first, full)
    assert seen["b"].detected == ()
    (occurrence,) = result.field(42, "a").occurrences
    assert occurrence.detected == (full,)
    assert occurrence.origins == ()
    assert occurrence.edit is not None and occurrence.edit.span == occurrence.mention.span == g.Span(0, 8)
    assert occurrence.association is occurrence.substitution is None
    assert not result.field(42, "b").occurrences
    assert "Dana" not in repr(occurrence) + repr(report)


class _OutOfOrder:
    def run(self, dataframe: pd.DataFrame, **_: object) -> a.DetectorResult:
        one, _, three, four = dataframe[RECORD_ID_COLUMN]
        # Use the same reason as the implicit omission. Identity and status must still differ.
        return a.DetectorResult(
            (
                a.DetectorRow(four, (a.DetectedSpan(0, 4, "first_name", "Dana", 0.75, "four"),)),
                a.DetectorRow(one, (a.DetectedSpan(0, 4, "first_name", "Dana", 0.25, "one"),)),
            ),
            (a.FailedRecord(three, "detect", "dropped_output"),),
        )


def test_duplicate_text_out_of_order_and_omission_are_attributed_by_original_field() -> None:
    sdk = a.Anonymizer(detection_workflow=_OutOfOrder())
    data = a.bind([{"id": i, "body": "Dana"} for i in range(4)], fields=["body"])
    observed = sdk.observe(data=data, detect=_POLICY)
    plan = data.detect(_POLICY)
    for branch in (plan.assess(lambda row: row.observation.status), plan.replace(a.Redact())):
        result = sdk.execute(branch, observation=observed)
        assert [f.observation.status for f in result.fields] == ["answered", "omitted", "failed", "answered"]
        assert tuple(f.observation for f in result.fields) == observed.fields
        assert [f.occurrences[0].detected[0].source for f in result.fields if f.mentions] == ["one", "four"]
        assert not result.field(1, "body").occurrences and not result.field(2, "body").occurrences


@pytest.mark.parametrize("padding", [" ", "x " * 15000])
def test_proposer_only_receives_occurrences_in_its_requested_read(padding: str) -> None:
    sdk = a.Anonymizer()
    data = a.bind([{"id": 1, "title": "Dana" + padding + "Dana", "body": "Dana"}], fields=["title", "body"])
    calls: list[a.Proposal] = []

    def detect(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        return tuple(
            a.DetectedSpan(m.start(), m.end(), "first_name", m.group()) for m in re.finditer("Dana", view.text)
        )

    def propose(request: a.Proposal) -> dict[str, str]:
        calls.append(request)
        return {e.alias: "Vera" for e in request.entries}

    result = sdk.execute(data.detect(_POLICY, detector=detect).replace(a.Substitute(), proposer=propose))
    assert result.released == {1: {"title": "Vera" + padding + "Vera", "body": "Vera"}}
    (request,) = calls
    assert request.source.name == "title"
    (entry,) = request.entries
    assert entry.spans == ((g.Span(0, 4), g.Span(5, 9)) if padding == " " else (g.Span(0, 4),))
    assert not hasattr(entry, "datum") and not hasattr(entry, "mentions")
    for field in result.fields:
        assert tuple(o.mention for o in field.occurrences) == field.mentions
        for occurrence in field.occurrences:
            assert occurrence.association is not None and occurrence.association.mention == occurrence.mention
            assert occurrence.substitution is not None and occurrence.substitution.mention == occurrence.mention
            assert occurrence.edit is not None and occurrence.edit.span == occurrence.mention.span
            assert occurrence.edit.replacement == "Vera"


@pytest.mark.parametrize("branch", ["assess", "replace", "rewrite", "observe"])
def test_raising_detector_is_not_masked_by_result_projection(branch: str) -> None:
    sdk = a.Anonymizer()
    data = a.bind([{"id": 1, "name": "Dana"}], fields=["name"])

    def fail(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        raise RuntimeError("detector failed")

    plan = data.detect(_POLICY, detector=fail)
    with pytest.raises(RuntimeError, match="detector failed"):
        if branch == "assess":
            sdk.execute(plan.assess(lambda field: field.coverage))
        elif branch == "replace":
            sdk.execute(plan.replace(a.Redact()))
        elif branch == "rewrite":
            sdk.execute(plan.rewrite(a.Rewrite()))
        else:
            sdk.execute(plan)


def test_replay_and_public_diagnostics_do_not_alias_the_detectors_spans() -> None:
    sdk = a.Anonymizer()
    data = a.bind([{"id": 1, "name": "Dana"}], fields=["name"])
    supplied = a.DetectedSpan(0, 4, "first_name", "Dana", 0.7, "custom")
    plan = data.detect(_POLICY, detector=lambda _: (supplied,))
    observed = sdk.execute(plan)
    assert isinstance(observed, a.Observation)
    field = observed.field(1, "name")
    assert field.detected[0] is not supplied
    object.__setattr__(field.detected[0], "source", "changed")

    def assess(view: a.AssessmentInput) -> str:
        span = view.observation.detected[0]
        assert span.source == "custom"
        object.__setattr__(span, "source", "again")
        return span.source

    report = sdk.execute(plan.assess(assess), observation=observed)
    assert report.field(1, "name").assessment == "again"
    assert report.field(1, "name").observation.detected == (supplied,)

    def propose(request: a.Proposal) -> dict[str, str]:
        object.__setattr__(supplied, "source", "changed")
        return {entry.alias: "Vera" for entry in request.entries}

    protected = sdk.execute(plan.replace(a.Substitute(), proposer=propose))
    assert protected.released == {1: {"name": "Vera"}}
    assert protected.field(1, "name").occurrences[0].detected[0].source == "custom"


@pytest.mark.parametrize("route", ["observe", "assess", "replace", "preview"])
@pytest.mark.parametrize("mutation", ["swapped", "duplicate", "missing", "typed", "reverse"])
def test_inconsistent_indexes_are_rejected_before_callbacks_or_session_effects(route: str, mutation: str) -> None:
    sdk = a.Anonymizer()
    data = a.bind([{"id": 1, "name": "Dana"}, {"id": "1", "name": "Bill"}], fields=["name"])
    first, second = data.graph.targets
    sources = dict(data.sources)
    if mutation == "swapped":
        sources[first], sources[second] = sources[second], sources[first]
    elif mutation == "duplicate":
        sources[second] = sources[first]
    elif mutation == "missing":
        del sources[second]
    elif mutation == "typed":
        sources[first] = replace(sources[first], row_id=True)
    else:
        data = replace(data, _targets={sources[first]: second, sources[second]: first})
    changed = replace(data, sources=sources)
    session = g.Session(stable_replacements=True)
    calls: list[str] = []

    def detect(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        calls.append("detect")
        return (a.DetectedSpan(0, 4, "first_name", view.text),)

    def propose(request: a.Proposal) -> dict[str, str]:
        calls.append("propose")
        return {entry.alias: "Vera" for entry in request.entries}

    plan = changed.detect(_POLICY, detector=detect)
    strategy = a.Substitute(consistency="session")
    with pytest.raises(a.InvalidConfigError):
        if route == "assess":
            sdk.execute(plan.assess(lambda _: calls.append("assess")))
        elif route == "replace":
            sdk.execute(plan.replace(strategy, proposer=propose), session=session)
        elif route == "preview":
            sdk.preview(
                config=a.AnonymizerConfig(detect=_POLICY, replace=strategy),
                data=changed,
                num_records=1,
                detector=detect,
                proposer=propose,
                session=session,
            )
        else:
            sdk.execute(plan)
    assert not calls and session.size == 0


@pytest.mark.parametrize("proxy", [True, False])
def test_caller_owned_indexes_are_snapshots_during_a_callback(proxy: bool) -> None:
    sdk = a.Anonymizer()
    data = a.bind([{"id": 1, "name": "Dana"}, {"id": "1", "name": "Bill"}], fields=["name"])
    first, second = data.graph.targets
    backing = dict(data.sources)
    data = replace(data, sources=MappingProxyType(backing) if proxy else backing)

    def detect(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        if view.text == "Dana":
            backing[first], backing[second] = backing[second], backing[first]
            object.__setattr__(view.source, "row_id", "different")
        return (a.DetectedSpan(0, 4, "first_name", view.text),)

    def propose(request: a.Proposal) -> dict[str, str]:
        return {entry.alias: {"Dana": "Vera", "Bill": "Rene"}[entry.value] for entry in request.entries}

    result = sdk.execute(data.detect(_POLICY, detector=detect).replace(a.Substitute(), proposer=propose))
    assert result.released == {1: {"name": "Vera"}, "1": {"name": "Rene"}}
