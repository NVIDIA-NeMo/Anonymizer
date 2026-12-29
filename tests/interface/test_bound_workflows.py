# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The public task and composition APIs share binding, verification and release."""

from __future__ import annotations

import re
from typing import Any
from unittest.mock import Mock

import pandas as pd
import pytest

import anonymizer as a
from anonymizer import graph as g
from anonymizer.engine.constants import RECORD_ID_COLUMN

_FIELDS = ("subject", "body")
_ROWS = [
    {"id": "t", "subject": "Alice", "body": "Alice called Alice", "customer": 42},
    {"id": "u", "subject": "Bob", "body": "OK", "customer": 43},
]
_NAMES = a.Detect(entity_labels=["first_name"], builtin_regexes=False)


def _spans(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    assert not hasattr(view, "customer")
    return tuple(
        a.DetectedSpan(m.start(), m.end(), "first_name", m.group()) for m in re.finditer("Alice|Bob", view.text)
    )


def _propose(request: a.Proposal) -> dict[str, str]:
    assert not hasattr(request, "session") and all(not hasattr(e, "slot") for e in request.entries)
    return {e.alias: {"Alice": "Maya", "Bob": "Daniel"}[e.value] for e in request.entries}


@pytest.mark.parametrize("composed", [False, True])
def test_ticket_session_restore_and_occurrence_evidence(composed: bool) -> None:
    sdk = a.Anonymizer()
    history = g.Session(stable_replacements=True)
    strategy = a.Substitute(consistency="session")
    data = a.bind(_ROWS, fields=_FIELDS)
    propose = Mock(side_effect=_propose)
    plan = data.detect(_NAMES, detector=_spans).replace(strategy, proposer=propose)
    config = a.AnonymizerConfig(detect=_NAMES, replace=strategy)
    assert data.record("t", "body") == data.record("t", "subject") != data.record("u", "body")
    assert not propose.called
    if composed:
        result = sdk.execute(plan, session=history)
    else:
        result = sdk.run(data=data, config=config, session=history, detector=_spans, proposer=propose)
    assert result.released == {
        "t": {"subject": "Maya", "body": "Maya called Maya"},
        "u": {"subject": "Daniel", "body": "OK"},
    }
    body = result.field("t", "body")
    assert body.record == data.record("t", "subject")
    assert body.coverage == "complete" and body.outcome.protected
    assert [(c.check, c.status) for c in body.checks if c.check == "replacements_applied"] == [
        ("replacements_applied", "passed")
    ]
    assert tuple(m.span for m in body.mentions) == (g.Span(0, 5), g.Span(13, 18))
    assert [e.replacement for e in body.edits] == ["Maya", "Maya"]
    assert all(not body.origins(m) for m in body.mentions)
    assert propose.call_count == 2 and history.size == 2
    snapshot = history.snapshot().to_bytes()
    restored = g.Session.restore(g.SessionSnapshot.from_bytes(snapshot))
    propose.reset_mock()
    assert sdk.execute(plan, session=restored).released == result.released
    assert not propose.called and restored.snapshot().to_bytes() == snapshot


@pytest.mark.parametrize("table", [False, True])
def test_preview_never_truncates_a_chunk_group(table: bool) -> None:
    chunks = [{"id": i, "book": i // 10, "seq": i, "text": "Alice"} for i in (12, 11, 20)]
    data = a.bind(pd.DataFrame(chunks) if table else chunks, fields=["text"], group_by="book", order_by="seq")
    calls = Mock(side_effect=_spans)
    chunks[0]["text"] = "changed"
    result = a.Anonymizer().preview(
        data=data,
        config=a.AnonymizerConfig(detect=_NAMES, replace=a.Substitute()),
        num_records=1,
        detector=calls,
        proposer=_propose,
    )
    assert list(result.released) == [11, 12]
    assert result.released[12] == {"text": "Maya"}
    assert calls.call_count == 2
    with pytest.raises(KeyError):
        result.field(20, "text")


def test_detect_only_and_late_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = a.Anonymizer()
    config = a.Detect(entity_labels=["first_name"])
    source = a.bind(_ROWS, fields=_FIELDS)
    analysis = source.detect(config, detector=_spans)
    assert config.entity_labels
    config.entity_labels.clear()
    report = sdk.execute(analysis.assess(lambda field: len(field.mentions)))
    assert not report.released
    assert [f.assessment for f in report.fields] == [1, 2, 1, 0]
    assert all(not f.outcome.protected and f.candidate is None for f in report.fields)
    history = g.Session(stable_replacements=True)
    monkeypatch.setattr(sdk, "_maybe_emit_telemetry", Mock(side_effect=RuntimeError("late failure")))
    with pytest.raises(RuntimeError, match="late failure"):
        sdk.execute(analysis.replace(a.Substitute(), proposer=_propose), session=history)
    assert history.size == history.revision == 0


@pytest.mark.parametrize("links", ["declared", "accepted", "directory"])
def test_association_evidence_and_ambiguity(links: str) -> None:
    data = a.bind(_ROWS, fields=_FIELDS, about="customer")
    analysis = data.detect(_NAMES, detector=_spans)
    assertion = g.Identity(data.datum("t", "subject"), g.Span(0, 5), g.SubjectKey("42"))
    if links == "directory":
        analysis = analysis.resolve(directory={42: {"name": "Alice"}, 43: {"name": "Alice"}})
    elif links == "declared":
        analysis = analysis.resolve(declarations=(assertion,))
    else:
        analysis = analysis.resolve(accepted=(assertion,))
    history = g.Session(stable_replacements=True)
    result = a.Anonymizer().execute(analysis.replace(a.Substitute(), proposer=_propose), session=history)
    subject = result.field("t", "subject")
    (link,) = subject.associations
    assert link.basis == links
    if links == "directory":
        assert link.status == "unresolved" and subject.reason == "ambiguous"
        assert list(result.released) == ["u"] and history.size == 1
    else:
        assert link.subject == assertion.subject and link.status == "bound"
        assert set(result.released) == {"t", "u"}


def test_conflicting_malformed_and_foreign_sources() -> None:
    with pytest.raises(a.InvalidInputError):
        a.bind([_ROWS[0], _ROWS[0]], fields=_FIELDS)
    with pytest.raises(a.InvalidInputError):
        a.bind([_ROWS[0], {"id": "v", "subject": "Alice"}], fields=_FIELDS)
    with pytest.raises(a.InvalidInputError):
        a.bind(
            [{"id": i, "book": "b", "seq": 0, "text": "ok"} for i in (1, 2)],
            fields=["text"],
            group_by="book",
            order_by="seq",
        )
    data = a.bind(_ROWS, fields=_FIELDS)
    claims = tuple(g.Identity(data.datum("t", "subject"), g.Span(0, 5), g.SubjectKey(k)) for k in ("left", "right"))
    with pytest.raises(g.GraphRejection):
        data.resolve(declarations=claims[:1], accepted=claims[1:])
    with pytest.raises(g.GraphRejection):
        a.bind(_ROWS, fields=_FIELDS).resolve(accepted=claims[:1])
    with pytest.raises(a.InvalidConfigError):
        data.resolve(infer_cross_record_identity=True)


def test_selected_trace_paths_and_missing_answer() -> None:
    class Detector:
        def run(self, dataframe: pd.DataFrame, **_: object) -> a.DetectorResult:
            assert dataframe[a.TEXT_COLUMN].tolist() == ["Alice"] * 4
            ids = list(dataframe[RECORD_ID_COLUMN])
            return a.DetectorResult(
                tuple(a.DetectorRow(key, (a.DetectedSpan(0, 5, "first_name", "Alice"),)) for key in reversed(ids[:3]))
            )

    traces = [{"keep": "Alice", "tool": ["Alice", "", "Alice"], "drop": "private"}] * 2
    bound = a.bind_traces(traces, select=[("tool",)], drop=[("drop",)])
    sdk = a.Anonymizer(detection_workflow=Detector())
    output = sdk.execute(bound.detect(_NAMES).replace(a.Redact()))
    mask = "[REDACTED_FIRST_NAME]"
    assert output.traces == [{"keep": "Alice", "tool": [mask, "", mask]}, None]
    assert output.withheld == {1: {("tool", 2): "missing"}}
    with pytest.raises(a.InvalidConfigError):
        a.bind_traces(traces, select=[("tool",)], drop=[("tool",)])


@pytest.mark.parametrize("combined", [False, True])
def test_preservation_rule_withholds_paired_subject(combined: bool) -> None:
    address = "a@example.test"
    data = a.bind([{"id": "t", "subject": "OK", "body": address}], fields=_FIELDS)

    def detect(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        return (a.DetectedSpan(0, len(address), "email", address),) if view.text == address else ()

    strategy = a.Rewrite(use_combined_graph=combined, preserve=("email",), evaluator=lambda view: view.finding(False))
    result = a.Anonymizer().execute(data.detect(_NAMES, detector=detect).rewrite(strategy))
    assert not result.released
    assert result.field("t", "subject").outcome.withheld_by == (data.datum("t", "body"),)
    assert result.field("t", "body").rounds[-1].finding_status == "fail"


@pytest.mark.parametrize("about,directory_key", [(42, "42"), ("42", 42)])
def test_directory_keys_are_subject_text_across_restore(about: str | int, directory_key: str | int) -> None:
    sdk = a.Anonymizer()
    history = g.Session(stable_replacements=True)
    rows = [{"id": 1, "text": "Alice", "owner": about}, {"id": "1", "text": "", "owner": about}]
    data = a.bind(rows, fields=["text"], about="owner")
    resolved = data.resolve(directory={directory_key: {"name": "Alice"}})
    propose = Mock(side_effect=_propose)
    strategy = a.Substitute(consistency="session")
    first = sdk.execute(resolved.detect(_NAMES, detector=_spans).replace(strategy, proposer=propose), session=history)
    assert first.released == {1: {"text": "Maya"}, "1": {"text": ""}}
    assert first.field(1, "text").associations[0].subject == g.SubjectKey("42")
    snapshot = history.snapshot().to_bytes()
    restored = g.Session.restore(g.SessionSnapshot.from_bytes(snapshot))
    declaration = g.Identity(data.datum(1, "text"), g.Span(0, 5), g.SubjectKey("42"))
    for linked in (data.resolve(accepted=(declaration,)), data.resolve(directory={about: {"name": "Alice"}})):
        result = sdk.execute(
            linked.detect(_NAMES, detector=_spans).replace(strategy, proposer=propose), session=restored
        )
        assert result.released == first.released and restored.snapshot().to_bytes() == snapshot
    different = data.resolve(directory={"042": {"name": "Alice"}})
    result = sdk.execute(
        different.detect(_NAMES, detector=_spans).replace(strategy, proposer=propose), session=restored
    )
    assert result.field(1, "text").reason == "unauthorized" and result.released == {"1": {"text": ""}}
    assert propose.call_count == 1 and restored.snapshot().to_bytes() == snapshot
    with pytest.raises(a.InvalidInputError):
        data.resolve(directory={42: {"name": "Alice"}, "42": {"name": "Bob"}})


@pytest.mark.parametrize("key", [True, False, 3.1, "", " ", None])
def test_row_identity_rejects_missing_and_ambiguous_keys(key: object) -> None:
    with pytest.raises(a.InvalidInputError):
        a.bind([{"id": key, "text": ""}], fields=["text"])


def test_ambiguous_directory_link_withholds_ordered_group() -> None:
    data = a.bind(
        [
            {"id": 1, "book": "a", "seq": 2, "owner": "1", "text": "Alice"},
            {"id": 2, "book": "a", "seq": 1, "owner": "1", "text": "Alice"},
            {"id": 3, "book": "b", "seq": 1, "owner": "2", "text": "Bob"},
        ],
        fields=["text"],
        group_by="book",
        order_by="seq",
        about="owner",
    )
    plan = data.detect(_NAMES, detector=_spans).resolve(
        directory={"1": {"first_name": "Alice"}, "2": {"name": "Alice", "first_name": "Bob"}}
    )
    result = a.Anonymizer().execute(plan.replace(a.Substitute(), proposer=_propose))
    assert result.released == {3: {"text": "Daniel"}}
    assert result.field(1, "text").reason == result.field(2, "text").reason == "ambiguous"


def test_grouped_errors_do_not_commit_other_uses() -> None:
    class Missing:
        def run(self, dataframe: pd.DataFrame, **_: object) -> a.DetectorResult:
            keys = list(dataframe[RECORD_ID_COLUMN])
            return a.DetectorResult(
                (
                    a.DetectorRow(keys[3]),
                    a.DetectorRow(keys[2], (a.DetectedSpan(0, 3, "first_name", "Bob"),)),
                    a.DetectorRow(keys[0], (a.DetectedSpan(0, 5, "first_name", "Alice"),)),
                )
            )

    sdk = a.Anonymizer(detection_workflow=Missing())
    history = g.Session(stable_replacements=True)
    plan = a.bind(_ROWS, fields=_FIELDS).detect(_NAMES).replace(a.Substitute(), proposer=_propose)
    result = sdk.execute(plan, session=history)
    assert result.released == {"u": {"subject": "Daniel", "body": "OK"}}
    assert result.field("t", "body").coverage == "missing"
    assert result.field("t", "subject").outcome.withheld_by
    assert history.size == 1 and result.session_changes and result.session_changes.added == 1


@pytest.mark.parametrize("method", [a.Redact(), a.Hash(key="sample-key")])
def test_local_methods_keep_exact_patches_and_source_order(method: a.Redact | a.Hash) -> None:
    data = a.bind(_ROWS, fields=_FIELDS)
    sdk = a.Anonymizer()
    report = sdk.execute(data.detect(_NAMES, detector=_spans).replace(method))
    field = report.field("t", "body")
    assert field.outcome.protected
    assert [(e.span.start, e.span.end) for e in field.edits] == [(0, 5), (13, 18)]
    first, last = field.edits
    assert report.released["t"]["body"] == f"{first.replacement} called {last.replacement}"


@pytest.mark.parametrize("action", ["assess", "propose"])
def test_async_callbacks_rejected_before_detection(action: str) -> None:
    data = a.bind(_ROWS, fields=_FIELDS)
    detector = Mock(side_effect=_spans)
    sdk = a.Anonymizer()
    invalid: Any = MockAsyncProposal()
    with pytest.raises(a.InvalidConfigError):
        plan = data.detect(_NAMES, detector=detector)
        if action == "assess":
            sdk.execute(plan.assess(invalid))
        else:
            sdk.execute(plan.replace(a.Substitute(), proposer=invalid))
    assert not detector.called


class MockAsyncProposal:
    async def __call__(self, _: a.Proposal) -> dict[str, str]:
        raise AssertionError


@pytest.mark.parametrize("supplied", [False, True])
@pytest.mark.parametrize("configured", [False, True])
def test_substitution_provenance_uses_checked_mentions(supplied: bool, configured: bool) -> None:
    stable = supplied or configured
    strategy = a.Substitute(consistency="session" if configured else "record")
    plan = a.bind(_ROWS, fields=_FIELDS).detect(_NAMES, detector=_spans).replace(strategy, proposer=_propose)
    sdk = a.Anonymizer()
    history = g.Session(stable_replacements=True) if supplied else None
    result = sdk.execute(plan, session=history)
    body = result.field("t", "body")
    assert tuple(s.mention for s in body.substitutions) == body.mentions
    assert [(s.basis, s.scope) for s in body.substitutions] == [("proposal", "primary" if stable else "record")] * 2
    assert result.field("u", "body").substitutions == ()
    if history is not None:
        restored = g.Session.restore(g.SessionSnapshot.from_bytes(history.snapshot().to_bytes()))
        replay = sdk.execute(plan, session=restored).field("t", "body")
        assert [(s.basis, s.scope) for s in replay.substitutions] == [("by_value", "primary")] * 2


def test_substitution_receipts_follow_mentions_when_slot_answers_arrive_in_reverse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from anonymizer.engine.replace import route

    original = route._use_output

    def reversed_uses(*args: Any, **kwargs: Any) -> dict[str, Any]:
        output = original(*args, **kwargs)
        output["uses"]["uses"].reverse()
        return output

    monkeypatch.setattr(route, "_use_output", reversed_uses)
    data = a.bind([{"id": 1, "text": "Alice met Bob"}], fields=["text"])
    strategy = a.Substitute(consistency="session")
    plan = data.detect(_NAMES, detector=_spans).replace(strategy, proposer=_propose)
    field = a.Anonymizer().execute(plan).field(1, "text")
    assert len(field.substitutions) == 2
    assert tuple(receipt.mention for receipt in field.substitutions) == field.mentions
