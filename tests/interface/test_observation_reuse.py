# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit detection reuse keeps source attribution and repeats only the effects still needed."""

from __future__ import annotations

import re

import pandas as pd
import pytest

import anonymizer as a
from anonymizer import graph as g
from anonymizer.engine.constants import RECORD_ID_COLUMN

_LABELS = a.Detect(entity_labels=["first_name"], builtin_regexes=False)
_MASK = "[REDACTED_FIRST_NAME]"


def _names(text: str) -> tuple[a.DetectedSpan, ...]:
    return tuple(
        a.DetectedSpan(m.start(), m.end(), "first_name", m.group()) for m in re.finditer("Alice|Bob|Maya", text)
    )


def test_one_observation_branches_and_consults_the_current_session() -> None:
    sdk = a.Anonymizer()
    data = a.bind([{"id": 1, "title": "Alice", "body": "Alice and Bob"}], fields=["title", "body"])
    reads: list[str] = []
    requests: list[str] = []

    def detect(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        reads.append(view.source.name)
        return _names(view.text)

    def propose(request: a.Proposal) -> dict[str, str]:
        requests.extend(e.value for e in request.entries)
        return {e.alias: {"Alice": "Maya", "Bob": "Noah", "Maya": "Helen"}[e.value] for e in request.entries}

    observation = sdk.observe(data=data, detect=_LABELS, detector=detect)
    assert isinstance(observation, a.Observation)
    assert not requests
    assert observation.field(1, "title").mentions == (
        g.Mention(data.datum(1, "title"), g.Span(0, 5), "first_name", "Alice"),
    )
    branch = data.detect(_LABELS, detector=detect)
    report = sdk.execute(branch.assess(lambda field: len(field.mentions)), observation=observation)
    assert [field.assessment for field in report.fields] == [1, 2] and not report.released
    redacted = sdk.run(
        config=a.AnonymizerConfig(detect=_LABELS, replace=a.Redact()),
        data=data,
        detector=detect,
        observation=observation,
    )
    assert redacted.released == {1: {"title": _MASK, "body": f"{_MASK} and {_MASK}"}}
    assert not requests

    history = g.Session(stable_replacements=True)
    plan = branch.replace(a.Substitute(consistency="session"), proposer=propose)
    result = sdk.execute(plan, session=history, observation=observation)
    assert result.released == {1: {"title": "Maya", "body": "Maya and Noah"}}
    assert requests == ["Alice", "Bob"]
    saved = history.snapshot().to_bytes()
    restored = g.Session.restore(g.SessionSnapshot.from_bytes(saved))
    requests.clear()
    again = sdk.execute(plan, session=restored, observation=observation)
    assert again.released == result.released
    assert not requests and restored.snapshot().to_bytes() == saved
    assert reads == ["title", "body"]

    # The held assignment is an original in this observation. Recheck eligibility before requesting slots.
    collision = a.bind([{"id": 2, "body": "Alice and Maya"}], fields=["body"])
    observed = sdk.observe(data=collision, detect=_LABELS, detector=detect)
    checked = sdk.run(
        data=collision,
        config=a.AnonymizerConfig(detect=_LABELS, replace=a.Substitute(consistency="session")),
        detector=detect,
        proposer=propose,
        session=restored,
        observation=observed,
    )
    assert reads == ["title", "body", "body"]
    assert requests == ["Alice", "Maya"]
    assert checked.released == {2: {"body": "[SUBSTITUTE_FIRST_NAME_1] and Helen"}}


def test_incompatible_observation_rejects_before_any_consumer_effect() -> None:
    rows = [{"id": "one", "body": "Alice"}]
    sdk = a.Anonymizer()
    data = a.bind(rows, fields=["body"])
    events: list[str] = []

    def detect(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        events.append("detect")
        return _names(field.text)

    def check(field: a.AssessmentInput) -> int:
        events.append("check")
        return len(field.mentions)

    observed = sdk.observe(data=data, detect=_LABELS, detector=detect)
    for source, policy, callback in (
        (a.bind(rows, fields=["body"]), _LABELS, detect),
        (data, a.Detect(entity_labels=["email"]), detect),
        (data, _LABELS, lambda field: detect(field)),
    ):
        with pytest.raises(a.InvalidConfigError):
            sdk.assess(data=source, detect=policy, detector=callback, check=check, observation=observed)
    assert events == ["detect"]


class _Partial:
    """Omit one specific input, regardless of equal text, and reverse the returned rows."""

    def __init__(self, index: int, *, failure: bool = False) -> None:
        self.index = index
        self.failure = failure
        self.reads: list[list[str]] = []

    def run(self, dataframe: pd.DataFrame, **_: object) -> a.DetectorResult:
        ids = list(dataframe[RECORD_ID_COLUMN])
        texts = list(dataframe[a.TEXT_COLUMN])
        self.reads.append(texts)
        rows = tuple(a.DetectorRow(ids[i], _names(texts[i])) for i in reversed(range(len(ids))) if i != self.index)
        failed = (a.FailedRecord(ids[self.index], "detect", "scripted"),) if self.failure else ()
        return a.DetectorResult(rows, failed)


@pytest.mark.parametrize("failed", [False, True])
def test_unanswered_field_still_restricts_other_proposals(failed: bool) -> None:
    detector = _Partial(1, failure=failed)
    sdk = a.Anonymizer(detection_workflow=detector)
    data = a.bind(
        [{"id": 1, "title": "Bob", "body": "Maya"}, {"id": 2, "title": "Alice", "body": "OK"}], fields=["title", "body"]
    )
    observation = sdk.observe(data=data, detect=_LABELS)
    missing = observation.field(1, "body")
    assert missing.coverage == "missing" and missing.status == ("failed" if failed else "omitted")
    assert observation.field(2, "body").status == "answered_empty"
    effects: list[str] = []

    def propose(request: a.Proposal) -> dict[str, str]:
        effects.extend(e.value for e in request.entries)
        return {e.alias: {"Alice": "Maya", "Bob": "Noah"}[e.value] for e in request.entries}

    plan = data.detect(_LABELS).replace(a.Substitute(consistency="session"), proposer=propose)
    history = g.Session(stable_replacements=True)
    result = sdk.execute(plan, session=history, observation=observation)
    assert detector.reads == [["Bob", "Maya", "Alice", "OK"]]
    assert set(result.released) == {2}
    assert result.field(1, "title").outcome.withheld_by == (data.datum(1, "body"),)
    assert "Maya" not in result.released[2]["title"]
    calls = effects.copy()
    effects.clear()
    fresh = g.Session(stable_replacements=True)
    reference = sdk.execute(plan, session=fresh)
    assert effects == calls and len(detector.reads) == 2
    assert result.fields == reference.fields and result.released == reference.released
    assert history.snapshot().to_bytes() == fresh.snapshot().to_bytes()


def test_trace_reuse_follows_original_positions_through_drops_and_blanks() -> None:
    detector = _Partial(2)
    sdk = a.Anonymizer(detection_workflow=detector)
    traces = [["drop", "Alice", " ", "Alice"], ["drop", "Alice", " ", "Alice"]]
    data = a.bind_traces(traces, select=[(1,), (2,), (3,)], drop=[(0,)])
    observed = sdk.observe(data=data, detect=_LABELS)
    assert observed.leaf(0, (2,)).status == "blank"
    assert observed.leaf(1, (1,)).status == "omitted"
    assert observed.leaf(1, (3,)).status == "answered"
    result = sdk.execute(data.detect(_LABELS).replace(a.Redact()), observation=observed)
    assert result.traces == [[_MASK, " ", _MASK], None]
    assert result.withheld == {1: {(1,): "missing"}}
    moved = a.bind_traces(traces, select=[(3,), (2,)], drop=[(0,)])
    with pytest.raises(a.InvalidConfigError):
        sdk.run(config=a.AnonymizerConfig(detect=_LABELS, replace=a.Redact()), data=moved, observation=observed)
    assert detector.reads == [["Alice"] * 4]
