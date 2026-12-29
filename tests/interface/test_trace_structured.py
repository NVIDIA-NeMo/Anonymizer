# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structured trace paths, declarations and lexical reconstruction."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from anonymizer import (
    Anonymizer,
    AnonymizerConfig,
    DetectedSpan,
    DetectorResult,
    DetectorRow,
    InvalidConfigError,
    Redact,
    Substitute,
    bind_traces,
)
from anonymizer.engine.constants import COL_TEXT, RECORD_ID_COLUMN
from anonymizer.interface.results import AnonymizerResult
from anonymizer.interface.trace_records import bind
from tests.engine.slot_answers import SlotAnswers

_CONFIG = AnonymizerConfig(replace=Redact())


class _Detector:
    def __init__(self, omit: str | None = None) -> None:
        self.omit = omit
        self.reads: list[tuple[str, str]] = []

    def run(self, dataframe: pd.DataFrame, **_: object) -> DetectorResult:
        rows = []
        for key, text in zip(dataframe[RECORD_ID_COLUMN], dataframe[COL_TEXT], strict=True):
            self.reads.append((key, text))
            if key == self.omit:
                continue
            end = text.rfind("Dana") + 4
            spans = (DetectedSpan(end - 4, end, "first_name", "Dana"),) if end >= 4 else ()
            rows.append(DetectorRow(key, spans))
        return DetectorResult(tuple(reversed(rows)))


def test_paths_stay_in_source_order_across_blanks_drops_and_declaration_order() -> None:
    raw = '{"name":"Dana","blank":" ", "other":["Dana", null, true, 13]}'
    original = bind_traces([["x", raw], ["x", raw]], select=[(1,)], drop=[(0,)])
    claims = [DetectedSpan(0, 4, "first_name", "Dana")]
    schema = original.structured(1, json_paths=[(1,)], spans={(1, "other", 0): claims}).structured(
        0, json_paths=[(1,)], labels={(1, "name"): "first_name", (1, "blank"): "first_name"}
    )
    claims.clear()
    assert bind(original).records[0].text == raw
    binding = bind(schema)
    assert list(binding.targets.values()) == [
        (position, path) for position in range(2) for path in [(1, "name"), (1, "blank"), (1, "other", 0)]
    ]
    assert [record.id for record in binding.records] == ["0", "2", "3", "5"]
    assert binding.evidence() == {
        "0": (DetectedSpan(0, 4, "first_name", "Dana", source="structured"),),
        "5": (DetectedSpan(0, 4, "first_name", "Dana"),),
    }
    assert list(bind(schema, 1).evidence()) == ["0"]
    detector = _Detector(omit="5")
    sdk = Anonymizer(detection_workflow=detector)
    full = sdk.run(config=_CONFIG, data=schema)
    assert full.traces == [[raw.replace("Dana", "[REDACTED_FIRST_NAME]")], None]
    assert set(full.withheld[1]) == {(1, "other", 0)}
    assert sdk.preview(config=_CONFIG, data=schema, num_records=1).traces == full.traces[:1]


@pytest.mark.parametrize("layers", [0, 1, 2])
def test_partial_replacement_preserves_escaped_gaps_keys_and_nested_syntax(layers: int) -> None:
    prefix = r' { "Dana" : true, "q\u0075ery" : [ -0.50e+02 , '
    inner = r'{"data":"\ud83d\udd52 \u0041nd\/or\tD\u0061na!!\u00ff","empty":"\r\n"}'
    suffix = r' ], "key" : null } '
    raw = prefix + json.dumps(inner) + suffix
    expected = prefix + json.dumps(inner.replace(r"D\u0061na", "[REDACTED_FIRST_NAME]")) + suffix
    for _ in range(layers):
        raw = json.dumps(raw)
        expected = json.dumps(expected)
    source = bind_traces([{"args": raw, "preserve": "Dana"}], select=[("args",)]).structured(
        json_paths=[("args", "query", 1), ("args",)]
    )
    detector = _Detector()
    sdk = Anonymizer(detection_workflow=detector)
    result = sdk.run(config=_CONFIG, data=source)
    assert detector.reads == [("0", "🕒 And/or\tDana!!ÿ")]
    assert result.traces == [{"args": expected, "preserve": "Dana"}]
    assert [leaf.path for leaf in result.inventory] == [
        ("args", "query", 1, "data"),
        ("args", "query", 1, "empty"),
        ("preserve",),
    ]


@pytest.mark.parametrize(
    "raw",
    [
        '{"first":"Dana", "first":"Chris"}',
        r'{"first":"Dana","fir\u0073t":"Chris"}',
        r'{"name":"\ud800"}',
        r'["\uDC00"]',
        '{"name":"Dana"}{}',
        "NaN",
        "[1e9999]",
        "[] trailing",
        "[true,]",
        '"not a document"',
        "null",
    ],
)
def test_malformed_structured_declarations_reject_before_any_effect(raw: str) -> None:
    source = bind_traces([[raw]], select=[()])
    with pytest.raises(InvalidConfigError) as failure:
        source.structured(json_paths=[(0,)])
    assert "Dana" not in str(failure.value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"position": False},
        {"position": -1},
        {"json_paths": [(True,)]},
        {"json_paths": [(0.0,)]},
        {"json_paths": [[0]]},
        {"json_paths": [(0,), (0,)]},
        {"json_paths": [(1,)]},
        {"json_paths": [(2,)]},
        {"labels": {(0, "name"): "first_name"}},
        {"labels": {(3,): "first_name"}},
        {"labels": {(4,): ""}},
        {"labels": {(4,): "first_name"}, "spans": {(4,): [DetectedSpan(0, 4, "first_name", "Dana")]}},
        {"spans": {(4,): [DetectedSpan(True, 4, "label", "ana")]}},
        {"spans": {(4,): [DetectedSpan(0, 0, "label", "")]}},
        {"spans": {(4,): [DetectedSpan(0, 8, "label", "Dana")]}},
        {"spans": {(4,): [DetectedSpan(0, 4, "label", "Robin")]}},
        {"spans": {(4,): [DetectedSpan(0, 4, "a", "Dana"), DetectedSpan(1, 4, "b", "ana")]}},
    ],
)
def test_invalid_locations_and_claims_refused(kwargs: dict[str, Any]) -> None:
    source = bind_traces([['{"name":"Dana"}', "{}", "{}", 0, "Dana"]], select=[(0,), (3,), (4,)], drop=[(1,)])
    with pytest.raises(InvalidConfigError):
        source.structured(**kwargs)


def test_stale_source_outside_preview_rejected_before_effects() -> None:
    source = bind_traces([["Dana"], ['["Dana"]']], select=[()]).structured(
        1, json_paths=[(0,)], labels={(0, 0): "first_name"}
    )
    source.traces[1] = ['["Erin"]']
    detector = Mock()
    with pytest.raises(InvalidConfigError):
        Anonymizer(detection_workflow=detector).preview(config=_CONFIG, data=source, num_records=1)
    detector.run.assert_not_called()


def test_copied_schema_cannot_drop_explicit_evidence_or_silently_unblank() -> None:
    source = bind_traces([['{"part":"Dana","other":" "}']], select=[()]).structured(
        json_paths=[(0,)], labels={(0, "part"): "first_name", (0, "other"): "first_name"}
    )
    copied = replace(source)
    assert bind(copied).evidence() == {"0": (DetectedSpan(0, 4, "first_name", "Dana", source="structured"),)}
    with pytest.raises(InvalidConfigError):
        bind(replace(source, traces=[['{"part":"Dana","other":"Pierre"}']]))
    with pytest.raises(InvalidConfigError):
        bind_traces(['{"part":"Dana"}'], select=[()]).structured(json_paths=[()])


def test_changed_decoded_value_requires_an_edit_receipt() -> None:
    data = (
        bind_traces([['{"part":"Dana"}'], ['["fine"]']], select=[()])
        .structured(json_paths=[(0,)])
        .structured(1, json_paths=[(0,)])
    )
    result = bind(data).release([("0", "other"), ("1", "fine")])
    assert result.traces == [None, ['["fine"]']]
    assert result.withheld == {0: {(0, "part"): "unresolved"}}


@pytest.mark.parametrize("missing", [True, False])
def test_substitution_needs_the_projected_edits_even_without_explicit_claims(missing: bool) -> None:
    sdk = Anonymizer(detection_workflow=_Detector())
    source = bind_traces([[r'["\u0021Dana\u263A"]'], ["plain"]], select=[()]).structured(json_paths=[(0,)])
    run = sdk._run_internal

    def project(**kwargs: Any) -> AnonymizerResult:
        result = run(**kwargs)
        if missing:
            result._occurrence_edits = ()
        return result

    with (
        patch.object(sdk, "_run_internal", side_effect=project),
        patch.object(sdk._replace_runner, "_llm_workflow", SlotAnswers({"Dana": "Maya"})),
    ):
        result = sdk.run(config=AnonymizerConfig(replace=Substitute()), data=source)
    assert result.traces == [None if missing else [r'["\u0021Maya\u263A"]'], ["plain"]]
    assert result.withheld == ({0: {(0, 0): "unresolved"}} if missing else {})


def test_mapping_and_sequence_truth_values_do_not_control_structured_claims() -> None:
    class Claims(dict[Any, Any]):
        def __bool__(self) -> bool:
            return False

    class Spans(list[DetectedSpan]):
        def __bool__(self) -> bool:
            return False

    span = DetectedSpan(0, 3, "first_name", "Kai")
    source = bind_traces([["Lee", "Kai"]], select=[()]).structured(
        labels=Claims({(0,): "first_name"}),
        spans=Claims({(1,): Spans([span])}),
    )
    assert bind(source).evidence() == {
        "0": (DetectedSpan(0, 3, "first_name", "Lee", source="structured"),),
        "1": (span,),
    }
