# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Path-scoped exact values in raw and serialized trace strings."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pandas as pd
import pytest

import anonymizer as a
from anonymizer.engine.constants import RECORD_ID_COLUMN

_CONFIG = a.AnonymizerConfig(replace=a.Redact())


class _Detector:
    def __init__(self, failure: str = "") -> None:
        self.failure = failure
        self.calls = 0

    def run(self, dataframe: pd.DataFrame, **_: object) -> a.DetectorResult:
        self.calls += 1
        failed = (a.FailedRecord("1", "detect", "declined"),) if self.failure == "failed" else ()
        rows = tuple(
            a.DetectorRow(key)
            for key in reversed(dataframe[RECORD_ID_COLUMN].tolist())
            if not self.failure or key != "1"
        )
        return a.DetectorResult(rows, failed)


@pytest.mark.parametrize("atif", [True, False])
def test_exact_values_cover_adjacent_decoded_copies_without_editing_keys_or_siblings(atif: bool) -> None:
    path = ("steps", 0, "tool_calls", 0, "arguments") if atif else ("messages", 0, "tool_calls", 0, "arguments")
    name = r"Ke\u00ef Ro"
    code = r"P\u002d773"
    raw = r' { "P-773":false, "hint": "\ud83d\ude80\t' + name + r"Keï Ro\/x" + code + r'y", "other":"P-773" }'
    masked = raw.replace(name + "Keï Ro", "[REDACTED_FULL_NAME]" * 2).replace(code, "[REDACTED_ORDER_ID]")

    def example(payload: str) -> dict[str, Any]:
        args = {"arguments": json.dumps(payload, ensure_ascii=False)}
        if atif:
            return {"steps": [{"tool_calls": [dict(tool_call_id="r3", **args)]}]}
        return {"messages": [{"tool_calls": [dict(id="r3", **args)]}]}

    detector = _Detector()
    sdk = a.Anonymizer(detection_workflow=detector)
    field = (*path, "hint")
    literals = {"P-773": "order_id", "Keï Ro": "full_name"}
    source = a.bind_traces([example(raw)], select=[path])
    data = source.structured(json_paths=[path], values={field: literals})
    literals.clear()
    assert sdk.run(data=source, config=_CONFIG).traces == [example(raw)]
    plan = data.detect(_CONFIG.detect)
    observed = sdk.execute(plan)
    assert observed.leaf(0, field).declared == (
        a.DetectedSpan(2, 8, "full_name", "Keï Ro", source="structured"),
        a.DetectedSpan(8, 14, "full_name", "Keï Ro", source="structured"),
        a.DetectedSpan(16, 21, "order_id", "P-773", source="structured"),
    )
    output = sdk.execute(plan.replace(a.Redact()), observation=observed)
    assert output.traces == [example(masked)] and not output.withheld
    assert detector.calls == 2
    assert "P-773" not in repr(data)


@pytest.mark.parametrize("failure", ["omitted", "failed"])
def test_literals_cannot_rescue_unanswered_siblings(failure: str) -> None:
    data = a.bind_traces([["PX99", "PX99"], ["PX99"]], select=[()])
    data = data.structured(values={(0,): {"PX99": "id"}, (1,): {"PX99": "id"}})
    data = data.structured(1, values={(0,): {"PX99": "id"}})
    sdk = a.Anonymizer(detection_workflow=_Detector(failure))
    observed = sdk.observe(data=data, detect=_CONFIG.detect)
    leaf = observed.leaf(0, (1,))
    assert leaf.status == failure and len(leaf.declared) == 1
    result = sdk.run(data=data, config=_CONFIG, observation=observed)
    assert result.traces == [None, ["[REDACTED_ID]"]]
    assert set(result.withheld) == {0}


@pytest.mark.parametrize(
    "values",
    [
        None,
        {},
        {"": "code"},
        {"   ": "code"},
        {"PX99": " "},
        {"PX99": False},
        {123: "code"},
        {"px99": "code"},
        {"PX99": "code", "PX99X": "code"},
        {"PX99": "code", "PX": "prefix"},
        {"777": "code"},
    ],
)
def test_malformed_absent_and_overlapping_values_reject_without_echo(values: Any) -> None:
    data = a.bind_traces([["PX99 and 7777"]], select=[()])
    with pytest.raises(a.InvalidConfigError) as exc:
        data.structured(values={(0,): values})
    assert "PX99" not in str(exc.value) and "777" not in str(exc.value)


def test_wrong_field_conflicting_claim_and_malformed_json_reject_before_detection() -> None:
    data = a.bind_traces([["PX99", "wrong", '{"item":"PX99",}']], select=[()])
    with pytest.raises(a.InvalidConfigError):
        data.structured(values={(1,): {"PX99": "code"}})
    with pytest.raises(a.InvalidConfigError):
        data.structured(labels={(0,): "kind"}, values={(0,): {"PX99": "code"}})
    with pytest.raises(a.InvalidConfigError):
        data.structured(json_paths=[(2,)], values={(2, "item"): {"PX99": "code"}})


@pytest.mark.parametrize("encoded", [True, False])
def test_appending_a_copy_invalidates_the_declaration_even_outside_preview(encoded: bool) -> None:
    def row(text: str) -> list[str]:
        return [json.dumps([text]) if encoded else text]

    data = a.bind_traces([row(""), row("PX99")], select=[()]).structured(
        1, json_paths=[(0,)] if encoded else [], values={(0, 0) if encoded else (0,): {"PX99": "code"}}
    )
    detector = _Detector()
    sdk = a.Anonymizer(detection_workflow=detector)
    stale = replace(data, traces=[row(""), row("PX99PX99")])
    with pytest.raises(a.InvalidConfigError):
        sdk.preview(data=stale, config=_CONFIG, num_records=1)
    with pytest.raises(a.InvalidConfigError):
        sdk.observe(data=stale, detect=_CONFIG.detect)
    assert detector.calls == 0


def test_a_string_subclass_cannot_hide_later_matches() -> None:
    class _FirstOnly(str):
        def find(self, sub: str, *args: Any, **kwargs: Any) -> int:
            return -1 if args else str.find(self, sub)

    text = "PX99 and PX99"
    untrusted = _FirstOnly(text)
    with pytest.raises(a.InvalidConfigError):
        a.bind_traces([[untrusted]], select=[()]).structured(values={(0,): {"PX99": "id"}})
    data = a.bind_traces([[text]], select=[()]).structured(values={(0,): {"PX99": "id"}})
    detector = _Detector()
    with pytest.raises(a.InvalidConfigError):
        a.Anonymizer(detection_workflow=detector).run(data=replace(data, traces=[[untrusted]]), config=_CONFIG)
    assert detector.calls == 0


def test_serialized_projection_does_not_invoke_custom_slicing() -> None:
    class _RewriteGap(str):
        def __getitem__(self, item: Any) -> str:
            result = str.__getitem__(self, item)
            return result.replace("live", "lost") if isinstance(item, slice) else result

    raw = _RewriteGap('{"key":"PX99","live":true}')
    data = a.bind_traces([[raw]], select=[()]).structured(json_paths=[(0,)], labels={(0, "key"): "order_id"})
    out = a.Anonymizer(detection_workflow=_Detector()).run(data=data, config=_CONFIG)
    assert out.traces == [['{"key":"[REDACTED_ORDER_ID]","live":true}']]
