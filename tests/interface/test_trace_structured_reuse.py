# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structured arguments keep their original coordinates, coverage and replacement policy."""

from __future__ import annotations

import json
from unittest.mock import patch

import pandas as pd
import pytest

import anonymizer as a
from anonymizer import graph as g
from anonymizer.engine.constants import COL_SLOTS_FOR_REPLACE, RECORD_ID_COLUMN
from tests.engine.slot_answers import SlotAnswers

_DETECT = a.Detect(entity_labels=["first_name", "order_id"], builtin_regexes=False)
_REDACT = a.AnonymizerConfig(detect=_DETECT, replace=a.Redact())


class _Empty:
    """Return explicit empty evidence in reverse order, optionally omitting one leaf."""

    def __init__(self, omit: int | None = None) -> None:
        self.reads: list[list[str]] = []
        self.omit = omit

    def run(self, dataframe: pd.DataFrame, **_: object) -> a.DetectorResult:
        self.reads.append(list(dataframe[a.TEXT_COLUMN]))
        rows = [a.DetectorRow(key, ()) for i, key in enumerate(dataframe[RECORD_ID_COLUMN]) if i != self.omit]
        return a.DetectorResult(tuple(reversed(rows)))


def test_decoded_spans_edit_only_the_selected_encoded_values() -> None:
    raw = r'{ "m\u0065mo" : "lead \ud83d\udd52 \u0041lice tail\/", "Alice":"Alice", "order":"Q\u002d21", "n":1.00 }'
    source = a.bind_traces([{"args": raw}], select=[("args",)])
    decoded = source.structured(json_paths=[("args",)])
    start = len("lead 🕒 ")
    name = a.DetectedSpan(start, start + 5, "first_name", "Alice")
    data = decoded.structured(labels={("args", "order"): "order_id"}, spans={("args", "memo"): [name]})
    detector = _Empty()
    sdk = a.Anonymizer(detection_workflow=detector)
    observed = sdk.execute(data.detect(_DETECT))
    field = observed.leaf(0, ("args", "memo"))
    assert field.detected == ()
    assert [span.value for span in field.declared] == ["Alice"]
    (mention,) = field.mentions
    assert mention.span == g.Span(start, start + 5)
    assert [origin.stage for origin in field.origins(mention)] == ["structured"]
    result = sdk.run(data=data, config=_REDACT, observation=observed)
    expected = raw.replace(r"\u0041lice", "[REDACTED_FIRST_NAME]").replace(r"Q\u002d21", "[REDACTED_ORDER_ID]")
    assert result.traces == [{"args": expected}]
    assert source.traces == [{"args": raw}]
    with pytest.raises(a.InvalidConfigError):
        sdk.run(data=decoded, config=_REDACT, observation=observed)
    assert detector.reads == [["lead 🕒 Alice tail/", "Alice", "Q-21"]]


def test_omitted_repeat_withholds_only_its_own_trace_even_when_declared() -> None:
    raw = json.dumps({"items": ["Alice", " ", "Alice"]})
    data = a.bind_traces([["drop", raw], ["drop", raw]], select=[(1,)], drop=[(0,)])
    for position in range(2):
        data = data.structured(position, json_paths=[(1,)], labels={(1, "items", i): "first_name" for i in (0, 2)})
    detector = _Empty(omit=3)
    sdk = a.Anonymizer(detection_workflow=detector)
    observed = sdk.observe(data=data, detect=_DETECT)
    assert observed.leaf(0, (1, "items", 1)).status == "blank"
    assert observed.leaf(1, (1, "items", 2)).status == "omitted"
    result = sdk.execute(data.detect(_DETECT).replace(a.Redact()), observation=observed)
    assert result.traces == [[raw.replace("Alice", "[REDACTED_FIRST_NAME]")], None]
    assert result.withheld == {1: {(1, "items", 2): "missing"}}
    assert detector.reads == [["Alice"] * 4]


def test_restored_assignments_recheck_the_current_decoded_originals_before_generation() -> None:
    detector = _Empty()
    sdk = a.Anonymizer(detection_workflow=detector)
    data = a.bind_traces([{"args": '["ZX-2409","ZX-2409"]'}], select=[("args",)]).structured(
        json_paths=[("args",)], labels={("args", i): "order_id" for i in range(2)}
    )
    config = a.AnonymizerConfig(detect=_DETECT, replace=a.Substitute(consistency="session"))
    history = g.Session(stable_replacements=True)
    answers = SlotAnswers({"ZX-2409": "ZX-3521", "ZX-3521": "ZX-8846"})
    with patch.object(sdk._replace_runner, "_llm_workflow", answers):
        observed = sdk.observe(data=data, detect=_DETECT)
        result = sdk.run(data=data, config=config, observation=observed, session=history)
        assert result.traces == [{"args": '["ZX-3521","ZX-3521"]'}]
        saved = history.snapshot().to_bytes()
        restored = g.Session.restore(g.SessionSnapshot.from_bytes(saved))
        answers.calls.clear()
        again = sdk.run(data=data, config=config, observation=observed, session=restored)
        assert again.traces == result.traces and restored.snapshot().to_bytes() == saved
        assert not answers.calls

        changed = a.bind_traces([{"args": '["ZX-2409","ZX-3521"]'}], select=[("args",)]).structured(
            json_paths=[("args",)], labels={("args", i): "order_id" for i in range(2)}
        )
        with pytest.raises(a.InvalidConfigError):
            sdk.run(data=changed, config=config, observation=observed, session=restored)
        assert not answers.calls and restored.snapshot().to_bytes() == saved
        current = sdk.observe(data=changed, detect=_DETECT)
        checked = sdk.run(data=changed, config=config, observation=current, session=restored)
        assert [slot["value"] for df in answers.calls for lines in df[COL_SLOTS_FOR_REPLACE] for slot in lines] == [
            "ZX-2409",
            "ZX-3521",
        ]
        assert checked.traces == [{"args": '["[SUBSTITUTE_ORDER_ID_1]","ZX-8846"]'}]
    assert detector.reads == [["ZX-2409", "ZX-2409"], ["ZX-2409", "ZX-3521"]]
