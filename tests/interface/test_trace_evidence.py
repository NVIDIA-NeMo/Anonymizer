# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structured declarations contribute to the existing detector, guard and checked projection."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import pandas as pd
import pytest

import anonymizer as a
from anonymizer import graph as g
from anonymizer.engine.constants import RECORD_ID_COLUMN
from tests.engine.slot_answers import SlotAnswers


class _Detector:
    def __init__(self, *spans: a.DetectedSpan, missing: str = "") -> None:
        self.spans = spans
        self.missing = missing
        self.calls: list[list[str]] = []

    def run(self, dataframe: pd.DataFrame, **_: object) -> a.DetectorResult:
        ids = dataframe[RECORD_ID_COLUMN].tolist()
        self.calls.append(ids)
        failed = (a.FailedRecord("1", "detect", "declined"),) if self.missing == "failed" else ()
        return a.DetectorResult(
            tuple(a.DetectorRow(key, self.spans) for key in reversed(ids) if key != "1" or not self.missing),
            failed,
        )


@pytest.mark.parametrize(
    "start,end,expected",
    [
        (3, 7, "Dr [REDACTED_FULL_NAME] MD"),
        (3, 11, "Dr [REDACTED_FULL_NAME] MD"),
        (0, 11, "[REDACTED_PERSON] MD"),
        (0, 7, None),
        (8, 14, None),
    ],
)
def test_declarations_keep_every_original_claim_and_only_reconstruct_complete_coverage(
    start: int, end: int, expected: str | None
) -> None:
    text = "Dr Dana Lee MD"
    model = a.DetectedSpan(start, end, "person", text[start:end])
    exact = a.DetectedSpan(3, 11, "full_name", "Dana Lee", source="supplied")
    trace = a.bind_traces([[" ", text]], select=[()]).structured(spans={(1,): [exact]})
    workflow = _Detector(model)
    sdk = a.Anonymizer(detection_workflow=workflow)
    plan = trace.detect(a.Detect(entity_labels=["person"]))
    observation = sdk.execute(plan)
    leaf = observation.leaf(0, (1,))
    assert (leaf.declared, leaf.detected) == ((exact,), (model,))
    if expected is None:
        assert leaf.status == "failed" and leaf.reason == "overlapping_output_ownership"
    else:
        assert len(leaf.mentions) == 1
        assert [o.stage for o in leaf.origins(leaf.mentions[0])] == (["structured"] if start == 3 else [])
    result = sdk.execute(plan.replace(a.Redact()), observation=observation)
    assert workflow.calls == [["1"]]
    assert result.traces == [None if expected is None else [" ", expected]]
    assert bool(result.withheld) == (expected is None)


@pytest.mark.parametrize("declared_index", [0, 1, None], ids=["first", "second", "neither"])
def test_observe_retains_detector_claims_on_every_answered_trace_leaf(declared_index: int | None) -> None:
    text = "Dr Dana Lee MD"
    model = a.DetectedSpan(3, 7, "person", "Dana")
    exact = a.DetectedSpan(3, 11, "full_name", "Dana Lee")
    trace = a.bind_traces([[text, text]], select=[()])
    if declared_index is not None:
        trace = trace.structured(spans={(declared_index,): [exact]})
    workflow = _Detector(model)
    sdk = a.Anonymizer(detection_workflow=workflow)
    plan = trace.detect(a.Detect(entity_labels=["person"]))
    observation = sdk.execute(plan)
    expected = []
    for index in range(2):
        leaf = observation.leaf(0, (index,))
        declared = index == declared_index
        assert len(leaf.mentions) == 1
        assert leaf.detected == (model,)
        assert leaf.declared == ((exact,) if declared else ())
        expected.append("Dr [REDACTED_FULL_NAME] MD" if declared else "Dr [REDACTED_PERSON] Lee MD")

    result = sdk.execute(plan.replace(a.Redact()), observation=observation)
    assert result.traces == [expected]
    assert not result.withheld
    assert workflow.calls == [["0", "1"]]


@pytest.mark.parametrize("status", ["failed", "omitted"])
@pytest.mark.parametrize("replay", [True, False])
def test_failed_declared_identifier_inside_a_token_still_restricts_a_different_record(
    status: str, replay: bool
) -> None:
    target = a.DetectedSpan(1, 7, "account_number", "QR3344")
    data = a.bind_traces([[" ", "xQR3344y"], ["TY5678"]], select=[()])
    data = data.structured(spans={(1,): [target]}).structured(1, labels={(0,): "account_number"})
    detector = _Detector(missing=status)
    sdk = a.Anonymizer(detection_workflow=detector)
    config = a.AnonymizerConfig(replace=a.Substitute(consistency="session"))
    answers = SlotAnswers({"TY5678": "QR3344"})
    session = g.Session(stable_replacements=True)
    observed = sdk.observe(data=data, detect=config.detect) if replay else None
    if observed is not None:
        leaf = observed.leaf(0, (1,))
        assert leaf.status == status and leaf.declared == (target,) and not leaf.mentions
    with patch.object(sdk._replace_runner, "_llm_workflow", answers):
        result = sdk.run(config=config, data=data, session=session, observation=observed)
    assert result.traces == [None, ["[SUBSTITUTE_ACCOUNT_NUMBER_1]"]]
    assert set(result.withheld) == {0} and session.size == 1
    assert detector.calls == [["1", "2"]] and len(answers.calls) == 1


@pytest.mark.parametrize("explicit", [False, True])
def test_structured_substitution_projects_detector_and_declared_edits_across_restore(explicit: bool) -> None:
    original = r'{ "person" : "D\u0061na Lee", "note": "\u2605" }'
    data = a.bind_traces([{"args": original}], select=[("args",)]).structured(
        json_paths=[("args",)], labels={("args", "person"): "full_name"} if explicit else None
    )

    class _Names:
        def run(self, dataframe: pd.DataFrame, **_: object) -> a.DetectorResult:
            return a.DetectorResult(
                (a.DetectorRow("1"), a.DetectorRow("0", (a.DetectedSpan(0, 4, "first_name", "Dana"),)))
            )

    sdk = a.Anonymizer(detection_workflow=_Names())
    config = a.AnonymizerConfig(replace=a.Substitute(consistency="session"))
    answers = SlotAnswers({"Dana Lee": "Maya Kay", "Dana": "Maya"})
    session = g.Session(stable_replacements=True)
    with patch.object(sdk._replace_runner, "_llm_workflow", answers):
        cold = sdk.preview(data=data, config=config, session=session, num_records=1)
        wire = session.snapshot().to_bytes()
        restored = g.Session.restore(g.SessionSnapshot.from_bytes(wire))
        warm = sdk.run(data=data, config=config, session=restored)
    changed = original.replace(r"D\u0061na Lee", "Maya Kay" if explicit else "Maya Lee")
    assert cold.traces == warm.traces == [{"args": changed}]
    assert not warm.withheld and len(answers.calls) == 1 and restored.size == 1
    assert restored.snapshot().to_bytes() == wire


def test_reuse_is_bound_to_the_original_declarations_before_any_new_call() -> None:
    detector = _Detector()
    sdk = a.Anonymizer(detection_workflow=detector)
    trace = a.bind_traces([["Dana"]], select=[()]).structured(labels={(0,): "first_name"})
    config = a.AnonymizerConfig(replace=a.Redact())
    observed = sdk.observe(data=trace, detect=config.detect)
    key = (0, (0,))
    original = trace._spans[key][0]
    trace._spans[key] = (replace(original, label="different"),)
    with pytest.raises(a.InvalidConfigError):
        sdk.run(config=config, data=trace, observation=observed)
    assert observed.leaf(0, (0,)).declared == (original,)
    assert detector.calls == [["0"]]
