# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Release-policy behaviour through the public API only (``Anonymizer.run``, the result's dataframe, ``outcome()``
and ``failed_records``): the Substitute placeholder flag and an override runner's unplaceable rows. The tests import
no policy module, so they run against a tree that predates it."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pandas as pd
import pytest
from data_designer.interface.data_designer import DataDesigner

from anonymizer.config.anonymizer_config import AnonymizerConfig, Rewrite, TextRecord, TextRecordsInput
from anonymizer.config.replace_strategies import Redact, Substitute
from anonymizer.engine.constants import (
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_REPLACED_TEXT,
    COL_REPLACEMENT_MAP,
    COL_REWRITTEN_TEXT,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.detection.result import DetectionFrame, _build_entities_by_value
from anonymizer.engine.ndd.adapter import FailedRecord, NddAdapter, WorkflowRunResult
from anonymizer.engine.ndd.model_loader import load_default_model_providers
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow
from anonymizer.engine.replace.replace_runner import ReplacementResult, ReplacementWorkflow
from anonymizer.engine.rewrite.rewrite_workflow import RewriteResult, RewriteWorkflow
from anonymizer.interface.anonymizer import Anonymizer
from tests.engine.slot_answers import by_id


def builtin_stub(run: Any) -> EntityDetectionWorkflow:
    """The built-in workflow class with its detection pipeline (``detect_frame``) replaced (a local copy: older trees
    lack the shared helper)."""
    detector = EntityDetectionWorkflow(adapter=Mock())
    detector.detect_frame = Mock(side_effect=run)
    return detector


# --- the Replace placeholder flag ----------------------------------------------------------------------------------------


def _alice(frame: pd.DataFrame, **_: object) -> DetectionFrame:
    out = frame.copy()
    entities = [
        {"entities": [{"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5}]}
        for _ in range(len(out))
    ]
    out[COL_FINAL_ENTITIES] = entities
    out[COL_ENTITIES_BY_VALUE] = [_build_entities_by_value(e) for e in entities]
    return DetectionFrame(out, [], tuple(range(len(out))))


@pytest.mark.parametrize(("synthetic", "flagged"), [("[SUBSTITUTE_FIRST_NAME_1]", True), ("Carol", False)])
def test_a_substitute_row_keeping_a_placeholder_is_flagged_not_failed(synthetic: str, flagged: bool) -> None:
    def run_workflow(self: NddAdapter, df: pd.DataFrame, **_: Any) -> WorkflowRunResult:
        out = df.copy().reset_index(drop=True)
        out[COL_REPLACEMENT_MAP] = [
            {"replacements": [{"original": "Alice", "label": "first_name", "synthetic": synthetic}]}
        ] * len(out)
        return WorkflowRunResult(dataframe=by_id(out), failed_records=[], source_positions=tuple(range(len(out))))

    data = TextRecordsInput(records=[TextRecord(id="r", text="Alice wrote.")])
    with patch.object(NddAdapter, "run_workflow", run_workflow):
        result = Anonymizer(detection_workflow=builtin_stub(_alice)).run(
            config=AnonymizerConfig(replace=Substitute()), data=data
        )
    assert result.failed_records == []
    assert list(result.dataframe["placeholder_in_text"]) == [flagged]
    assert result.outcome(0).qualification == "met"


def test_redact_rows_carry_no_placeholder_flag() -> None:
    data = TextRecordsInput(records=[TextRecord(id="r", text="Alice wrote.")])
    result = Anonymizer(detection_workflow=builtin_stub(_alice)).run(
        config=AnonymizerConfig(replace=Redact()), data=data
    )
    assert "placeholder_in_text" not in result.dataframe.columns


# --- an override runner's output that cannot be placed (unplaced_output) ---------------------------------------------

DATA = TextRecordsInput(records=[TextRecord(id=i, text=f"Alice {i}.") for i in ("a", "b", "c")])


@pytest.mark.parametrize("mode", ["replace", "rewrite"])
def test_an_override_runners_unplaceable_rows_fail_their_records(mode: str) -> None:
    """Rows without an id, with an unknown id, or with a repeated id are not released; each input record no placed
    row answers fails with ``unplaced_output`` at the runner's step. Row ``a`` keeps its id and is released."""

    def output(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy().reset_index(drop=True)
        out[COL_REPLACED_TEXT] = "x"
        out[COL_REWRITTEN_TEXT] = "x"
        out[RECORD_ID_COLUMN] = ["a", "zz", None]
        return pd.concat([out, out.iloc[[0]].assign(**{RECORD_ID_COLUMN: "zz"})], ignore_index=True)

    class Replace(ReplacementWorkflow):
        def run(self, dataframe: pd.DataFrame, **_: object) -> ReplacementResult:
            return ReplacementResult(output(dataframe), [])

    class Rewriter(RewriteWorkflow):
        def run(self, dataframe: pd.DataFrame, **_: object) -> RewriteResult:
            return RewriteResult(output(dataframe), [])

    anonymizer = Anonymizer(
        detection_workflow=builtin_stub(_alice), replace_runner=Replace(), rewrite_runner=Rewriter(Mock())
    )
    config = AnonymizerConfig(replace=Redact()) if mode == "replace" else AnonymizerConfig(rewrite=Rewrite())
    result = anonymizer.run(config=config, data=DATA)
    assert result.failed_records == [FailedRecord(i, mode, "unplaced_output") for i in ("b", "c")]
    assert {type(f.reason) for f in result.failed_records} == {str}  # plain strings, not enum members
    assert list(result.dataframe["text"]) == ["Alice a."]


@pytest.mark.parametrize("mode", ["replace", "rewrite"])
def test_a_valid_id_returned_twice_places_neither_row(mode: str) -> None:
    """Two rows with the same input id cannot be placed: neither is released and the record fails once."""

    def output(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy().reset_index(drop=True)
        out[COL_REPLACED_TEXT] = "x"
        out[COL_REWRITTEN_TEXT] = "x"
        return pd.concat([out, out.iloc[[0]]], ignore_index=True)

    class Replace(ReplacementWorkflow):
        def run(self, dataframe: pd.DataFrame, **_: object) -> ReplacementResult:
            return ReplacementResult(output(dataframe), [])

    class Rewriter(RewriteWorkflow):
        def run(self, dataframe: pd.DataFrame, **_: object) -> RewriteResult:
            return RewriteResult(output(dataframe), [])

    anonymizer = Anonymizer(
        detection_workflow=builtin_stub(_alice), replace_runner=Replace(), rewrite_runner=Rewriter(Mock())
    )
    config = AnonymizerConfig(replace=Redact()) if mode == "replace" else AnonymizerConfig(rewrite=Rewrite())
    result = anonymizer.run(config=config, data=DATA)
    assert result.failed_records == [FailedRecord("a", mode, "unplaced_output")]
    assert list(result.dataframe["text"]) == ["Alice b.", "Alice c."]


@pytest.mark.parametrize("runner", ["forwarding-run", "built-in"])
def test_a_forwarding_run_override_flags_a_kept_placeholder_like_the_built_in_runner(
    runner: str, tmp_path: Path
) -> None:
    """A custom runner whose ``run()`` forwards to ``super().run()`` takes the Substitute route without detection;
    it must set ``placeholder_in_text`` as the built-in runner does."""

    forwarded: list[str] = []

    class Forwarding(ReplacementWorkflow):
        def run(self, dataframe: pd.DataFrame, **kwargs: Any) -> ReplacementResult:
            forwarded.extend(dataframe[COL_TEXT])
            return super().run(dataframe, **kwargs)

    def run_workflow(self: NddAdapter, df: pd.DataFrame, **_: Any) -> WorkflowRunResult:
        out = df.copy().reset_index(drop=True)
        synthetic = "[SUBSTITUTE_FIRST_NAME_1]"
        out[COL_REPLACEMENT_MAP] = [
            {"replacements": [{"original": "Alice", "label": "first_name", "synthetic": synthetic}]}
        ] * len(out)
        return WorkflowRunResult(dataframe=by_id(out), failed_records=[], source_positions=tuple(range(len(out))))

    # Size the real Substitute prompt on both paths before the scripted reply.
    designer = DataDesigner(artifact_path=tmp_path, model_providers=load_default_model_providers())
    kwargs: dict[str, Any] = {"data_designer": designer}
    if runner == "forwarding-run":
        kwargs["replace_runner"] = Forwarding(llm_workflow=LlmReplaceWorkflow(adapter=NddAdapter(designer)))
    data = TextRecordsInput(records=[TextRecord(id="r", text="Alice wrote.")])
    with patch.object(NddAdapter, "run_workflow", run_workflow):
        result = Anonymizer(detection_workflow=builtin_stub(_alice), **kwargs).run(
            config=AnonymizerConfig(replace=Substitute()), data=data
        )
    assert result.failed_records == []
    assert list(result.dataframe["placeholder_in_text"]) == [True]
    assert result.dataframe["text_replaced"].tolist() == ["[SUBSTITUTE_FIRST_NAME_1] wrote."]
    assert forwarded == (["Alice wrote."] if runner == "forwarding-run" else [])


# --- spans on the runner-override paths ---------------------------------------------------------------------------------

_SPANS: dict[str, list[tuple[str, str, int]]] = {
    "Alice Smith met Bob.": [("Alice Smith", "full_name", 0), ("Smith met", "event", 6)],  # a straddling pair
    "Bob left.": [("Bob", "first_name", 0)],
    "Ann Lee left.": [("Ann", "first_name", 0), ("Ann Lee", "full_name", 0)],  # nested: the outer span stays
}
_SPAN_DATA = TextRecordsInput(records=[TextRecord(id=i, text=t) for i, t in zip("abc", _SPANS)])


def _spans(frame: pd.DataFrame, **_: object) -> DetectionFrame:
    out = frame.copy()
    entities = [
        {
            "entities": [
                {"value": v, "label": label, "start_position": start, "end_position": start + len(v)}
                for v, label, start in _SPANS[text]
            ]
        }
        for text in out[COL_TEXT]
    ]
    out[COL_FINAL_ENTITIES] = entities
    out[COL_ENTITIES_BY_VALUE] = [_build_entities_by_value(e) for e in entities]
    return DetectionFrame(out, [], tuple(range(len(out))))


def test_a_rewrite_override_gets_the_folded_spans_and_a_straddling_pair_fails_its_record() -> None:
    """A Rewrite runner that overrides ``run()`` gets the spans the detect step keeps: the outer of nested spans, and
    no record whose spans straddle; that record fails at ``detect`` and the others are released."""
    seen: dict[str, list[str]] = {}

    class Rewriter(RewriteWorkflow):
        def run(self, dataframe: pd.DataFrame, **_: object) -> RewriteResult:
            out = dataframe.copy().reset_index(drop=True)
            for text, cell in zip(out[COL_TEXT], out[COL_FINAL_ENTITIES]):
                seen[text] = [e["label"] for e in cell["entities"]]
            out[COL_REWRITTEN_TEXT] = "x"
            return RewriteResult(out, [])

    anonymizer = Anonymizer(detection_workflow=builtin_stub(_spans), rewrite_runner=Rewriter(Mock()))
    result = anonymizer.run(config=AnonymizerConfig(rewrite=Rewrite()), data=_SPAN_DATA)

    assert result.failed_records == [FailedRecord("a", "detect", "overlapping_output_ownership")]
    assert {type(f.reason) for f in result.failed_records} == {str}
    assert list(result.dataframe["text"]) == ["Bob left.", "Ann Lee left."]
    assert seen == {"Bob left.": ["first_name"], "Ann Lee left.": ["full_name"]}


def test_a_straddling_pair_on_a_replace_override_fails_its_record_not_the_batch() -> None:
    """A Replace runner whose ``run()`` forwards to ``super().run()`` lowers every row into one graph; a straddling pair
    fails its own record at ``replace`` with the detect step's reason, and the other rows are replaced."""

    class Forwarding(ReplacementWorkflow):
        def run(self, dataframe: pd.DataFrame, **kwargs: Any) -> ReplacementResult:
            return super().run(dataframe, **kwargs)

    anonymizer = Anonymizer(detection_workflow=builtin_stub(_spans), replace_runner=Forwarding())
    result = anonymizer.run(config=AnonymizerConfig(replace=Redact()), data=_SPAN_DATA)

    assert result.failed_records == [FailedRecord("a", "replace", "overlapping_output_ownership")]
    assert {type(f.reason) for f in result.failed_records} == {str}
    assert list(result.dataframe["text"]) == ["Bob left.", "Ann Lee left."]
    assert list(result.dataframe["text_replaced"]) == ["[REDACTED_FIRST_NAME] left.", "[REDACTED_FULL_NAME] left."]


# --- a missed repeat on every runner path ------------------------------------------------------------------------------

_REPEATS = {"f": "สมชายบอกให้สมชายมา", "j": "Alice met Alice‍👩."}
_REPEAT_DATA = TextRecordsInput(records=[TextRecord(id=i, text=t) for i, t in _REPEATS.items()])


def _first_occurrence(frame: pd.DataFrame, **_: Any) -> DetectionFrame:
    """The built-in detector's pipeline, scripted: a span on the first occurrence of the name only."""
    out = frame.copy()
    entities = []
    for text in out[COL_TEXT]:
        value = "สมชาย" if "สมชาย" in text else "Alice"
        entities.append(
            {"entities": [{"value": value, "label": "first_name", "start_position": 0, "end_position": len(value)}]}
        )
    out[COL_FINAL_ENTITIES] = entities
    out[COL_ENTITIES_BY_VALUE] = [_build_entities_by_value(e) for e in entities]
    return DetectionFrame(out, [], tuple(range(len(out))))


@pytest.mark.parametrize("override", [False, True], ids=["built-in-runner", "forwarding-run"])
def test_the_built_in_detectors_missed_repeat_is_replaced_on_every_runner_path(override: bool) -> None:
    """The built-in detector spans a missed repeat itself, so a Replace runner whose ``run()`` forwards to
    ``super().run()`` replaces it too: before, only the built-in runner's detect step added the span, and the
    override released the repeat."""

    class Forwarding(ReplacementWorkflow):
        def run(self, dataframe: pd.DataFrame, **kwargs: Any) -> ReplacementResult:
            return super().run(dataframe, **kwargs)

    runner: dict[str, Any] = {"replace_runner": Forwarding()} if override else {}
    result = Anonymizer(detection_workflow=builtin_stub(_first_occurrence), **runner).run(
        config=AnonymizerConfig(replace=Redact()), data=_REPEAT_DATA
    )

    assert result.failed_records == []
    assert list(result.dataframe["text_replaced"]) == [
        "[REDACTED_FIRST_NAME]บอกให้[REDACTED_FIRST_NAME]มา",
        "[REDACTED_FIRST_NAME] met [REDACTED_FIRST_NAME]‍👩.",
    ]
