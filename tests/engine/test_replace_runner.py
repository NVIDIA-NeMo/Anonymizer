# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from data_designer.config.models import ModelConfig

from anonymizer.config.anonymizer_config import AnonymizerConfig, AnonymizerInput
from anonymizer.config.models import EvaluateModelSelection, ReplaceModelSelection
from anonymizer.config.replace_strategies import Annotate, Hash, Redact, Substitute
from anonymizer.engine.constants import (
    COL_ATTRIBUTE_FIDELITY_JUDGE,
    COL_ATTRIBUTE_FIDELITY_VALID,
    COL_AUGMENTED_ENTITIES,
    COL_DETECTION_VALID,
    COL_ENTITIES_BY_VALUE,
    COL_ENTITY_COVERAGE,
    COL_ENTITY_COVERAGE_JUDGE,
    COL_FINAL_ENTITIES,
    COL_RELATIONAL_CONSISTENCY_JUDGE,
    COL_RELATIONAL_CONSISTENCY_VALID,
    COL_REPLACED_TEXT,
    COL_REPLACEMENT_APPLICATION,
    COL_REPLACEMENT_MAP,
    COL_TEXT,
    COL_TYPE_FIDELITY_JUDGE,
    COL_TYPE_FIDELITY_VALID,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.detect_step import NormalizedDetection
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.evaluation.detection_judge import DetectionJudgeWorkflow
from anonymizer.engine.evaluation.replace.attribute_fidelity_judge import AttributeFidelityJudgeWorkflow
from anonymizer.engine.evaluation.replace.relational_consistency_judge import RelationalConsistencyJudgeWorkflow
from anonymizer.engine.evaluation.replace.type_fidelity_judge import TypeFidelityJudgeWorkflow
from anonymizer.engine.graph_core.authoring import ProtectionGraph, Workflow
from anonymizer.engine.graph_core.execution import PreparedProtection, ProtectionResult
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.ndd import backend
from anonymizer.engine.ndd.adapter import FailedRecord, WorkflowRunResult
from anonymizer.engine.protection_policy import ReviewFinding
from anonymizer.engine.replace import route
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceResult, LlmReplaceWorkflow
from anonymizer.engine.replace.replace_runner import ReplacementWorkflow
from anonymizer.engine.schemas import EntitiesSchema
from anonymizer.engine.spans import Span, Spans
from anonymizer.engine.value_matching import format_cause
from anonymizer.interface.anonymizer import Anonymizer
from tests.detector_results import as_detector_result, returns_detector_result


def _ids(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` with the record id column the ``Anonymizer`` seam attaches before the detect step."""
    return frame.assign(**{RECORD_ID_COLUMN: [f"r{i}" for i in range(len(frame))]})


def _build_entities_payload(payload_kind: str) -> object:
    entities_list = [
        {"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5},
        {"value": "Acme", "label": "organization", "start_position": 15, "end_position": 19},
    ]
    if payload_kind == "dict_wrapper":
        return {"entities": entities_list}
    if payload_kind == "numpy_wrapped_dict_wrapper":
        return {"entities": np.array(entities_list, dtype=object)}
    if payload_kind == "entities_schema":
        return EntitiesSchema(entities=entities_list)
    raise ValueError(f"Unsupported payload kind: {payload_kind}")


def test_local_replace_runner_uses_strategy_directly(
    stub_dataframe_with_entities: pd.DataFrame,
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    runner = ReplacementWorkflow()
    result = runner.run(
        stub_dataframe_with_entities,
        replace_method=Redact(),
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )
    assert result.failed_records == []
    assert COL_REPLACED_TEXT in result.dataframe.columns
    assert "[REDACTED_FIRST_NAME]" in result.dataframe[COL_REPLACED_TEXT].iloc[0]


def test_replace_route_reads_each_row_without_searching_owners(
    stub_dataframe_with_entities: pd.DataFrame,
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The route looks up each target's detection row by its index map; ``NormalizedDetection.row`` searches the
    owner list, which is quadratic over a run."""

    def searched(self: NormalizedDetection, owner: object) -> object:
        raise AssertionError("replace route searched the owner list")

    monkeypatch.setattr(NormalizedDetection, "row", searched)
    dataframe = _ids(stub_dataframe_with_entities.drop(columns=[COL_FINAL_ENTITIES]))
    detected = _ids(stub_dataframe_with_entities)
    result = ReplacementWorkflow().run_with_detection(
        dataframe,
        detect=lambda _frame: DetectionFrame(dataframe=detected, failed_records=[]),
        replace_method=Redact(),
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )
    assert result.failed_records == []
    assert result.outcomes is not None and len(result.outcomes) == len(dataframe)
    assert "[REDACTED_FIRST_NAME]" in result.dataframe[COL_REPLACED_TEXT].iloc[0]


def test_local_replace_runner_with_custom_format_template(
    stub_dataframe_with_entities: pd.DataFrame,
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    runner = ReplacementWorkflow()
    result = runner.run(
        stub_dataframe_with_entities,
        replace_method=Redact(format_template="***"),
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )
    assert result.failed_records == []
    assert result.dataframe[COL_REPLACED_TEXT].iloc[0] == "*** works at ***"


@pytest.mark.parametrize(("stable", "expected"), [(False, ["Maya", "Nora"]), (True, ["Maya", "Maya"])])
def test_substitute_shares_values_across_records_only_under_a_stable_session(
    stable: bool,
    expected: list[str],
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    def generate(dataframe: pd.DataFrame, **_: object) -> WorkflowRunResult:
        out = dataframe.copy()
        out[COL_REPLACEMENT_MAP] = [
            {"replacements": [{"original": "Alice", "label": "first_name", "synthetic": name}]}
            for name in ["Maya", "Nora"]
        ]
        return WorkflowRunResult(dataframe=out, failed_records=[], source_positions=(0, 1))

    adapter = Mock()
    adapter.run_workflow.side_effect = generate
    entities = {"entities": [{"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5}]}
    frame = pd.DataFrame(
        {
            COL_TEXT: ["Alice called", "Alice wrote"],
            COL_FINAL_ENTITIES: [entities, entities],
            COL_ENTITIES_BY_VALUE: [{"entities_by_value": [{"value": "Alice", "labels": ["first_name"]}]}] * 2,
        }
    )
    result = ReplacementWorkflow(llm_workflow=LlmReplaceWorkflow(adapter=adapter)).run_with_detection(
        _ids(frame),
        detect=lambda df: DetectionFrame(df, [], tuple(range(len(df)))),
        replace_method=Substitute(),
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
        session=Session(stable_replacements=True) if stable else None,
    )
    assert adapter.run_workflow.call_count == 1
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [f"{expected[0]} called", f"{expected[1]} wrote"]


def test_substitute_runner_applies_generated_map(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
    stub_entities: list[dict],
) -> None:
    llm_workflow = Mock()
    llm_workflow.generate_validated_maps.return_value = LlmReplaceResult(
        dataframe=pd.DataFrame(
            {
                COL_TEXT: ["Alice works at Acme"],
                COL_FINAL_ENTITIES: [{"entities": stub_entities}],
                COL_REPLACEMENT_MAP: [
                    {
                        "replacements": [
                            {"original": "Alice", "label": "first_name", "synthetic": "Maya"},
                            {"original": "Acme", "label": "organization", "synthetic": "NovaCorp"},
                        ]
                    }
                ],
            }
        ),
        failed_records=[FailedRecord(record_id="r1", step="replace-map-generation", reason="none")],
        placeholders=((),),
        source_positions=(0,),
    )
    runner = ReplacementWorkflow(llm_workflow=llm_workflow)
    result = runner.run(
        pd.DataFrame({COL_TEXT: ["Alice works at Acme"], COL_FINAL_ENTITIES: [{"entities": stub_entities}]}),
        replace_method=Substitute(),
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )
    assert llm_workflow.generate_validated_maps.call_count == 1
    assert result.dataframe[COL_REPLACED_TEXT].iloc[0] == "Maya works at NovaCorp"
    assert len(result.failed_records) == 1
    assert result.dataframe[COL_REPLACEMENT_APPLICATION].iloc[0] == {
        "targeted_span_count": 2,
        "applied_span_count": 2,
        "skipped_span_count": 0,
        "skipped_span_label_counts": "{}",
    }


@pytest.mark.parametrize("replace_method", [Redact(), Substitute()], ids=["redact", "substitute"])
@pytest.mark.parametrize(
    "malformed",
    ["{not json", {"entities": [{"value": "Bob", "start_position": "x"}]}, 42],
    ids=["json", "schema", "shape"],
)
def test_malformed_entities_row_fails_while_others_are_replaced(
    replace_method: Redact | Substitute,
    malformed: object,
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
    stub_entities: list[dict],
) -> None:
    def _generate_validated_maps(dataframe: pd.DataFrame, **_: object) -> LlmReplaceResult:
        replacements = [{"original": "Alice", "label": "first_name", "synthetic": "Maya"}]
        return LlmReplaceResult(
            dataframe=dataframe.assign(**{COL_REPLACEMENT_MAP: [{"replacements": replacements}] * len(dataframe)}),
            failed_records=[],
            placeholders=((),) * len(dataframe),
        )

    llm_workflow = Mock()
    llm_workflow.generate_validated_maps.side_effect = _generate_validated_maps
    dataframe = pd.DataFrame({COL_TEXT: ["Alice works at Acme", "Bob works at Acme"], RECORD_ID_COLUMN: ["r0", "r1"]})
    detected = dataframe.assign(**{COL_FINAL_ENTITIES: [{"entities": stub_entities[:1]}, malformed]})
    result = ReplacementWorkflow(llm_workflow=llm_workflow).run_with_detection(
        dataframe,
        detect=lambda _frame: DetectionFrame(dataframe=detected, failed_records=[]),
        replace_method=replace_method,
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )
    assert [(f.record_id, f.step) for f in result.failed_records] == [("r1", "replace")]
    assert "Bob" not in result.failed_records[0].reason
    assert result.dataframe[RECORD_ID_COLUMN].tolist() == ["r0"]
    assert "Alice" not in result.dataframe[COL_REPLACED_TEXT].iloc[0]


def test_substitute_without_workflow_raises(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    runner = ReplacementWorkflow()
    with pytest.raises(ValueError, match="llm_workflow"):
        runner.run(
            pd.DataFrame({COL_TEXT: ["Alice"], COL_FINAL_ENTITIES: [{"entities": []}]}),
            replace_method=Substitute(),
            model_configs=stub_model_configs,
            selected_models=stub_replace_model_selection,
        )


def test_evaluate_runs_one_dd_workflow_per_judge(
    stub_model_configs: list[ModelConfig],
    stub_evaluate_model_selection: EvaluateModelSelection,
) -> None:
    """``evaluate()`` runs each judge as its own DD workflow call, so a row one
    judge cannot answer does not take the other judges' answers with it."""

    # Trace-shaped input: simulates a dataframe returned by a prior ``run()``.
    saved_trace = pd.DataFrame(
        {
            COL_TEXT: ["Alice works at Acme"],
            COL_FINAL_ENTITIES: [{"entities": []}],
            COL_REPLACED_TEXT: ["Maya works at NovaCorp"],
            COL_REPLACEMENT_MAP: [
                {
                    "replacements": [
                        {"original": "Alice", "label": "first_name", "synthetic": "Maya"},
                        {"original": "Acme", "label": "organization", "synthetic": "NovaCorp"},
                    ]
                }
            ],
            COL_ENTITIES_BY_VALUE: [
                {
                    "entities_by_value": [
                        {"value": "Alice", "labels": ["first_name"]},
                        {"value": "Acme", "labels": ["organization"]},
                    ]
                }
            ],
            COL_REPLACEMENT_APPLICATION: [
                {
                    "targeted_span_count": 2,
                    "applied_span_count": 2,
                    "skipped_span_count": 0,
                    "skipped_span_label_counts": "{}",
                }
            ],
        }
    )

    judge_defaults = {
        COL_ENTITY_COVERAGE_JUDGE: {"candidate_entities": []},
        COL_TYPE_FIDELITY_JUDGE: {"all_valid": True, "invalid_replacements": []},
        COL_RELATIONAL_CONSISTENCY_JUDGE: {"all_consistent": True, "relations": []},
        COL_ATTRIBUTE_FIDELITY_JUDGE: {"all_valid": True, "entities": []},
    }

    def fake_run_workflow(df: pd.DataFrame, *, columns, **_: object) -> WorkflowRunResult:
        assert COL_REPLACEMENT_APPLICATION not in df.columns
        out = df.copy()
        for column in columns:
            out[column.name] = [judge_defaults[column.name]] * len(out)
        return WorkflowRunResult(dataframe=out, failed_records=[])

    def fake_attach_ids(df: pd.DataFrame) -> pd.DataFrame:
        if RECORD_ID_COLUMN in df.columns:
            return df.copy()
        out = df.copy()
        out[RECORD_ID_COLUMN] = [f"id-{i}" for i in range(len(out))]
        return out

    adapter = Mock()
    adapter.run_workflow.side_effect = fake_run_workflow
    adapter._attach_record_ids.side_effect = fake_attach_ids

    runner = ReplacementWorkflow(
        detection_judge=DetectionJudgeWorkflow(adapter=adapter),
        type_fidelity_judge=TypeFidelityJudgeWorkflow(adapter=adapter),
        relational_consistency_judge=RelationalConsistencyJudgeWorkflow(adapter=adapter),
        attribute_fidelity_judge=AttributeFidelityJudgeWorkflow(adapter=adapter),
        adapter=adapter,
    )

    result = runner.evaluate(
        saved_trace,
        replace_method=Substitute(),
        model_configs=stub_model_configs,
        selected_models=stub_evaluate_model_selection,
    )

    # One adapter call per judge, each with exactly that judge's column.
    call_columns = [call.kwargs["columns"] for call in adapter.run_workflow.call_args_list]
    assert all(len(columns) == 1 for columns in call_columns)
    assert sorted(columns[0].name for columns in call_columns) == sorted(judge_defaults)

    # And each judge's output column ended up on the result.
    # Entity coverage is a float (1.0 = full coverage); replace judges use bool True.
    assert COL_ENTITY_COVERAGE in result.dataframe.columns
    assert result.dataframe[COL_ENTITY_COVERAGE].iloc[0] == 1.0
    assert result.dataframe[COL_REPLACEMENT_APPLICATION].iloc[0] == {
        "targeted_span_count": 2,
        "applied_span_count": 2,
        "skipped_span_count": 0,
        "skipped_span_label_counts": "{}",
    }
    for col in (
        COL_TYPE_FIDELITY_VALID,
        COL_RELATIONAL_CONSISTENCY_VALID,
        COL_ATTRIBUTE_FIDELITY_VALID,
    ):
        assert col in result.dataframe.columns, f"missing column: {col}"
        assert bool(result.dataframe[col].iloc[0]) is True


@pytest.mark.parametrize("entity_labels", [["first_name", "organization", "email"], None])
def test_evaluate_threads_detection_context_into_coverage_prompt(
    stub_model_configs: list[ModelConfig],
    stub_evaluate_model_selection: EvaluateModelSelection,
    entity_labels: list[str] | None,
) -> None:
    """Replace-mode ``evaluate()`` must forward detection context into the
    coverage prompt so it uses the run's effective taxonomy.
    """
    saved_trace = pd.DataFrame(
        {
            COL_TEXT: ["Alice works at Acme"],
            COL_FINAL_ENTITIES: [{"entities": []}],
            COL_REPLACED_TEXT: ["Maya works at NovaCorp"],
            COL_REPLACEMENT_MAP: [{"replacements": []}],
            COL_ENTITIES_BY_VALUE: [{"entities_by_value": []}],
        }
    )

    def fake_run_workflow(df: pd.DataFrame, *, columns, **_: object) -> WorkflowRunResult:
        out = df.copy()
        for column in columns:
            out[column.name] = [{"candidate_entities": []}] * len(out)
        return WorkflowRunResult(dataframe=out, failed_records=[])

    def fake_attach_ids(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out[RECORD_ID_COLUMN] = [f"id-{i}" for i in range(len(out))]
        return out

    adapter = Mock()
    adapter.run_workflow.side_effect = fake_run_workflow
    adapter._attach_record_ids.side_effect = fake_attach_ids

    runner = ReplacementWorkflow(adapter=adapter)
    runner.evaluate(
        saved_trace,
        replace_method=Redact(),
        model_configs=stub_model_configs,
        selected_models=stub_evaluate_model_selection,
        entity_labels=entity_labels,
        effective_entity_labels=["first_name", "organization", "ticket"],
        excluded_entity_labels=["email"],
        data_summary="Employee HR records.",
    )

    call_columns = adapter.run_workflow.call_args.kwargs["columns"]
    coverage_col = next(c for c in call_columns if c.name == COL_ENTITY_COVERAGE_JUDGE)
    if entity_labels is None:
        assert "Common entity types include: first_name, organization, ticket." in coverage_col.prompt
        assert "This list is not exhaustive" in coverage_col.prompt
    else:
        assert "ONLY these entity types: first_name, organization." in coverage_col.prompt
    assert "Employee HR records." in coverage_col.prompt


def test_evaluate_preserves_all_rows_when_llm_drops_some(
    stub_model_configs: list[ModelConfig],
    stub_evaluate_model_selection: EvaluateModelSelection,
) -> None:
    """Evaluation is non-critical: rows the LLM drops (parse error, timeout,
    etc.) must still appear in the result with *_valid=None ("Unavailable"),
    not vanish from a previously successful preview/run.
    """
    saved_trace = pd.DataFrame(
        {
            COL_TEXT: ["Alice works at Acme", "Bob works at Globex"],
            COL_FINAL_ENTITIES: [
                {
                    "entities": [
                        {"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5},
                        {"value": "Acme", "label": "organization", "start_position": 15, "end_position": 19},
                    ]
                },
                {
                    "entities": [
                        {"value": "Bob", "label": "first_name", "start_position": 0, "end_position": 3},
                        {"value": "Globex", "label": "organization", "start_position": 13, "end_position": 19},
                    ]
                },
            ],
            COL_REPLACED_TEXT: ["Maya works at NovaCorp", "Carl works at Initech"],
            COL_REPLACEMENT_MAP: [
                {
                    "replacements": [
                        {"original": "Alice", "label": "first_name", "synthetic": "Maya"},
                        {"original": "Acme", "label": "organization", "synthetic": "NovaCorp"},
                    ]
                },
                {
                    "replacements": [
                        {"original": "Bob", "label": "first_name", "synthetic": "Carl"},
                        {"original": "Globex", "label": "organization", "synthetic": "Initech"},
                    ]
                },
            ],
            COL_ENTITIES_BY_VALUE: [
                {"entities_by_value": [{"value": "Alice", "labels": ["first_name"]}]},
                {"entities_by_value": [{"value": "Bob", "labels": ["first_name"]}]},
            ],
        }
    )

    judge_payload = {
        COL_ENTITY_COVERAGE_JUDGE: {"candidate_entities": []},
        COL_TYPE_FIDELITY_JUDGE: {"all_valid": True, "invalid_replacements": []},
        COL_RELATIONAL_CONSISTENCY_JUDGE: {"all_consistent": True, "relations": []},
        COL_ATTRIBUTE_FIDELITY_JUDGE: {"all_valid": True, "entities": []},
    }

    def fake_attach_ids(df: pd.DataFrame) -> pd.DataFrame:
        if RECORD_ID_COLUMN in df.columns:
            return df.copy()
        out = df.copy()
        out[RECORD_ID_COLUMN] = [f"id-{i}" for i in range(len(out))]
        return out

    def fake_run_workflow(df: pd.DataFrame, *, columns, **_: object) -> WorkflowRunResult:
        # Simulate the LLM successfully judging only the first row;
        # the second row got dropped during the workflow.
        kept = df.iloc[:1].copy()
        for column in columns:
            kept[column.name] = [judge_payload[column.name]] * len(kept)
        dropped = FailedRecord(record_id="id-1", step="replace-judges", reason="parse error")
        return WorkflowRunResult(dataframe=kept, failed_records=[dropped])

    adapter = Mock()
    adapter._attach_record_ids.side_effect = fake_attach_ids
    adapter.run_workflow.side_effect = fake_run_workflow

    runner = ReplacementWorkflow(
        detection_judge=DetectionJudgeWorkflow(adapter=adapter),
        type_fidelity_judge=TypeFidelityJudgeWorkflow(adapter=adapter),
        relational_consistency_judge=RelationalConsistencyJudgeWorkflow(adapter=adapter),
        attribute_fidelity_judge=AttributeFidelityJudgeWorkflow(adapter=adapter),
        adapter=adapter,
    )
    result = runner.evaluate(
        saved_trace,
        replace_method=Substitute(),
        model_configs=stub_model_configs,
        selected_models=stub_evaluate_model_selection,
    )

    # Row count is preserved end-to-end.
    assert len(result.dataframe) == 2
    # First row got a real verdict (entity_coverage is a float, replace judges are bool).
    assert result.dataframe[COL_ENTITY_COVERAGE].iloc[0] == 1.0
    assert bool(result.dataframe[COL_TYPE_FIDELITY_VALID].iloc[0]) is True
    # Second row (LLM-dropped) is surfaced as Unavailable, not dropped.
    # Float column: None becomes NaN in pandas, so use pd.isna instead of `is None`.
    assert pd.isna(result.dataframe[COL_ENTITY_COVERAGE].iloc[1])
    assert result.dataframe[COL_TYPE_FIDELITY_VALID].iloc[1] is None
    assert result.dataframe[COL_RELATIONAL_CONSISTENCY_VALID].iloc[1] is None
    assert result.dataframe[COL_ATTRIBUTE_FIDELITY_VALID].iloc[1] is None
    # The drop is still visible via failed_records, once per judge that dropped it.
    assert len(result.failed_records) == len(judge_payload)
    assert {record.record_id for record in result.failed_records} == {"id-1"}


def test_runner_does_not_invoke_judges(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
    stub_entities: list[dict],
) -> None:
    """``ReplacementWorkflow.run()`` only does the replace step — never the judges.

    The judges live behind a separate ``evaluate()`` call.
    """
    llm_workflow = Mock()
    llm_workflow.generate_validated_maps.return_value = LlmReplaceResult(
        dataframe=pd.DataFrame(
            {
                COL_TEXT: ["Alice works at Acme"],
                COL_FINAL_ENTITIES: [{"entities": stub_entities}],
                COL_REPLACEMENT_MAP: [
                    {
                        "replacements": [
                            {"original": "Alice", "label": "first_name", "synthetic": "Maya"},
                            {"original": "Acme", "label": "organization", "synthetic": "NovaCorp"},
                        ]
                    }
                ],
            }
        ),
        failed_records=[],
        placeholders=((),),
        source_positions=(0,),
    )
    detection_judge = Mock()
    type_fidelity_judge = Mock()
    relational_judge = Mock()
    attribute_judge = Mock()
    adapter = Mock()
    runner = ReplacementWorkflow(
        llm_workflow=llm_workflow,
        detection_judge=detection_judge,
        type_fidelity_judge=type_fidelity_judge,
        relational_consistency_judge=relational_judge,
        attribute_fidelity_judge=attribute_judge,
        adapter=adapter,
    )

    result = runner.run(
        pd.DataFrame({COL_TEXT: ["Alice works at Acme"], COL_FINAL_ENTITIES: [{"entities": stub_entities}]}),
        replace_method=Substitute(),
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )

    detection_judge.evaluate.assert_not_called()
    type_fidelity_judge.evaluate.assert_not_called()
    relational_judge.evaluate.assert_not_called()
    attribute_judge.evaluate.assert_not_called()
    adapter.run_workflow.assert_not_called()
    for col in (
        COL_DETECTION_VALID,
        COL_TYPE_FIDELITY_VALID,
        COL_ATTRIBUTE_FIDELITY_VALID,
        COL_RELATIONAL_CONSISTENCY_VALID,
    ):
        assert col not in result.dataframe.columns
    assert result.dataframe[COL_REPLACED_TEXT].iloc[0] == "Maya works at NovaCorp"


def test_evaluate_raises_on_missing_required_columns(
    stub_model_configs: list[ModelConfig],
    stub_evaluate_model_selection: EvaluateModelSelection,
) -> None:
    """``evaluate()`` rejects dataframes lacking the columns the judges need,
    with a message that hints at the trace_dataframe workflow."""
    runner = ReplacementWorkflow(
        detection_judge=DetectionJudgeWorkflow(adapter=Mock()),
        type_fidelity_judge=TypeFidelityJudgeWorkflow(adapter=Mock()),
        relational_consistency_judge=RelationalConsistencyJudgeWorkflow(adapter=Mock()),
        attribute_fidelity_judge=AttributeFidelityJudgeWorkflow(adapter=Mock()),
        adapter=Mock(),
    )
    bare_df = pd.DataFrame({COL_TEXT: ["Alice"]})  # missing _entities_by_value and _replacement_map
    with pytest.raises(ValueError, match="trace_dataframe"):
        runner.evaluate(
            bare_df,
            replace_method=Substitute(),
            model_configs=stub_model_configs,
            selected_models=stub_evaluate_model_selection,
        )


def test_hash_strategy_executes(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    runner = ReplacementWorkflow()
    input_df = pd.DataFrame(
        {
            COL_TEXT: ["Alice"],
            COL_FINAL_ENTITIES: [
                {"entities": [{"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5}]}
            ],
        }
    )
    result = runner.run(
        input_df,
        replace_method=Hash(key="s3cr3t"),
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )
    assert result.failed_records == []
    assert result.dataframe[COL_REPLACED_TEXT].iloc[0] == Hash(key="s3cr3t").replace(text="Alice", label="first_name")


def test_redact_none_replaces_all(
    stub_dataframe_with_entities: pd.DataFrame,
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    runner = ReplacementWorkflow()
    result = runner.run(
        stub_dataframe_with_entities,
        replace_method=Redact(),
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )
    replaced = result.dataframe[COL_REPLACED_TEXT].iloc[0]
    assert "Alice" not in replaced
    assert "Acme" not in replaced


# --- detection → replace integration ---


def test_detection_output_flows_through_redact(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    """Smoke test: dict-wrapped final_entities from detection must work with Redact."""
    detection_output = pd.DataFrame(
        {
            COL_TEXT: ["Alice works at Acme"],
            COL_FINAL_ENTITIES: [
                {
                    "entities": [
                        {
                            "id": "first_name_0_5",
                            "value": "Alice",
                            "label": "first_name",
                            "start_position": 0,
                            "end_position": 5,
                            "score": 1.0,
                            "source": "detector",
                        },
                        {
                            "id": "org_15_19",
                            "value": "Acme",
                            "label": "organization",
                            "start_position": 15,
                            "end_position": 19,
                            "score": 0.9,
                            "source": "augmenter",
                        },
                    ]
                }
            ],
        }
    )
    runner = ReplacementWorkflow()
    result = runner.run(
        detection_output,
        replace_method=Redact(),
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )
    replaced = result.dataframe[COL_REPLACED_TEXT].iloc[0]
    assert "Alice" not in replaced
    assert "Acme" not in replaced
    assert "[REDACTED_FIRST_NAME]" in replaced
    assert "[REDACTED_ORGANIZATION]" in replaced


def test_detection_output_with_numpy_entities_flows_through_redact(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    """Regression: parquet round-trip produces {"entities": numpy_array}."""
    detection_output = pd.DataFrame(
        {
            COL_TEXT: ["Alice works at Acme"],
            COL_FINAL_ENTITIES: [
                {
                    "entities": np.array(
                        [
                            {
                                "id": "first_name_0_5",
                                "value": "Alice",
                                "label": "first_name",
                                "start_position": 0,
                                "end_position": 5,
                            },
                            {
                                "id": "org_15_19",
                                "value": "Acme",
                                "label": "organization",
                                "start_position": 15,
                                "end_position": 19,
                            },
                        ],
                        dtype=object,
                    )
                }
            ],
        }
    )
    runner = ReplacementWorkflow()
    result = runner.run(
        detection_output,
        replace_method=Redact(),
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )
    replaced = result.dataframe[COL_REPLACED_TEXT].iloc[0]
    assert "Alice" not in replaced
    assert "[REDACTED_FIRST_NAME]" in replaced


@pytest.mark.parametrize("omit_bob", [True, False], ids=["map-omits-bob", "map-complete"])
def test_run_reports_each_rows_protection_outcome(omit_bob: bool, tmp_path: Path, stub_entities: list[dict]) -> None:
    """A Substitute map that omits a detected entity leaves its row ``not_met``; the frame is unchanged."""
    replacements = [
        {"original": "Alice", "label": "first_name", "synthetic": "Maya"},
        {"original": "Acme", "label": "organization", "synthetic": "NovaCorp"},
        *([] if omit_bob else [{"original": "Bob", "label": "first_name", "synthetic": "Ravi"}]),
    ]

    def _generate_validated_maps(dataframe: pd.DataFrame, **_: object) -> LlmReplaceResult:
        maps = [{"replacements": replacements}] * len(dataframe)
        frame = dataframe.assign(**{COL_REPLACEMENT_MAP: maps})
        return LlmReplaceResult(
            dataframe=frame,
            failed_records=[],
            source_positions=tuple(range(len(frame))),
            placeholders=((),) * len(frame),
        )

    llm_workflow = Mock()
    llm_workflow.generate_validated_maps.side_effect = _generate_validated_maps
    texts = ["Alice works at Acme", "Bob works at Acme"]
    bob = [{"value": "Bob", "label": "first_name", "start_position": 0, "end_position": 3}, dict(stub_entities[1])]
    bob[1].update(start_position=13, end_position=17)
    detector = returns_detector_result(Mock(spec=EntityDetectionWorkflow))
    detector.run.side_effect = lambda frame, **_: as_detector_result(
        frame,
        DetectionFrame(
            dataframe=frame.assign(**{COL_FINAL_ENTITIES: [{"entities": stub_entities}, {"entities": bob}]}),
            failed_records=[],
            source_positions=(0, 1),
        ),
    )
    csv_path = tmp_path / "input.csv"
    pd.DataFrame({"text": texts}).to_csv(csv_path, index=False)
    anonymizer = Anonymizer(detection_workflow=detector, replace_runner=ReplacementWorkflow(llm_workflow=llm_workflow))

    result = anonymizer.run(
        config=AnonymizerConfig(replace=Substitute(), emit_telemetry=False),
        data=AnonymizerInput(source=str(csv_path), text_column="text"),
    )

    assert result.dataframe["text_replaced"].tolist() == [
        "Maya works at NovaCorp",
        "Bob works at NovaCorp" if omit_bob else "Ravi works at NovaCorp",
    ]
    assert result.outcome(0).qualification == "met"
    second = result.outcome(1)
    assert second.qualification == ("not_met" if omit_bob else "met")
    assert any(reason.check == "replacements_applied" for reason in second.reasons) is omit_bob
    assert [(v.check, v.status) for v in _added(result.outcome(0))] == [("no_detected_value_added", "passed")]
    second_status = "failed" if omit_bob else "passed"
    assert [(v.check, v.status) for v in _added(second)] == [("no_detected_value_added", second_status)]
    with pytest.raises(IndexError):
        result.outcome(2)


def _ent(value: str, start: int, label: str = "first_name") -> dict:
    return {"value": value, "label": label, "start_position": start, "end_position": start + len(value)}


_ALICE = {("Alice", "first_name"): "Maya"}


@pytest.mark.parametrize(
    ("text", "entities", "patches", "advisory"),
    [
        pytest.param("Alice met Alice", [_ent("Alice", 0)], _ALICE, ("passed", ""), id="value-repeated-in-kept-text"),
        pytest.param('{"Alice": 1} Alice', [_ent("Alice", 13)], _ALICE, ("passed", ""), id="json-key-in-kept-text"),
        pytest.param(
            "Alice met Alice", [_ent("Alice", 0), _ent("Alice", 10)], _ALICE, ("passed", ""), id="all-patched"
        ),
        pytest.param(
            "Alice Smith and Alice",
            [_ent("Alice Smith", 0, "full_name"), _ent("Alice", 16)],
            {("Alice Smith", "full_name"): "Ravi Rao", **_ALICE},
            ("passed", ""),
            id="value-only-inside-patches",
        ),
        pytest.param(
            "Alice and Bob",
            [_ent("Alice", 0), _ent("Bob", 10)],
            {("Alice", "first_name"): "Bob", ("Bob", "first_name"): "Alice Jr"},
            ("failed", "e0:N1,D1,O1;e1:N1,D1,O1"),
            id="substitute-equals-another-original",
        ),
        pytest.param("Alice met ALICE", [_ent("Alice", 0)], _ALICE, ("passed", ""), id="case-insensitive"),
        pytest.param(
            "IN and in", [_ent("IN", 0, "state")], {("IN", "state"): "OH"}, ("passed", ""), id="short-code-case"
        ),
        pytest.param(
            "IN and IN", [_ent("IN", 0, "state")], {("IN", "state"): "OH"}, ("passed", ""), id="short-code-kept"
        ),
        pytest.param("Alice met Alicea", [_ent("Alice", 0)], _ALICE, ("passed", ""), id="letter-boundary"),
        pytest.param("Alice met x_Alice_y", [_ent("Alice", 0)], _ALICE, ("passed", ""), id="underscore-boundary"),
        pytest.param(
            "José met Jose", [_ent("José", 0)], {("José", "first_name"): "Luis"}, ("passed", ""), id="accent-folded"
        ),
        pytest.param(
            "Alice is alice_smith_42", [_ent("Alice", 0)], _ALICE, ("passed", ""), id="inside-unpatched-user-id"
        ),
        pytest.param(
            "Alice met Bob", [_ent("Alice", 0), _ent("Bob", 10)], _ALICE, ("failed", "e1:N1,D1,O1"), id="map-omits"
        ),
        pytest.param(
            "Alice met Bob",
            [_ent("Alice", 0)],
            {("Alice", "last_name"): "Maya"},
            ("passed", ""),
            id="value-only-fallback",
        ),
        pytest.param("nobody here", [], {}, ("passed", ""), id="no-mentions"),
        pytest.param(
            "Alice met José",
            [_ent("Alice", 0), _ent("José", 10)],
            {("Alice", "first_name"): "Jose Ruiz", ("José", "first_name"): "Tom"},
            ("failed", "e1:N1,D1,O1"),
            id="substitute-holds-another-original",
        ),
        pytest.param(
            "Mayfield and May",
            [_ent("field", 3, "street"), _ent("May", 13)],
            {("field", "street"): "XYZ", ("May", "first_name"): "Ann"},
            ("passed", ""),
            id="letter-substitute-at-seam",
        ),
        pytest.param(
            "John Smith called. John said hi.",
            [_ent("John Smith", 0, "full_name"), _ent("John", 19)],
            {("John Smith", "full_name"): "[A]", ("John", "first_name"): "John"},
            ("failed", "e1:N2,D2,O1"),
            id="value-inside-another-names-its-own-span",
        ),
    ],
)
def test_replace_reports_detected_values_added(
    text: str, entities: list[dict], patches: dict, advisory: tuple[str, str]
) -> None:
    """The advisory bounds each detected value by its count outside the detected spans, under Rewrite's matching rule
    over the whole replaced text, and never touches the row's outcome."""

    def build_map(index: int, rows: object) -> dict:
        return {"replacements": [{"original": o, "label": lab, "synthetic": s} for (o, lab), s in patches.items()]}

    frame = pd.DataFrame({COL_TEXT: [text], COL_FINAL_ENTITIES: [{"entities": entities}]})
    graph = route._lower(frame, COL_TEXT, COL_FINAL_ENTITIES)
    with_check = route._protect_rows(graph, "redact", build_map, False)
    outcome = with_check.outcome(graph.targets[0])

    assert [(a.check, a.verifier, a.status, a.cause) for a in _added(outcome)] == [
        ("no_detected_value_added", "verify-no-original", *advisory)
    ]
    without = _without_advisory_verifier(graph, build_map)
    base = without.outcome(graph.targets[0])
    assert (outcome.terminal, outcome.qualification, outcome.protected, outcome.reasons) == (
        base.terminal,
        base.qualification,
        base.protected,
        base.reasons,
    )
    assert with_check.content() == without.content()
    assert with_check.protected == without.protected


def _without_advisory_verifier(graph: ProtectionGraph, build_map: Callable[..., dict]) -> ProtectionResult:
    """The same rows run with the advisory verifier removed: the outcome the check must not change."""
    real_prepare = backend.prepare

    def drop_advisory(g: ProtectionGraph, workflow: Workflow, **kwargs: Any) -> PreparedProtection:
        steps = tuple(op for op in workflow.steps if op.name != "verify-no-original")
        return real_prepare(g, dataclasses.replace(workflow, steps=steps), **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(backend, "prepare", drop_advisory)
        return route._protect_rows(graph, "redact", build_map, False)


def test_replace_advisory_error_is_could_not_assess(monkeypatch: pytest.MonkeyPatch) -> None:
    """A matcher error gives could_not_assess with a code; the row stays met and released; no text leaks."""
    canary = "canary-rpc-41"

    def boom(*args: object) -> object:
        raise ValueError(canary)

    monkeypatch.setattr(route, "count_values", boom)
    frame = pd.DataFrame({COL_TEXT: ["Alice met Alice"], COL_FINAL_ENTITIES: [{"entities": [_ent("Alice", 0)]}]})
    graph = route._lower(frame, COL_TEXT, COL_FINAL_ENTITIES)
    complete = {"replacements": [{"original": "Alice", "label": "first_name", "synthetic": "Maya"}]}
    result = route._protect_rows(graph, "redact", lambda i, rows: complete, False)
    outcome = result.outcome(graph.targets[0])

    assert (outcome.qualification, outcome.protected, outcome.reasons) == ("met", True, ())
    assert [(a.check, a.status, a.cause) for a in outcome.advisories] == [
        ("no_detected_value_added", "could_not_assess", "check_error"),
        ("undetected_value_kept", "could_not_assess", "check_error"),
    ]
    assert canary not in repr(outcome) and "Alice" not in repr(outcome.advisories)


def test_annotate_has_no_advisory() -> None:
    frame = pd.DataFrame({COL_TEXT: ["Alice met Alice"], COL_FINAL_ENTITIES: [{"entities": [_ent("Alice", 0)]}]})
    graph = route._lower(frame, COL_TEXT, COL_FINAL_ENTITIES)
    result = route._protect_rows(graph, "annotate", lambda i, rows: {"replacements": []}, True)

    assert "verify-no-original" not in result.prepared.names
    assert result.outcome(graph.targets[0]).advisories == ()


def _agrees(result: Any, row: int, cause: str) -> None:
    """Every ``e<i>:N..,D..,O..`` entry of ``cause`` is the helper's entry ``i`` with the same counts."""
    entries = {
        f"e{'-' if x.position is None else x.position}": f"N{x.in_source},D{x.detected},O{x.in_output}"
        for x in result.leftovers(row)
    }
    assert cause
    for part in cause.split(";"):
        key, counts = part.split(":")
        assert entries[key] == counts


def test_leftovers_explain_a_substitute_that_brings_a_value_back(tmp_path: Path) -> None:
    text = "Alice met José."
    entities = [_ent("Alice", 0), _ent("José", 10)]
    replacements = [
        {"original": "Alice", "label": "first_name", "synthetic": "Jose Ruiz"},
        {"original": "José", "label": "first_name", "synthetic": "Tom"},
    ]
    llm_workflow = Mock()
    llm_workflow.generate_validated_maps.side_effect = lambda frame, **_: LlmReplaceResult(
        dataframe=frame.assign(**{COL_REPLACEMENT_MAP: [{"replacements": replacements}]}),
        failed_records=[],
        placeholders=((),),
        source_positions=(0,),
    )
    detector = returns_detector_result(Mock(spec=EntityDetectionWorkflow))
    detector.run.side_effect = lambda frame, **_: as_detector_result(
        frame,
        DetectionFrame(
            dataframe=frame.assign(**{COL_FINAL_ENTITIES: [{"entities": entities}]}),
            failed_records=[],
            source_positions=(0,),
        ),
    )
    csv_path = tmp_path / "input.csv"
    pd.DataFrame({"text": [text]}).to_csv(csv_path, index=False)
    anonymizer = Anonymizer(detection_workflow=detector, replace_runner=ReplacementWorkflow(llm_workflow=llm_workflow))
    result = anonymizer.run(
        config=AnonymizerConfig(replace=Substitute(), emit_telemetry=False),
        data=AnonymizerInput(source=str(csv_path), text_column="text"),
    )

    (advisory,) = _added(result.outcome(0))
    assert (advisory.check, advisory.status, advisory.cause) == ("no_detected_value_added", "failed", "e1:N1,D1,O1")
    assert result.findings(0) == (ReviewFinding.DETECTED_VALUE_IN_OUTPUT,)
    assert result.dataframe["review_findings"].tolist() == [["detected_value_in_output"]]
    assert result.outcome(0).qualification == "met"
    _agrees(result, 0, advisory.cause)
    jose = result.leftovers(0)[1]
    assert (jose.value, jose.label, jose.span, jose.undetected_spans, jose.output_spans) == (
        "José",
        "first_name",
        Span(10, 14),
        Spans(),
        Spans([Span(0, 4)]),
    )
    with pytest.raises(IndexError):
        result.leftovers(1)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("Mira\U0001d157\U0001d16d\U0001d16e", id="marks-out-of-canonical-order"),
        pytest.param("Mira\U0001d16d\u093a\u1b44", id="marks-reordered-after-a-dropped-mark"),
    ],
)
def test_a_redact_template_that_brings_back_a_name_with_reordered_marks_fails_the_advisory(
    tmp_path: Path, name: str
) -> None:
    text = f"{name} called."
    detector = returns_detector_result(Mock(spec=EntityDetectionWorkflow))
    detector.run.side_effect = lambda frame, **_: as_detector_result(
        frame,
        DetectionFrame(
            dataframe=frame.assign(**{COL_FINAL_ENTITIES: [{"entities": [_ent(name, 0)]}]}),
            failed_records=[],
            source_positions=(0,),
        ),
    )
    csv_path = tmp_path / "input.csv"
    pd.DataFrame({"text": [text]}).to_csv(csv_path, index=False)
    result = Anonymizer(detection_workflow=detector).run(
        config=AnonymizerConfig(replace=Redact(format_template=f"[X] {name}"), emit_telemetry=False),
        data=AnonymizerInput(source=str(csv_path), text_column="text"),
    )

    (advisory,) = _added(result.outcome(0))
    assert (advisory.status, advisory.cause) == ("failed", "e0:N1,D1,O1")
    _agrees(result, 0, advisory.cause)


@pytest.mark.parametrize(
    ("columns", "entities", "method", "preview"),
    [
        pytest.param(
            {"text": ["Alice met Bob"]}, [[_ent("Alice", 0)]], Redact(format_template="Alice"), False, id="str"
        ),
        pytest.param(
            {"text": ["Alice met Bob"], "text_rewritten": ["note"]},
            [[_ent("Alice", 0)]],
            Redact(format_template="Alice"),
            False,
            id="metadata-column-named-like-the-rewrite-output",
        ),
        pytest.param(
            {"text": ["Alice met Bob"], "text_rewritten": ["note"]},
            [[_ent("Alice", 0)]],
            Redact(format_template="Alice"),
            True,
            id="metadata-column-preview",
        ),
        pytest.param(
            {"text": [123456]}, [[_ent("123456", 0)]], Redact(format_template="123456 archived"), False, id="int"
        ),
        pytest.param(
            {"text": [123456, None]},
            [[_ent("123456", 0)], []],
            Redact(format_template="123456 archived"),
            False,
            id="float-with-a-blank-row",
        ),
        pytest.param({"text": [True]}, [[_ent("True", 0)]], Redact(format_template="True"), False, id="bool"),
        pytest.param({"text": [123456]}, [[_ent("123456", 0)]], Hash(key="s3cr3t"), False, id="int-hash-passes"),
    ],
)
def test_leftovers_are_what_the_replace_advisory_counted(
    tmp_path: Path, columns: dict[str, list[object]], entities: list[list[dict]], method: Any, preview: bool
) -> None:
    """For every row, passing ones included, the audit holds one entry per detected value and its over-bound entries
    are the advisory's cause, whatever the source cell's type and whatever the other columns are named."""
    detector = returns_detector_result(Mock(spec=EntityDetectionWorkflow))
    detector.run.side_effect = lambda frame, **_: as_detector_result(
        frame,
        DetectionFrame(
            dataframe=frame.assign(**{COL_FINAL_ENTITIES: [{"entities": e} for e in entities]}),
            failed_records=[],
            source_positions=tuple(range(len(entities))),
        ),
    )
    csv_path = tmp_path / "input.csv"
    pd.DataFrame(columns).to_csv(csv_path, index=False)
    anonymizer = Anonymizer(detection_workflow=detector)
    config = AnonymizerConfig(replace=method, emit_telemetry=False)
    data = AnonymizerInput(source=str(csv_path), text_column="text")
    result = (
        anonymizer.preview(config=config, data=data, num_records=len(entities))
        if preview
        else anonymizer.run(config=config, data=data)
    )

    for row, row_entities in enumerate(entities):
        (advisory,) = _added(result.outcome(row))
        leftovers = result.leftovers(row)
        assert format_cause(x for x in leftovers if x.over_bound) == advisory.cause
        assert [x.in_source for x in leftovers] == [1] * len(row_entities)
    first = _added(result.outcome(0))[0]
    assert first.status == ("passed" if isinstance(method, Hash) else "failed")


def test_leftovers_name_a_value_by_its_own_span(tmp_path: Path) -> None:
    """John matches inside "John Smith" first, yet its entry is John's own span."""
    text = "John Smith called. John said hi."
    entities = [_ent("John Smith", 0, "full_name"), _ent("John", 19)]
    detector = returns_detector_result(Mock(spec=EntityDetectionWorkflow))
    detector.run.side_effect = lambda frame, **_: as_detector_result(
        frame,
        DetectionFrame(
            dataframe=frame.assign(**{COL_FINAL_ENTITIES: [{"entities": entities}]}),
            failed_records=[],
            source_positions=(0,),
        ),
    )
    csv_path = tmp_path / "input.csv"
    pd.DataFrame({"text": [text]}).to_csv(csv_path, index=False)
    result = Anonymizer(detection_workflow=detector).run(
        config=AnonymizerConfig(replace=Redact(), emit_telemetry=False),
        data=AnonymizerInput(source=str(csv_path), text_column="text"),
    )

    smith, john = result.leftovers(0)
    assert (smith.position, smith.value, smith.label, smith.span, smith.in_source, smith.detected) == (
        0,
        "John Smith",
        "full_name",
        Span(0, 10),
        1,
        1,
    )
    assert (john.position, john.value, john.label, john.span, john.in_source, john.detected, john.in_output) == (
        1,
        "John",
        "first_name",
        Span(19, 23),
        2,
        2,
        0,
    )


def _added(outcome: Any) -> tuple[Any, ...]:
    """The outcome's ``no_detected_value_added`` advisories: these tests are about that check, not the
    ``undetected_value_kept`` advisory beside it."""
    return tuple(a for a in outcome.advisories if a.check == "no_detected_value_added")


# --- The unlocated flag (spec L13) -------------------------------------------------------------------------------------


def _replace_outcomes(strategy: Any, augmented: list[object] | None, models: Any, selection: Any) -> list[Any]:
    """Two "Alice" rows through the Replace route; ``augmented`` is their ``_augmented_entities`` cells, or none."""
    entities = {"entities": [{"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5}]}
    columns: dict[str, list[object]] = {
        COL_TEXT: ["Alice called", "Alice wrote"],
        COL_FINAL_ENTITIES: [entities, entities],
        COL_ENTITIES_BY_VALUE: [{"entities_by_value": [{"value": "Alice", "labels": ["first_name"]}]}] * 2,
    }
    if augmented is not None:
        columns[COL_AUGMENTED_ENTITIES] = augmented
    llm_workflow = None
    if isinstance(strategy, Substitute):

        def generate(dataframe: pd.DataFrame, **_: object) -> WorkflowRunResult:
            out = dataframe.copy()
            out[COL_REPLACEMENT_MAP] = [
                {"replacements": [{"original": "Alice", "label": "first_name", "synthetic": "Maya"}]}
            ] * len(out)
            return WorkflowRunResult(dataframe=out, failed_records=[], source_positions=tuple(range(len(out))))

        adapter = Mock()
        adapter.run_workflow.side_effect = generate
        llm_workflow = LlmReplaceWorkflow(adapter=adapter)
    result = ReplacementWorkflow(llm_workflow=llm_workflow).run_with_detection(
        _ids(pd.DataFrame(columns)),
        detect=lambda df: DetectionFrame(df, [], tuple(range(len(df))), labels=("first_name",)),
        replace_method=strategy,
        model_configs=models,
        selected_models=selection,
    )
    assert result.outcomes is not None
    return list(result.outcomes)


@pytest.mark.parametrize(
    "strategy",
    [Redact(), Annotate(), Hash(key="s3cr3t"), Substitute()],
    ids=["redact", "annotate", "hash", "substitute"],
)
def test_replace_reports_unlocated_augmenter_values_as_an_advisory(
    strategy: Any, stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    """The ``augmenter_unlocated`` advisory is present exactly on the row with an ``UnlocatedCount`` (failed, naming the
    count and configured labels, never the value) and absent on the other; no row's qualification moves."""
    unlocated = {"entities": [{"value": "Zed", "label": "first_name", "placement": "unlocated"}], "items": 1}
    flagged = _replace_outcomes(
        strategy, [unlocated, {"entities": [], "items": 0}], stub_model_configs, stub_replace_model_selection
    )
    plain = _replace_outcomes(strategy, None, stub_model_configs, stub_replace_model_selection)
    found = [[(a.status, a.cause) for a in o.advisories if a.check == "augmenter_unlocated"] for o in flagged]
    assert found == [[("failed", "1 augmenter value(s) not found in the text; labels: first_name")], []]
    assert [o.qualification for o in flagged] == [o.qualification for o in plain]
    assert [o.advisories for o in flagged[1:]] == [o.advisories for o in plain[1:]]
