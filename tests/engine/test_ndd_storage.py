# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from data_designer.config import custom_column_generator
from data_designer.config.column_configs import CustomColumnConfig, LLMStructuredColumnConfig
from data_designer.config.errors import InvalidFileFormatError
from data_designer.config.models import ModelConfig, ModelProvider
from data_designer.config.run_config import RunConfig
from data_designer.config.seed_source import LocalFileSeedSource
from data_designer.config.utils.io_helpers import read_parquet_dataset
from data_designer.config.utils.storage_encoding import read_storage_plan
from data_designer.config.utils.storage_schema import JSON_STORAGE_RUN_KEY
from data_designer.engine.models.facade import ModelFacade
from data_designer.interface.data_designer import DataDesigner
from data_designer.interface.errors import DataDesignerGenerationError

from anonymizer.config.anonymizer_config import Detect
from anonymizer.config.models import DetectionModelSelection, ReplaceModelSelection
from anonymizer.config.replace_strategies import Substitute
from anonymizer.config.rewrite import PrivacyGoal
from anonymizer.engine.constants import (
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_LATENT_ENTITIES,
    COL_REPLACED_TEXT,
    COL_REPLACEMENT_APPLICATION,
    COL_REPLACEMENT_MAP,
    COL_SEED_ENTITIES,
    COL_SLOTS_FOR_REPLACE,
    COL_TAG_NOTATION,
    COL_TAGGED_TEXT,
    COL_TEXT,
    COL_VALIDATION_DECISIONS,
    COL_VALIDATION_INVENTORIES,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.graph_core.span import Span
from anonymizer.engine.ndd.adapter import NddAdapter
from anonymizer.engine.ndd.storage import prepare_json_storage_column, prepare_json_storage_seed
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow
from anonymizer.engine.replace.replace_runner import ReplacementWorkflow
from anonymizer.engine.schemas import EntitiesSchema
from anonymizer.graph import GraphScope, Mention
from anonymizer.interface.errors import AnonymizerWorkflowError
from tests.conftest import detection_context

_USER_JSON_TEXT = "user_json_text"
_PLUGIN_DIAGNOSTIC = "plugin_diagnostic"


def test_lifecycle_inventory_arrow_handoff_preserves_nested_values(tmp_path: Path) -> None:
    values = [[{"request_id": "synthetic", "entries": []}], []]
    table = pa.table({COL_VALIDATION_INVENTORIES: values})
    original = table.to_pandas(types_mapper=pd.ArrowDtype)
    prepared = prepare_json_storage_seed(original)
    source = LocalFileSeedSource.from_dataframe(prepared, str(tmp_path / "inventories.parquet"))
    loaded = read_parquet_dataset(Path(source.path))
    assert loaded[COL_VALIDATION_INVENTORIES].tolist() == values
    assert read_storage_plan(pq.read_schema(source.path)).columns == {COL_VALIDATION_INVENTORIES: [[]]}


@custom_column_generator(required_columns=[COL_TEXT])
def _generate_nested_decisions(row: dict[str, Any]) -> dict[str, Any]:
    row[COL_VALIDATION_DECISIONS] = {"decisions": [], "diagnostics": {"count": 0, "details": {}}}
    return row


@custom_column_generator(required_columns=[COL_VALIDATION_DECISIONS])
def _generate_latent_entities(row: dict[str, Any]) -> dict[str, Any]:
    assert isinstance(row[COL_VALIDATION_DECISIONS], dict)
    row[COL_LATENT_ENTITIES] = {"latent_entities": []}
    return row


@custom_column_generator(required_columns=[COL_TEXT], side_effect_columns=[_PLUGIN_DIAGNOSTIC])
def _generate_side_effect(row: dict[str, Any]) -> dict[str, Any]:
    row[COL_VALIDATION_DECISIONS] = {"decisions": []}
    row[_PLUGIN_DIAGNOSTIC] = [{"request": "synthetic", "empty": {}}]
    return row


@custom_column_generator(required_columns=[COL_TEXT], side_effect_columns=[COL_SEED_ENTITIES])
def _generate_seed_entities_side_effect(row: dict[str, Any]) -> dict[str, Any]:
    span = {"value": "Ada", "label": "first_name", "start_position": 0, "end_position": 3}
    row[COL_VALIDATION_DECISIONS] = {"decisions": []}
    row[COL_SEED_ENTITIES] = {"entities": [span] if row[COL_TEXT].startswith("Ada") else []}
    return row


@custom_column_generator(required_columns=[COL_TEXT])
def _fail_generation(row: dict[str, Any]) -> dict[str, Any]:
    raise ValueError("Synthetic deterministic generation failure")


async def _stub_model_generation(
    self: ModelFacade, *, parser: Callable[[str], Any], purpose: str, **kwargs: Any
) -> tuple[Any, list[Any]]:
    if COL_REPLACEMENT_MAP in purpose:
        return parser('{"replacements":[]}'), []
    if COL_LATENT_ENTITIES in purpose:
        return parser('{"latent_entities":[]}'), []
    raise AssertionError(f"Unexpected model boundary: {purpose}")


@pytest.mark.parametrize(
    "values",
    [
        [{}, {}],
        [[], []],
        [None, None],
        [{"nested": {"empty": {}, "values": [1, "two", None]}}, []],
        [{"decisions": []}, {"decisions": [{"keep": True, "reason": None}]}],
    ],
)
def test_json_handoff_roundtrip_preserves_logical_shapes(tmp_path: Path, values: list[Any]) -> None:
    original = pd.DataFrame({COL_VALIDATION_DECISIONS: values, _USER_JSON_TEXT: ['{"untouched":1}'] * 2})
    prepared = prepare_json_storage_seed(original)
    source = LocalFileSeedSource.from_dataframe(prepared, str(tmp_path / "first.parquet"))
    first = read_parquet_dataset(Path(source.path))
    second_source = LocalFileSeedSource.from_dataframe(first, str(tmp_path / "second.parquet"))
    second = read_parquet_dataset(Path(second_source.path))

    assert first[COL_VALIDATION_DECISIONS].tolist() == values
    assert second[COL_VALIDATION_DECISIONS].tolist() == values
    assert second[_USER_JSON_TEXT].tolist() == original[_USER_JSON_TEXT].tolist()
    assert read_storage_plan(pq.read_schema(second_source.path)).columns == {COL_VALIDATION_DECISIONS: [[]]}
    assert original.attrs == {}
    assert original[COL_VALIDATION_DECISIONS].tolist() == values


def _application(counts: dict[str, int]) -> dict[str, Any]:
    skipped = sum(counts.values())
    return {
        "targeted_span_count": 2,
        "applied_span_count": 2 - skipped,
        "skipped_span_count": skipped,
        "skipped_span_label_counts": counts,
    }


@pytest.mark.parametrize(
    "values",
    [
        [_application({}), _application({})],
        [_application({}), _application({"city": 1})],
    ],
    ids=["all-empty", "mixed"],
)
def test_replacement_application_seed_roundtrip_is_exact(tmp_path: Path, values: list[Any]) -> None:
    original = pd.DataFrame({COL_REPLACEMENT_APPLICATION: values})
    source = LocalFileSeedSource.from_dataframe(prepare_json_storage_seed(original), str(tmp_path / "seed.parquet"))
    restored = read_parquet_dataset(Path(source.path))

    assert restored[COL_REPLACEMENT_APPLICATION].tolist() == values


def test_arrow_backed_batch_column_is_materialized_without_dtype_reuse(tmp_path: Path) -> None:
    values = [{"decisions": []}, {"decisions": [{"id": "synthetic", "keep": True}]}]
    first_path = tmp_path / "native.parquet"
    pq.write_table(pa.Table.from_pylist([{COL_VALIDATION_DECISIONS: value} for value in values]), first_path)
    batch = read_parquet_dataset(first_path)
    assert isinstance(batch[COL_VALIDATION_DECISIONS].dtype, pd.ArrowDtype)

    prepared = prepare_json_storage_seed(batch)
    second_source = LocalFileSeedSource.from_dataframe(prepared, str(tmp_path / "handoff.parquet"))
    restored = read_parquet_dataset(Path(second_source.path))

    assert restored[COL_VALIDATION_DECISIONS].tolist() == values
    assert isinstance(batch[COL_VALIDATION_DECISIONS].dtype, pd.ArrowDtype)
    assert prepared[COL_VALIDATION_DECISIONS].dtype == object


def test_existing_field_contract_is_preserved() -> None:
    frame = pd.DataFrame({COL_VALIDATION_DECISIONS: [{"freeform": {}}]})
    frame.attrs[JSON_STORAGE_RUN_KEY] = {"version": 1, "columns": {COL_VALIDATION_DECISIONS: [["freeform"]]}}
    prepared = prepare_json_storage_seed(frame)
    assert prepared.attrs[JSON_STORAGE_RUN_KEY] == frame.attrs[JSON_STORAGE_RUN_KEY]
    column = LLMStructuredColumnConfig(
        name=COL_VALIDATION_DECISIONS,
        model_alias="synthetic",
        prompt="Synthetic",
        output_format={
            "type": "object",
            "properties": {"freeform": {"type": "object", "x-data-designer-storage": "json"}},
        },
    )
    assert prepare_json_storage_column(column) is column


def test_real_batch_write_read_write_preserves_nested_outputs(tmp_path: Path) -> None:
    designer = DataDesigner(
        artifact_path=tmp_path,
        model_providers=[ModelProvider(name="unused-synthetic", endpoint="http://127.0.0.1:9/v1")],
        auto_configure_logging=False,
    )
    adapter = NddAdapter(designer)
    first = adapter.run_workflow(
        pd.DataFrame({COL_TEXT: ["Synthetic record"]}),
        model_configs=[],
        columns=[CustomColumnConfig(name=COL_VALIDATION_DECISIONS, generator_function=_generate_nested_decisions)],
        workflow_name="synthetic-detection",
    )
    second = adapter.run_workflow(
        first.dataframe,
        model_configs=[],
        columns=[CustomColumnConfig(name=COL_LATENT_ENTITIES, generator_function=_generate_latent_entities)],
        workflow_name="synthetic-latent",
    )
    assert first.failed_records == second.failed_records == []
    assert second.dataframe[COL_VALIDATION_DECISIONS].tolist() == first.dataframe[COL_VALIDATION_DECISIONS].tolist()
    assert second.dataframe[COL_LATENT_ENTITIES].tolist() == [{"latent_entities": []}]
    assert COL_VALIDATION_DECISIONS in second.dataframe.attrs[JSON_STORAGE_RUN_KEY]["columns"]


def test_registered_side_effect_survives_row_groups_with_different_nested_types(tmp_path: Path) -> None:
    # Empty row groups infer a different nested type than populated ones, so DD reads the side-effect column back
    # as object arrays; the next seed must still encode it as JSON.
    designer = DataDesigner(
        artifact_path=tmp_path,
        model_providers=[ModelProvider(name="unused-synthetic", endpoint="http://127.0.0.1:9/v1")],
        auto_configure_logging=False,
    )
    designer.set_run_config(RunConfig(buffer_size=2))
    adapter = NddAdapter(designer)
    first = adapter.run_workflow(
        pd.DataFrame({COL_TEXT: ["No names", "No names", "Ada one", "Ada two"]}),
        model_configs=[],
        columns=[
            CustomColumnConfig(name=COL_VALIDATION_DECISIONS, generator_function=_generate_seed_entities_side_effect)
        ],
        workflow_name="synthetic-detection",
    )
    second = adapter.run_workflow(
        first.dataframe,
        model_configs=[],
        columns=[CustomColumnConfig(name=COL_LATENT_ENTITIES, generator_function=_generate_latent_entities)],
        workflow_name="synthetic-latent",
    )

    assert first.failed_records == second.failed_records == []
    span = {"value": "Ada", "label": "first_name", "start_position": 0, "end_position": 3}
    assert second.dataframe[COL_SEED_ENTITIES].tolist() == [{"entities": []}] * 2 + [{"entities": [span]}] * 2


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (float("nan"), None),
        (
            {"entities": np.array([{"start_position": np.int64(0)}], dtype=object)},
            {"entities": [{"start_position": 0}]},
        ),
    ],
    ids=["nan", "numpy"],
)
def test_seed_values_are_plain_python_before_json_encoding(tmp_path: Path, value: Any, expected: Any) -> None:
    prepared = prepare_json_storage_seed(pd.DataFrame({COL_VALIDATION_DECISIONS: [value]}))
    source = LocalFileSeedSource.from_dataframe(prepared, str(tmp_path / "seed.parquet"))

    assert read_parquet_dataset(Path(source.path))[COL_VALIDATION_DECISIONS].tolist() == [expected]


def test_build_config_uses_same_storage_contract(tmp_path: Path) -> None:
    adapter = NddAdapter(Mock(spec=DataDesigner))
    path = tmp_path / "seed.parquet"
    adapter.build_config(
        pd.DataFrame({COL_VALIDATION_DECISIONS: [{"empty": {}}]}),
        model_configs=[],
        columns=[],
        seed_path=path,
    )
    assert read_parquet_dataset(path)[COL_VALIDATION_DECISIONS].tolist() == [{"empty": {}}]
    assert read_storage_plan(pq.read_schema(path)).columns == {COL_VALIDATION_DECISIONS: [[]]}


@pytest.mark.parametrize("mode", ["run", "preview", "export"])
@pytest.mark.parametrize("failure", ["metadata", "encoding"])
def test_seed_storage_errors_use_workflow_error(tmp_path: Path, mode: str, failure: str) -> None:
    designer = DataDesigner(
        artifact_path=tmp_path,
        model_providers=[ModelProvider(name="unused-synthetic", endpoint="http://127.0.0.1:9/v1")],
        auto_configure_logging=False,
    )
    adapter = NddAdapter(designer)
    dataframe = pd.DataFrame({COL_TEXT: ["Synthetic record"], COL_VALIDATION_DECISIONS: [{"score": float("inf")}]})
    if failure == "metadata":
        dataframe.attrs[JSON_STORAGE_RUN_KEY] = {"version": 2, "columns": {COL_VALIDATION_DECISIONS: [[]]}}

    with pytest.raises(AnonymizerWorkflowError) as captured:
        if mode == "export":
            adapter.build_config(dataframe, model_configs=[], columns=[], seed_path=tmp_path / "seed.parquet")
        else:
            adapter.run_workflow(
                dataframe,
                model_configs=[],
                columns=[],
                workflow_name="synthetic-invalid-seed",
                preview_num_records=1 if mode == "preview" else None,
            )

    assert isinstance(captured.value.__cause__, InvalidFileFormatError)


@pytest.mark.parametrize("next_step", ["substitute", "latent"])
def test_actual_workflow_handoff_from_batch_loaded_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, next_step: str
) -> None:
    # Only the remote model and readiness boundaries are replaced. Config building,
    # scheduling, prompt rendering, response parsing, and every Parquet I/O are real.
    monkeypatch.setattr(ModelFacade, "agenerate", _stub_model_generation)
    monkeypatch.setattr("data_designer.engine.dataset_builders.dataset_builder.run_readiness_check", Mock())
    designer = DataDesigner(
        artifact_path=tmp_path,
        model_providers=[ModelProvider(name="synthetic", endpoint="http://127.0.0.1:9/v1")],
        auto_configure_logging=False,
    )
    designer.set_run_config(RunConfig(buffer_size=2))
    adapter = NddAdapter(designer)
    texts = ["No names one", "No names two", "Ada one", "Ada two"]
    entities = {"entities_by_value": [{"value": "Ada", "labels": ["first_name"]}]}
    detected = adapter.run_workflow(
        pd.DataFrame(
            {
                COL_TEXT: texts,
                COL_TAGGED_TEXT: texts,
                COL_TAG_NOTATION: ["sentinel"] * len(texts),
                COL_ENTITIES_BY_VALUE: [{"entities_by_value": []}] * 2 + [entities] * 2,
            }
        ),
        model_configs=[],
        columns=[
            CustomColumnConfig(name=COL_VALIDATION_DECISIONS, generator_function=_generate_seed_entities_side_effect)
        ],
        workflow_name="synthetic-detection-batch",
    )
    configs = [ModelConfig(alias="synthetic", model="synthetic-model", provider="synthetic")]
    if next_step == "substitute":
        result = LlmReplaceWorkflow(adapter).generate_map_only(
            detected.dataframe,
            model_configs=configs,
            selected_models=ReplaceModelSelection(replacement_generator="synthetic"),
        )
        assert result.dataframe[COL_REPLACEMENT_MAP].tolist() == [{"replacements": []}] * len(texts)
    else:
        result = EntityDetectionWorkflow(adapter).identify_latent_entities(
            detected.dataframe,
            options=Detect(gliner_threshold=0.3).resolve(),
            context=detection_context(
                configs,
                DetectionModelSelection(
                    entity_detector="synthetic",
                    entity_validator=["synthetic"],
                    entity_augmenter="synthetic",
                    latent_detector="synthetic",
                ),
            ),
            latent_goal=PrivacyGoal(protect="Protect names from disclosure.", preserve="Keep the meaning of the text."),
        )
        assert result.dataframe[COL_LATENT_ENTITIES].tolist() == [{"latent_entities": []}] * len(texts)
    assert detected.failed_records == []
    assert result.failed_records == []
    assert result.dataframe[COL_TEXT].tolist() == texts
    assert result.dataframe[RECORD_ID_COLUMN].tolist() == detected.dataframe[RECORD_ID_COLUMN].tolist()
    entity_spans = [EntitiesSchema.from_raw(raw).entities for raw in result.dataframe[COL_SEED_ENTITIES]]
    assert [
        [(entity.value, entity.label, entity.start_position, entity.end_position) for entity in entities]
        for entities in entity_spans
    ] == [[], [], [("Ada", "first_name", 0, 3)], [("Ada", "first_name", 0, 3)]]
    assert result.dataframe[COL_VALIDATION_DECISIONS].tolist() == detected.dataframe[COL_VALIDATION_DECISIONS].tolist()


_SLOT_LINES = [
    {"id": "c1", "value": "Ada", "labels_str": "first_name"},
    {"id": "c2", "value": "Grace", "labels_str": "x"},
]


@pytest.mark.parametrize(
    "values", [[_SLOT_LINES, _SLOT_LINES[:1]], [_SLOT_LINES[:1], []]], ids=["two-requests", "with-empty"]
)
def test_slot_request_seed_roundtrip_is_exact(tmp_path: Path, values: list[Any]) -> None:
    """The per-slot request column is stored as JSON, as the echo request column is."""
    original = pd.DataFrame({COL_SLOTS_FOR_REPLACE: values})
    source = LocalFileSeedSource.from_dataframe(prepare_json_storage_seed(original), str(tmp_path / "seed.parquet"))
    restored = read_parquet_dataset(Path(source.path))

    assert restored[COL_SLOTS_FOR_REPLACE].tolist() == values
    assert read_storage_plan(pq.read_schema(source.path)).columns == {COL_SLOTS_FOR_REPLACE: [[]]}


async def _stub_slot_generation(
    self: ModelFacade, *, parser: Callable[[str], Any], purpose: str, **kwargs: Any
) -> tuple[Any, list[Any]]:
    if COL_REPLACEMENT_MAP in purpose:
        return parser('{"replacements":[{"id":"c1","synthetic":"Eve"}]}'), []
    raise AssertionError(f"Unexpected model boundary: {purpose}")


def test_slot_request_handoff_from_batch_loaded_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``generate_slot_assignments`` through a real DataDesigner run over a batch-loaded frame; only the model and
    readiness boundaries are replaced."""
    monkeypatch.setattr(ModelFacade, "agenerate", _stub_slot_generation)
    monkeypatch.setattr("data_designer.engine.dataset_builders.dataset_builder.run_readiness_check", Mock())
    designer = DataDesigner(
        artifact_path=tmp_path,
        model_providers=[ModelProvider(name="synthetic", endpoint="http://127.0.0.1:9/v1")],
        auto_configure_logging=False,
    )
    designer.set_run_config(RunConfig(buffer_size=2))
    adapter = NddAdapter(designer)

    texts = ["No names one", "No names two", "Ada one", "Ada two"]
    detected = adapter.run_workflow(
        pd.DataFrame({COL_TEXT: texts, COL_TAGGED_TEXT: texts, COL_TAG_NOTATION: ["sentinel"] * len(texts)}),
        model_configs=[],
        columns=[
            CustomColumnConfig(name=COL_VALIDATION_DECISIONS, generator_function=_generate_seed_entities_side_effect)
        ],
        workflow_name="synthetic-detection-batch",
    )
    scope = GraphScope()
    targets = tuple(scope.datum(text) for text in detected.dataframe[COL_TEXT])
    mentions = [Mention(datum, Span(0, 3), "first_name") for datum in targets if datum.text.startswith("Ada")]
    # Record the storage plan of every seed DataDesigner writes for the slot request.
    from_dataframe = LocalFileSeedSource.from_dataframe
    plans: list[dict[str, Any]] = []

    def recording(df: pd.DataFrame, path: str) -> LocalFileSeedSource:
        source = from_dataframe(df, path)
        if COL_SLOTS_FOR_REPLACE in df.columns:
            plans.append(read_storage_plan(pq.read_schema(source.path)).columns)
        return source

    monkeypatch.setattr(LocalFileSeedSource, "from_dataframe", recording)
    result = LlmReplaceWorkflow(adapter).generate_slot_assignments(
        detected.dataframe,
        targets=targets,
        mentions=mentions,
        model_configs=[ModelConfig(alias="synthetic", model="synthetic-model", provider="synthetic")],
        selected_models=ReplaceModelSelection(replacement_generator="synthetic"),
    )

    assert detected.failed_records == []
    assert result.failed_records == []
    assert result.source_positions == (0, 1, 2, 3)
    assert [dict(answers) for _, answers in result.answered] == [{}, {}, {"c1": "Eve"}, {"c1": "Eve"}]
    assert result.dataframe[COL_TEXT].tolist() == texts
    # The one seed written for the request stores the alias lines as JSON, as the echo request column is stored.
    assert len(plans) == 1 and plans[0].get(COL_SLOTS_FOR_REPLACE) == [[]]


def test_record_mode_substitute_route_through_the_real_adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Record-mode Substitute end to end through a real DataDesigner run over a batch-loaded frame: the map step's
    alias request, the model's id-only answer, the planned uses, ``replace`` and the slot verifier. Only the model and
    readiness boundaries are replaced."""
    monkeypatch.setattr(ModelFacade, "agenerate", _stub_slot_generation)
    monkeypatch.setattr("data_designer.engine.dataset_builders.dataset_builder.run_readiness_check", Mock())
    designer = DataDesigner(
        artifact_path=tmp_path,
        model_providers=[ModelProvider(name="synthetic", endpoint="http://127.0.0.1:9/v1")],
        auto_configure_logging=False,
    )
    designer.set_run_config(RunConfig(buffer_size=2))
    adapter = NddAdapter(designer)
    texts = ["No names one", "No names two", "Ada one", "Ada met ADA"]
    detected = adapter.run_workflow(
        pd.DataFrame({COL_TEXT: texts, COL_TAGGED_TEXT: texts, COL_TAG_NOTATION: ["sentinel"] * len(texts)}),
        model_configs=[],
        columns=[
            CustomColumnConfig(name=COL_VALIDATION_DECISIONS, generator_function=_generate_seed_entities_side_effect)
        ],
        workflow_name="synthetic-detection-batch",
    )

    def ada(text: str) -> dict[str, Any]:
        starts = [i for i in range(len(text)) if text[i : i + 3].casefold() == "ada"]
        return {
            "entities": [
                {"value": text[i : i + 3], "label": "first_name", "start_position": i, "end_position": i + 3}
                for i in starts
            ]
        }

    frame = detected.dataframe.assign(**{COL_FINAL_ENTITIES: [ada(text) for text in detected.dataframe[COL_TEXT]]})
    result = ReplacementWorkflow(llm_workflow=LlmReplaceWorkflow(adapter)).run(
        frame,
        replace_method=Substitute(),
        model_configs=[ModelConfig(alias="synthetic", model="synthetic-model", provider="synthetic")],
        selected_models=ReplaceModelSelection(replacement_generator="synthetic"),
    )

    assert detected.failed_records == []
    assert result.failed_records == []
    # One request line per slot: "Ada" and "ADA" are one value, answered once, and recased per mention.
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["No names one", "No names two", "Eve one", "Eve met EVE"]
    assert result.dataframe[COL_REPLACEMENT_MAP].tolist()[3] == {
        "replacements": [
            {"original": "Ada", "label": "first_name", "synthetic": "Eve"},
            {"original": "ADA", "label": "first_name", "synthetic": "EVE"},
        ]
    }


def test_side_effect_storage_is_not_implied_by_producer() -> None:
    producer = CustomColumnConfig(name=COL_VALIDATION_DECISIONS, generator_function=_generate_side_effect)
    configured = prepare_json_storage_column(producer)
    assert configured.storage_encoding == "json"
    assert configured.side_effect_columns == [_PLUGIN_DIAGNOSTIC]
    frame = prepare_json_storage_seed(pd.DataFrame({_PLUGIN_DIAGNOSTIC: [[{"empty": {}}]]}))
    assert frame.attrs[JSON_STORAGE_RUN_KEY]["columns"] == {_PLUGIN_DIAGNOSTIC: [[]]}
    scalar = prepare_json_storage_seed(pd.DataFrame({_PLUGIN_DIAGNOSTIC: ["{}"]}))
    assert JSON_STORAGE_RUN_KEY not in scalar.attrs


def test_dd010_all_failed_batch_still_raises_not_failed_records(tmp_path: Path) -> None:
    # #331 tracks returning failed records for all-failed batches; retain the current exception until then.
    designer = DataDesigner(
        artifact_path=tmp_path,
        model_providers=[ModelProvider(name="unused-synthetic", endpoint="http://127.0.0.1:9/v1")],
        auto_configure_logging=False,
    )
    adapter = NddAdapter(designer)
    with pytest.raises(AnonymizerWorkflowError) as captured:
        adapter.run_workflow(
            pd.DataFrame({COL_TEXT: ["Synthetic record"], RECORD_ID_COLUMN: ["synthetic-id"]}),
            model_configs=[],
            columns=[CustomColumnConfig(name=COL_VALIDATION_DECISIONS, generator_function=_fail_generation)],
            workflow_name="synthetic-all-failed",
        )
    assert isinstance(captured.value.__cause__, DataDesignerGenerationError)


@pytest.mark.parametrize("nested", [{}, [{}], {"a": {}}])
def test_nested_user_column_roundtrip(tmp_path: Path, nested: object) -> None:
    frame = pd.DataFrame({"trace": [None, nested], "literal": ["{}", "[]"]})
    source = LocalFileSeedSource.from_dataframe(prepare_json_storage_seed(frame), str(tmp_path / "seed.parquet"))
    assert pd.read_parquet(source.path)["literal"].tolist() == ["{}", "[]"]
    decoded = read_parquet_dataset(Path(source.path))
    assert decoded["trace"].tolist() == [None, nested]
    assert decoded["literal"].tolist() == ["{}", "[]"]


def test_nested_date_keeps_native_storage(tmp_path: Path) -> None:
    values = [{"date": date(2026, 12, 18)}]
    frame = pd.DataFrame({"trace_timestamp": values, "trace": [{}]})
    source = LocalFileSeedSource.from_dataframe(prepare_json_storage_seed(frame), str(tmp_path / "native.parquet"))
    schema = pq.read_schema(source.path)
    assert schema.field("trace_timestamp").type == pa.struct([("date", pa.date32())])
    assert read_storage_plan(schema).columns == {"trace": [[]]}
    assert pd.read_parquet(source.path)["trace_timestamp"].tolist() == values


def test_nested_discovery_keeps_explicit_field_contract_and_scalar_literals(tmp_path: Path) -> None:
    trace = [{"tool": {"input": [], "result": {}}}, '{"literal":1}']
    frame = pd.DataFrame({"trace": trace, COL_VALIDATION_DECISIONS: [{"freeform": {}}, {"freeform": []}]})
    contract = {COL_VALIDATION_DECISIONS: [["freeform"]]}
    frame.attrs[JSON_STORAGE_RUN_KEY] = {"version": 1, "columns": contract}
    prepared = prepare_json_storage_seed(frame)
    assert prepared.attrs[JSON_STORAGE_RUN_KEY]["columns"] == {**contract, "trace": [[]]}
    assert frame.attrs[JSON_STORAGE_RUN_KEY]["columns"] == contract
    source = LocalFileSeedSource.from_dataframe(prepared, str(tmp_path / "mixed.parquet"))
    assert read_parquet_dataset(Path(source.path))["trace"].tolist() == trace


@pytest.mark.parametrize(
    "native,expected",
    [
        (np.datetime64("2026-12-21", "ns"), pa.timestamp("ns")),
        (np.timedelta64(6, "ns"), pa.duration("ns")),
        (np.array(["2026-12-21"], dtype="datetime64[ns]"), pa.list_(pa.timestamp("ns"))),
    ],
)
def test_nested_nanoseconds_keep_arrow_type(tmp_path: Path, native: object, expected: pa.DataType) -> None:
    frame = pd.DataFrame({"event": [{"when": native}], "trace": [np.array([1, 2])]})
    source = LocalFileSeedSource.from_dataframe(prepare_json_storage_seed(frame), str(tmp_path / "time.parquet"))
    schema = pq.read_schema(source.path)
    assert schema.field("event").type == pa.struct([("when", expected)])
    assert read_storage_plan(schema).columns == {"trace": [[]]}
    assert read_parquet_dataset(Path(source.path))["trace"].tolist() == [[1, 2]]
