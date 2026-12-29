# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock, patch

import pandas as pd
import pytest
from data_designer.config.column_configs import LLMStructuredColumnConfig
from data_designer.config.models import ModelConfig
from data_designer.engine.models.clients import factory as client_factory
from data_designer.interface.data_designer import DataDesigner
from data_designer.plugins.plugin import PluginType
from data_designer.plugins.registry import PluginRegistry
from jinja2 import Environment, StrictUndefined

from anonymizer.config.anonymizer_config import Detect, DetectionScope
from anonymizer.config.models import DetectionModelSelection
from anonymizer.config.options import AugmenterValues, DetectionOptions
from anonymizer.config.rewrite import PrivacyGoal
from anonymizer.config.validator import LLMValidator
from anonymizer.engine.constants import (
    COL_ADMISSION_RESULTS,
    COL_AUGMENTATION_DETECTION_RESULT,
    COL_AUGMENTED_ENTITIES,
    COL_DETECTED_ENTITIES,
    COL_DETECTOR_SOURCE,
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_INITIAL_TAGGED_TEXT,
    COL_LATENT_ENTITIES,
    COL_MERGED_ENTITIES,
    COL_RAW_DETECTED,
    COL_REGEX_DETECTION_RESULTS,
    COL_SEED_DETECTION_RESULT,
    COL_SEED_ENTITIES,
    COL_SEED_ENTITIES_JSON,
    COL_SEED_VALIDATION_CANDIDATES,
    COL_TAG_NOTATION,
    COL_TAGGED_TEXT,
    COL_TEXT,
    COL_VALIDATION_DECISIONS,
    COL_VALIDATION_SKELETON,
    DEFAULT_ENTITY_LABELS,
    ENTITY_LABEL_EXAMPLES,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.augmentation import parse_response, place_proposals
from anonymizer.engine.detection.chunked_validation import VALIDATION_EXCERPT_VAR
from anonymizer.engine.detection.detection_prompts import (
    _format_label_examples,
    _get_augment_prompt,
    _get_latent_prompt,
    _get_validation_prompt,
)
from anonymizer.engine.detection.detection_workflow import (
    EntityDetectionWorkflow,
    _filter_excluded_latent_entities,
    _materialize_final_entities,
)
from anonymizer.engine.detection.postprocess import TagNotation
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.graph_core.kernel import run_in_frame
from anonymizer.engine.graph_core.public_kernel import CancelToken
from anonymizer.engine.ndd.adapter import FailedRecord, NddAdapter, WorkflowRunResult
from anonymizer.engine.ndd.model_loader import (
    load_default_model_selection,
    parse_model_configs,
    resolve_model_alias,
    resolve_model_aliases,
)
from anonymizer.engine.prompt_utils import jinja_literal
from anonymizer.engine.schemas import (
    AugmenterResponse,
    EffectiveLabelPolicy,
    EntitiesSchema,
    SourceTextRef,
    SourceView,
    ValidationInventoryEntry,
)
from anonymizer.engine.workflow_columns.detection.config import (
    ChunkedValidationConfig,
    DetectionTransformConfig,
    DetectionTransformOperation,
)
from anonymizer.interface.errors import AnonymizerWorkflowError
from anonymizer.measurement import MeasurementCollector, measurement_session
from tests.conftest import detection_context, positional_run_result
from tests.scripted_models import PROVIDER, ScriptedClient, model


def _ground_augmentation_items(*, canonical_text: str, source_view: SourceView, output: AugmenterResponse) -> Any:
    """Parse ``output`` with no label scope and place it in ``canonical_text``, with no seeds."""
    policy = EffectiveLabelPolicy.from_labels(allowed_labels=None, excluded_labels=[])
    parsed = parse_response(output, policy=policy)
    return place_proposals(canonical_text=canonical_text, source_view=source_view, parsed=parsed, seed_values=())


@pytest.fixture
def _detection_with_novel_augmented_label(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
) -> tuple[EntityDetectionWorkflow, pd.DataFrame, list[ModelConfig], DetectionModelSelection]:
    """Workflow whose detector returns an entity with a label (server_name) outside the user's list."""
    input_df = pd.DataFrame({COL_TEXT: ["Connect to srv01.internal on 10.0.0.5"]})
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame(
            {
                COL_TEXT: ["Connect to srv01.internal on 10.0.0.5"],
                COL_DETECTED_ENTITIES: [
                    {
                        "entities": [
                            {"value": "srv01.internal", "label": "hostname", "start_position": 11, "end_position": 25},
                            {"value": "10.0.0.5", "label": "ipv4", "start_position": 29, "end_position": 37},
                            {"value": "srv01", "label": "server_name", "start_position": 11, "end_position": 16},
                        ]
                    }
                ],
            }
        ),
        failed_records=[],
    )
    return (
        EntityDetectionWorkflow(adapter=adapter),
        input_df,
        stub_detector_model_configs,
        stub_detection_model_selection,
    )


def test_run_with_latent_detection_calls_second_workflow(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
) -> None:
    adapter = Mock()
    adapter.run_workflow.side_effect = [
        positional_run_result(
            dataframe=pd.DataFrame(
                {
                    COL_TEXT: ["Alice works in Seattle"],
                    COL_TAGGED_TEXT: ["<first_name>Alice</first_name> works in <city>Seattle</city>"],
                    COL_DETECTED_ENTITIES: [{"entities": [{"value": "Alice", "label": "first_name"}]}],
                }
            ),
            failed_records=[],
        ),
        positional_run_result(
            dataframe=pd.DataFrame(
                {
                    COL_TEXT: ["Alice works in Seattle"],
                    COL_TAGGED_TEXT: ["<first_name>Alice</first_name> works in <city>Seattle</city>"],
                    COL_DETECTED_ENTITIES: [{"entities": [{"value": "Alice", "label": "first_name"}]}],
                    COL_LATENT_ENTITIES: [[{"value": "Acme Corp", "label": "organization", "sensitivity": "medium"}]],
                }
            ),
            failed_records=[FailedRecord(record_id="1", step="latent-entity-detection", reason="none")],
        ),
    ]

    workflow = EntityDetectionWorkflow(adapter=adapter)
    input_df = pd.DataFrame({COL_TEXT: ["Alice works in Seattle"]})

    result = workflow.detect_frame(
        input_df,
        options=Detect(gliner_threshold=0.5).resolve(),
        context=detection_context(
            stub_detector_model_configs, stub_detection_model_selection, data_summary="Employee records"
        ),
        latent_goal=PrivacyGoal(
            protect="Protect direct and latent identifiers from disclosure.",
            preserve="General utility and semantic meaning of the original text.",
        ),
    )

    assert adapter.run_workflow.call_count == 2
    second_columns = adapter.run_workflow.call_args_list[1].kwargs["columns"]
    assert len(second_columns) == 1
    assert isinstance(second_columns[0], LLMStructuredColumnConfig)
    assert second_columns[0].name == COL_LATENT_ENTITIES
    assert COL_LATENT_ENTITIES in result.dataframe.columns
    assert COL_FINAL_ENTITIES in result.dataframe.columns
    assert len(result.failed_records) == 1


@pytest.mark.parametrize("with_ids", [True, False], ids=["record-ids", "no-record-ids"])
def test_run_with_latent_detection_accepts_a_result_without_positions(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
    with_ids: bool,
) -> None:
    """A subclass returning the older two-argument result reports no positions: unique record IDs resolve them, and
    without IDs the run still returns its rows, reporting no positions either."""

    class OlderResult(EntityDetectionWorkflow):
        def detect_and_validate_entities(self, dataframe: pd.DataFrame, **_: object) -> DetectionFrame:
            out = dataframe.iloc[::-1].reset_index(drop=True)
            out[COL_DETECTED_ENTITIES] = [{"entities": []} for _ in range(len(out))]
            return DetectionFrame(out, [])

    def latent(dataframe: pd.DataFrame, **_: object) -> WorkflowRunResult:
        return positional_run_result(
            dataframe.assign(**{COL_LATENT_ENTITIES: [{"latent_entities": []}] * len(dataframe)}), []
        )

    adapter = Mock()
    adapter.run_workflow.side_effect = latent
    input_df = pd.DataFrame({COL_TEXT: ["The sky is blue.", "Grass is green."]})
    if with_ids:
        input_df[RECORD_ID_COLUMN] = ["r1", "r2"]

    result = OlderResult(adapter=adapter).detect_frame(
        input_df,
        options=Detect(gliner_threshold=0.5).resolve(),
        context=detection_context(stub_detector_model_configs, stub_detection_model_selection),
        latent_goal=PrivacyGoal(protect="Protect direct identifiers here.", preserve="Keep the general meaning."),
    )

    assert list(result.dataframe[COL_TEXT]) == ["Grass is green.", "The sky is blue."]
    assert result.source_positions == ((1, 0) if with_ids else ())
    assert result.failed_records == []


def test_latent_prompt_includes_summary_and_goal() -> None:
    prompt = _get_latent_prompt(
        data_summary="Medical visit notes",
        privacy_goal=PrivacyGoal(
            protect="Protect direct and inferred identities from re-identification.",
            preserve="Clinical utility and semantic meaning of the original text.",
        ),
    )
    assert f"Data type summary:\n{jinja_literal('Medical visit notes')}" in prompt
    assert "The text will be rewritten according to this privacy goal:" in prompt
    assert "PROTECT: Protect direct and inferred identities from re-identification." in prompt
    assert "PRESERVE: Clinical utility and semantic meaning of the original text." in prompt
    assert "Every latent entity MUST include 1-2 short quotes from the text as evidence." in prompt
    assert COL_TAGGED_TEXT in prompt


def test_latent_prompt_excludes_configured_labels() -> None:
    prompt = _get_latent_prompt(
        data_summary=None,
        privacy_goal=None,
        excluded_entity_labels=["Health_Condition", "occupation"],
    )
    assert "Do NOT return latent entities with these labels: health_condition, occupation." in prompt


def test_filter_excluded_latent_entities_normalizes_configured_labels() -> None:
    raw = {
        "latent_entities": [
            {"label": "Health_Condition", "value": "diabetes"},
            {"label": "employer", "value": "Acme"},
        ]
    }
    result = _filter_excluded_latent_entities(raw, [" HEALTH_CONDITION "])
    assert result == {"latent_entities": [{"label": "employer", "value": "Acme"}]}


def test_filter_excluded_latent_entities_handles_json_string_payload() -> None:
    raw = json.dumps(
        {
            "latent_entities": [
                {"label": "Health_Condition", "value": "diabetes"},
                {"label": "employer", "value": "Acme"},
            ]
        }
    )
    result = _filter_excluded_latent_entities(raw, [" HEALTH_CONDITION "])
    assert result == {"latent_entities": [{"label": "employer", "value": "Acme"}]}


def test_identify_latent_entities_filters_excluded_labels(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
) -> None:
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame(
            {
                COL_TEXT: ["The patient works at Acme."],
                COL_LATENT_ENTITIES: [
                    {
                        "latent_entities": [
                            {"label": "Health_Condition", "value": "diabetes"},
                            {"label": "employer", "value": "Acme"},
                        ]
                    }
                ],
            }
        ),
        failed_records=[],
    )
    workflow = EntityDetectionWorkflow(adapter=adapter)

    result = workflow.identify_latent_entities(
        pd.DataFrame({COL_TEXT: ["The patient works at Acme."]}),
        options=Detect(gliner_threshold=0.5, excluded_entity_labels=["health_condition"]).resolve(),
        context=detection_context(stub_detector_model_configs, stub_detection_model_selection),
        latent_goal=PrivacyGoal(
            protect="Protect inferred sensitive attributes.",
            preserve="Preserve non-sensitive facts.",
        ),
    )

    assert result.dataframe[COL_LATENT_ENTITIES].iloc[0] == {
        "latent_entities": [{"label": "employer", "value": "Acme"}]
    }


def test_run_without_latent_detection_materializes_final_entities(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
) -> None:
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame(
            {
                COL_TEXT: ["Alice works in Seattle"],
                COL_DETECTED_ENTITIES: [{"entities": [{"value": "Alice", "label": "first_name"}]}],
            }
        ),
        failed_records=[],
    )
    workflow = EntityDetectionWorkflow(adapter=adapter)

    result = workflow.detect_frame(
        pd.DataFrame({COL_TEXT: ["Alice works in Seattle"]}),
        options=Detect(gliner_threshold=0.5).resolve(),
        context=detection_context(stub_detector_model_configs, stub_detection_model_selection),
    )

    assert adapter.run_workflow.call_count == 1
    assert COL_FINAL_ENTITIES in result.dataframe.columns
    final = result.dataframe[COL_FINAL_ENTITIES].iloc[0]
    assert isinstance(final, dict)
    assert len(final["entities"]) == 1
    assert final["entities"][0]["value"] == "Alice"
    assert final["entities"][0]["label"] == "first_name"


def test_run_with_latent_detection_merges_failures_in_order(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
) -> None:
    adapter = Mock()
    adapter.run_workflow.side_effect = [
        positional_run_result(
            dataframe=pd.DataFrame(
                {
                    COL_TEXT: ["Alice works in Seattle"],
                    COL_DETECTED_ENTITIES: [{"entities": [{"value": "Alice", "label": "first_name"}]}],
                }
            ),
            failed_records=[FailedRecord(record_id="d1", step="entity-detection", reason="detected failure")],
        ),
        positional_run_result(
            dataframe=pd.DataFrame(
                {
                    COL_TEXT: ["Alice works in Seattle"],
                    COL_DETECTED_ENTITIES: [{"entities": [{"value": "Alice", "label": "first_name"}]}],
                    COL_LATENT_ENTITIES: [[{"value": "Acme Corp", "label": "organization", "sensitivity": "medium"}]],
                }
            ),
            failed_records=[FailedRecord(record_id="l1", step="latent-entity-detection", reason="latent failure")],
        ),
    ]
    workflow = EntityDetectionWorkflow(adapter=adapter)
    result = workflow.detect_frame(
        pd.DataFrame({COL_TEXT: ["Alice works in Seattle"]}),
        options=Detect(gliner_threshold=0.5).resolve(),
        context=detection_context(stub_detector_model_configs, stub_detection_model_selection),
        latent_goal=PrivacyGoal(
            protect="Protect direct and latent identifiers from disclosure.",
            preserve="General utility and semantic meaning of the original text.",
        ),
    )
    assert [item.record_id for item in result.failed_records] == ["d1", "l1"]


@pytest.mark.parametrize("cancel_at", ["before-first-stage", "between-stages"])
def test_run_in_cancelled_frame_raises_and_skips_later_stages(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
    cancel_at: str,
) -> None:
    token = CancelToken()
    adapter = Mock()

    def detect(*args, **kwargs) -> WorkflowRunResult:
        token.cancel()
        return positional_run_result(
            dataframe=pd.DataFrame(
                {
                    COL_TEXT: ["Alice works in Seattle"],
                    COL_DETECTED_ENTITIES: [{"entities": [{"value": "Alice", "label": "first_name"}]}],
                }
            ),
            failed_records=[],
        )

    adapter.run_workflow.side_effect = detect
    if cancel_at == "before-first-stage":
        token.cancel()

    with pytest.raises(AnonymizerWorkflowError):
        run_in_frame(
            EntityDetectionWorkflow(adapter=adapter).detect_frame,
            pd.DataFrame({COL_TEXT: ["Alice works in Seattle"]}),
            options=Detect(gliner_threshold=0.5).resolve(),
            context=detection_context(stub_detector_model_configs, stub_detection_model_selection),
            latent_goal=PrivacyGoal(
                protect="Protect direct and latent identifiers from disclosure.",
                preserve="General utility and semantic meaning of the original text.",
            ),
            token=token,
        )

    # Before the first stage nothing runs; between stages only detection ran, not latent tagging.
    assert adapter.run_workflow.call_count == (0 if cancel_at == "before-first-stage" else 1)


def test_inject_detector_params_does_not_mutate_input_configs(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
) -> None:
    workflow = EntityDetectionWorkflow(adapter=Mock())

    assert stub_detector_model_configs[0].inference_parameters.extra_body is None

    updated = workflow._inject_detector_params(
        model_configs=stub_detector_model_configs,
        selected_models=stub_detection_model_selection,
        labels=["email", "phone_number"],
        gliner_detection_threshold=0.42,
    )

    assert stub_detector_model_configs[0].inference_parameters.extra_body is None
    assert updated[0].inference_parameters.extra_body is not None
    assert updated[0].inference_parameters.extra_body["labels"] == ["email", "phone_number"]
    assert updated[0].inference_parameters.extra_body["threshold"] == 0.42
    assert "chunk_length" not in updated[0].inference_parameters.extra_body
    assert "overlap" not in updated[0].inference_parameters.extra_body
    assert updated[0].inference_parameters.extra_body["flat_ner"] is False


def test_default_model_pool_defers_chunk_settings_to_local_server() -> None:
    parsed = parse_model_configs(None)
    updated = EntityDetectionWorkflow(adapter=Mock())._inject_detector_params(
        model_configs=parsed.model_configs,
        selected_models=parsed.selected_models.detection,
        labels=["first_name"],
        gliner_detection_threshold=0.3,
    )
    detector = next(config for config in updated if config.alias == parsed.selected_models.detection.entity_detector)
    assert detector.inference_parameters.extra_body is not None
    assert "chunk_length" not in detector.inference_parameters.extra_body
    assert "overlap" not in detector.inference_parameters.extra_body


def test_inject_detector_params_preserves_chunk_settings_but_injects_labels_and_threshold(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
) -> None:
    configured = {"chunk_length": 128, "overlap": 32, "labels": ["old"], "threshold": 0.9}
    stub_detector_model_configs[0].inference_parameters.extra_body = configured.copy()
    updated = EntityDetectionWorkflow(adapter=Mock())._inject_detector_params(
        model_configs=stub_detector_model_configs,
        selected_models=stub_detection_model_selection,
        labels=["first_name"],
        gliner_detection_threshold=0.3,
    )
    assert stub_detector_model_configs[0].inference_parameters.extra_body == configured
    assert updated[0].inference_parameters.extra_body == {
        "chunk_length": 128,
        "overlap": 32,
        "labels": ["first_name"],
        "threshold": 0.3,
        "flat_ner": False,
    }


def test_inject_detector_params_no_matching_alias_leaves_configs_unchanged(
    stub_detector_model_configs: list[ModelConfig],
) -> None:
    workflow = EntityDetectionWorkflow(adapter=Mock())
    defaults = load_default_model_selection().detection
    selected_models = defaults.model_copy(update={"entity_detector": "missing-detector"})
    updated = workflow._inject_detector_params(
        model_configs=stub_detector_model_configs,
        selected_models=selected_models,
        labels=["email"],
        gliner_detection_threshold=0.42,
    )
    assert all(config.inference_parameters.extra_body is None for config in updated)


def test_resolve_model_alias_reads_from_selection_model() -> None:
    defaults = load_default_model_selection().detection
    selection = defaults.model_copy(update={"entity_detector": "custom-model"})
    assert resolve_model_alias("entity_detector", selection) == "custom-model"
    assert resolve_model_aliases("entity_validator", selection) == defaults.entity_validator


def test_resolve_model_alias_raises_for_list_valued_role() -> None:
    selection = load_default_model_selection().detection
    with pytest.raises(TypeError, match="list-valued"):
        resolve_model_alias("entity_validator", selection)


def test_resolve_model_aliases_wraps_scalar_roles() -> None:
    selection = load_default_model_selection().detection
    assert resolve_model_aliases("entity_detector", selection) == [selection.entity_detector]


def test_latent_prompt_uses_not_provided_defaults() -> None:
    prompt = _get_latent_prompt(data_summary=None, privacy_goal=None)
    assert "Data type summary:\nNot provided" in prompt
    assert "The text will be rewritten according to this privacy goal: Not provided" in prompt


def test_format_label_examples_includes_known_labels() -> None:
    result = _format_label_examples(["first_name", "city", "ssn", "race_ethnicity"])
    assert "- first_name: Michael, Isabella, Carlos, Wei" in result
    assert "- city: Houston, San Diego, Doha, Lahore" in result
    assert "- ssn: 007-52-4910, 252-96-0016, 523-25-1554, 228-94-9430" in result
    assert "- race_ethnicity: white, African-American, Korean, Hispanic" in result


def test_format_label_examples_handles_non_default_labels_without_examples() -> None:
    result = _format_label_examples(["first_name", "non_default_label"])
    assert "- first_name: Michael, Isabella, Carlos, Wei" in result
    assert "- non_default_label" in result
    assert "- non_default_label:" not in result


def test_validation_prompt_includes_label_examples() -> None:
    prompt = _get_validation_prompt(data_summary=None, labels=["email", "city", "sexuality", "age", "first_name"])
    assert "Here are all the valid entity classes with examples" in prompt
    assert "- email: derez_lester94@icloud.com" in prompt
    assert "- city: Houston, San Diego, Doha, Lahore" in prompt
    assert "Copy ids exactly as given; never modify entries" in prompt
    assert "You MUST fill in a decision for EVERY entry in the template" in prompt
    assert "Return ONLY the entries from the template" in prompt
    assert 'The word "straight" rarely has the label "sexuality"' in prompt
    assert "PARTIAL-TOKEN RULE (HARD DROP):" in prompt
    assert '"((SENSITIVE:political_view|dem))eanor" → drop, because "dem" is inside "demeanor"' in prompt
    assert 'The entity label "occupation" refers only to a specific paid job title or profession' in prompt
    assert "AGE RULE:" in prompt
    assert "indicate duration, not age" in prompt
    assert "tagged as a first_name but is not followed by a last_name, drop it" not in prompt


@pytest.mark.parametrize("notation", list(TagNotation))
@pytest.mark.parametrize("strict_labels", [False, True])
def test_name_guidance_prompts_render_without_lone_initial_drop_rule(
    notation: TagNotation, strict_labels: bool
) -> None:
    """Both prompts render in every tag notation and label mode; the lone-initial drop rule stays removed."""
    labels = ["first_name", "last_name"]
    context = {COL_TAG_NOTATION: notation.value}
    validation = Environment().from_string(_get_validation_prompt(data_summary=None, labels=labels)).render(**context)
    Environment().from_string(
        _get_augment_prompt(data_summary=None, labels=labels, strict_labels=strict_labels)
    ).render(**context)

    assert "is not followed by a last_name, drop it" not in validation


def test_contextual_personal_name_guidance_preserves_default_label_scope() -> None:
    labels = Detect().resolve().ordered_labels

    assert {"first_name", "last_name"} <= set(labels)
    assert {"middle_name", "full_name", "name_initial"}.isdisjoint(labels)


@pytest.mark.parametrize("data_summary", [None, "", "Medical records. Public hospital names are not sensitive."])
@pytest.mark.parametrize("strict_labels", [False, True])
def test_detection_prompt_builders_substitute_placeholders_and_summary(
    data_summary: str | None, strict_labels: bool
) -> None:
    labels = ["first_name", "organization"]
    validation = _get_validation_prompt(data_summary=data_summary, labels=labels)
    augment = _get_augment_prompt(data_summary=data_summary, labels=labels, strict_labels=strict_labels)

    for prompt in (validation, augment):
        assert re.search(r"<<[A-Z_]+>>", prompt) is None
        if data_summary:
            assert prompt.count(data_summary) == 1

    if not data_summary:
        assert "data summary" not in validation.lower()
        assert "data summary" not in augment.lower()
        assert "Focus on:" in augment


@pytest.mark.parametrize("notation", list(TagNotation))
def test_validation_prompt_example_matches_conflict_skeleton_and_excerpt_offsets(notation: TagNotation) -> None:
    prompt = _get_validation_prompt(data_summary=None, labels=["first_name", "age", "country", "city", "state"])
    rendered = (
        Environment(undefined=StrictUndefined)
        .from_string(prompt)
        .render(
            {
                COL_TAG_NOTATION: notation.value,
                VALIDATION_EXCERPT_VAR: "",
                COL_VALIDATION_SKELETON: "",
            }
        )
    )
    example = rendered.split("Example:")[-1].split("---")[0]
    entries = json.loads(example.split("Template: ")[1].split("\nOutput:")[0])["decisions"]
    output = json.loads(example.split("Output: ")[1].strip())["decisions"]
    source = "My name is Amy, 35 in San Diego, California."

    for entry in entries:
        assert source[entry["start_position"] : entry["end_position"]] == entry["value"]
        if entry["id"] in {"ex4", "ex5"}:
            assert entry["conflict_group_id"] == "g1"
        else:
            assert entry["conflict_group_id"] is None
        assert entry["decision"] is None
    assert [entry["id"] for entry in entries] == [entry["id"] for entry in output]
    alternatives = [entry for entry in entries if entry["conflict_group_id"] == "g1"]
    assert [(entry["value"], entry["label"]) for entry in alternatives] == [
        ("San Diego", "country"),
        ("Diego", "first_name"),
    ]
    assert notation.tag("San Diego", "NAGROUP_g1") in example
    assert output[3]["decision"] == "reclass"
    assert output[3]["proposed_label"] == "city"
    assert output[4]["decision"] == "drop"


@pytest.mark.parametrize("notation", list(TagNotation))
def test_validation_prompt_example_ids_can_never_be_request_aliases(notation: TagNotation) -> None:
    """A response copying the worked example cannot name a real candidate: every example id is outside any request."""
    prompt = _get_validation_prompt(data_summary=None, labels=["first_name", "age", "country", "city", "state"])
    rendered = (
        Environment(undefined=StrictUndefined)
        .from_string(prompt)
        .render({COL_TAG_NOTATION: notation.value, VALIDATION_EXCERPT_VAR: "", COL_VALIDATION_SKELETON: ""})
    )
    example = rendered.split("Example:")[-1].split("---")[0]
    entries = json.loads(example.split("Template: ")[1].split("\nOutput:")[0])["decisions"]
    output = json.loads(example.split("Output: ")[1].strip())["decisions"]
    alias_pattern = re.compile(ValidationInventoryEntry.model_fields["alias"].metadata[0].pattern)

    example_ids = {entry["id"] for entry in entries} | {item["id"] for item in output}
    assert example_ids == {f"ex{index}" for index in range(1, 7)}
    assert not any(alias_pattern.fullmatch(example_id) for example_id in example_ids)


def test_validation_prompt_keeps_contextual_partial_dates() -> None:
    prompt = _get_validation_prompt(data_summary=None, labels=["date"])

    assert "DATE RULE:" in prompt
    assert "a day, month, and year are NOT all required" in prompt
    assert '"The appointment is in March"' in prompt
    assert '"She joined in 2024"' in prompt
    assert '"We met in March 2024"' in prompt
    assert '"The appointment is on the 15th"' in prompt
    assert "Standalone numbers without date context are not dates" in prompt
    assert '"March forward"' in prompt
    assert '"2024 items"' in prompt
    assert 'Vague time references (e.g., "today", "now", "soon")' in prompt
    assert "Generic time references that are not specific dates" not in prompt
    assert set(ENTITY_LABEL_EXAMPLES["date"]) >= {"March", "2024", "March 2024", "the 15th"}
    assert f"- date: {', '.join(ENTITY_LABEL_EXAMPLES['date'])}" in prompt


@pytest.mark.parametrize("strict_labels", [False, True])
def test_augment_prompt_uses_same_partial_date_policy(strict_labels: bool) -> None:
    prompt = _get_augment_prompt(data_summary=None, labels=["date"], strict_labels=strict_labels)

    assert "date includes complete and partial calendar dates" in prompt
    assert "a day, month, and year are NOT all required" in prompt
    for example in ("in March", "in 2024", "in March 2024", "on the 15th"):
        assert f'"{example}"' in prompt
    assert "Standalone numbers without date context" in prompt
    assert '"March forward"' in prompt
    assert '"2024 items"' in prompt
    assert 'vague time words such as "today", "now", and "soon" are not dates' in prompt


def test_validation_prompt_adds_configured_examples_to_full_label_config() -> None:
    options = Detect(
        entity_labels=[*DEFAULT_ENTITY_LABELS, "vendor_api_key"],
        entity_label_examples={
            "api_key": ["sk-ant-api03-abc123"],
            "vendor_api_key": ["acme_live_abc123"],
        },
    ).resolve()

    prompt = _get_validation_prompt(
        data_summary=None,
        labels=list(options.ordered_labels),
        examples_by_label=options.validator_examples,
        configured_examples=options.augmenter_examples,
    )

    assert "sk-abc123def456" in prompt
    assert "sk-ant-api03-abc123" in prompt
    assert "- vendor_api_key: acme_live_abc123" in prompt


def test_augment_prompt_permissive_when_using_defaults() -> None:
    """In practice strict_labels=False only fires with DEFAULT_ENTITY_LABELS (entity_labels=None).
    We pass a small list here to verify the permissive prompt text in isolation."""
    prompt = _get_augment_prompt(data_summary=None, labels=["phone_number", "age"], strict_labels=False)
    assert "Strongly prefer labels from this list when they fit" in prompt
    assert "phone_number, age" in prompt
    assert "If no known label fits, create a concise snake_case label" in prompt
    assert "employment_status" in prompt
    assert 'Return "context_before" and "context_after" as exact, immediately adjacent' in prompt
    assert '"reason"' not in prompt
    assert "Return each distinct value and label pair once" in prompt
    assert "Never copy those tags" not in prompt


def test_augment_prompt_strict_when_explicit_labels_provided() -> None:
    prompt = _get_augment_prompt(data_summary=None, labels=["hostname", "ipv4"], strict_labels=True)
    assert "Use ONLY labels from this list" in prompt
    assert "hostname, ipv4" in prompt
    assert "Do not create new labels" in prompt
    assert "Strongly prefer" not in prompt
    assert "create a concise snake_case label" not in prompt
    assert "employment_status" not in prompt
    assert "first_name" not in prompt.split("Output:")[1]
    assert "nothing is returned" in prompt


@pytest.mark.parametrize("strict_labels", [False, True])
@pytest.mark.parametrize("summary", [None, "Protect customer identities; preserve generic resource names."])
def test_plain_augment_prompt_preserves_current_sensitivity_policy(strict_labels: bool, summary: str | None) -> None:
    prompt = _get_augment_prompt(data_summary=summary, labels=["first_name"], strict_labels=strict_labels)
    source = "Literal <city>source</city> remains source text."
    rendered = Environment(undefined=StrictUndefined).from_string(prompt).render({COL_TEXT: source})

    assert "Task: Find sensitive entities in text." in rendered
    assert "Use surrounding text and field names to determine what a value actually represents." in rendered
    assert "context supports both its entity label and its sensitivity" in rendered
    assert f"Input text: {source}" in rendered
    assert "ignore already tagged entities" not in rendered
    assert "Already-detected entities" not in rendered
    assert "<<SENSITIVITY_GUIDANCE>>" not in rendered
    if summary:
        assert summary in rendered
        assert "Follow its explicit sensitivity rules when they conflict" in rendered
        assert (
            "Do not infer that a value is non-sensitive merely because the data summary does not mention it."
            in rendered
        )
        assert "Do not add a value merely because it matches an allowed label" in rendered
    else:
        assert "Focus on:" in rendered


@pytest.mark.parametrize("notation", list(TagNotation))
@pytest.mark.parametrize("strict_labels", [False, True])
def test_plain_augment_prompt_examples_ground_exact_source(notation: TagNotation, strict_labels: bool) -> None:
    prompt = _get_augment_prompt(
        data_summary=None, labels=["first_name", "last_name", "city"], strict_labels=strict_labels
    )
    rendered = (
        Environment(undefined=StrictUndefined)
        .from_string(prompt)
        .render(
            {
                COL_TAG_NOTATION: notation.value,
                COL_INITIAL_TAGGED_TEXT: "",
                COL_SEED_ENTITIES_JSON: "[]",
                COL_TEXT: "Literal <city>source</city> stays unchanged.",
            }
        )
    )
    output_line = next(line for line in rendered.splitlines() if line.startswith("Output: "))
    output = AugmenterResponse.model_validate_json(output_line.removeprefix("Output: "))
    source = "Jane Doe lives in Santa Clara. She works full-time."
    result = _ground_augmentation_items(
        canonical_text=source,
        source_view=SourceView(
            source_text_ref=SourceTextRef(record_id="prompt-example", field_id=COL_TEXT),
            start_position=0,
            end_position=len(source),
        ),
        output=output,
    )

    assert "NAGROUP" not in rendered
    assert "Already-detected entities" not in rendered
    assert "already-tagged" not in rendered
    assert "engine-inserted" not in rendered
    assert "Input text: Literal <city>source</city> stays unchanged." in rendered
    assert all(
        list(item) == ["value", "context_before", "context_after", "label"]
        for item in json.loads(output_line.removeprefix("Output: "))["entities"]
    )
    expected_values = ["Jane", "Doe", "Santa Clara"] if strict_labels else ["Jane", "Doe", "Santa Clara", "full-time"]
    assert [item.value for item in result.grounded_entities.entities] == expected_values
    assert all(item.context_verified for item in result.grounded_entities.entities)
    assert [(source[item.span.slice], item.span.start, item.span.end) for item in result.occurrences] == [
        (value, source.index(value), source.index(value) + len(value)) for value in expected_values
    ]


def test_augment_prompt_receives_only_configured_examples() -> None:
    prompt = _get_augment_prompt(
        data_summary=None,
        labels=["email", "vendor_api_key"],
        strict_labels=False,
        configured_examples={"vendor_api_key": ["acme_live_abc123"]},
    )

    assert "User-configured positive examples" in prompt
    assert "vendor_api_key: acme_live_abc123" in prompt
    assert "derez_lester94@icloud.com" not in prompt


def test_configured_examples_are_encoded_as_validator_and_augmenter_prompt_data() -> None:
    configured_value = '{{ dangerous }}\n{% include "secret" %}'
    configured_label = "custom_{{ label_template }}"
    configured_examples = {configured_label: [configured_value]}
    augmenter_prompt = _get_augment_prompt(
        data_summary=None,
        labels=[configured_label],
        strict_labels=False,
        configured_examples=configured_examples,
    )
    validator_prompt = _get_validation_prompt(
        data_summary=None,
        labels=[configured_label],
        examples_by_label=configured_examples,
        configured_examples=configured_examples,
    )

    for prompt in (validator_prompt, augmenter_prompt):
        assert "{{ dangerous }}" not in prompt
        assert "{{ label_template }}" not in prompt
        assert '{% include "secret" %}' not in prompt
        assert r"\u007b\u007b dangerous \u007d\u007d" in prompt
        assert r"\n" in prompt


def test_no_configured_examples_preserves_existing_prompt_text() -> None:
    original_validation = _get_validation_prompt(data_summary=None, labels=["email", "city"])
    resolved_validation = _get_validation_prompt(
        data_summary=None,
        labels=["email", "city"],
        examples_by_label={label: list(ENTITY_LABEL_EXAMPLES[label]) for label in ["email", "city"]},
        configured_examples={},
    )
    original_augmenter = _get_augment_prompt(
        data_summary=None,
        labels=["email", "city"],
        strict_labels=False,
    )
    resolved_augmenter = _get_augment_prompt(
        data_summary=None,
        labels=["email", "city"],
        strict_labels=False,
        configured_examples={},
    )

    assert resolved_validation == original_validation
    assert resolved_augmenter == original_augmenter


def test_augmenter_prompt_growth_uses_configured_examples_not_full_defaults() -> None:
    base = _get_augment_prompt(
        data_summary=None,
        labels=DEFAULT_ENTITY_LABELS,
        strict_labels=False,
    )
    configured = _get_augment_prompt(
        data_summary=None,
        labels=DEFAULT_ENTITY_LABELS,
        strict_labels=False,
        configured_examples={"api_key": ["sk-ant-api03-abc123"]},
    )

    configured_growth = len(configured) - len(base)
    full_default_example_size = len(_format_label_examples(DEFAULT_ENTITY_LABELS))
    assert 0 < configured_growth < full_default_example_size


@pytest.mark.parametrize(
    "labels,strict",
    [
        (["hostname", "ipv4"], True),
        (["ssn"], True),
        (["phone_number", "age"], False),
    ],
)
def test_augment_prompt_always_includes_disguised_identifier_hints(labels: list[str], strict: bool) -> None:
    """Disguised-identifier hints and examples are included for all label sets."""
    prompt = _get_augment_prompt(data_summary=None, labels=labels, strict_labels=strict)
    assert "digit words" in prompt
    assert "letter by letter" in prompt
    assert "nine o two" in prompt
    assert "J-O-H-N" in prompt


def test_explicit_entity_labels_filter_out_of_scope_augmented_entities(
    _detection_with_novel_augmented_label: tuple[
        EntityDetectionWorkflow, pd.DataFrame, list[ModelConfig], DetectionModelSelection
    ],
) -> None:
    """Augmented entities with labels outside entity_labels must be stripped from final_entities."""
    workflow, input_df, model_configs, selected_models = _detection_with_novel_augmented_label
    result = workflow.detect_frame(
        input_df,
        options=Detect(gliner_threshold=0.5, entity_labels=["hostname", "ipv4"]).resolve(),
        context=detection_context(model_configs, selected_models),
    )

    final = EntitiesSchema.from_raw(result.dataframe[COL_FINAL_ENTITIES].iloc[0])
    final_labels = {e.label for e in final.entities}
    assert final_labels == {"hostname", "ipv4"}
    assert "server_name" not in final_labels

    ebv = result.dataframe[COL_ENTITIES_BY_VALUE].iloc[0]
    ebv_values = {e["value"] for e in ebv["entities_by_value"]}
    assert "srv01" not in ebv_values

    detected = EntitiesSchema.from_raw(result.dataframe[COL_DETECTED_ENTITIES].iloc[0])
    assert "server_name" in {e.label for e in detected.entities}


def test_default_entity_labels_preserves_novel_augmented_entities(
    _detection_with_novel_augmented_label: tuple[
        EntityDetectionWorkflow, pd.DataFrame, list[ModelConfig], DetectionModelSelection
    ],
) -> None:
    """When entity_labels=None, augmented entities with novel labels must be preserved."""
    workflow, input_df, model_configs, selected_models = _detection_with_novel_augmented_label
    result = workflow.detect_frame(
        input_df,
        options=Detect(gliner_threshold=0.5).resolve(),
        context=detection_context(model_configs, selected_models),
    )

    final = EntitiesSchema.from_raw(result.dataframe[COL_FINAL_ENTITIES].iloc[0])
    final_labels = {e.label for e in final.entities}
    assert "server_name" in final_labels
    assert "hostname" in final_labels
    assert "ipv4" in final_labels


def test_defaults_plus_non_default_examples_use_strict_augmentation(
    _detection_with_novel_augmented_label: tuple[
        EntityDetectionWorkflow, pd.DataFrame, list[ModelConfig], DetectionModelSelection
    ],
) -> None:
    workflow, input_df, model_configs, selected_models = _detection_with_novel_augmented_label
    result = workflow.detect_frame(
        input_df,
        options=Detect(
            gliner_threshold=0.5,
            entity_labels=[*DEFAULT_ENTITY_LABELS, "vendor_api_key"],
            entity_label_examples={"vendor_api_key": ["acme_live_abc123"]},
        ).resolve(),
        context=detection_context(model_configs, selected_models),
    )

    final = EntitiesSchema.from_raw(result.dataframe[COL_FINAL_ENTITIES].iloc[0])
    assert "server_name" not in {entity.label for entity in final.entities}

    adapter = cast(Mock, workflow._adapter)
    call = adapter.run_workflow.call_args
    detector_config = next(config for config in call.kwargs["model_configs"] if config.alias == "gliner-pii-detector")
    assert "vendor_api_key" in detector_config.inference_parameters.extra_body["labels"]
    augmenter = next(column for column in call.kwargs["columns"] if column.name == COL_AUGMENTED_ENTITIES)
    assert "Use ONLY labels from this list" in augmenter.prompt_template
    assert "vendor_api_key: acme_live_abc123" in augmenter.prompt_template
    assert "acme_live_abc123" not in repr(augmenter)


@pytest.mark.parametrize(("entity_labels", "strict"), [(None, False), (["first_name", "city"], True)])
def test_run_marks_labels_strict_only_when_entity_labels_are_given(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
    entity_labels: list[str] | None,
    strict: bool,
) -> None:
    """Detection receives the resolved scope already marked, before any stage builds its own columns."""
    frame = pd.DataFrame({COL_TEXT: ["Alice"]})
    received: list[bool] = []

    def detect(dataframe: pd.DataFrame, **kwargs: object) -> DetectionFrame:
        received.append(cast(DetectionOptions, kwargs["options"]).strict_labels)
        return DetectionFrame(dataframe=dataframe, failed_records=[], source_positions=(0,))

    workflow = EntityDetectionWorkflow(adapter=Mock())
    with patch.object(workflow, "detect_and_validate_entities", side_effect=detect):
        workflow.detect_frame(
            frame,
            options=Detect(gliner_threshold=0.5, entity_labels=entity_labels).resolve(),
            context=detection_context(stub_detector_model_configs, stub_detection_model_selection),
        )

    assert received == [strict]


# ── excluded_entity_labels ────────────────────────────────────────────────────


def test_materialize_final_entities_normalizes_configured_labels() -> None:
    raw = {
        "entities": [
            {"value": "Alice", "label": "First_Name", "start_position": 0, "end_position": 5},
            {"value": "alice@example.com", "label": "Email", "start_position": 7, "end_position": 24},
            {"value": "Houston", "label": "City", "start_position": 28, "end_position": 35},
        ]
    }

    result = _materialize_final_entities(
        raw,
        allowed_labels={" first_name ", " email "},
        excluded_entity_labels={" EMAIL "},
    )

    final = EntitiesSchema.from_raw(result)
    assert [entity.label for entity in final.entities] == ["First_Name"]


def test_excluded_labels_are_removed_from_final_entities(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
) -> None:
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame(
            {
                COL_TEXT: ["Alice works at Acme, her email is alice@example.com"],
                COL_DETECTED_ENTITIES: [
                    {
                        "entities": [
                            {"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5},
                            {"value": "alice@example.com", "label": "email", "start_position": 33, "end_position": 50},
                        ]
                    }
                ],
            }
        ),
        failed_records=[],
    )
    workflow = EntityDetectionWorkflow(adapter=adapter)

    result = workflow.detect_frame(
        pd.DataFrame({COL_TEXT: ["Alice works at Acme, her email is alice@example.com"]}),
        options=Detect(gliner_threshold=0.5, excluded_entity_labels=["email"]).resolve(),
        context=detection_context(stub_detector_model_configs, stub_detection_model_selection),
    )

    final = EntitiesSchema.from_raw(result.dataframe[COL_FINAL_ENTITIES].iloc[0])
    final_labels = {e.label for e in final.entities}
    assert "email" not in final_labels
    assert "first_name" in final_labels


def test_excluded_labels_do_not_affect_col_detected_entities(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
) -> None:
    """COL_DETECTED_ENTITIES is the raw pre-filter output and must be untouched."""
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame(
            {
                COL_TEXT: ["Alice, alice@example.com"],
                COL_DETECTED_ENTITIES: [
                    {
                        "entities": [
                            {"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5},
                            {"value": "alice@example.com", "label": "email", "start_position": 7, "end_position": 24},
                        ]
                    }
                ],
            }
        ),
        failed_records=[],
    )
    workflow = EntityDetectionWorkflow(adapter=adapter)

    result = workflow.detect_frame(
        pd.DataFrame({COL_TEXT: ["Alice, alice@example.com"]}),
        options=Detect(gliner_threshold=0.5, excluded_entity_labels=["email"]).resolve(),
        context=detection_context(stub_detector_model_configs, stub_detection_model_selection),
    )

    detected = EntitiesSchema.from_raw(result.dataframe[COL_DETECTED_ENTITIES].iloc[0])
    assert "email" in {e.label for e in detected.entities}


def test_exclusions_combined_with_allowlist_preserve_other_allowed_labels(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
) -> None:
    """entity_labels restricts to an allowlist; exclusions further remove from that set."""
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame(
            {
                COL_TEXT: ["Alice in Houston, alice@example.com"],
                COL_DETECTED_ENTITIES: [
                    {
                        "entities": [
                            {"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5},
                            {"value": "Houston", "label": "city", "start_position": 9, "end_position": 16},
                            {"value": "alice@example.com", "label": "email", "start_position": 18, "end_position": 35},
                        ]
                    }
                ],
            }
        ),
        failed_records=[],
    )
    workflow = EntityDetectionWorkflow(adapter=adapter)

    result = workflow.detect_frame(
        pd.DataFrame({COL_TEXT: ["Alice in Houston, alice@example.com"]}),
        options=Detect(
            gliner_threshold=0.5, entity_labels=["first_name", "city", "email"], excluded_entity_labels=["email"]
        ).resolve(),
        context=detection_context(stub_detector_model_configs, stub_detection_model_selection),
    )

    final = EntitiesSchema.from_raw(result.dataframe[COL_FINAL_ENTITIES].iloc[0])
    final_labels = {e.label for e in final.entities}
    assert final_labels == {"first_name", "city"}


def test_excluded_labels_are_removed_from_gliner_labels(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
) -> None:
    """Denied labels must be absent from the label list injected into GLiNER."""
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame({COL_TEXT: ["Alice"]}), failed_records=[]
    )
    workflow = EntityDetectionWorkflow(adapter=adapter)

    workflow.detect_frame(
        pd.DataFrame({COL_TEXT: ["Alice"]}),
        options=Detect(
            gliner_threshold=0.5, entity_labels=["first_name", "email", "city"], excluded_entity_labels=["email"]
        ).resolve(),
        context=detection_context(stub_detector_model_configs, stub_detection_model_selection),
    )

    injected_configs = adapter.run_workflow.call_args.kwargs["model_configs"]
    gliner_labels = injected_configs[0].inference_parameters.extra_body["labels"]
    assert "email" not in gliner_labels
    assert "first_name" in gliner_labels
    assert "city" in gliner_labels


# ---------------------------------------------------------------------------
# Workflow column wiring
# ---------------------------------------------------------------------------


def _find_column(columns: list, name: str):
    for col in columns:
        if getattr(col, "name", None) == name:
            return col
    raise AssertionError(f"Column {name!r} not found in workflow columns: {[getattr(c, 'name', c) for c in columns]}")


def test_detection_workflow_plugins_are_discoverable() -> None:
    PluginRegistry.reset()
    try:
        names = {
            plugin.name
            for plugin in PluginRegistry().get_plugins(PluginType.COLUMN_GENERATOR)
            if plugin.name.startswith("anonymizer-")
        }
        assert {
            "anonymizer-detection-transform",
            "anonymizer-chunked-validation",
            "anonymizer-caller-validation",
            "anonymizer-augmentation",
        } <= names
    finally:
        PluginRegistry.reset()


def test_detection_workflow_uses_plugin_transform_columns(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
) -> None:
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame(
            {
                COL_TEXT: ["Alice"],
                COL_DETECTED_ENTITIES: [{"entities": [{"value": "Alice", "label": "first_name"}]}],
            }
        ),
        failed_records=[],
    )
    workflow = EntityDetectionWorkflow(adapter=adapter)
    workflow.detect_frame(
        pd.DataFrame({COL_TEXT: ["Alice"]}),
        options=Detect(gliner_threshold=0.5, excluded_entity_labels=["email"]).resolve(),
        context=detection_context(stub_detector_model_configs, stub_detection_model_selection),
    )
    columns = adapter.run_workflow.call_args.kwargs["columns"]
    expected_operations = {
        COL_DETECTOR_SOURCE: DetectionTransformOperation.PREPARE_DETECTOR_SOURCE,
        COL_SEED_ENTITIES: DetectionTransformOperation.PARSE_DETECTED_ENTITIES,
        COL_SEED_VALIDATION_CANDIDATES: DetectionTransformOperation.PREPARE_VALIDATION_INPUTS,
        COL_ADMISSION_RESULTS: DetectionTransformOperation.ADMIT_VALIDATION_DECISIONS,
        COL_SEED_ENTITIES_JSON: DetectionTransformOperation.APPLY_VALIDATION_TO_SEED_ENTITIES,
        COL_MERGED_ENTITIES: DetectionTransformOperation.MERGE_AND_BUILD_CANDIDATES,
        COL_DETECTED_ENTITIES: DetectionTransformOperation.FINALIZE_ENTITIES,
    }
    for name, operation in expected_operations.items():
        column = _find_column(columns, name)
        assert isinstance(column, DetectionTransformConfig)
        assert DetectionTransformOperation(column.operation) == operation
    parse_column = _find_column(columns, COL_SEED_ENTITIES)
    source_column = _find_column(columns, COL_DETECTOR_SOURCE)
    assert source_column.required_columns == [COL_TEXT]
    assert source_column.drop is True
    detector_column = _find_column(columns, COL_RAW_DETECTED)
    assert detector_column.required_columns == [COL_TEXT]
    assert isinstance(parse_column, DetectionTransformConfig)
    assert parse_column.detection_result_id == "r1"
    assert parse_column.source_instance == stub_detection_model_selection.entity_detector
    assert RECORD_ID_COLUMN in parse_column.required_columns
    assert COL_SEED_DETECTION_RESULT in parse_column.side_effect_columns
    assert COL_ADMISSION_RESULTS not in _find_column(columns, COL_ADMISSION_RESULTS).side_effect_columns
    assert _find_column(columns, COL_ADMISSION_RESULTS).excluded_entity_labels == ["email"]
    assert _find_column(columns, COL_ADMISSION_RESULTS).allowed_entity_labels is None
    assert COL_ADMISSION_RESULTS not in _find_column(columns, COL_DETECTED_ENTITIES).required_columns
    assert _find_column(columns, COL_MERGED_ENTITIES).excluded_entity_labels == []
    assert all(getattr(column, "column_type", None) != "custom" for column in columns)


def test_detection_workflow_columns_are_json_serializable(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
) -> None:
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame(
            {
                COL_TEXT: ["Alice"],
                COL_DETECTED_ENTITIES: [{"entities": [{"value": "Alice", "label": "first_name"}]}],
            }
        ),
        failed_records=[],
    )
    workflow = EntityDetectionWorkflow(adapter=adapter)
    workflow.detect_frame(
        pd.DataFrame({COL_TEXT: ["Alice"]}),
        options=Detect(gliner_threshold=0.5).resolve(),
        context=detection_context(stub_detector_model_configs, stub_detection_model_selection),
    )
    payload = json.dumps(
        [column.model_dump(mode="json") for column in adapter.run_workflow.call_args.kwargs["columns"]]
    )
    assert "generator_function" not in payload
    assert "generator_params" not in payload


def test_validation_column_is_chunked_validation_plugin(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
) -> None:
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame(
            {
                COL_TEXT: ["Alice"],
                COL_DETECTED_ENTITIES: [{"entities": [{"value": "Alice", "label": "first_name"}]}],
            }
        ),
        failed_records=[],
    )
    workflow = EntityDetectionWorkflow(adapter=adapter)
    workflow.detect_frame(
        pd.DataFrame({COL_TEXT: ["Alice"]}),
        options=Detect(gliner_threshold=0.5).resolve(),
        context=detection_context(stub_detector_model_configs, stub_detection_model_selection),
    )
    columns = adapter.run_workflow.call_args.kwargs["columns"]
    validation_col = _find_column(columns, COL_VALIDATION_DECISIONS)
    assert isinstance(validation_col, ChunkedValidationConfig)
    assert not isinstance(validation_col, LLMStructuredColumnConfig)
    assert validation_col.drop is True
    assert validation_col.pool == stub_detection_model_selection.entity_validator
    assert validation_col.max_entities_per_call > 0
    assert validation_col.excerpt_window_chars > 0
    assert validation_col.get_model_aliases() == list(stub_detection_model_selection.entity_validator)
    assert set(validation_col.required_columns) == {
        COL_TEXT,
        COL_SEED_DETECTION_RESULT,
        COL_AUGMENTATION_DETECTION_RESULT,
        COL_TAG_NOTATION,
        COL_REGEX_DETECTION_RESULTS,
    }


def test_validator_pool_kwargs_thread_through_to_plugin_config(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
) -> None:
    """Explicit ``Detect.validator`` settings propagate from ``run()`` to ``ChunkedValidationConfig``."""
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame(
            {
                COL_TEXT: ["Alice"],
                COL_DETECTED_ENTITIES: [{"entities": [{"value": "Alice", "label": "first_name"}]}],
            }
        ),
        failed_records=[],
    )
    workflow = EntityDetectionWorkflow(adapter=adapter)
    workflow.detect_frame(
        pd.DataFrame({COL_TEXT: ["Alice"]}),
        options=Detect(
            gliner_threshold=0.5, validator=LLMValidator(max_entities_per_call=17, excerpt_window_chars=42)
        ).resolve(),
        context=detection_context(stub_detector_model_configs, stub_detection_model_selection),
    )
    columns = adapter.run_workflow.call_args.kwargs["columns"]
    config = _find_column(columns, COL_VALIDATION_DECISIONS)
    assert config.max_entities_per_call == 17
    assert config.excerpt_window_chars == 42


def test_build_detection_config_uses_default_validation_single_chunk_full_text(
    tmp_path,
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
) -> None:
    adapter = Mock()
    workflow = EntityDetectionWorkflow(adapter=adapter)
    workflow.build_detection_config(
        pd.DataFrame({COL_TEXT: ["Alice"]}),
        seed_path=tmp_path / "seed.parquet",
        options=Detect(gliner_threshold=0.5).resolve(),
        context=detection_context(stub_detector_model_configs, stub_detection_model_selection),
    )
    columns = adapter.build_config.call_args.kwargs["columns"]
    config = _find_column(columns, COL_VALIDATION_DECISIONS)
    assert config.single_chunk_full_text is True


def test_pool_size_greater_than_one_emits_warning(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Operators with multiple validator aliases must be alerted that
    ``max_parallel_requests`` is enforced per alias (pool multiplies in-flight)."""
    selection = stub_detection_model_selection.model_copy(
        update={"entity_validator": [*stub_detection_model_selection.entity_validator, "extra-validator"]}
    )
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame(
            {
                COL_TEXT: ["Alice"],
                COL_DETECTED_ENTITIES: [{"entities": [{"value": "Alice", "label": "first_name"}]}],
            }
        ),
        failed_records=[],
    )
    workflow = EntityDetectionWorkflow(adapter=adapter)
    with caplog.at_level("WARNING"):
        workflow.detect_frame(
            pd.DataFrame({COL_TEXT: ["Alice"]}),
            options=Detect(gliner_threshold=0.5).resolve(),
            context=detection_context(stub_detector_model_configs, selection),
        )
    # caplog can attach handlers at both the target logger and root, so the
    # same record may appear twice in ``records``; dedupe by identity.
    pool_warnings = {
        id(r): r
        for r in caplog.records
        if r.name == "anonymizer.detection" and "pool of" in r.getMessage() and "aliases" in r.getMessage()
    }
    assert len(pool_warnings) == 1
    (only,) = pool_warnings.values()
    assert "multiplies total in-flight" in only.getMessage()


def test_pool_size_one_does_not_emit_warning(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Default single-alias configurations must not spam the warning: it's a pool caveat, not advice for everyone."""
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame(
            {
                COL_TEXT: ["Alice"],
                COL_DETECTED_ENTITIES: [{"entities": [{"value": "Alice", "label": "first_name"}]}],
            }
        ),
        failed_records=[],
    )
    assert len(stub_detection_model_selection.entity_validator) == 1, (
        "baseline default must be a single validator for this test to be meaningful"
    )
    workflow = EntityDetectionWorkflow(adapter=adapter)
    with caplog.at_level("WARNING"):
        workflow.detect_frame(
            pd.DataFrame({COL_TEXT: ["Alice"]}),
            options=Detect(gliner_threshold=0.5).resolve(),
            context=detection_context(stub_detector_model_configs, stub_detection_model_selection),
        )
    pool_warnings = [
        r
        for r in caplog.records
        if r.name == "anonymizer.detection" and "pool of" in r.getMessage() and "aliases" in r.getMessage()
    ]
    assert pool_warnings == []


def test_run_without_latent_goal_runs_no_latent_workflow(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
) -> None:
    frame = pd.DataFrame({COL_TEXT: ["Alice"], COL_DETECTED_ENTITIES: [{"entities": []}]})
    goal = PrivacyGoal(protect="Protect names from disclosure.", preserve="Keep the meaning of the text.")
    context = detection_context(stub_detector_model_configs, stub_detection_model_selection)
    for latent_goal, expected in (
        (None, ["entity-detection"]),
        (goal, ["entity-detection", "latent-entity-detection"]),
    ):
        adapter = Mock()
        adapter.run_workflow.return_value = positional_run_result(dataframe=frame, failed_records=[])
        collector = MeasurementCollector(record_hash_key="test-key")

        with measurement_session(collector):
            EntityDetectionWorkflow(adapter=adapter).detect_frame(
                pd.DataFrame({COL_TEXT: ["Alice"]}),
                options=Detect().resolve(),
                context=context,
                latent_goal=latent_goal,
            )

        assert [c.kwargs["workflow_name"] for c in adapter.run_workflow.call_args_list] == expected
        [record] = [r for r in collector.records if r["stage"] == "EntityDetectionWorkflow.run"]
        assert record["tag_latent_entities"] is (latent_goal is not None)


@pytest.mark.parametrize("detect", [Detect(), Detect(excluded_entity_labels=["email"])], ids=["default", "excluded"])
def test_detection_keeps_resolution_label_order(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
    detect: Detect,
) -> None:
    expected = [label for label in DEFAULT_ENTITY_LABELS if label not in (detect.excluded_entity_labels or [])]
    options = detect.resolve()
    assert list(options.ordered_labels) == expected
    assert list(DetectionScope.of(options).effective_labels) != expected
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame({COL_TEXT: ["Alice"]}), failed_records=[]
    )

    EntityDetectionWorkflow(adapter=adapter).detect_and_validate_entities(
        pd.DataFrame({COL_TEXT: ["Alice"]}),
        options=options,
        context=detection_context(stub_detector_model_configs, stub_detection_model_selection),
    )

    kwargs = adapter.run_workflow.call_args.kwargs
    assert kwargs["model_configs"][0].inference_parameters.extra_body["labels"] == expected
    prompt = _find_column(kwargs["columns"], COL_VALIDATION_DECISIONS).prompt_template
    label_lines = [line[2:].split(":")[0] for line in prompt.splitlines() if line.startswith("- ")]
    assert [label for label in label_lines if label in expected][: len(expected)] == expected


@pytest.mark.parametrize(
    ("values", "protected"),
    [(None, True), (AugmenterValues.PROTECT, True), (AugmenterValues.VALIDATE, False)],
    ids=["default", "protect", "validate"],
)
def test_augmenter_values_set_the_protected_labels_of_admission(
    stub_detector_model_configs: list[ModelConfig],
    stub_detection_model_selection: DetectionModelSelection,
    values: AugmenterValues | None,
    protected: bool,
) -> None:
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame({COL_TEXT: ["Alice"], COL_DETECTED_ENTITIES: [{"entities": []}]}), failed_records=[]
    )
    detect = Detect(entity_labels=["first_name", "city"])
    if values is not None:
        detect = Detect(entity_labels=["first_name", "city"], augmenter_values=values)
    EntityDetectionWorkflow(adapter=adapter).detect_frame(
        pd.DataFrame({COL_TEXT: ["Alice"]}),
        options=detect.resolve(),
        context=detection_context(stub_detector_model_configs, stub_detection_model_selection),
    )
    columns = adapter.run_workflow.call_args.kwargs["columns"]
    admission = _find_column(columns, COL_ADMISSION_RESULTS)
    labels = admission.augmenter_protected_labels
    assert (sorted(labels) if labels is not None else None) == (["city", "first_name"] if protected else None)
    names = [column.name for column in columns]
    assert names.index(COL_AUGMENTED_ENTITIES) < names.index(COL_VALIDATION_DECISIONS)


def test_an_attached_repeat_of_an_augmenter_value_gets_a_span(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The augmenter proposes a bare name; its repeat with an attached suffix is placed over the name and, kept by the
    validator, is a detected span, so Replace replaces it."""
    detector, validator, augmenter = "scripted-detector", "scripted-validator", "scripted-augmenter"
    script = {
        detector: ['{"entities": []}'],
        augmenter: [json.dumps({"entities": [{"value": "Ayse", "label": "first_name"}]})],
        validator: ['{"decisions": []}'],
    }
    calls: dict[str, int] = defaultdict(int)

    def create_model_client(model_config: ModelConfig, *args: Any, **kwargs: Any) -> ScriptedClient:
        return ScriptedClient(model_config.alias, script, calls)

    monkeypatch.setattr(client_factory, "create_model_client", create_model_client)
    selection = DetectionModelSelection(
        entity_detector=detector, entity_validator=[validator], entity_augmenter=augmenter, latent_detector=augmenter
    )
    adapter = NddAdapter(data_designer=DataDesigner(artifact_path=tmp_path, model_providers=[PROVIDER]))
    frame = pd.DataFrame({COL_TEXT: ["Ayse came. Aysenin bag.", "Nothing to see."], RECORD_ID_COLUMN: ["r1", "clean"]})
    result = EntityDetectionWorkflow(adapter=adapter).detect_and_validate_entities(
        frame,
        options=Detect().resolve(),
        context=detection_context([model(detector), model(validator), model(augmenter)], selection),
    )

    assert result.failed_records == []
    row = result.dataframe.set_index(RECORD_ID_COLUMN).loc["r1"]
    detected = [(e["value"], e["start_position"]) for e in row[COL_DETECTED_ENTITIES]["entities"]]
    assert detected == [("Ayse", 0), ("Ayse", 11)]


@pytest.mark.parametrize(
    ("context_before", "context_after", "spanned"),
    [
        pytest.param("if ", " agrees", False, id="unverified-is-judged"),
        pytest.param("Will ", " sign", True, id="verified-is-protected"),
    ],
)
def test_a_miscopied_augmenter_value_is_protected_only_when_its_context_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, context_before: str, context_after: str, spanned: bool
) -> None:
    """The augmenter writes a lowercase "will" meant as the name "Will". Its exact occurrence is the modal verb, so the
    reply's context for the third "Will" matches none of them and the validator's drop stands; with the modal's own
    context it verifies and the default ``protect`` keeps it."""
    detector, validator, augmenter = "scripted-detector", "scripted-validator", "scripted-augmenter"
    item = {"value": "will", "context_before": context_before, "context_after": context_after, "label": "first_name"}
    script = {
        detector: ['{"entities": []}'],
        augmenter: [json.dumps({"entities": [item]})],
        validator: ['{"decisions": [{"id": "c1", "decision": "drop", "proposed_label": "", "reason": "a verb"}]}'],
    }
    calls: dict[str, int] = defaultdict(int)

    def create_model_client(model_config: ModelConfig, *args: Any, **kwargs: Any) -> ScriptedClient:
        return ScriptedClient(model_config.alias, script, calls)

    monkeypatch.setattr(client_factory, "create_model_client", create_model_client)
    selection = DetectionModelSelection(
        entity_detector=detector, entity_validator=[validator], entity_augmenter=augmenter, latent_detector=augmenter
    )
    adapter = NddAdapter(data_designer=DataDesigner(artifact_path=tmp_path, model_providers=[PROVIDER]))
    frame = pd.DataFrame(
        {COL_TEXT: ["Will will sign the lease if Will agrees.", "Nothing to see."], RECORD_ID_COLUMN: ["r1", "clean"]}
    )
    result = EntityDetectionWorkflow(adapter=adapter).detect_and_validate_entities(
        frame,
        options=Detect().resolve(),
        context=detection_context([model(detector), model(validator), model(augmenter)], selection),
    )

    assert result.failed_records == []
    assert calls[validator] == 1
    row = result.dataframe.set_index(RECORD_ID_COLUMN).loc["r1"]
    detected = [(e["value"], e["start_position"]) for e in row[COL_DETECTED_ENTITIES]["entities"]]
    assert detected == ([("will", 5)] if spanned else [])
