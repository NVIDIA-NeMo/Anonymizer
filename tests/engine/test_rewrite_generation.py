# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import pandas as pd
import pytest
from data_designer.config.column_configs import CustomColumnConfig, LLMStructuredColumnConfig
from data_designer.engine.column_generators.generators.custom import CustomColumnGenerator

from anonymizer.config.models import RewriteModelSelection
from anonymizer.config.rewrite import PrivacyGoal
from anonymizer.engine.constants import (
    COL_FINAL_ENTITIES,
    COL_FULL_REWRITE,
    COL_REPLACEMENT_APPLICATION,
    COL_REPLACEMENT_MAP,
    COL_REPLACEMENT_MAP_FOR_PROMPT,
    COL_REWRITE_BASELINE_TEXT,
    COL_REWRITE_DISPOSITION_BLOCK,
    COL_REWRITE_REPLACEMENT_READY,
    COL_REWRITE_TAGGED_TEXT,
    COL_REWRITTEN_TEXT,
    COL_SENSITIVITY_DISPOSITION,
    COL_TAG_NOTATION,
    COL_TAGGED_TEXT,
    COL_TEXT,
    _jinja,
)
from anonymizer.engine.rewrite.rewrite_generation import (
    RewriteGenerationWorkflow,
    _extract_rewritten_text,
    _filter_replacement_map_for_prompt,
    _format_rewrite_disposition_block,
    _get_rewrite_prompt,
    _prepare_rewrite_tagged_text,
)
from anonymizer.engine.schemas import EntityReplacementMapSchema, RewriteOutputSchema

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def privacy_goal() -> PrivacyGoal:
    return PrivacyGoal(
        protect="All direct identifiers including names, locations, and contact details",
        preserve="Career trajectory, skills, and professional context in abstract terms",
    )


@pytest.fixture
def stub_sensitivity_disposition() -> dict:
    return {
        "sensitivity_disposition": [
            {
                "id": 1,
                "source": "tagged",
                "category": "direct_identifier",
                "sensitivity": "high",
                "entity_label": "first_name",
                "entity_value": "Alice",
                "protection_method_suggestion": "replace",
            }
        ],
    }


@pytest.fixture
def stub_replacement_map() -> dict:
    return {"replacements": [{"original": "Alice", "label": "first_name", "synthetic": "Maria"}]}


# ---------------------------------------------------------------------------
# Tests: _format_rewrite_disposition_block
# ---------------------------------------------------------------------------


def test_format_rewrite_disposition_block_filters_to_protected_only(
    stub_sensitivity_disposition: dict,
) -> None:
    row = {COL_SENSITIVITY_DISPOSITION: stub_sensitivity_disposition}
    result = _format_rewrite_disposition_block(row)
    block = result[COL_REWRITE_DISPOSITION_BLOCK]
    assert len(block) == 1
    assert block[0]["entity_value"] == "Alice"


def test_format_rewrite_disposition_block_excludes_unprotected_entities() -> None:
    disposition = {
        "sensitivity_disposition": [
            {
                "id": 1,
                "source": "tagged",
                "category": "quasi_identifier",
                "sensitivity": "low",
                "low_sensitivity_reason": "The retained detail adds no meaningful linkage in this synthetic context.",
                "entity_label": "city",
                "entity_value": "Portland",
                "protection_method_suggestion": "leave_as_is",
            }
        ],
    }
    row = {COL_SENSITIVITY_DISPOSITION: disposition}
    result = _format_rewrite_disposition_block(row)
    assert result[COL_REWRITE_DISPOSITION_BLOCK] == []


def test_format_rewrite_disposition_block_serializes_required_fields(
    stub_sensitivity_disposition: dict,
) -> None:
    row = {COL_SENSITIVITY_DISPOSITION: stub_sensitivity_disposition}
    result = _format_rewrite_disposition_block(row)
    block = result[COL_REWRITE_DISPOSITION_BLOCK]
    entry = block[0]
    assert set(entry.keys()) == {
        "entity_label",
        "entity_value",
        "sensitivity",
        "protection_method_suggestion",
    }


def test_format_rewrite_disposition_block_empty_when_no_protected_entities() -> None:
    disposition = {
        "sensitivity_disposition": [
            {
                "id": 1,
                "source": "tagged",
                "category": "quasi_identifier",
                "sensitivity": "low",
                "low_sensitivity_reason": "The retained detail adds no meaningful linkage in this synthetic context.",
                "entity_label": "city",
                "entity_value": "Portland",
                "protection_method_suggestion": "leave_as_is",
            }
        ],
    }
    row = {COL_SENSITIVITY_DISPOSITION: disposition}
    result = _format_rewrite_disposition_block(row)
    assert result[COL_REWRITE_DISPOSITION_BLOCK] == []


# ---------------------------------------------------------------------------
# Tests: _filter_replacement_map_for_prompt
# ---------------------------------------------------------------------------


def test_filter_replacement_map_keeps_only_replace_method_entities(
    stub_sensitivity_disposition: dict,
    stub_replacement_map: dict,
) -> None:
    disposition_block = [
        {
            "entity_label": "first_name",
            "entity_value": "Alice",
            "sensitivity": "high",
            "protection_method_suggestion": "replace",
        }
    ]
    row = {
        COL_REPLACEMENT_MAP: stub_replacement_map,
        COL_REWRITE_DISPOSITION_BLOCK: disposition_block,
    }
    result = _filter_replacement_map_for_prompt(row)
    filtered = result[COL_REPLACEMENT_MAP_FOR_PROMPT]
    assert len(filtered["replacements"]) == 1
    assert filtered["replacements"][0]["original"] == "Alice"


def test_filter_replacement_map_empty_when_no_replace_method() -> None:
    disposition_block = [
        {
            "entity_label": "city",
            "entity_value": "Portland",
            "sensitivity": "low",
            "low_sensitivity_reason": "The retained detail adds no meaningful linkage in this synthetic context.",
            "protection_method_suggestion": "generalize",
        }
    ]
    row = {
        COL_REPLACEMENT_MAP: {"replacements": [{"original": "Portland", "label": "city", "synthetic": "Seattle"}]},
        COL_REWRITE_DISPOSITION_BLOCK: disposition_block,
    }
    result = _filter_replacement_map_for_prompt(row)
    assert result[COL_REPLACEMENT_MAP_FOR_PROMPT]["replacements"] == []


def test_filter_replacement_map_accepts_schema_instance(
    stub_replacement_map: dict,
) -> None:
    disposition_block = [
        {
            "entity_label": "first_name",
            "entity_value": "Alice",
            "sensitivity": "high",
            "protection_method_suggestion": "replace",
        }
    ]
    schema = EntityReplacementMapSchema.model_validate(stub_replacement_map)
    row = {
        COL_REPLACEMENT_MAP: schema,
        COL_REWRITE_DISPOSITION_BLOCK: disposition_block,
    }
    result = _filter_replacement_map_for_prompt(row)
    assert len(result[COL_REPLACEMENT_MAP_FOR_PROMPT]["replacements"]) == 1


def test_prepare_rewrite_tagged_text_is_label_aware_and_preserves_tag_label() -> None:
    row = {
        COL_TEXT: "Alice met Alice",
        COL_FINAL_ENTITIES: {
            "entities": [
                {"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5},
                {"value": "Alice", "label": "company_name", "start_position": 10, "end_position": 15},
            ]
        },
        COL_REPLACEMENT_MAP: {
            "replacements": [
                {"original": "Alice", "label": "first_name", "synthetic": "Maria"},
                {"original": "Alice", "label": "company_name", "synthetic": "Nova"},
            ]
        },
        COL_REWRITE_DISPOSITION_BLOCK: [
            {"entity_value": "Alice", "entity_label": "first_name", "protection_method_suggestion": "replace"},
            {"entity_value": "Alice", "entity_label": "company_name", "protection_method_suggestion": "replace"},
        ],
        COL_TAG_NOTATION: "bracket",
        COL_TAGGED_TEXT: "[[Alice|first_name]] met [[Alice|company_name]]",
    }
    result = _prepare_rewrite_tagged_text(row)
    assert result[COL_REWRITE_TAGGED_TEXT] == "[[Maria|first_name]] met [[Nova|company_name]]"
    assert result[COL_REWRITE_BASELINE_TEXT] == "Maria met Nova"
    assert result[COL_REWRITE_REPLACEMENT_READY] is True
    assert result[COL_REPLACEMENT_APPLICATION]["applied_span_count"] == 2


def test_prepare_rewrite_tagged_text_fails_closed_for_partial_map() -> None:
    row = {
        COL_TEXT: "Alice met Bob",
        COL_FINAL_ENTITIES: {
            "entities": [
                {"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5},
                {"value": "Bob", "label": "first_name", "start_position": 10, "end_position": 13},
            ]
        },
        COL_REPLACEMENT_MAP: {"replacements": [{"original": "Alice", "label": "first_name", "synthetic": "Maria"}]},
        COL_REWRITE_DISPOSITION_BLOCK: [
            {"entity_value": "Alice", "entity_label": "first_name", "protection_method_suggestion": "replace"},
            {"entity_value": "Bob", "entity_label": "first_name", "protection_method_suggestion": "replace"},
        ],
        COL_TAG_NOTATION: "bracket",
        COL_TAGGED_TEXT: "[[Alice|first_name]] met [[Bob|first_name]]",
    }
    result = _prepare_rewrite_tagged_text(row)
    assert result[COL_REWRITE_REPLACEMENT_READY] is False
    assert result[COL_REPLACEMENT_APPLICATION]["targeted_span_count"] == 2
    assert result[COL_REPLACEMENT_APPLICATION]["applied_span_count"] == 1
    assert result[COL_REPLACEMENT_APPLICATION]["skipped_span_label_counts"] == '{"first_name": 1}'


def test_prepare_rewrite_tagged_text_preserves_side_effects_through_data_designer() -> None:
    row = {
        COL_TEXT: "Alice",
        COL_FINAL_ENTITIES: {
            "entities": [{"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5}]
        },
        COL_REPLACEMENT_MAP: {"replacements": [{"original": "Alice", "label": "first_name", "synthetic": "Maria"}]},
        COL_REWRITE_DISPOSITION_BLOCK: [
            {"entity_value": "Alice", "entity_label": "first_name", "protection_method_suggestion": "replace"},
        ],
        COL_TAG_NOTATION: "bracket",
        COL_TAGGED_TEXT: "[[Alice|first_name]]",
    }
    config = CustomColumnConfig(
        name=COL_REWRITE_TAGGED_TEXT,
        generator_function=_prepare_rewrite_tagged_text,
    )
    assert COL_TAGGED_TEXT in config.required_columns
    assert set(config.side_effect_columns) == {
        COL_REPLACEMENT_APPLICATION,
        COL_REWRITE_BASELINE_TEXT,
        COL_REWRITE_REPLACEMENT_READY,
    }

    result = CustomColumnGenerator(config, resource_provider=Mock()).generate(row)

    assert isinstance(result, dict)
    assert result[COL_REWRITE_TAGGED_TEXT] == "[[Maria|first_name]]"
    assert result[COL_REWRITE_BASELINE_TEXT] == "Maria"
    assert result[COL_REWRITE_REPLACEMENT_READY] is True
    assert result[COL_REPLACEMENT_APPLICATION]["applied_span_count"] == 1


def test_prepare_rewrite_tagged_text_never_rewrites_tag_metadata() -> None:
    row = {
        COL_TEXT: "name",
        COL_FINAL_ENTITIES: {
            "entities": [{"value": "name", "label": "first_name", "start_position": 0, "end_position": 4}]
        },
        COL_REPLACEMENT_MAP: {"replacements": [{"original": "name", "label": "first_name", "synthetic": "alias"}]},
        COL_REWRITE_DISPOSITION_BLOCK: [
            {"entity_value": "name", "entity_label": "first_name", "protection_method_suggestion": "replace"},
        ],
        COL_TAG_NOTATION: "bracket",
        COL_TAGGED_TEXT: "[[name|first_name]]",
    }

    result = _prepare_rewrite_tagged_text(row)

    assert result[COL_REWRITE_TAGGED_TEXT] == "[[alias|first_name]]"


@pytest.mark.parametrize("replacement_map", [None, "not-json", {"replacements": [{"original": "Alice"}]}])
def test_rewrite_replacement_fails_closed_for_absent_or_malformed_map(replacement_map: object) -> None:
    row = {
        COL_TEXT: "Alice",
        COL_FINAL_ENTITIES: {
            "entities": [{"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5}]
        },
        COL_REPLACEMENT_MAP: replacement_map,
        COL_REWRITE_DISPOSITION_BLOCK: [
            {"entity_value": "Alice", "entity_label": "first_name", "protection_method_suggestion": "replace"},
        ],
        COL_TAG_NOTATION: "bracket",
        COL_TAGGED_TEXT: "[[Alice|first_name]]",
    }

    filtered = _filter_replacement_map_for_prompt(row)
    result = _prepare_rewrite_tagged_text(filtered)

    assert result[COL_REWRITE_REPLACEMENT_READY] is False
    assert result[COL_REWRITE_BASELINE_TEXT] is None


# ---------------------------------------------------------------------------
# Tests: Parquet-safe skipped_span_label_counts round-trip
# ---------------------------------------------------------------------------


def test_prepare_rewrite_tagged_text_serializes_zero_skipped_spans_as_json_string() -> None:
    """When nothing is skipped, the diagnostic dict must not reach DataDesigner as a bare `{}`.

    A dict column that is `{}` on some rows and non-empty on others gets inferred
    as incompatible Arrow types (`null` vs. `struct`) across independently-checkpointed
    Parquet batches, so `ReplacementApplication.to_metrics()` always encodes it as a
    JSON string -- a stable Arrow type regardless of content.
    """
    row = {
        COL_TEXT: "Alice",
        COL_FINAL_ENTITIES: {
            "entities": [{"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5}]
        },
        COL_REPLACEMENT_MAP: {"replacements": [{"original": "Alice", "label": "first_name", "synthetic": "Maria"}]},
        COL_REWRITE_DISPOSITION_BLOCK: [
            {"entity_value": "Alice", "entity_label": "first_name", "protection_method_suggestion": "replace"},
        ],
        COL_TAG_NOTATION: "bracket",
        COL_TAGGED_TEXT: "[[Alice|first_name]]",
    }
    result = _prepare_rewrite_tagged_text(row)
    assert result[COL_REPLACEMENT_APPLICATION]["skipped_span_count"] == 0
    assert result[COL_REPLACEMENT_APPLICATION]["skipped_span_label_counts"] == "{}"


def test_prepare_rewrite_tagged_text_no_targeted_spans_serializes_as_json_string() -> None:
    """Rows with zero targeted spans hit the early-return path in apply_replacements_to_spans."""
    row = {
        COL_TEXT: "Nothing sensitive here",
        COL_FINAL_ENTITIES: {"entities": []},
        COL_REPLACEMENT_MAP: {"replacements": []},
        COL_REWRITE_DISPOSITION_BLOCK: [],
        COL_TAG_NOTATION: "bracket",
        COL_TAGGED_TEXT: "Nothing sensitive here",
    }
    result = _prepare_rewrite_tagged_text(row)
    assert result[COL_REPLACEMENT_APPLICATION]["targeted_span_count"] == 0
    assert result[COL_REPLACEMENT_APPLICATION]["skipped_span_label_counts"] == "{}"


def test_prepare_rewrite_tagged_text_serializes_non_empty_skipped_label_counts_as_json_string() -> None:
    row = {
        COL_TEXT: "Alice met Bob",
        COL_FINAL_ENTITIES: {
            "entities": [
                {"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5},
                {"value": "Bob", "label": "first_name", "start_position": 10, "end_position": 13},
            ]
        },
        COL_REPLACEMENT_MAP: {"replacements": [{"original": "Alice", "label": "first_name", "synthetic": "Maria"}]},
        COL_REWRITE_DISPOSITION_BLOCK: [
            {"entity_value": "Alice", "entity_label": "first_name", "protection_method_suggestion": "replace"},
            {"entity_value": "Bob", "entity_label": "first_name", "protection_method_suggestion": "replace"},
        ],
        COL_TAG_NOTATION: "bracket",
        COL_TAGGED_TEXT: "[[Alice|first_name]] met [[Bob|first_name]]",
    }
    result = _prepare_rewrite_tagged_text(row)
    assert result[COL_REPLACEMENT_APPLICATION]["skipped_span_label_counts"] == '{"first_name": 1}'


def test_skipped_span_label_counts_survives_multi_file_parquet_dataset(tmp_path) -> None:
    """Regression for schema drift across independently-checkpointed Parquet batches.

    Before JSON-string encoding, writing an all-empty batch and a non-empty batch to
    separate Parquet files (as DataDesigner's checkpointing does) produced incompatible
    inferred types (`null` vs. `struct<...>`), and reading them back as one dataset
    raised ``ArrowNotImplementedError: Unsupported cast from struct<...> to null``.
    """
    pyarrow = pytest.importorskip("pyarrow")
    pyarrow_dataset = pytest.importorskip("pyarrow.dataset")
    pyarrow_parquet = pytest.importorskip("pyarrow.parquet")

    empty_row = _prepare_rewrite_tagged_text(
        {
            COL_TEXT: "Nothing sensitive here",
            COL_FINAL_ENTITIES: {"entities": []},
            COL_REPLACEMENT_MAP: {"replacements": []},
            COL_REWRITE_DISPOSITION_BLOCK: [],
            COL_TAG_NOTATION: "bracket",
            COL_TAGGED_TEXT: "Nothing sensitive here",
        }
    )
    non_empty_row = _prepare_rewrite_tagged_text(
        {
            COL_TEXT: "Alice met Bob",
            COL_FINAL_ENTITIES: {
                "entities": [
                    {"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5},
                    {"value": "Bob", "label": "first_name", "start_position": 10, "end_position": 13},
                ]
            },
            COL_REPLACEMENT_MAP: {"replacements": [{"original": "Alice", "label": "first_name", "synthetic": "Maria"}]},
            COL_REWRITE_DISPOSITION_BLOCK: [
                {"entity_value": "Alice", "entity_label": "first_name", "protection_method_suggestion": "replace"},
                {"entity_value": "Bob", "entity_label": "first_name", "protection_method_suggestion": "replace"},
            ],
            COL_TAG_NOTATION: "bracket",
            COL_TAGGED_TEXT: "[[Alice|first_name]] met [[Bob|first_name]]",
        }
    )

    empty_batch_df = pd.DataFrame({COL_REPLACEMENT_APPLICATION: [empty_row[COL_REPLACEMENT_APPLICATION]]})
    non_empty_batch_df = pd.DataFrame({COL_REPLACEMENT_APPLICATION: [non_empty_row[COL_REPLACEMENT_APPLICATION]]})

    pyarrow_parquet.write_table(pyarrow.Table.from_pandas(empty_batch_df), tmp_path / "batch-0.parquet")
    pyarrow_parquet.write_table(pyarrow.Table.from_pandas(non_empty_batch_df), tmp_path / "batch-1.parquet")

    dataset = pyarrow_dataset.dataset(tmp_path, format="parquet")
    combined = dataset.to_table().to_pandas()

    assert combined[COL_REPLACEMENT_APPLICATION].iloc[0]["skipped_span_label_counts"] == "{}"
    assert combined[COL_REPLACEMENT_APPLICATION].iloc[1]["skipped_span_label_counts"] == '{"first_name": 1}'


# ---------------------------------------------------------------------------
# Tests: _extract_rewritten_text
# ---------------------------------------------------------------------------


def test_extract_rewritten_text_from_pydantic_instance() -> None:
    row = {COL_FULL_REWRITE: RewriteOutputSchema(rewritten_text="Maria works at TechCorp")}
    result = _extract_rewritten_text(row)
    assert result[COL_REWRITTEN_TEXT] == "Maria works at TechCorp"


def test_extract_rewritten_text_from_dict_payload() -> None:
    row = {COL_FULL_REWRITE: {"rewritten_text": "Maria works at TechCorp"}}
    result = _extract_rewritten_text(row)
    assert result[COL_REWRITTEN_TEXT] == "Maria works at TechCorp"


def test_extract_rewritten_text_preserves_draft_when_replacement_unavailable() -> None:
    row = {
        COL_FULL_REWRITE: {"rewritten_text": "Maria works at TechCorp"},
        COL_REWRITE_REPLACEMENT_READY: False,
    }
    result = _extract_rewritten_text(row)
    assert result[COL_REWRITTEN_TEXT] == "Maria works at TechCorp"
    assert result[COL_REWRITE_REPLACEMENT_READY] is False


def test_extract_rewritten_text_returns_none_on_failure() -> None:
    row = {COL_FULL_REWRITE: "not-a-valid-payload"}
    result = _extract_rewritten_text(row)
    assert result[COL_REWRITTEN_TEXT] is None


def test_extract_rewritten_text_returns_none_on_missing_key() -> None:
    row = {COL_FULL_REWRITE: {"wrong_key": "value"}}
    result = _extract_rewritten_text(row)
    assert result[COL_REWRITTEN_TEXT] is None


def test_extract_rewritten_text_returns_none_on_blank_output() -> None:
    row = {COL_FULL_REWRITE: {"rewritten_text": "   "}}
    result = _extract_rewritten_text(row)
    assert result[COL_REWRITTEN_TEXT] is None


# ---------------------------------------------------------------------------
# Tests: _get_rewrite_prompt
# ---------------------------------------------------------------------------


def test_get_rewrite_prompt_contains_privacy_goal(privacy_goal: PrivacyGoal) -> None:
    prompt = _get_rewrite_prompt(privacy_goal)
    assert "PROTECT" in prompt
    assert "PRESERVE" in prompt


def test_get_rewrite_prompt_uses_xml_section_headers(privacy_goal: PrivacyGoal) -> None:
    prompt = _get_rewrite_prompt(privacy_goal)
    for tag in ["privacy_goal", "instructions", "input", "sensitivity_disposition", "output_requirements"]:
        assert f"<{tag}>" in prompt
        assert f"</{tag}>" in prompt


def test_get_rewrite_prompt_injects_data_context_when_provided(privacy_goal: PrivacyGoal) -> None:
    prompt = _get_rewrite_prompt(privacy_goal, data_summary="Biographical profiles")
    assert "Biographical profiles" in prompt
    assert "<data_context>" in prompt


def test_get_rewrite_prompt_no_data_context_when_none(privacy_goal: PrivacyGoal) -> None:
    prompt = _get_rewrite_prompt(privacy_goal, data_summary=None)
    assert "<data_context>" not in prompt


def test_get_rewrite_prompt_references_required_columns(privacy_goal: PrivacyGoal) -> None:
    prompt = _get_rewrite_prompt(privacy_goal)
    assert _jinja(COL_REWRITE_TAGGED_TEXT) in prompt
    assert COL_TAG_NOTATION in prompt
    assert COL_REWRITE_DISPOSITION_BLOCK in prompt
    assert _jinja(COL_REPLACEMENT_MAP_FOR_PROMPT) in prompt


# ---------------------------------------------------------------------------
# Tests: RewriteGenerationWorkflow.columns()
# ---------------------------------------------------------------------------


def test_columns_returns_five_configs(
    stub_rewrite_model_selection: RewriteModelSelection,
    privacy_goal: PrivacyGoal,
) -> None:
    workflow = RewriteGenerationWorkflow()
    cols = workflow.columns(selected_models=stub_rewrite_model_selection, privacy_goal=privacy_goal)
    assert len(cols) == 5


def test_columns_has_llm_config_with_rewriter_alias(
    stub_rewrite_model_selection: RewriteModelSelection,
    privacy_goal: PrivacyGoal,
) -> None:
    workflow = RewriteGenerationWorkflow()
    cols = workflow.columns(selected_models=stub_rewrite_model_selection, privacy_goal=privacy_goal)
    llm_cols = [c for c in cols if isinstance(c, LLMStructuredColumnConfig)]
    assert len(llm_cols) == 1
    assert llm_cols[0].name == COL_FULL_REWRITE


def test_columns_full_rewrite_uses_rewrite_output_schema(
    stub_rewrite_model_selection: RewriteModelSelection,
    privacy_goal: PrivacyGoal,
) -> None:
    workflow = RewriteGenerationWorkflow()
    cols = workflow.columns(selected_models=stub_rewrite_model_selection, privacy_goal=privacy_goal)
    full_rewrite_col = next(c for c in cols if c.name == COL_FULL_REWRITE)
    assert isinstance(full_rewrite_col, LLMStructuredColumnConfig)
    assert full_rewrite_col.output_format == RewriteOutputSchema.model_json_schema()


def test_columns_includes_custom_configs_for_disposition_and_text_extraction(
    stub_rewrite_model_selection: RewriteModelSelection,
    privacy_goal: PrivacyGoal,
) -> None:
    workflow = RewriteGenerationWorkflow()
    cols = workflow.columns(selected_models=stub_rewrite_model_selection, privacy_goal=privacy_goal)
    custom_names = {c.name for c in cols if isinstance(c, CustomColumnConfig)}
    assert COL_REWRITE_DISPOSITION_BLOCK in custom_names
    assert COL_REPLACEMENT_MAP_FOR_PROMPT in custom_names
    assert COL_REWRITE_TAGGED_TEXT in custom_names
    assert COL_REWRITTEN_TEXT in custom_names


def _overlap_row(text: str, entities: list[tuple[str, str, int]], replaced: tuple[str, str, str]) -> dict[str, Any]:
    """A row whose entities (value, label, start) include ``replaced`` (value, label, synthetic), the only entity the
    disposition replaces."""
    value, label, synthetic = replaced
    return {
        COL_TEXT: text,
        COL_FINAL_ENTITIES: {
            "entities": [
                {"value": v, "label": lab, "start_position": start, "end_position": start + len(v)}
                for v, lab, start in entities
            ]
        },
        COL_REPLACEMENT_MAP: {"replacements": [{"original": value, "label": label, "synthetic": synthetic}]},
        COL_REWRITE_DISPOSITION_BLOCK: [
            {"entity_value": value, "entity_label": label, "protection_method_suggestion": "replace"},
        ],
        COL_TAG_NOTATION: "bracket",
        COL_TAGGED_TEXT: "unused",
    }


@pytest.mark.parametrize(
    ("text", "entities", "replaced", "tagged"),
    [
        pytest.param(
            "Alice Lee met Bob",
            [("Alice", "first_name", 0), ("Alice Lee", "person", 0)],
            ("Alice", "first_name", "Maria"),
            "[[Maria|first_name]] Lee met Bob",
            id="nested-at-one-start",
        ),
        pytest.param(
            "Dr Alice Lee met Bob",
            [("Lee", "last_name", 9), ("Dr Alice Lee", "person", 0)],
            ("Lee", "last_name", "Wong"),
            "[[Dr Alice Wong|person]] met Bob",
            id="outer-starts-first",
        ),
        pytest.param(
            "Alice Lee met Bob",
            [("Alice Lee", "person", 0), ("Lee met", "event", 6)],
            ("Alice Lee", "person", "Maria Wong"),
            "[[Maria Wong|person]] met Bob",
            id="straddling",
        ),
    ],
)
def test_prepare_rewrite_tagged_text_keeps_the_substitution_when_entities_overlap(
    text: str, entities: list[tuple[str, str, int]], replaced: tuple[str, str, str], tagged: str
) -> None:
    """A runner override can hand Rewrite overlapping entities. The replaced entity's substitute stands in the
    baseline; another entity is tagged around the substitute when it holds it whole and gets no tag when an end of it
    falls inside the substitute."""
    result = _prepare_rewrite_tagged_text(_overlap_row(text, entities, replaced))
    assert result[COL_REWRITE_REPLACEMENT_READY] is True
    assert result[COL_REWRITE_BASELINE_TEXT] == text.replace(replaced[0], replaced[2], 1)
    assert result[COL_REWRITE_TAGGED_TEXT] == tagged


def test_prepare_rewrite_tagged_text_keeps_the_outer_of_two_overlapping_replaced_entities() -> None:
    """Both nested entities are to be replaced; the baseline applies the outer one (``Prefer(OUTER_FIRST)``), as the
    detect step keeps it, and the row is ready with no tail of the inner one left."""
    row = _overlap_row(
        "Alice Lee met Bob", [("Alice", "first_name", 0), ("Alice Lee", "person", 0)], ("Alice", "first_name", "Maria")
    )
    row[COL_REPLACEMENT_MAP]["replacements"].append({"original": "Alice Lee", "label": "person", "synthetic": "Sam"})
    row[COL_REWRITE_DISPOSITION_BLOCK].append(
        {"entity_value": "Alice Lee", "entity_label": "person", "protection_method_suggestion": "replace"}
    )
    result = _prepare_rewrite_tagged_text(row)
    assert result[COL_REWRITE_REPLACEMENT_READY] is True
    assert result[COL_REWRITE_BASELINE_TEXT] == "Sam met Bob"
    assert result[COL_REWRITE_TAGGED_TEXT] == "[[Sam|person]] met Bob"


@pytest.mark.parametrize(("city", "ready"), [("replace", True), ("generalize", False)])
def test_prepare_rewrite_tagged_text_covers_a_folded_value_only_inside_a_substitute(city: str, ready: bool) -> None:
    """The fold keeps a dropped span's value in the view, so the disposition can ask to replace a value with no span of
    its own. The row is ready only when the substitute of the span around it covers every occurrence."""
    text = "Alice Smith met a colleague."
    row = _overlap_row(text, [("Alice Smith met", "city", 0)], ("Alice Smith met", "city", "Syn1f4223"))
    row[COL_REPLACEMENT_MAP]["replacements"].append(
        {"original": "Alice Smith", "label": "first_name", "synthetic": "Syn8ae10d"}
    )
    row[COL_REWRITE_DISPOSITION_BLOCK] = [
        {"entity_value": "Alice Smith met", "entity_label": "city", "protection_method_suggestion": city},
        {"entity_value": "Alice Smith", "entity_label": "first_name", "protection_method_suggestion": "replace"},
    ]
    result = _prepare_rewrite_tagged_text(row)
    assert result[COL_REWRITE_REPLACEMENT_READY] is ready
    assert result[COL_REWRITE_BASELINE_TEXT] == ("Syn1f4223 a colleague." if ready else None)


def test_prepare_rewrite_tagged_text_keeps_an_empty_range_as_an_insertion() -> None:
    row = {
        COL_TEXT: "Alice met Bob",
        COL_FINAL_ENTITIES: {
            "entities": [
                {"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5},
                {"value": "", "label": "marker", "start_position": 9, "end_position": 9},
            ]
        },
        COL_REPLACEMENT_MAP: {"replacements": [{"original": "Alice", "label": "first_name", "synthetic": "Maria"}]},
        COL_REWRITE_DISPOSITION_BLOCK: [
            {"entity_value": "Alice", "entity_label": "first_name", "protection_method_suggestion": "replace"},
        ],
        COL_TAG_NOTATION: "bracket",
        COL_TAGGED_TEXT: "",
    }
    result = _prepare_rewrite_tagged_text(row)
    assert result[COL_REWRITE_REPLACEMENT_READY] is True
    assert result[COL_REWRITE_BASELINE_TEXT] == "Maria met Bob"
    assert result[COL_REWRITE_TAGGED_TEXT].startswith("[[Maria|first_name]] met")
    assert "marker" in result[COL_REWRITE_TAGGED_TEXT]
