# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import random
from contextlib import nullcontext
from typing import Literal, cast
from unittest.mock import Mock

import pandas as pd
import pytest
from data_designer.config.models import ModelConfig
from data_designer.config.run_config import JinjaRenderingEngine, RunConfig

from anonymizer.config.models import ReplaceModelSelection
from anonymizer.engine.constants import (
    COL_ENTITIES_BY_VALUE,
    COL_REPLACEMENT_MAP,
    COL_TAGGED_TEXT,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.graph_core.session import BY_VALUE, SessionMode, SessionView
from anonymizer.engine.ndd.adapter import NddAdapter, WorkflowRunResult
from anonymizer.engine.ndd.prompt_size import rendered_prompt_chars
from anonymizer.engine.protection_policy import FailureStep
from anonymizer.engine.replace.llm_replace_workflow import (
    _INTERNAL_COLUMNS,
    LlmReplaceWorkflow,
    _filter_replacement_map_to_input_entities,
    _fold,
    _fold_replacement_maps,
)
from anonymizer.engine.schemas.detection import EntitiesByValueSchema
from anonymizer.measurement import measurement_session
from tests.conftest import positional_run_result


def test_generate_map_only_returns_replacement_map(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    """Workflow operates on plain DataFrames; pipeline metadata is the orchestrator's job."""
    adapter = Mock()
    adapter.run_workflow.return_value = WorkflowRunResult(
        dataframe=pd.DataFrame(
            {
                "text": ["Alice works at Acme"],
                COL_REPLACEMENT_MAP: [{"replacements": []}],
                "_anonymizer_row_order": [0],
            }
        ),
        failed_records=[],
    )
    workflow = LlmReplaceWorkflow(adapter=adapter)

    input_df = pd.DataFrame(
        {
            "text": ["Alice works at Acme"],
            "_entities_by_value": [[{"value": "Alice", "labels": ["first_name"]}]],
            "tagged_text": ["<<SENSITIVE:first_name>>Alice<</SENSITIVE:first_name>> works at Acme"],
        }
    )

    result = workflow.generate_map_only(
        input_df,
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )

    assert COL_REPLACEMENT_MAP in result.dataframe.columns


def test_generate_map_only_skips_llm_for_rows_without_entities(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    adapter = Mock()
    workflow = LlmReplaceWorkflow(adapter=adapter)

    input_df = pd.DataFrame(
        {
            COL_TEXT: ["CT guided biopsy revealed a fatty mass which was diagnosed as lipoma."],
            COL_ENTITIES_BY_VALUE: [{"entities_by_value": []}],
            "tagged_text": ["CT guided biopsy revealed a fatty mass which was diagnosed as lipoma."],
        }
    )

    result = workflow.generate_map_only(
        input_df,
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )

    adapter.run_workflow.assert_not_called()
    assert result.dataframe[COL_REPLACEMENT_MAP].iloc[0] == {"replacements": []}


def test_generate_map_only_filters_hallucinated_replacements(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame(
            {
                COL_TEXT: ["Alice works at Acme"],
                COL_ENTITIES_BY_VALUE: [{"entities_by_value": [{"value": "Alice", "labels": ["first_name"]}]}],
                "tagged_text": ["<<PII:first_name>>Alice<</PII:first_name>> works at Acme"],
                "_anonymizer_row_order": [0],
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
    )
    workflow = LlmReplaceWorkflow(adapter=adapter)

    input_df = pd.DataFrame(
        {
            COL_TEXT: ["Alice works at Acme"],
            COL_ENTITIES_BY_VALUE: [{"entities_by_value": [{"value": "Alice", "labels": ["first_name"]}]}],
            "tagged_text": ["<<PII:first_name>>Alice<</PII:first_name>> works at Acme"],
        }
    )

    result = workflow.generate_map_only(
        input_df,
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )

    assert result.dataframe[COL_REPLACEMENT_MAP].iloc[0] == {
        "replacements": [{"original": "Alice", "label": "first_name", "synthetic": "Maya"}]
    }


def test_generate_map_only_preserves_original_anonymizer_row_order_with_mixed_rows(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame(
            {
                COL_TEXT: ["Alice works at Acme"],
                COL_ENTITIES_BY_VALUE: [{"entities_by_value": [{"value": "Alice", "labels": ["first_name"]}]}],
                "tagged_text": ["<<PII:first_name>>Alice<</PII:first_name>> works at Acme"],
                "_anonymizer_row_order": [1],
                COL_REPLACEMENT_MAP: [
                    {"replacements": [{"original": "Alice", "label": "first_name", "synthetic": "Maya"}]}
                ],
            }
        ),
        failed_records=[],
    )
    workflow = LlmReplaceWorkflow(adapter=adapter)

    input_df = pd.DataFrame(
        {
            COL_TEXT: ["No entities here", "Alice works at Acme", "Still no entities"],
            COL_ENTITIES_BY_VALUE: [
                {"entities_by_value": []},
                {"entities_by_value": [{"value": "Alice", "labels": ["first_name"]}]},
                {"entities_by_value": []},
            ],
            "tagged_text": [
                "No entities here",
                "<<PII:first_name>>Alice<</PII:first_name>> works at Acme",
                "Still no entities",
            ],
        }
    )

    result = workflow.generate_map_only(
        input_df,
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )

    assert result.dataframe[COL_TEXT].tolist() == ["No entities here", "Alice works at Acme", "Still no entities"]
    assert result.dataframe[COL_REPLACEMENT_MAP].tolist() == [
        {"replacements": []},
        {"replacements": [{"original": "Alice", "label": "first_name", "synthetic": "Maya"}]},
        {"replacements": []},
    ]


def test_generate_map_only_strips_internal_prompt_columns(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    """Workflow-internal prompt-construction columns must be stripped from the
    result. They carry pyarrow-backed pandas extension dtypes that would break
    a downstream `trace_dataframe.to_parquet` round-trip, and nothing
    downstream of this workflow consumes them.
    """
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame(
            {
                COL_TEXT: ["Alice works at Acme"],
                COL_ENTITIES_BY_VALUE: [{"entities_by_value": [{"value": "Alice", "labels": ["first_name"]}]}],
                "tagged_text": ["<<PII:first_name>>Alice<</PII:first_name>> works at Acme"],
                "_anonymizer_row_order": [0],
                COL_REPLACEMENT_MAP: [
                    {"replacements": [{"original": "Alice", "label": "first_name", "synthetic": "Maya"}]}
                ],
                # NDD passes input columns through to its output; simulate that so the
                # drop in the entity-rows return path actually has work to do.
                **{col: [""] for col in _INTERNAL_COLUMNS},
            }
        ),
        failed_records=[],
    )
    workflow = LlmReplaceWorkflow(adapter=adapter)

    input_df = pd.DataFrame(
        {
            COL_TEXT: ["Alice works at Acme"],
            COL_ENTITIES_BY_VALUE: [{"entities_by_value": [{"value": "Alice", "labels": ["first_name"]}]}],
            "tagged_text": ["<<PII:first_name>>Alice<</PII:first_name>> works at Acme"],
        }
    )

    result = workflow.generate_map_only(
        input_df,
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )

    for col in _INTERNAL_COLUMNS:
        assert col not in result.dataframe.columns, f"workflow-internal column {col!r} leaked into result"


def test_generate_map_only_strips_internal_prompt_columns_when_no_entities(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    """Same guarantee as above for the early-return path (no entities → no NDD call)."""
    adapter = Mock()
    workflow = LlmReplaceWorkflow(adapter=adapter)

    input_df = pd.DataFrame(
        {
            COL_TEXT: ["No entities here"],
            COL_ENTITIES_BY_VALUE: [{"entities_by_value": []}],
            "tagged_text": ["No entities here"],
        }
    )

    result = workflow.generate_map_only(
        input_df,
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )

    adapter.run_workflow.assert_not_called()
    for col in _INTERNAL_COLUMNS:
        assert col not in result.dataframe.columns, f"workflow-internal column {col!r} leaked into result"


# ---------------------------------------------------------------------------
# PII-free logging regression tests for _filter_replacement_map_to_input_entities
#
# The replacement map filter runs after the LLM proposes substitutions and
# emits a DEBUG summary plus a WARNING when the filter empties out. Both
# log paths must report counts and labels only, never raw entity values.
# ---------------------------------------------------------------------------

_ORIGINAL_PII = ("Jane Doe", "jane.doe@example.com", "+1-555-867-5309")
_SYNTHETIC_PII = ("Maya Chen", "maya.chen@example.com", "+1-555-000-1234")


def _assert_no_pii_in_logs(caplog: pytest.LogCaptureFixture, extra_secrets: tuple[str, ...] = ()) -> None:
    for secret in (*_ORIGINAL_PII, *_SYNTHETIC_PII, *extra_secrets):
        assert secret not in caplog.text, f"PII leak in logs: {secret!r} appeared in:\n{caplog.text}"


def test_filter_replacement_map_debug_log_does_not_leak_pii(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The DEBUG summary on the happy path must not emit raw entity values."""
    parsed_entities = EntitiesByValueSchema.model_validate(
        {
            "entities_by_value": [
                {"value": "Jane Doe", "labels": ["first_name"]},
                {"value": "jane.doe@example.com", "labels": ["email"]},
                {"value": "+1-555-867-5309", "labels": ["phone_number"]},
            ]
        }
    )
    raw_map = {
        "replacements": [
            {"original": "Jane Doe", "label": "first_name", "synthetic": "Maya Chen"},
            {"original": "jane.doe@example.com", "label": "email", "synthetic": "maya.chen@example.com"},
            {"original": "+1-555-867-5309", "label": "phone_number", "synthetic": "+1-555-000-1234"},
        ]
    }

    with caplog.at_level(logging.DEBUG, logger="anonymizer"):
        result = _filter_replacement_map_to_input_entities(raw_map=raw_map, parsed_entities=parsed_entities)

    assert "Replacement map: requested=" in caplog.text
    assert "requested=3" in caplog.text
    _assert_no_pii_in_logs(caplog)
    assert len(result["replacements"]) == 3


def test_filter_replacement_map_anomaly_summaries_do_not_leak_pii(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Anomaly logs expose counts while retaining labels and values in returned maps."""
    parsed_entities = EntitiesByValueSchema.model_validate(
        {
            "entities_by_value": [
                {"value": "Jane Doe", "labels": ["first_name"]},
                {"value": "+1-555-867-5309", "labels": ["phone_number"]},
            ]
        }
    )
    raw_map = {
        "replacements": [
            {"original": "Jane Doe", "label": "first_name", "synthetic": "Maya Chen"},
            {"original": "Acme Corp", "label": "organization_name", "synthetic": "NovaCorp"},
        ]
    }

    with caplog.at_level(logging.DEBUG, logger="anonymizer"):
        _filter_replacement_map_to_input_entities(raw_map=raw_map, parsed_entities=parsed_entities)

    assert "unrequested=1" in caplog.text
    assert "unfilled=1" in caplog.text
    assert "organization_name" not in caplog.text
    assert "phone_number" not in caplog.text

    _assert_no_pii_in_logs(caplog, extra_secrets=("Acme Corp", "NovaCorp"))


def test_fold_repairs_synthetic_original_collisions_without_pii(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Synthetic values must not reuse another protected original from the same row."""
    maps = _maps([("date", "1979-01-01", "1980-02-02"), ("date", "1980-02-02", "1991-03-04")])

    with caplog.at_level(logging.WARNING, logger="anonymizer"):
        result = _fold_replacement_maps(maps, "record")

    assert result == _maps([("date", "1979-01-01", "[SUBSTITUTE_DATE_1]"), ("date", "1980-02-02", "1991-03-04")])
    assert "placeholder substitutes to avoid collisions" in caplog.text
    assert "date" not in caplog.text
    _assert_no_pii_in_logs(caplog, extra_secrets=("1979-01-01", "1980-02-02", "1991-03-04"))


@pytest.mark.parametrize(
    "colliding_synthetic",
    [
        pytest.param("Maya Chen", id="exact"),
        pytest.param("MAYA CHEN", id="case"),
        pytest.param(" Maya \t Chen ", id="whitespace"),
    ],
)
def test_fold_repairs_folded_synthetic_original_collisions(colliding_synthetic: str) -> None:
    """A synthetic that matches another protected original up to case or whitespace is a collision too."""
    maps = _maps(
        [("full_name", "Alice Wong", colliding_synthetic), ("full_name", "Maya Chen", "Priya Nair")],
    )

    result = _fold_replacement_maps(maps, "record")

    assert result == _maps(
        [("full_name", "Alice Wong", "[SUBSTITUTE_FULL_NAME_1]"), ("full_name", "Maya Chen", "Priya Nair")],
    )
    synthetics = {" ".join(entry["synthetic"].casefold().split()) for entry in result[0]["replacements"]}
    assert synthetics.isdisjoint({"maya chen", "alice wong"})


def test_filter_replacement_map_empty_warning_does_not_leak_pii(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The empty-after-filtering WARNING must report counts only."""
    parsed_entities = EntitiesByValueSchema.model_validate(
        {
            "entities_by_value": [
                {"value": "Jane Doe", "labels": ["first_name"]},
            ]
        }
    )
    raw_map = {
        "replacements": [
            {"original": "Acme Corp", "label": "organization_name", "synthetic": "NovaCorp"},
        ]
    }

    with caplog.at_level(logging.WARNING, logger="anonymizer"):
        result = _filter_replacement_map_to_input_entities(raw_map=raw_map, parsed_entities=parsed_entities)

    assert "Replacement map empty after filtering" in caplog.text
    assert "first_name" not in caplog.text
    _assert_no_pii_in_logs(caplog, extra_secrets=("Acme Corp", "NovaCorp"))
    assert result == {"replacements": []}


def _maps(*records: list[tuple[str, str, str]]) -> list[dict]:
    return [{"replacements": [{"label": lb, "original": o, "synthetic": sy} for lb, o, sy in r]} for r in records]


_ACME_TWICE = _maps([("company", "Acme", "Nova")], [("company", "Acme", "Zeta")])
_ANN_TWICE = _maps([("first_name", "Ann", "Bea")], [("first_name", "Ann", "Cy")])
_CASE = _maps([("person", "John Smith", "Mark Lee"), ("person", "JOHN SMITH", "Paul Hu")])
_NNBSP = _maps([("person", "John Smith", "Mark Lee"), ("person", "John\u202fsmith", "Paul Hu")])
_TWO_LABELS = _maps([("city", "Paris", "Lyon")], [("first_name", "Paris", "Dana")])
_COLLISION = _maps([("company", "Acme", "Nova")], [("company", "Acme", "Zeta"), ("company", "Initech", "Nova")])
_COLLISION_RUN = _maps(
    [("company", "Acme", "Nova")], [("company", "Acme", "Nova"), ("company", "Initech", "[SUBSTITUTE_COMPANY_1]")]
)
_NEWCOMER_FIRST = _maps([("company", "Acme", "Nova")], [("company", "Initech", "Nova"), ("company", "Acme", "Zeta")])
_NEWCOMER_FIRST_RUN = _maps(
    [("company", "Acme", "Nova")], [("company", "Initech", "[SUBSTITUTE_COMPANY_1]"), ("company", "Acme", "Nova")]
)
_HOLDER_AFTER = _maps(
    [("first_name", "Alice", "Maya")],
    [("first_name", "Bob", "Nora"), ("first_name", "Alice", "Nora"), ("first_name", "Maya", "Lena")],
)
_HOLDER_AFTER_FOLDED = _maps(
    [("first_name", "Alice", "Maya")],
    [
        ("first_name", "Bob", "Nora"),
        ("first_name", "Alice", "[SUBSTITUTE_FIRST_NAME_1]"),
        ("first_name", "Maya", "Lena"),
    ],
)
_CROSS_KEY = _maps([("first_name", "Alice", "Maya")], [("first_name", "Carl", "Maya")])
_CROSS_KEY_RUN = _maps([("first_name", "Alice", "Maya")], [("first_name", "Carl", "[SUBSTITUTE_FIRST_NAME_1]")])
_SINGLE = _maps([("company", "Acme", "Nova"), ("person", "Bob", "Tim")])
_VARIANT = _maps([("first_name", "Alice", "Maya"), ("first_name", "ALICE", "NORA"), ("first_name", "MAYA", "LENA")])
_VARIANT_FOLDED = _maps(
    [
        ("first_name", "Alice", "[SUBSTITUTE_FIRST_NAME_1]"),
        ("first_name", "ALICE", "[SUBSTITUTE_FIRST_NAME_1]"),
        ("first_name", "MAYA", "LENA"),
    ]
)
_SAME_OWN = _maps([("first_name", "Alice", "Maya"), ("first_name", "Bob", "Maya")])
_SAME_OWN_FOLDED = _maps([("first_name", "Alice", "Maya"), ("first_name", "Bob", "[SUBSTITUTE_FIRST_NAME_1]")])
_SHARED = _maps([("city", "Paris", "Lyon"), ("city", "Berlin", "Lyon")])
_SHARED_RUN = _maps([("city", "Paris", "Lyon"), ("city", "Berlin", "[SUBSTITUTE_CITY_1]")])
_SHARED_LABELS = _maps([("first_name", "Jordan", "Morgan"), ("last_name", "Smith", "Morgan")])
_SHARED_LABELS_RUN = _maps([("first_name", "Jordan", "Morgan"), ("last_name", "Smith", "[SUBSTITUTE_LAST_NAME_1]")])
_SHARED_THREE = _maps([("city", "Paris", "Lyon"), ("city", "Berlin", "Lyon"), ("city", "Rome", "Lyon")])
_SHARED_THREE_RUN = _maps(
    [("city", "Paris", "Lyon"), ("city", "Berlin", "[SUBSTITUTE_CITY_1]"), ("city", "Rome", "[SUBSTITUTE_CITY_2]")]
)
_SAME_VALUE_LABELS = _maps([("first_name", "Jordan", "Alex"), ("last_name", "Jordan", "Alex")])
_REAL_VALUE = _maps([("city", "Paris", "London"), ("city", "London", "Berlin")])
_REAL_VALUE_FOLDED = _maps([("city", "Paris", "[SUBSTITUTE_CITY_1]"), ("city", "London", "Berlin")])
_SELF = _maps([("city", "Paris", "Paris")])
_SELF_FOLDED = _maps([("city", "Paris", "[SUBSTITUTE_CITY_1]")])
_UNMAPPED = _maps([("first_name", "Alice", "Maya")])
_UNMAPPED_FOLDED = _maps([("first_name", "Alice", "[SUBSTITUTE_FIRST_NAME_1]")])
_DOTLESS = _maps([("first_name", "Ayşe", "Yıldız"), ("first_name", "AYŞE", "Can"), ("first_name", "YILDIZ", "Deniz")])
# "Yıldız" is the record's value "YILDIZ" under the value key (the dotless ı folds to "i"), so it is refused.
_DOTLESS_FOLDED = _maps(
    [
        ("first_name", "Ayşe", "[SUBSTITUTE_FIRST_NAME_1]"),
        ("first_name", "AYŞE", "[SUBSTITUTE_FIRST_NAME_1]"),
        ("first_name", "YILDIZ", "Deniz"),
    ]
)
_RUN_VARIANT = _maps(
    [("first_name", "Alice", "Maya")],
    [("first_name", "Ann", "Mia"), ("first_name", "ALICE", "NORA"), ("first_name", "MAYA", "LENA")],
)


@pytest.mark.parametrize(
    ("maps", "record", "run", "requested"),
    [
        (*row, None)
        for row in [
            (_ACME_TWICE, _ACME_TWICE, _maps([("company", "Acme", "Nova")], [("company", "Acme", "Nova")])),
            (_CASE, *[_maps([("person", "John Smith", "Mark Lee"), ("person", "JOHN SMITH", "MARK LEE")])] * 2),
            (_NNBSP, *[_maps([("person", "John Smith", "Mark Lee"), ("person", "John\u202fsmith", "Mark Lee")])] * 2),
            (_TWO_LABELS, _TWO_LABELS, _TWO_LABELS),
            (_ANN_TWICE, _ANN_TWICE, _maps([("first_name", "Ann", "Bea")], [("first_name", "Ann", "Bea")])),
            (_COLLISION, _COLLISION, _COLLISION_RUN),
            (_CROSS_KEY, _CROSS_KEY, _CROSS_KEY_RUN),
            (_SINGLE, _SINGLE, _SINGLE),
            (_VARIANT, *[_VARIANT_FOLDED] * 2),
            (_RUN_VARIANT, _RUN_VARIANT, _RUN_VARIANT),
            (_DOTLESS, _DOTLESS_FOLDED, _DOTLESS_FOLDED),
            (_SAME_OWN, _SAME_OWN, _SAME_OWN_FOLDED),
            (_NEWCOMER_FIRST, _NEWCOMER_FIRST, _NEWCOMER_FIRST_RUN),
            (_HOLDER_AFTER, _HOLDER_AFTER, _HOLDER_AFTER_FOLDED),
            (_SHARED, _SHARED, _SHARED_RUN),
            (_SHARED_LABELS, _SHARED_LABELS, _SHARED_LABELS_RUN),
            (_SHARED_THREE, _SHARED_THREE, _SHARED_THREE_RUN),
            (_SAME_VALUE_LABELS, _SAME_VALUE_LABELS, _SAME_VALUE_LABELS),
            (_REAL_VALUE, *[_REAL_VALUE_FOLDED] * 2),
            (_SELF, *[_SELF_FOLDED] * 2),
        ]
    ]
    + [(_UNMAPPED, *[_UNMAPPED_FOLDED] * 2, [{"Alice", "Maya"}])],
    ids=[
        "cross-record",
        "case",
        "nnbsp",
        "two-labels",
        "first-name",
        "collision",
        "cross-key",
        "single",
        "variant",
        "run-variant",
        "dotless-i",
        "same-own",
        "newcomer-first",
        "holder-fallback-after-proposer",
        "shared-substitute",
        "shared-across-labels",
        "shared-by-three",
        "same-value-two-labels",
        "substitute-is-real-value",
        "substitute-is-own-value",
        "unmapped-entity",
    ],
)
def test_fold_replacement_maps(
    maps: list[dict], record: list[dict], run: list[dict], requested: list[set[str]] | None
) -> None:
    assert _fold_replacement_maps(maps, "record", requested) == record
    assert _fold_replacement_maps(maps, "run", requested) == run


@pytest.mark.parametrize("consistency", ["record", "run"])
def test_fold_never_emits_a_colliding_substitute(consistency: Literal["record", "run"]) -> None:
    rng = random.Random(20261106)
    names = ["Ayşe", "Yıldız", "İsmail", "Irmak", "ılgın", "Maya", "Alice", "Lena"]

    def variant(name: str) -> str:
        cased = rng.choice([name, name.upper(), name.lower(), name.title()])
        return rng.choice(["", " "]) + cased.replace("a", rng.choice(["a", "A"])) + rng.choice(["", "  "])

    maps = [
        {
            "replacements": [
                {
                    "label": rng.choice(["first_name", "city"]),
                    "original": variant(o),
                    "synthetic": variant(rng.choice(names)),
                }
                for o in rng.choices(names, k=rng.randint(1, 6))
            ]
        }
        for _ in range(300)
    ]
    unmapped = [{variant(o) for o in rng.choices(names, k=rng.randint(0, 2))} for _ in maps]
    run_wide: dict[str, set[tuple[str, str]]] = {}
    for raw, extra, out in zip(maps, unmapped, _fold_replacement_maps(maps, consistency, unmapped), strict=True):
        originals = {_fold(e["original"]) for e in raw["replacements"]} | {_fold(v) for v in extra}
        by_value: dict[str, set[tuple[str, str]]] = {}
        for e in out["replacements"]:
            value = _fold(e["synthetic"])
            assert value not in originals, (raw, out)
            by_value.setdefault(value, set()).add((e["label"], _fold(e["original"])))
        assert consistency == "record" or all(len({k[1] for k in keys}) == 1 for keys in by_value.values()), (raw, out)
        for value, keys in by_value.items():
            run_wide.setdefault(value, set()).update(keys)
    if consistency == "run":
        assert all(len({k[1] for k in keys}) == 1 for keys in run_wide.values()), run_wide


_FALLBACKS = _maps(
    [("first_name", "Alice", "Maya"), ("first_name", "ALICE", "NORA"), ("first_name", "Bob", "Maya")],
    [("city", "Paris", "Lyon"), ("city", "LYON", "Nice")],
)
_FALLBACK_COUNTS_RECORD = {"city": {"placeholder_protected": 1}, "first_name": {"own": 1}}
_FALLBACK_COUNTS = {"city": {"placeholder_protected": 1}, "first_name": {"own": 1, "placeholder_taken": 1}}
# Records 1 and 2 propose one substitute for different names; record 3 repeats record 2's name. In run mode Bob
# falls back to a run-wide placeholder once and record 3 reuses it without a new count.
_REUSED = _maps([("first_name", "Alice", "Maya")], [("first_name", "Bob", "Maya")], [("first_name", "Bob", "Zed")])


@pytest.mark.parametrize(
    ("maps", "expected"),
    [
        (_FALLBACKS, {"record": (5, 1, _FALLBACK_COUNTS_RECORD), "run": (5, 2, _FALLBACK_COUNTS)}),
        (_REUSED, {"record": (3, 0, {}), "run": (3, 1, {"first_name": {"placeholder_taken": 1}})}),
    ],
    ids=["within_record", "across_records"],
)
@pytest.mark.parametrize("measured", [True, False])
@pytest.mark.parametrize("consistency", ["record", "run"])
def test_generate_map_only_records_fold_fallbacks(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
    consistency: Literal["record", "run"],
    measured: bool,
    maps: list[dict],
    expected: dict[str, tuple[int, int, dict]],
) -> None:
    entities = [
        {"entities_by_value": [{"value": e["original"], "labels": [e["label"]]} for e in m["replacements"]]}
        for m in maps
    ]
    texts = [str(i) for i in range(len(maps))]
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame(
            {
                COL_TEXT: texts,
                COL_ENTITIES_BY_VALUE: entities,
                "tagged_text": texts,
                "_anonymizer_row_order": list(range(len(maps))),
                COL_REPLACEMENT_MAP: maps,
            }
        ),
        failed_records=[],
    )
    input_df = pd.DataFrame({COL_TEXT: texts, COL_ENTITIES_BY_VALUE: entities, "tagged_text": texts})
    with measurement_session() if measured else nullcontext() as collector:
        result = LlmReplaceWorkflow(adapter=adapter).generate_map_only(
            input_df,
            model_configs=stub_model_configs,
            selected_models=stub_replace_model_selection,
            consistency=consistency,
        )

    assert result.dataframe[COL_REPLACEMENT_MAP].tolist() == _fold_replacement_maps(maps, consistency)
    if collector is None:
        return
    [stage] = [r for r in collector.records if r.get("stage") == "LlmReplaceWorkflow.fold"]
    entry_count, with_placeholder, fallback_counts = expected[consistency]
    assert {k: stage[k] for k in ("consistency", "input_row_count", "entry_count", "records_with_placeholder")} == {
        "consistency": consistency,
        "input_row_count": len(maps),
        "entry_count": entry_count,
        "records_with_placeholder": with_placeholder,
    }
    assert stage["fallback_counts"] == fallback_counts


@pytest.mark.parametrize("consistency", ["record", "run"])
def test_generate_map_only_records_fold_when_no_row_has_entities(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
    consistency: Literal["record", "run"],
) -> None:
    adapter = Mock()
    input_df = pd.DataFrame({COL_TEXT: ["a", "b"], COL_ENTITIES_BY_VALUE: [{"entities_by_value": []}] * 2})
    with measurement_session() as collector:
        result = LlmReplaceWorkflow(adapter=adapter).generate_map_only(
            input_df,
            model_configs=stub_model_configs,
            selected_models=stub_replace_model_selection,
            consistency=consistency,
        )

    adapter.run_workflow.assert_not_called()
    assert result.failed_records == []
    assert result.source_positions == (0, 1)
    assert result.dataframe[COL_REPLACEMENT_MAP].tolist() == [{"replacements": []}] * 2
    [stage] = [r for r in collector.records if r.get("stage") == "LlmReplaceWorkflow.fold"]
    assert {k: stage[k] for k in ("consistency", "input_row_count", "entry_count", "records_with_placeholder")} == {
        "consistency": consistency,
        "input_row_count": 2,
        "entry_count": 0,
        "records_with_placeholder": 0,
    }
    assert stage["fallback_counts"] == {}


def test_the_fold_counts_each_placeholder_cause() -> None:
    """Alice's proposal is her own original, Carol's is the substitute Bob took, and Dave's is free in the call but
    held by another value in the Session: one placeholder each, under its own cause."""
    from collections import Counter

    from anonymizer.engine.replace.llm_replace_workflow import _fold_replacement_maps

    maps = _maps(
        [("first_name", "Alice", "Alice"), ("first_name", "Bob", "Maya")],
        [("first_name", "Carol", "Maya"), ("first_name", "Dave", "Zed")],
    )
    view = SessionView(SessionMode(True, False), 1, {(BY_VALUE, "first_name", "eve"): "Zed"})
    tally: Counter[tuple[str, ...]] = Counter()
    _fold_replacement_maps(maps, "run", None, tally, view, [])
    placeholders = {key[-1]: n for key, n in tally.items() if key[-1].startswith("placeholder_")}
    assert placeholders == {"placeholder_protected": 1, "placeholder_taken": 1, "placeholder_session": 1}


# A value detected under two labels is shown to the model with its labels joined ("Jordan (first_name, last_name)").
_TWO_LABEL_ENTITIES = {"entities_by_value": [{"value": "Jordan", "labels": ["first_name", "last_name"]}]}
_FILLED = [
    {"original": "Jordan", "label": "first_name", "synthetic": "Alex"},
    {"original": "Jordan", "label": "last_name", "synthetic": "Alex"},
]


@pytest.mark.parametrize(
    ("replacements", "expected"),
    [
        ([{"original": "Jordan", "label": "first_name, last_name", "synthetic": "Alex"}], _FILLED),
        # The Rewrite fill matches the exact original only, so a case variant fills nothing.
        ([{"original": "jordan", "label": "person", "synthetic": "Alex"}], []),
        ([{"original": "Jordan", "label": "first_name", "synthetic": "Alex"}], _FILLED),
        (
            [
                {"original": "JORDAN", "label": "person", "synthetic": "Alex"},
                {"original": "jordan", "label": "person", "synthetic": "Sam"},
            ],
            [],
        ),
        (
            [
                {"original": "Jordan", "label": "person", "synthetic": "Sam"},
                {"original": "Jordan", "label": "last_name", "synthetic": "Alex"},
                {"original": "Jordan", "label": "last_name", "synthetic": "Lee"},
            ],
            [_FILLED[1], _FILLED[0]],
        ),
        (
            [
                {"original": "Jordan", "label": "first_name", "synthetic": "Alex"},
                {"original": "Jordan", "label": "last_name", "synthetic": "Reed"},
            ],
            [_FILLED[0], {**_FILLED[1], "synthetic": "Reed"}],
        ),
    ],
    ids=[
        "joined-label",
        "folded-original",
        "single-entry",
        "first-folded-match",
        "same-value-before-folded",
        "exact-pair-wins",
    ],
)
@pytest.mark.parametrize("consistency", ["record", "run"])
def test_generate_map_only_fills_every_label_of_a_value(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
    consistency: Literal["record", "run"],
    replacements: list[dict[str, str]],
    expected: list[dict[str, str]],
) -> None:
    text = "Jordan Jordan"
    adapter = Mock()
    adapter.run_workflow.return_value = positional_run_result(
        dataframe=pd.DataFrame(
            {
                COL_TEXT: [text],
                COL_ENTITIES_BY_VALUE: [_TWO_LABEL_ENTITIES],
                "tagged_text": [text],
                "_anonymizer_row_order": [0],
                COL_REPLACEMENT_MAP: [{"replacements": replacements}],
            }
        ),
        failed_records=[],
    )
    input_df = pd.DataFrame({COL_TEXT: [text], COL_ENTITIES_BY_VALUE: [_TWO_LABEL_ENTITIES], "tagged_text": [text]})
    result = LlmReplaceWorkflow(adapter=adapter).generate_map_only(
        input_df,
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
        consistency=consistency,
    )
    assert result.dataframe[COL_REPLACEMENT_MAP].tolist() == [{"replacements": expected}]


def test_fold_record_mode_does_not_block_a_key_on_its_own_value() -> None:
    maps = _maps([("last_name", "Jordan", "Alex"), ("first_name", "Jordan", "Alex"), ("first_name", "JORDAN", "Bob")])

    assert [e["synthetic"] for e in _fold_replacement_maps(maps, "record")[0]["replacements"]] == [
        "Alex",
        "Alex",
        "ALEX",
    ]


@pytest.mark.parametrize(
    ("replacements", "expected"),
    [
        ([{"original": "Jordan", "label": "first_name", "synthetic": "Alex"}], [_FILLED[0]]),
        ([{"original": "Jordan", "label": "first_name, last_name", "synthetic": "Alex"}], []),
    ],
    ids=["single-entry", "joined-label"],
)
def test_substitute_filter_does_not_fill_from_another_label(
    replacements: list[dict[str, str]], expected: list[dict[str, str]]
) -> None:
    """Substitute retries an unfilled pair rather than filling it locally (with Unicode reconciliation on)."""
    filtered = _filter_replacement_map_to_input_entities(
        raw_map={"replacements": replacements},
        parsed_entities=EntitiesByValueSchema.from_raw(_TWO_LABEL_ENTITIES),
        retry_unfilled=True,
    )
    assert filtered == {"replacements": expected}


def test_unicode_whitespace_reconcile_log_omits_record_id(
    caplog: pytest.LogCaptureFixture,
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    """The reconcile DEBUG line gives a count but never the caller's record id."""
    entities = {"entities_by_value": [{"value": "Alice Smith", "labels": ["full_name"]}]}
    replacement = {"original": "Alice Smith", "label": "full_name", "synthetic": "Carol Jones"}

    def run_workflow(dataframe: pd.DataFrame, **_: object) -> WorkflowRunResult:
        output = dataframe.copy()
        output[COL_REPLACEMENT_MAP] = [{"replacements": [replacement]}] * len(output)
        return positional_run_result(dataframe=output, failed_records=[])

    adapter = Mock()
    adapter.run_workflow.side_effect = run_workflow
    input_df = pd.DataFrame(
        {
            RECORD_ID_COLUMN: ["john-doe-medical-123"],
            COL_TEXT: ["Alice Smith called."],
            COL_ENTITIES_BY_VALUE: [entities],
        }
    )

    with caplog.at_level(logging.DEBUG, logger="anonymizer"):
        result = LlmReplaceWorkflow(adapter=adapter).generate_validated_maps(
            input_df, model_configs=stub_model_configs, selected_models=stub_replace_model_selection
        )

    assert "Replacement map matched folded originals" in caplog.text
    assert "reconciled=1" in caplog.text
    assert "john-doe-medical-123" not in caplog.text
    _assert_no_pii_in_logs(caplog, extra_secrets=("Alice", "Carol Jones"))
    assert result.dataframe[COL_REPLACEMENT_MAP].iloc[0]["replacements"][0]["synthetic"] == "Carol Jones"


def test_map_log_lines_omit_model_written_labels(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With entity_labels unset an augmenter label is model text; neither map log line may print it."""
    label = "alice smith"
    entities = {
        "entities_by_value": [
            {"value": "Bob Jones", "labels": [label]},
            {"value": "Carol", "labels": [label]},
        ]
    }
    calls: list[pd.DataFrame] = []

    def run_workflow(dataframe: pd.DataFrame, **_: object) -> WorkflowRunResult:
        calls.append(dataframe.copy())
        output = dataframe.copy()
        if len(calls) == 1:
            replacements = [{"original": "Bob Jones", "label": label, "synthetic": "Noah Smith"}]
        else:
            replacements = [
                {"original": "Bob Jones", "label": label, "synthetic": "Noah Smith"},
                {"original": "Carol", "label": label, "synthetic": "Maya"},
            ]
        output[COL_REPLACEMENT_MAP] = [{"replacements": replacements}] * len(output)
        return positional_run_result(dataframe=output, failed_records=[])

    adapter = Mock()
    adapter.run_workflow.side_effect = run_workflow
    input_df = pd.DataFrame(
        {RECORD_ID_COLUMN: ["r1"], COL_TEXT: ["Bob Jones met Carol."], COL_ENTITIES_BY_VALUE: [entities]}
    )

    with caplog.at_level(logging.DEBUG, logger="anonymizer"):
        result = LlmReplaceWorkflow(adapter=adapter).generate_validated_maps(
            input_df, model_configs=stub_model_configs, selected_models=stub_replace_model_selection
        )

    assert len(calls) == 2
    assert result.failed_records == []
    assert "Replacement map matched folded originals" in caplog.text
    assert "Substitution maps incomplete" in caplog.text
    assert label not in caplog.text.lower()


def _pair_frame(tagged_text: str = "Alice met Bob.") -> pd.DataFrame:
    return pd.DataFrame(
        {
            RECORD_ID_COLUMN: ["r1"],
            COL_TEXT: ["Alice met Bob."],
            COL_TAGGED_TEXT: [tagged_text],
            COL_ENTITIES_BY_VALUE: [
                {"entities_by_value": [{"value": v, "labels": ["first_name"]} for v in ("Alice", "Bob")]}
            ],
        }
    )


class _PairAdapter:
    """A stub ``run_workflow`` answering Alice on the first call and Bob on the retry; it keeps each request."""

    def __init__(self, run_config: object = None) -> None:
        self.requests: list[tuple[str, dict[str, object]]] = []
        self.run_config = run_config

    def run_workflow(self, dataframe: pd.DataFrame, *, columns: list, **_: object) -> WorkflowRunResult:
        call = len(self.requests)
        self.requests.append((columns[0].prompt, dataframe.iloc[0].to_dict()))
        entry = (
            {"original": "Alice", "label": "first_name", "synthetic": "M" * 400}
            if call == 0
            else {"original": "Bob", "label": "first_name", "synthetic": "Noah"}
        )
        output = dataframe.copy()
        output[COL_REPLACEMENT_MAP] = [{"replacements": [entry]}] * len(output)
        return positional_run_result(dataframe=output, failed_records=[])


def test_a_pair_retry_request_over_the_prompt_limit_fails_its_record_with_the_retry_reason(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    session = SessionView(SessionMode(True, False), 1, {})
    measured = _PairAdapter()
    LlmReplaceWorkflow(adapter=cast(NddAdapter, measured)).generate_validated_maps(
        _pair_frame(), model_configs=stub_model_configs, selected_models=stub_replace_model_selection, session=session
    )
    first, retry = (rendered_prompt_chars(prompt, row) for prompt, row in measured.requests)
    assert first is not None and retry is not None and retry > first

    adapter = _PairAdapter()
    result = LlmReplaceWorkflow(adapter=cast(NddAdapter, adapter), max_prompt_chars=retry - 1).generate_validated_maps(
        _pair_frame(), model_configs=stub_model_configs, selected_models=stub_replace_model_selection, session=session
    )

    assert len(adapter.requests) == 1
    assert result.dataframe.empty
    assert [(f.record_id, f.step, f.reason) for f in result.failed_records] == [
        (
            "r1",
            FailureStep.REPLACE_MAP_GENERATION,
            f"Replacement map retry request too long: the record has 14 characters and its prompt renders to "
            f"{retry:,} characters, over the {retry - 1:,}-character prompt limit; the record is too long for one "
            "map request",
        )
    ]


@pytest.mark.parametrize("keep_scalar_strings", [False, True], ids=["coerced", "kept"])
def test_the_map_request_is_measured_as_the_run_config_prepares_it(
    keep_scalar_strings: bool,
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    # "1.10" renders one character longer when scalar strings are kept; the cap sits between the two sizes.
    measured = _PairAdapter()
    LlmReplaceWorkflow(adapter=cast(NddAdapter, measured)).generate_map_only(
        _pair_frame("1.10"), model_configs=stub_model_configs, selected_models=stub_replace_model_selection
    )
    prompt, row = measured.requests[0]
    coerced = rendered_prompt_chars(prompt, row)
    assert coerced is not None and rendered_prompt_chars(prompt, row, keep_scalar_strings=True) == coerced + 1

    adapter = _PairAdapter(RunConfig(keep_template_scalar_strings=keep_scalar_strings))
    result = LlmReplaceWorkflow(adapter=cast(NddAdapter, adapter), max_prompt_chars=coerced).generate_map_only(
        _pair_frame("1.10"), model_configs=stub_model_configs, selected_models=stub_replace_model_selection
    )

    assert len(adapter.requests) == (0 if keep_scalar_strings else 1)
    assert [f.record_id for f in result.failed_records] == (["r1"] if keep_scalar_strings else [])


def test_the_native_rendering_engine_sends_a_map_request_over_the_limit(
    stub_model_configs: list[ModelConfig], stub_replace_model_selection: ReplaceModelSelection
) -> None:
    adapter = _PairAdapter(RunConfig(jinja_rendering_engine=JinjaRenderingEngine.NATIVE))
    result = LlmReplaceWorkflow(adapter=cast(NddAdapter, adapter), max_prompt_chars=10).generate_map_only(
        _pair_frame(), model_configs=stub_model_configs, selected_models=stub_replace_model_selection
    )

    assert len(adapter.requests) == 1
    assert result.failed_records == []
