# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pandas as pd
import pytest
from pydantic import ValidationError

from anonymizer.config.models import EvaluateModelSelection
from anonymizer.engine.constants import (
    COL_REPLACEMENT_MAP,
    COL_TYPE_FIDELITY_INVALID_REPLACEMENTS,
    COL_TYPE_FIDELITY_JUDGE,
    COL_TYPE_FIDELITY_VALID,
)
from anonymizer.engine.evaluation.replace.replace_judge import replacement_pairs
from anonymizer.engine.evaluation.replace.type_fidelity_judge import (
    TypeFidelityJudgeWorkflow,
    TypeFidelityJudgmentSchema,
    _judge_prompt,
    _label_examples_for_judge,
)
from anonymizer.engine.workflow_columns.evaluation.judge.config import JudgeColumnConfig, JudgeKind

_flatten_judgment = TypeFidelityJudgeWorkflow._flatten_judgment

# ---------------------------------------------------------------------------
# Tests: _judge_prompt
# ---------------------------------------------------------------------------


def test_judge_prompt_uses_xml_sections() -> None:
    prompt = _judge_prompt()
    for tag in (
        "scope",
        "replacements",
        "reference_label_examples",
        "task",
        "class_membership_rules",
        "format_type_rules",
        "edge_cases",
        "output_rules",
    ):
        assert f"<{tag}>" in prompt
        assert f"</{tag}>" in prompt


def test_judge_prompt_iterates_replacement_triples() -> None:
    prompt = _judge_prompt()
    assert "for entry in _replacements_for_type_fidelity_judge" in prompt
    assert "entry.original" in prompt
    assert "entry.label" in prompt
    assert "entry.synthetic" in prompt


def test_judge_prompt_disambiguates_from_neighbouring_metrics() -> None:
    """Prompt must call out that semantic attributes and cross-entity consistency are
    OUT of scope, otherwise the judge will silently penalize valid replacements."""
    prompt = _judge_prompt()
    assert "DIFFERENT metric" in prompt
    assert "gender of a name" in prompt
    assert "city/state" in prompt


# ---------------------------------------------------------------------------
# Tests: helpers
# ---------------------------------------------------------------------------


def test_replacements_for_judge_flattens_dict_form() -> None:
    raw = {
        "replacements": [
            {"original": "Alice", "label": "first_name", "synthetic": "Maya"},
            {"original": "Acme", "label": "company_name", "synthetic": "NovaCorp"},
        ]
    }
    assert replacement_pairs(raw) == [
        {"original": "Alice", "label": "first_name", "synthetic": "Maya"},
        {"original": "Acme", "label": "company_name", "synthetic": "NovaCorp"},
    ]


def test_replacements_for_judge_accepts_json_string() -> None:
    payload = '{"replacements":[{"original":"Alice","label":"first_name","synthetic":"Maya"}]}'
    assert replacement_pairs(payload) == [{"original": "Alice", "label": "first_name", "synthetic": "Maya"}]


def test_replacements_for_judge_returns_empty_for_malformed() -> None:
    assert replacement_pairs(None) == []
    assert replacement_pairs("not json") == []
    assert replacement_pairs(42) == []
    assert replacement_pairs({"replacements": "oops"}) == []


def test_label_examples_for_judge_only_includes_labels_in_replacements() -> None:
    examples_json = _label_examples_for_judge([{"original": "Alice", "label": "first_name", "synthetic": "Maya"}])
    assert "first_name" in examples_json
    assert "ssn" not in examples_json


def test_label_examples_for_judge_empty_when_no_replacements() -> None:
    assert _label_examples_for_judge([]) == "{}"


# ---------------------------------------------------------------------------
# Tests: _flatten_judgment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("all_valid", "invalid_replacements", "accepted"),
    [
        (True, None, True),
        (True, [], True),
        (
            True,
            [
                {
                    "original": "Alice",
                    "label": "first_name",
                    "synthetic": "[REDACTED]",
                    "reasoning": "placeholder, not a person name",
                }
            ],
            False,
        ),
        (False, None, False),
        (False, [], False),
        (
            False,
            [
                {
                    "original": "Alice",
                    "label": "first_name",
                    "synthetic": "[REDACTED]",
                    "reasoning": "placeholder, not a person name",
                }
            ],
            True,
        ),
    ],
)
def test_judgment_schema_normalizes_positive_null_and_enforces_verdict_consistency(
    all_valid: bool,
    invalid_replacements: list[dict[str, str]] | None,
    accepted: bool,
) -> None:
    payload = {"all_valid": all_valid, "invalid_replacements": invalid_replacements}
    if not accepted:
        with pytest.raises(ValidationError):
            TypeFidelityJudgmentSchema.model_validate(payload)
        return

    judgment = TypeFidelityJudgmentSchema.model_validate(payload)
    assert judgment.model_dump()["invalid_replacements"] == (invalid_replacements or [])


def test_flatten_judgment_all_valid_path() -> None:
    valid, invalid = _flatten_judgment({"all_valid": True, "invalid_replacements": []})
    assert valid is True
    assert invalid == []


def test_flatten_judgment_returns_invalid_entries() -> None:
    raw = {
        "all_valid": False,
        "invalid_replacements": [
            {
                "original": "Alice",
                "label": "first_name",
                "synthetic": "[REDACTED]",
                "reasoning": "class membership: placeholder, not a person name",
            },
        ],
    }
    valid, invalid = _flatten_judgment(raw)
    assert valid is False
    assert invalid == [
        {
            "original": "Alice",
            "label": "first_name",
            "synthetic": "[REDACTED]",
            "reasoning": "class membership: placeholder, not a person name",
        }
    ]


def test_flatten_judgment_accepts_pydantic_model() -> None:
    payload = TypeFidelityJudgmentSchema(all_valid=True, invalid_replacements=[])
    valid, invalid = _flatten_judgment(payload)
    assert valid is True
    assert invalid == []


def test_flatten_judgment_none_returns_unavailable_sentinel() -> None:
    assert _flatten_judgment(None) == (None, [])


def test_flatten_judgment_malformed_returns_unavailable_sentinel() -> None:
    assert _flatten_judgment("not json") == (None, [])
    assert _flatten_judgment(42) == (None, [])
    assert _flatten_judgment({"missing": "all_valid"}) == (None, [])


# ---------------------------------------------------------------------------
# Tests: TypeFidelityJudgeWorkflow.evaluate
# ---------------------------------------------------------------------------


def _map_payload(items: list[dict]) -> dict:
    return {"replacements": items}


def test_evaluate_short_circuits_when_no_replacements(
    stub_evaluate_model_selection: EvaluateModelSelection,
) -> None:
    df = pd.DataFrame({COL_REPLACEMENT_MAP: [_map_payload([])]})

    class _UnusedAdapter:
        def run_workflow(self, *args, **kwargs):  # pragma: no cover - should not be called
            raise AssertionError("run_workflow should not be called when there are no replacements")

    wf = TypeFidelityJudgeWorkflow(adapter=_UnusedAdapter())
    result = wf.evaluate(df, model_configs=[], selected_models=stub_evaluate_model_selection)
    assert result.failed_records == []
    assert bool(result.dataframe[COL_TYPE_FIDELITY_VALID].iloc[0]) is True
    assert result.dataframe[COL_TYPE_FIDELITY_INVALID_REPLACEMENTS].iloc[0] == []


def test_evaluate_invokes_adapter_with_correct_alias_and_schema(
    stub_evaluate_model_selection: EvaluateModelSelection,
) -> None:
    df = pd.DataFrame(
        {
            COL_REPLACEMENT_MAP: [
                _map_payload(
                    [
                        {"original": "Alice", "label": "first_name", "synthetic": "Maya"},
                        {"original": "alice@x.com", "label": "email", "synthetic": "not-an-email"},
                    ]
                )
            ]
        }
    )

    captured: dict = {}

    class _StubAdapter:
        def run_workflow(self, frame, *, model_configs, columns, workflow_name, preview_num_records=None):
            captured["columns"] = columns
            captured["workflow_name"] = workflow_name
            out = frame.copy()
            out[COL_TYPE_FIDELITY_JUDGE] = [
                {
                    "all_valid": False,
                    "invalid_replacements": [
                        {
                            "original": "alice@x.com",
                            "label": "email",
                            "synthetic": "not-an-email",
                            "reasoning": "format: missing '@' and domain",
                        }
                    ],
                }
            ]

            class _Result:
                dataframe = out
                failed_records: list = []
                source_positions = tuple(range(len(dataframe)))
                observed_requests = None

            return _Result()

    wf = TypeFidelityJudgeWorkflow(adapter=_StubAdapter())
    result = wf.evaluate(df, model_configs=[], selected_models=stub_evaluate_model_selection)

    assert captured["workflow_name"] == "replace-type-fidelity-judge"
    col = captured["columns"][0]
    assert isinstance(col, JudgeColumnConfig)
    assert col.name == COL_TYPE_FIDELITY_JUDGE
    assert col.model_alias == stub_evaluate_model_selection.replace_type_fidelity_judge
    assert col.judge_kind == JudgeKind.TYPE_FIDELITY.value

    assert bool(result.dataframe[COL_TYPE_FIDELITY_VALID].iloc[0]) is False
    invalid = result.dataframe[COL_TYPE_FIDELITY_INVALID_REPLACEMENTS].iloc[0]
    assert invalid == [
        {
            "original": "alice@x.com",
            "label": "email",
            "synthetic": "not-an-email",
            "reasoning": "format: missing '@' and domain",
        }
    ]


def test_evaluate_preserves_row_order_when_mixing_empty_and_populated_maps(
    stub_evaluate_model_selection: EvaluateModelSelection,
) -> None:
    df = pd.DataFrame(
        {
            COL_REPLACEMENT_MAP: [
                _map_payload([]),
                _map_payload([{"original": "Alice", "label": "first_name", "synthetic": "Maya"}]),
            ]
        }
    )

    class _StubAdapter:
        def run_workflow(self, frame, *, model_configs, columns, workflow_name, preview_num_records=None):
            out = frame.copy()
            out[COL_TYPE_FIDELITY_JUDGE] = [{"all_valid": True, "invalid_replacements": []}]

            class _Result:
                dataframe = out
                failed_records: list = []
                source_positions = tuple(range(len(dataframe)))
                observed_requests = None

            return _Result()

    wf = TypeFidelityJudgeWorkflow(adapter=_StubAdapter())
    result = wf.evaluate(df, model_configs=[], selected_models=stub_evaluate_model_selection)

    assert [bool(v) for v in result.dataframe[COL_TYPE_FIDELITY_VALID]] == [True, True]


def test_evaluate_marks_unavailable_for_malformed_payload(
    stub_evaluate_model_selection: EvaluateModelSelection,
) -> None:
    df = pd.DataFrame(
        {COL_REPLACEMENT_MAP: [_map_payload([{"original": "Alice", "label": "first_name", "synthetic": "Maya"}])]}
    )

    class _StubAdapter:
        def run_workflow(self, frame, *, model_configs, columns, workflow_name, preview_num_records=None):
            out = frame.copy()
            out[COL_TYPE_FIDELITY_JUDGE] = ["not json"]

            class _Result:
                dataframe = out
                failed_records: list = []
                source_positions = tuple(range(len(dataframe)))
                observed_requests = None

            return _Result()

    wf = TypeFidelityJudgeWorkflow(adapter=_StubAdapter())
    result = wf.evaluate(df, model_configs=[], selected_models=stub_evaluate_model_selection)

    assert result.dataframe[COL_TYPE_FIDELITY_VALID].iloc[0] is None
    assert result.dataframe[COL_TYPE_FIDELITY_INVALID_REPLACEMENTS].iloc[0] == []
