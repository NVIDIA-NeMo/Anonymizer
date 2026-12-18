# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
from typing import Literal
from unittest.mock import Mock

import pandas as pd
import pytest
from data_designer.config.models import ModelConfig

from anonymizer.config.models import ReplaceModelSelection
from anonymizer.config.replace_strategies import Substitute
from anonymizer.engine.constants import (
    COL_ENTITIES_BY_VALUE,
    COL_ENTITIES_FOR_REPLACE,
    COL_FINAL_ENTITIES,
    COL_REPLACED_TEXT,
    COL_REPLACEMENT_MAP,
    COL_REPLACEMENT_RETRY_CONTEXT,
    COL_TAGGED_TEXT,
    COL_TEXT,
)
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.ndd.adapter import RECORD_ID_COLUMN, FailedRecord, WorkflowRunResult
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow
from anonymizer.engine.replace.replace_runner import ReplacementWorkflow
from anonymizer.engine.row_partitioning import ROW_ORDER_COL
from tests.engine.slot_answers import by_id

_ALICE = {"original": "Alice", "label": "first_name", "synthetic": "Maya"}
_BOB = {"original": "Bob", "label": "first_name", "synthetic": "Noah"}


def _input_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            RECORD_ID_COLUMN: ["partial", "complete", "empty"],
            COL_TEXT: ["Alice sees Bob.", "Bob sees Bob.", "No entities."],
            COL_TAGGED_TEXT: ["Alice sees Bob.", "Bob sees Bob.", "No entities."],
            COL_FINAL_ENTITIES: [
                {
                    "entities": [
                        {"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5},
                        {"value": "Bob", "label": "first_name", "start_position": 11, "end_position": 14},
                    ]
                },
                {
                    "entities": [
                        {"value": "Bob", "label": "first_name", "start_position": 0, "end_position": 3},
                        {"value": "Bob", "label": "first_name", "start_position": 9, "end_position": 12},
                    ]
                },
                {"entities": []},
            ],
            COL_ENTITIES_BY_VALUE: [
                {
                    "entities_by_value": [
                        {"value": "Alice", "labels": ["first_name"]},
                        {"value": "Bob", "labels": ["first_name"]},
                    ]
                },
                {"entities_by_value": [{"value": "Bob", "labels": ["first_name"]}]},
                {"entities_by_value": []},
            ],
        }
    )


@pytest.mark.parametrize(
    "extra_entry",
    [
        pytest.param(None, id="omitted"),
        pytest.param(dict(_ALICE), id="duplicate-entry"),
        pytest.param({**_BOB, "original": "Unrequested"}, id="unrequested-original"),
        pytest.param({**_BOB, "original": "bob"}, id="original-case"),
        pytest.param({**_BOB, "label": "name"}, id="wrong-label"),
    ],
)
def test_incomplete_maps_retry_missing_pairs_and_preserve_accepted_mappings(
    extra_entry: dict[str, str] | None,
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls: list[pd.DataFrame] = []

    def generate(frame: pd.DataFrame, **_: object) -> WorkflowRunResult:
        calls.append(frame.copy(deep=True))
        output = frame.copy()
        if len(calls) == 1:
            output[COL_REPLACEMENT_MAP] = [
                {"replacements": [_ALICE, *([extra_entry] if extra_entry is not None else [])]}
                if record_id == "partial"
                else {"replacements": [_BOB]}
                for record_id in frame[RECORD_ID_COLUMN]
            ]
        else:
            output[COL_REPLACEMENT_MAP] = [
                {"replacements": [_BOB, {**_ALICE, "synthetic": "Changed"}]} for _ in range(len(output))
            ]
        return WorkflowRunResult(dataframe=by_id(output), failed_records=[])

    adapter = Mock()
    adapter.run_workflow.side_effect = generate
    source = _input_frame()
    original = source.copy(deep=True)
    with caplog.at_level(logging.WARNING, logger="anonymizer"):
        result = ReplacementWorkflow(llm_workflow=LlmReplaceWorkflow(adapter=adapter)).run(
            source,
            # The pair request now serves only consistency="session"; record mode asks once per value, by id.
            replace_method=Substitute(consistency="session"),
            session=Session(stable_replacements=True),
            model_configs=stub_model_configs,
            selected_models=stub_replace_model_selection,
        )

    pd.testing.assert_frame_equal(source, original)
    assert result.failed_records == []
    assert result.dataframe[RECORD_ID_COLUMN].tolist() == ["partial", "complete", "empty"]
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Maya sees Noah.", "Noah sees Noah.", "No entities."]
    assert len(calls) == 2
    assert calls[0][RECORD_ID_COLUMN].tolist() == ["partial", "complete"]
    assert calls[1][RECORD_ID_COLUMN].tolist() == ["partial"]
    assert calls[1][COL_ENTITIES_FOR_REPLACE].tolist() == [
        [{"value": "Bob", "labels": ["first_name"], "labels_str": "first_name"}]
    ]
    for value in ["Alice", "Bob", "Maya", "Noah", "Changed", "Unrequested"]:
        assert value not in caplog.text


@pytest.mark.parametrize("drop_retry", [False, True], ids=["incomplete-retry", "dropped-retry"])
def test_second_unsuccessful_attempt_fails_only_the_incomplete_record(
    drop_retry: bool,
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls: list[pd.DataFrame] = []

    def generate(frame: pd.DataFrame, **_: object) -> WorkflowRunResult:
        calls.append(frame.copy())
        if len(calls) == 2 and drop_retry:
            return WorkflowRunResult(
                dataframe=frame.iloc[:0],
                failed_records=[
                    FailedRecord(record_id="partial", step="replace-map-generation", reason="Model failed")
                ],
            )
        output = frame.copy()
        output[COL_REPLACEMENT_MAP] = [
            {"replacements": []} if record_id == "partial" else {"replacements": [_BOB]}
            for record_id in frame[RECORD_ID_COLUMN]
        ]
        return WorkflowRunResult(dataframe=by_id(output), failed_records=[])

    adapter = Mock()
    adapter.run_workflow.side_effect = generate
    with caplog.at_level(logging.WARNING, logger="anonymizer"):
        result = ReplacementWorkflow(llm_workflow=LlmReplaceWorkflow(adapter=adapter)).run(
            _input_frame(),
            replace_method=Substitute(),
            model_configs=stub_model_configs,
            selected_models=stub_replace_model_selection,
        )

    assert len(calls) == 2
    assert result.dataframe[RECORD_ID_COLUMN].tolist() == ["complete", "empty"]
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Noah sees Noah.", "No entities."]
    assert [failure.record_id for failure in result.failed_records] == ["partial"]
    for value in ["Alice", "Bob", "Maya", "Noah"]:
        assert value not in result.failed_records[0].reason
        assert value not in caplog.text


def test_unlisted_unicode_space_mutation_does_not_count_as_the_requested_original(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    source = _input_frame().iloc[:1].copy()
    source[COL_ENTITIES_BY_VALUE] = [{"entities_by_value": [{"value": "Bob\u202fJones", "labels": ["full_name"]}]}]
    calls: list[pd.DataFrame] = []

    def generate(frame: pd.DataFrame, **_: object) -> WorkflowRunResult:
        calls.append(frame.copy())
        output = frame.copy()
        output[COL_REPLACEMENT_MAP] = [
            {
                "replacements": [
                    {
                        "original": "Bob\u2003Jones" if len(calls) == 1 else "Bob\u202fJones",
                        "label": "full_name",
                        "synthetic": "Noah Smith",
                    }
                ]
            }
        ]
        return WorkflowRunResult(dataframe=by_id(output), failed_records=[])

    adapter = Mock()
    adapter.run_workflow.side_effect = generate
    result = LlmReplaceWorkflow(adapter=adapter).generate_validated_maps(
        source,
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )
    assert len(calls) == 2
    assert result.failed_records == []
    assert result.dataframe[COL_REPLACEMENT_MAP].iloc[0]["replacements"][0]["original"] == "Bob\u202fJones"


def test_completeness_compares_against_the_original_pre_call_inventory(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    calls: list[pd.DataFrame] = []

    def generate(frame: pd.DataFrame, **_: object) -> WorkflowRunResult:
        calls.append(frame.copy())
        output = frame.copy()
        output[COL_ENTITIES_BY_VALUE] = [{"entities_by_value": [{"value": "Alice", "labels": ["first_name"]}]}]
        output[COL_REPLACEMENT_MAP] = [{"replacements": [_ALICE] if len(calls) == 1 else [_BOB]}]
        return WorkflowRunResult(dataframe=by_id(output), failed_records=[])

    adapter = Mock()
    adapter.run_workflow.side_effect = generate
    source = _input_frame().iloc[:1]
    result = LlmReplaceWorkflow(adapter=adapter).generate_validated_maps(
        source,
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )

    assert len(calls) == 2
    assert calls[1][COL_ENTITIES_FOR_REPLACE].iloc[0] == [
        {"value": "Bob", "labels": ["first_name"], "labels_str": "first_name"}
    ]
    assert result.failed_records == []
    assert result.dataframe[COL_ENTITIES_BY_VALUE].iloc[0] == source[COL_ENTITIES_BY_VALUE].iloc[0]
    assert result.dataframe[COL_REPLACEMENT_MAP].iloc[0]["replacements"] == [_ALICE, _BOB]


def test_missing_label_for_a_shared_value_still_requires_its_own_mapping(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    source = _input_frame().iloc[:1].copy()
    source[COL_ENTITIES_BY_VALUE] = [
        {"entities_by_value": [{"value": "Jordan", "labels": ["first_name", "last_name"]}]}
    ]
    calls: list[pd.DataFrame] = []

    def generate(frame: pd.DataFrame, **_: object) -> WorkflowRunResult:
        calls.append(frame.copy())
        output = frame.copy()
        output[COL_REPLACEMENT_MAP] = [
            {
                "replacements": [
                    {
                        "original": "Jordan",
                        "label": "first_name" if len(calls) == 1 else "last_name",
                        "synthetic": "Taylor",
                    }
                ]
            }
        ]
        return WorkflowRunResult(dataframe=by_id(output), failed_records=[])

    adapter = Mock()
    adapter.run_workflow.side_effect = generate
    result = LlmReplaceWorkflow(adapter=adapter).generate_validated_maps(
        source,
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )

    assert len(calls) == 2
    assert calls[1][COL_ENTITIES_FOR_REPLACE].iloc[0] == [
        {"value": "Jordan", "labels": ["last_name"], "labels_str": "last_name"}
    ]
    assert result.failed_records == []
    assert {entry["label"] for entry in result.dataframe[COL_REPLACEMENT_MAP].iloc[0]["replacements"]} == {
        "first_name",
        "last_name",
    }


def test_complete_maps_and_no_entity_records_do_not_retry(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    def generate(frame: pd.DataFrame, **_: object) -> WorkflowRunResult:
        output = frame.copy()
        output[COL_REPLACEMENT_MAP] = [{"replacements": [_BOB]} for _ in range(len(output))]
        return WorkflowRunResult(dataframe=by_id(output), failed_records=[])

    adapter = Mock()
    adapter.run_workflow.side_effect = generate
    workflow = LlmReplaceWorkflow(adapter=adapter)
    result = workflow.generate_validated_maps(
        _input_frame().iloc[1:],
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )
    assert result.failed_records == []
    assert result.dataframe[RECORD_ID_COLUMN].tolist() == ["complete", "empty"]
    adapter.run_workflow.assert_called_once()

    adapter.reset_mock()
    for source in [_input_frame().iloc[2:], _input_frame().iloc[:0]]:
        result = workflow.generate_validated_maps(
            source,
            model_configs=stub_model_configs,
            selected_models=stub_replace_model_selection,
        )
        assert len(result.dataframe) == len(source)
        assert result.failed_records == []
    adapter.run_workflow.assert_not_called()


def test_retry_keeps_record_positions_when_ids_repeat_and_output_is_reordered(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    source = _input_frame().iloc[[0, 0]].copy()
    source[RECORD_ID_COLUMN] = ["duplicate", "duplicate"]
    calls: list[pd.DataFrame] = []

    def generate(frame: pd.DataFrame, **_: object) -> WorkflowRunResult:
        calls.append(frame.copy())
        output = frame.iloc[::-1].copy()
        output[COL_REPLACEMENT_MAP] = [
            {
                "replacements": [
                    {
                        "original": "Alice" if len(calls) == 1 else "Bob",
                        "label": "first_name",
                        "synthetic": ["Maya", "Lena"][position] if len(calls) == 1 else ["Noah", "Liam"][position],
                    }
                ]
            }
            for position in output[ROW_ORDER_COL]
        ]
        positions = tuple(reversed(range(len(frame))))
        return WorkflowRunResult(dataframe=by_id(output), failed_records=[], source_positions=positions)

    adapter = Mock()
    adapter.run_workflow.side_effect = generate
    result = ReplacementWorkflow(llm_workflow=LlmReplaceWorkflow(adapter=adapter)).run(
        source,
        replace_method=Substitute(),
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )
    assert len(calls) == 2
    assert result.failed_records == []
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Maya sees Noah.", "Lena sees Liam."]


def test_preview_retries_only_records_in_the_requested_entity_sample(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    calls: list[pd.DataFrame] = []

    def generate(frame: pd.DataFrame, **_: object) -> WorkflowRunResult:
        calls.append(frame.copy())
        output = frame.iloc[:1].copy()
        output[COL_REPLACEMENT_MAP] = [{"replacements": [_ALICE] if len(calls) == 1 else [_BOB]}]
        return WorkflowRunResult(dataframe=by_id(output), failed_records=[])

    adapter = Mock()
    adapter.run_workflow.side_effect = generate
    result = LlmReplaceWorkflow(adapter=adapter).generate_validated_maps(
        _input_frame(),
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
        preview_num_records=1,
    )
    assert len(calls) == 2
    assert all(frame[RECORD_ID_COLUMN].tolist() == ["partial"] for frame in calls)
    assert result.dataframe[RECORD_ID_COLUMN].tolist() == ["partial", "empty"]
    assert result.failed_records == []


@pytest.mark.parametrize(
    ("first_round", "retry", "expected"),
    [
        pytest.param(
            [("Paris", "Lyon"), ("Lyon", "Nantes")],
            [("Berlin", "Lyon")],
            {"Paris": "[SUBSTITUTE_CITY_1]", "Lyon": "Nantes", "Berlin": "[SUBSTITUTE_CITY_2]"},
            id="collision-on-both-attempts",
        ),
        pytest.param(
            [("Paris", "lyon"), ("Lyon", "Nantes")],
            [("Berlin", "LYON")],
            {"Paris": "[SUBSTITUTE_CITY_1]", "Lyon": "Nantes", "Berlin": "[SUBSTITUTE_CITY_2]"},
            id="folded-collision-on-both-attempts",
        ),
        pytest.param(
            [("Paris", "[SUBSTITUTE_CITY_1]")],
            [("Berlin", "Berlin")],
            {"Paris": "[SUBSTITUTE_CITY_1]", "Berlin": "[SUBSTITUTE_CITY_2]"},
            id="accepted-model-placeholder",
        ),
        pytest.param(
            [("Paris", " \t[substitute_city_1]\n")],
            [("Berlin", " BERLIN\t")],
            {"Paris": " \t[substitute_city_1]\n", "Berlin": "[SUBSTITUTE_CITY_2]"},
            id="folded-accepted-model-placeholder",
        ),
        pytest.param(
            [("Paris", "[SUBSTITUTE_CITY_1]")],
            [("Berlin", "Berlin"), ("Rome", "Rome")],
            {"Paris": "[SUBSTITUTE_CITY_1]", "Berlin": "[SUBSTITUTE_CITY_2]", "Rome": "[SUBSTITUTE_CITY_3]"},
            id="multiple-retry-placeholders",
        ),
        pytest.param(
            [("Paris", "[SUBSTITUTE_CITY_1]")],
            [("Berlin", "Berlin"), ("Rome", "[SUBSTITUTE_CITY_2]")],
            {"Paris": "[SUBSTITUTE_CITY_1]", "Berlin": "[SUBSTITUTE_CITY_3]", "Rome": "[SUBSTITUTE_CITY_2]"},
            id="later-model-placeholder-in-retry",
        ),
        pytest.param(
            [("Paris", "[SUBSTITUTE_CITY_1]"), ("[SUBSTITUTE_CITY_2]", "Nantes")],
            [("Berlin", "Berlin"), ("Rome", "Rome")],
            {
                "Paris": "[SUBSTITUTE_CITY_1]",
                "[SUBSTITUTE_CITY_2]": "Nantes",
                "Berlin": "[SUBSTITUTE_CITY_3]",
                "Rome": "[SUBSTITUTE_CITY_4]",
            },
            id="original-and-accepted-placeholder-skip-chain",
        ),
    ],
)
def test_retry_collision_fallbacks_avoid_occupied_values_and_preserve_accepted_mappings(
    first_round: list[tuple[str, str]],
    retry: list[tuple[str, str]],
    expected: dict[str, str],
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    source = pd.DataFrame(
        {
            RECORD_ID_COLUMN: ["cities"],
            COL_ENTITIES_BY_VALUE: [
                {"entities_by_value": [{"value": value, "labels": ["city"]} for value in expected]}
            ],
        }
    )
    calls: list[pd.DataFrame] = []

    def generate(frame: pd.DataFrame, **_: object) -> WorkflowRunResult:
        calls.append(frame.copy())
        output = frame.copy()
        output[COL_REPLACEMENT_MAP] = [
            {
                "replacements": [
                    {"original": original, "label": "city", "synthetic": synthetic}
                    for original, synthetic in (first_round if len(calls) == 1 else retry)
                ]
            }
        ]
        return WorkflowRunResult(dataframe=by_id(output), failed_records=[])

    adapter = Mock()
    adapter.run_workflow.side_effect = generate
    result = LlmReplaceWorkflow(adapter=adapter).generate_validated_maps(
        source,
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )

    assert len(calls) == 2
    assert result.failed_records == []
    replacements = result.dataframe[COL_REPLACEMENT_MAP].iloc[0]["replacements"]
    assert {entry["original"]: entry["synthetic"] for entry in replacements} == expected
    assert len({entry["synthetic"] for entry in replacements}) == len(replacements)
    accepted = json.loads(calls[1][COL_REPLACEMENT_RETRY_CONTEXT].iloc[0])["replacements"]
    assert {entry["original"]: entry["synthetic"] for entry in accepted} == {
        original: expected[original] for original, _ in first_round
    }


def test_retry_preserves_shared_non_original_substitutions(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    source = pd.DataFrame(
        {
            RECORD_ID_COLUMN: ["cities"],
            COL_ENTITIES_BY_VALUE: [
                {
                    "entities_by_value": [
                        {"value": "Paris", "labels": ["city"]},
                        {"value": "Berlin", "labels": ["city"]},
                    ]
                }
            ],
        }
    )
    calls: list[pd.DataFrame] = []

    def generate(frame: pd.DataFrame, **_: object) -> WorkflowRunResult:
        calls.append(frame.copy())
        output = frame.copy()
        output[COL_REPLACEMENT_MAP] = [
            {
                "replacements": [
                    {"original": "Paris" if len(calls) == 1 else "Berlin", "label": "city", "synthetic": "Lyon"}
                ]
            }
        ]
        return WorkflowRunResult(dataframe=by_id(output), failed_records=[])

    adapter = Mock()
    adapter.run_workflow.side_effect = generate
    result = LlmReplaceWorkflow(adapter=adapter).generate_validated_maps(
        source,
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
    )

    assert len(calls) == 2
    assert result.failed_records == []
    assert result.dataframe[COL_REPLACEMENT_MAP].iloc[0]["replacements"] == [
        {"original": "Paris", "label": "city", "synthetic": "Lyon"},
        {"original": "Berlin", "label": "city", "synthetic": "Lyon"},
    ]


def _cities_frame(*records: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            RECORD_ID_COLUMN: [f"r{index}" for index in range(len(records))],
            COL_TEXT: [" and ".join(cities) for cities in records],
            COL_TAGGED_TEXT: [" and ".join(cities) for cities in records],
            COL_ENTITIES_BY_VALUE: [
                {"entities_by_value": [{"value": city, "labels": ["city"]} for city in cities]} for cities in records
            ],
            COL_FINAL_ENTITIES: [
                {
                    "entities": [
                        {
                            "value": city,
                            "label": "city",
                            "start_position": " and ".join(cities).index(city),
                            "end_position": " and ".join(cities).index(city) + len(city),
                        }
                        for city in cities
                    ]
                }
                for cities in records
            ],
        }
    )


def _scripted_adapter(rounds: list[dict[str, list[tuple[str, str]]]]) -> Mock:
    """An adapter whose n-th call answers each record ID with ``rounds[n]``'s (original, synthetic) pairs."""

    def generate(frame: pd.DataFrame, **_: object) -> WorkflowRunResult:
        answers = rounds[adapter.run_workflow.call_count - 1]
        output = frame.copy()
        output[COL_REPLACEMENT_MAP] = [
            {"replacements": [{"original": o, "label": "city", "synthetic": s} for o, s in answers.get(rid, [])]}
            for rid in output[RECORD_ID_COLUMN]
        ]
        return WorkflowRunResult(by_id(output), [], tuple(range(len(output))))

    adapter = Mock()
    adapter.run_workflow.side_effect = generate
    return adapter


@pytest.mark.parametrize(
    ("consistency", "expected"),
    [
        pytest.param("record", ["Lyon and Lyon"], id="record-may-share"),
        pytest.param("session", ["Lyon and [SUBSTITUTE_CITY_1]"], id="session-never-shares"),
    ],
)
def test_retry_shares_a_substitute_only_in_record_mode(
    consistency: Literal["record", "session"],
    expected: list[str],
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    adapter = _scripted_adapter([{"r0": [("Paris", "Lyon")]}, {"r0": [("Berlin", "Lyon")]}])
    result = ReplacementWorkflow(llm_workflow=LlmReplaceWorkflow(adapter=adapter)).run(
        _cities_frame(["Paris", "Berlin"]),
        replace_method=Substitute(consistency=consistency),
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
        # The Anonymizer resolves "session" to a stable Session in preflight; the runner takes it as given.
        session=Session(stable_replacements=True) if consistency == "session" else None,
    )
    assert adapter.run_workflow.call_count == 2
    assert result.failed_records == []
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == expected


def test_session_mode_retry_keeps_call_wide_uniqueness_and_placeholder_numbers(
    stub_model_configs: list[ModelConfig],
    stub_replace_model_selection: ReplaceModelSelection,
) -> None:
    """A retried pair in a later record cannot take another value's substitute or restart placeholder numbers."""
    adapter = _scripted_adapter(
        [
            {"r0": [("Paris", "Paris"), ("Rome", "Lyon")], "r1": [("Oslo", "Oslo")]},
            {"r1": [("Berlin", "Lyon")]},
        ]
    )
    result = ReplacementWorkflow(llm_workflow=LlmReplaceWorkflow(adapter=adapter)).run(
        _cities_frame(["Paris", "Rome"], ["Oslo", "Berlin"]),
        replace_method=Substitute(consistency="session"),
        model_configs=stub_model_configs,
        selected_models=stub_replace_model_selection,
        session=Session(stable_replacements=True),
    )
    assert adapter.run_workflow.call_count == 2
    assert result.failed_records == []
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [
        "[SUBSTITUTE_CITY_1] and Lyon",
        "[SUBSTITUTE_CITY_2] and [SUBSTITUTE_CITY_3]",
    ]
