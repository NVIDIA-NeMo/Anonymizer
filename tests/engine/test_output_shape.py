# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nested values leave the library as plain JSON keyed by names, with None for NaN and for an empty object."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from anonymizer.engine.cells import is_missing, plain
from anonymizer.engine.constants import (
    COL_DOMAIN,
    COL_ENTITY_CLASSIFICATION,
    COL_FINAL_ENTITIES,
    COL_FULL_REWRITE,
    COL_JUDGE_EVALUATION,
    COL_LATENT_ENTITIES,
    COL_PRIVACY_QA,
    COL_REPLACEMENT_APPLICATION,
    COL_REPLACEMENT_MAP,
    COL_REPLACEMENT_MAP_FOR_PROMPT,
)
from anonymizer.engine.io.output_shape import from_output_shape, to_output_shape


def test_plain_gives_json_types_and_none_for_nan_and_empty_objects() -> None:
    value = {"a": np.int64(2), "b": np.array([1.5, float("nan")]), "c": {}, "d": ({"e": pd.NA},)}
    assert plain(value) == {"a": 2, "b": [1.5, None], "c": None, "d": [{"e": None}]}
    assert type(plain(value)["a"]) is int
    assert plain({}) is None
    assert plain(float("nan")) is None


def test_label_keyed_values_become_lists_of_records_and_come_back() -> None:
    application = {"applied_span_count": 1, "skipped_span_label_counts": json.dumps({"city": 2})}
    frame = pd.DataFrame(
        {
            COL_ENTITY_CLASSIFICATION: [{"first_name": "direct_identifier"}, {}],
            COL_REPLACEMENT_APPLICATION: [application, {"applied_span_count": 0, "skipped_span_label_counts": "{}"}],
            COL_FINAL_ENTITIES: [{"entities": []}, float("nan")],
            "passthrough": [{}, float("nan")],
            "_note": [{}, float("nan")],
            "_privacy_qa__iteration_notes": [[1.0, float("nan")], {}],
        }
    )
    shaped = to_output_shape(frame)
    assert shaped[COL_ENTITY_CLASSIFICATION].tolist() == [
        [{"label": "first_name", "classification": "direct_identifier"}],
        None,
    ]
    assert shaped[COL_REPLACEMENT_APPLICATION][0]["skipped_span_label_counts"] == [{"label": "city", "count": 2}]
    assert shaped[COL_REPLACEMENT_APPLICATION][1]["skipped_span_label_counts"] is None
    assert shaped[COL_FINAL_ENTITIES].tolist() == [{"entities": []}, None]
    # The caller's own columns are not reshaped, even one named like an internal column.
    assert shaped["passthrough"][0] == {}
    assert shaped["_note"][0] == {}
    assert shaped["_note"].isna()[1]
    kept = shaped["_privacy_qa__iteration_notes"]
    assert kept[0][1] != kept[0][1]  # NaN kept: a round-like name without a round number is the caller's column
    assert kept[1] == {}
    back = from_output_shape(shaped)
    assert back[COL_ENTITY_CLASSIFICATION][0] == {"first_name": "direct_identifier"}
    assert back[COL_REPLACEMENT_APPLICATION][0] == application
    assert back[COL_REPLACEMENT_APPLICATION][1]["skipped_span_label_counts"] == "{}"


def test_combined_rewrite_round_columns_are_shaped() -> None:
    shaped = to_output_shape(pd.DataFrame({"_privacy_qa__iteration_0": [{}], "_privacy_qa__iteration_12": [{}]}))
    assert shaped.iloc[0].tolist() == [None, None]


def test_is_missing_names_null_markers_and_not_empty_containers() -> None:
    assert [is_missing(v) for v in (None, float("nan"), pd.NA)] == [True, True, True]
    assert [is_missing(v) for v in ({}, [], "", 0)] == [False, False, False, False]


def _arrow_frame(rows: list[dict], schema: pa.Schema | None = None) -> pd.DataFrame:
    """A frame as DataDesigner returns it: every column Arrow-typed, nested ones as structs, lists or maps."""
    return pa.Table.from_pylist(rows, schema=schema).to_pandas(types_mapper=pd.ArrowDtype)


def test_label_counts_in_an_arrow_struct_become_records_or_none() -> None:
    frame = _arrow_frame(
        [
            {COL_REPLACEMENT_APPLICATION: {"applied_span_count": 4, "skipped_span_label_counts": "{}"}},
            {COL_REPLACEMENT_APPLICATION: {"applied_span_count": 1, "skipped_span_label_counts": '{"city": 2}'}},
        ]
    )
    assert isinstance(frame[COL_REPLACEMENT_APPLICATION].dtype, pd.ArrowDtype)
    shaped = to_output_shape(frame)
    assert shaped[COL_REPLACEMENT_APPLICATION].tolist() == [
        {"applied_span_count": 4, "skipped_span_label_counts": None},
        {"applied_span_count": 1, "skipped_span_label_counts": [{"label": "city", "count": 2}]},
    ]


def test_arrow_nulls_become_none_for_a_record_that_skipped_the_llm_steps() -> None:
    ran = {
        COL_REPLACEMENT_MAP_FOR_PROMPT: {
            "replacements": [{"original": "Lee", "label": "first_name", "synthetic": "Omar"}]
        },
        COL_REPLACEMENT_APPLICATION: {"applied_span_count": 1, "skipped_span_label_counts": "{}"},
        COL_DOMAIN: {"domain": "OTHER", "domain_confidence": 0.95},
    }
    frame = _arrow_frame([ran, dict.fromkeys(ran)])
    assert frame.iloc[1].tolist() == [pd.NA] * 3
    shaped = to_output_shape(frame)
    assert all(shaped[column][1] is None for column in ran)
    assert shaped[COL_DOMAIN][0] == {"domain": "OTHER", "domain_confidence": 0.95}


def test_arrow_scalar_columns_keep_their_dtype_and_a_map_becomes_named_records() -> None:
    schema = pa.schema(
        [(COL_ENTITY_CLASSIFICATION, pa.map_(pa.string(), pa.string())), ("_domain_supplement", pa.string())]
    )
    frame = _arrow_frame(
        [{COL_ENTITY_CLASSIFICATION: [("first_name", "direct_identifier")], "_domain_supplement": "x"}], schema
    )
    shaped = to_output_shape(frame)
    assert shaped[COL_ENTITY_CLASSIFICATION][0] == [{"label": "first_name", "classification": "direct_identifier"}]
    assert shaped["_domain_supplement"].dtype == frame["_domain_supplement"].dtype


@pytest.mark.parametrize(
    "column",
    [
        COL_FULL_REWRITE,
        f"{COL_FULL_REWRITE}__iteration_0",
        COL_LATENT_ENTITIES,
        COL_REPLACEMENT_MAP,
        COL_REPLACEMENT_APPLICATION,
        COL_ENTITY_CLASSIFICATION,
        COL_DOMAIN,
        COL_PRIVACY_QA,
        COL_FINAL_ENTITIES,
        COL_JUDGE_EVALUATION,
    ],
)
def test_an_all_null_arrow_column_becomes_none_when_no_row_has_a_value(column: str) -> None:
    """With no usable response in any row, Arrow infers the null type, which is not nested but holds no values."""
    frame = _arrow_frame([{column: None}, {column: None}])
    assert frame[column].dtype == pd.ArrowDtype(pa.null())
    shaped = to_output_shape(frame)
    assert shaped[column].dtype == object
    assert all(cell is None for cell in shaped[column])


def test_typed_all_null_scalar_columns_and_a_callers_null_column_keep_their_dtype() -> None:
    schema = pa.schema([("_domain_supplement", pa.string()), ("_utility_score", pa.float64()), ("notes", pa.null())])
    frame = _arrow_frame([dict.fromkeys(schema.names)], schema)
    shaped = to_output_shape(frame)
    for column in schema.names:
        assert shaped[column].dtype == frame[column].dtype
        assert shaped[column].iloc[0] is pd.NA
