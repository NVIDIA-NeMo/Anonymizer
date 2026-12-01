# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from anonymizer.config.replace_strategies import Redact
from anonymizer.engine.constants import (
    COL_REPLACED_TEXT,
    COL_REPLACEMENT_MAP,
)
from anonymizer.engine.detection.postprocess import EntitySpan
from anonymizer.engine.ndd import backend
from anonymizer.engine.replace.strategies import (
    ReplacementEntry,
    apply_entity_spans,
    apply_local_replace_strategy,
    apply_replacements_to_spans,
)
from anonymizer.engine.schemas import EntitiesSchema, EntitySchema


def test_apply_local_replace_strategy_records_progress_for_each_entity_value() -> None:
    dataframe = pd.DataFrame(
        {
            "source": ["Alice", "No PII"],
            "detected": [
                {"entities": [{"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5}]},
                {"entities": []},
            ],
        }
    )
    tracker = Mock()

    with patch("anonymizer.engine.replace.route.ProgressTracker", return_value=tracker):
        result = apply_local_replace_strategy(
            dataframe,
            strategy=Redact(format_template="***"),
            text_column="source",
            entities_column="detected",
        )

    assert tracker.record_success.call_count == len(dataframe)
    assert tracker.log_final.call_count == 1
    assert result[COL_REPLACED_TEXT].tolist() == ["***", "No PII"]
    assert result[COL_REPLACEMENT_MAP].iloc[0]["replacements"][0]["synthetic"] == "***"


@pytest.mark.parametrize("narrowed", [False, True])
def test_replace_applies_only_the_accepted_mentions(narrowed: bool) -> None:
    """``replace`` applies the mentions the graph accepted, not every entity in the row's payload."""
    entities = [
        {"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5},
        {"value": "Bob", "label": "first_name", "start_position": 10, "end_position": 13},
    ]
    dataframe = pd.DataFrame({"source": ["Alice met Bob."], "detected": [{"entities": entities}]})
    real_prepare = backend.prepare

    def accept_first(graph, workflow, **kwargs):
        if narrowed:
            graph = dataclasses.replace(graph, mentions=graph.mentions[:1])
        return real_prepare(graph, workflow, **kwargs)

    with patch.object(backend, "prepare", accept_first):
        result = apply_local_replace_strategy(
            dataframe, strategy=Redact(format_template="***"), text_column="source", entities_column="detected"
        )

    assert result[COL_REPLACED_TEXT].tolist() == ["*** met Bob." if narrowed else "*** met ***."]


@pytest.mark.parametrize("fallback", [False, True])
def test_typed_and_legacy_rendering_share_overlap_and_fallback_policy(fallback: bool) -> None:
    text = "Alice met Bob."
    spans = (
        EntitySpan("a", "Alice", "first_name", 0, 5, 0.9, "detector"),
        EntitySpan("overlap", "Alice met", "person", 0, 9, 0.8, "detector"),
        EntitySpan("b", "Bob", "last_name", 10, 13, 0.7, "detector"),
    )
    replacements = [ReplacementEntry("Alice", "first_name", "[A]"), ReplacementEntry("Bob", "", "[B]")]
    legacy = EntitiesSchema(entities=[EntitySchema.model_validate(span.as_dict()) for span in spans])
    actual = apply_entity_spans(text, spans, replacements, allow_value_fallback=fallback)
    assert actual == apply_replacements_to_spans(text, legacy, replacements, allow_value_fallback=fallback)
    assert actual[0] == ("[A] met [B]." if fallback else "[A] met Bob.")
    assert actual[1].targeted_span_count == 3
    assert actual[1].applied_span_count == (2 if fallback else 1)
    assert actual[1].skipped_span_count == (1 if fallback else 2)


@pytest.mark.parametrize("inner_first", [True, False], ids=["inner-first", "outer-first"])
def test_of_nested_replaced_spans_the_outer_one_stands_whatever_the_order(inner_first: bool) -> None:
    """At one start the outer span stands (``Prefer(OUTER_FIRST)``), as the detect step's ``covered_spans`` keeps it,
    so no tail of the outer value survives the inner substitute."""
    inner = EntitySchema(value="Alice", label="first_name", start_position=0, end_position=5)
    outer = EntitySchema(value="Alice Smith", label="full_name", start_position=0, end_position=11)
    replacements = [
        ReplacementEntry(original="Alice", label="first_name", synthetic="Maria"),
        ReplacementEntry(original="Alice Smith", label="full_name", synthetic="Sam Lee"),
    ]
    entities = EntitiesSchema(entities=[inner, outer] if inner_first else [outer, inner])

    replaced, application = apply_replacements_to_spans(
        "Alice Smith met Bob.", entities, replacements, allow_value_fallback=True
    )

    assert replaced == "Sam Lee met Bob."
    assert (application.applied_span_count, application.skipped_span_label_counts) == (1, {"first_name": 1})
