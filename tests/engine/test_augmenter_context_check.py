# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The augmenter's context check: the reply schema it is sent, and which exact values the reply's context verifies."""

from __future__ import annotations

import pytest

from anonymizer.engine.detection.augmentation import (
    _RESPONSE_FORMAT,
    _sent_schema,
    _to_detection_result,
    context_matches,
    parse_response,
    place_proposals,
)
from anonymizer.engine.schemas import AugmenterResponse, EffectiveLabelPolicy, LocateTier, SourceTextRef, SourceView

_WILL = "Will will sign the lease if Will agrees."


def _place(text: str, items: list[dict[str, str]]) -> list[tuple[str, int, LocateTier | None, bool | None]]:
    view = SourceView(
        source_text_ref=SourceTextRef(record_id="r", field_id="text"), start_position=0, end_position=len(text)
    )
    policy = EffectiveLabelPolicy.from_labels(allowed_labels=None, excluded_labels=[])
    reply = AugmenterResponse.model_validate({"entities": items})
    placed = place_proposals(
        canonical_text=text, source_view=view, parsed=parse_response(reply, policy=policy), seed_values=()
    )
    result = _to_detection_result(
        canonical_text=text,
        source_view=view,
        occurrences=placed.occurrences,
        detection_result_id="augmentation",
        source_instance="m",
    )
    return [(o.value, o.start_position, o.locate_tier, o.context_verified) for o in result.observations]


def test_the_sent_schema_requires_both_contexts() -> None:
    schema = _sent_schema()
    assert _RESPONSE_FORMAT == {"type": "json_schema", "json_schema": {"name": "AugmenterResponse", "schema": schema}}
    item = schema["$defs"]["AugmenterItem"]
    assert list(item["properties"]) == ["value", "context_before", "context_after", "label"]
    assert item["required"] == ["context_before", "context_after"]
    assert all(
        item["properties"][key] == {"default": "", "title": key.replace("_", " ").title(), "type": "string"}
        for key in item["properties"]
    )


def test_a_reply_without_context_still_parses() -> None:
    reply = AugmenterResponse.model_validate({"entities": [{"value": "Ann", "label": "first_name"}]})
    assert (reply.entities[0].context_before, reply.entities[0].context_after) == ("", "")


@pytest.mark.parametrize(
    ("context_before", "context_after", "verified"),
    [
        pytest.param("if ", " agrees", False, id="third-Will-context"),
        pytest.param("Will ", " sign", True, id="modal-context"),
        pytest.param("", " sign the", True, id="after-only"),
        pytest.param("", "", False, id="both-empty"),
    ],
)
def test_a_miscopied_lowercase_will_is_verified_only_by_the_modals_own_context(
    context_before: str, context_after: str, verified: bool
) -> None:
    item = {"value": "will", "context_before": context_before, "context_after": context_after, "label": "first_name"}
    assert _place(_WILL, [item]) == [("will", 5, LocateTier.exact, verified)]


def test_both_contexts_empty_verify_only_a_value_that_is_the_whole_text() -> None:
    assert context_matches("Ann", "Ann", 0, "", "")
    assert not context_matches("Ann came", "Ann", 0, "", "")


def test_whitespace_stripped_from_the_value_counts_as_context() -> None:
    item = {"value": " Jane", "context_before": "Dr.", "context_after": " came", "label": "first_name"}
    assert _place("Dr. Jane came.", [item]) == [("Jane", 4, LocateTier.exact, True)]


def test_any_item_matching_any_exact_occurrence_verifies_every_exact_occurrence() -> None:
    """Repeated items for one pair: one matching context is enough, and it marks each exact occurrence of the value,
    not only the one it describes."""
    items = [
        {"value": "Will", "context_before": "the ", "context_after": " sign", "label": "first_name"},
        {"value": "Will", "context_before": "if ", "context_after": " agrees", "label": "first_name"},
    ]
    assert _place(_WILL, items) == [("Will", 0, LocateTier.exact, True), ("Will", 28, LocateTier.exact, True)]
    assert _place(_WILL, items[:1]) == [("Will", 0, LocateTier.exact, False), ("Will", 28, LocateTier.exact, False)]


def test_only_exact_occurrences_carry_the_mark() -> None:
    """Values found by a later tier, and occurrences with a particle attached, are never checked: protect does not
    apply to them."""
    text = "Ayse came. Aysenin bag. Market day."
    items = [
        {"value": "Ayse", "context_before": "", "context_after": " came", "label": "first_name"},
        {"value": "Mark", "context_before": "bag. ", "context_after": "et day", "label": "first_name"},
    ]
    assert _place(text, items) == [
        ("Ayse", 0, LocateTier.exact, True),
        ("Ayse", 11, LocateTier.attached, None),
        ("Market", 24, LocateTier.word, None),
    ]
