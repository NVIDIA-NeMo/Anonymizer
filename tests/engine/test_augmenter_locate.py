# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The values-only augmenter: parsing a reply into proposals, and locating each value by tier."""

from __future__ import annotations

import unicodedata

import pytest

from anonymizer.engine.detection.augmentation import Proposal, _to_detection_result, parse_response, place_proposals
from anonymizer.engine.schemas import AugmenterResponse, EffectiveLabelPolicy, LocateTier, SourceTextRef, SourceView
from anonymizer.engine.value_matching import _cluster_edge, locate


def _spans(text: str, value: str) -> tuple[LocateTier | None, list[str]]:
    location = locate(text, value)
    if location is None:
        return None, []
    return location.tier, [text[s.slice] for s in location.spans]


@pytest.mark.parametrize(
    ("text", "value", "tier", "found"),
    [
        pytest.param("Ask Alice now", "Alice", LocateTier.exact, ["Alice"], id="exact"),
        pytest.param("Ana​Lee", "Ana", LocateTier.exact, ["Ana"], id="zwsp-separates-words"),
        pytest.param("aaa aaa", "aaa", LocateTier.exact, ["aaa", "aaa"], id="every-occurrence"),
        pytest.param("东京大学", "京", LocateTier.exact, ["京"], id="one-unspaced-char-by-plain-search"),
        pytest.param("Market day", "Mark", LocateTier.word, ["Market"], id="word-snap"),
        pytest.param("Anna came", "Ann", LocateTier.word, ["Anna"], id="word-snap-one-letter"),
        pytest.param("Smiths came", "Smith", LocateTier.word, ["Smiths"], id="word-snap-plural"),
        pytest.param("Jonathan came", "Jon", None, [], id="suffix-too-long"),
        pytest.param("Also", "Al", None, [], id="suffix-not-shorter-than-the-value"),
        pytest.param("a party", "art", None, [], id="not-at-a-word-start"),
        pytest.param("Mark and Market", "Mark", LocateTier.exact, ["Mark"], id="tier-1-wins"),
        pytest.param("Mary Jane came", "Mary Jane", LocateTier.narrow, ["Mary Jane"], id="narrow-space"),
        pytest.param("Ask alice", "Alice", None, [], id="case-kept"),
        pytest.param("Ana​Lee", "AnaLee", None, [], id="zwsp-joined-value-unlocated"),
        pytest.param("मेरा घर", "मरा", None, [], id="different-indic-word"),
        pytest.param("रामू आया", "राम", None, [], id="no-mark-stripping"),
    ],
)
def test_locate_by_tier(text: str, value: str, tier: LocateTier | None, found: list[str]) -> None:
    assert _spans(text, value) == (tier, found)


def test_one_unspaced_character_is_found_on_cluster_edges() -> None:
    assert _spans("我和你", "和") == (LocateTier.exact, ["和"])


def test_narrow_locates_nfd_text_with_spans_on_cluster_edges() -> None:
    value = unicodedata.normalize("NFC", "Lê Văn")
    text = "Gặp " + unicodedata.normalize("NFD", value) + "."
    location = locate(text, value)
    assert location is not None and location.tier is LocateTier.narrow
    for span in location.spans:
        assert _cluster_edge(text, span.start) and _cluster_edge(text, span.end)
        assert unicodedata.normalize("NFC", text[span.slice]) == value


def _policy(allowed: list[str] | None = None, excluded: list[str] | None = None) -> EffectiveLabelPolicy:
    return EffectiveLabelPolicy.from_labels(allowed_labels=allowed, excluded_labels=excluded or [])


def test_parse_drops_blank_and_ineligible_items_and_collapses_repeats() -> None:
    reply = AugmenterResponse.model_validate(
        {
            "entities": [
                {"value": " Alice ", "label": "First_Name"},
                {"value": "Alice", "label": "first_name"},
                {"value": "", "label": "first_name"},
                {"value": "Bob"},
                {"value": "Bob", "label": "nagroup_g1"},
                {"value": "Bob", "label": "first name!"},
                {"value": "x@y.z", "label": "email"},
                {"value": "4111", "label": "token"},
                {"value": "Carol", "label": "nickname", "context_before": "ignored"},
            ]
        }
    )
    parsed = parse_response(reply, policy=_policy(excluded=["email"]), regex_constrained_labels=["token"])
    assert parsed.proposals == (Proposal("Alice", "first_name"), Proposal("Carol", "nickname"))
    assert (parsed.items, parsed.blank, parsed.ineligible) == (9, 2, 4)


def test_strict_parse_drops_labels_outside_the_allowed_set() -> None:
    reply = AugmenterResponse.model_validate(
        {"entities": [{"value": "Alice", "label": "first_name"}, {"value": "Carol", "label": "nickname"}]}
    )
    parsed = parse_response(reply, policy=_policy(allowed=["first_name"]))
    assert parsed.proposals == (Proposal("Alice", "first_name"),)
    assert parsed.ineligible == 1


@pytest.mark.parametrize(
    "label",
    ["patient-id", "patient id", "patient.id", "patient/id", unicodedata.normalize("NFD", "étiquette")],
)
def test_a_configured_label_of_any_shape_is_eligible(label: str) -> None:
    """A label the caller configured is eligible whatever its characters; the shape check is for invented labels."""
    reply = AugmenterResponse.model_validate({"entities": [{"value": "MRN-1", "label": label}]})
    key = label.strip().casefold()
    parsed = parse_response(reply, policy=_policy(allowed=[label]), configured_labels=[label])
    assert parsed.proposals == (Proposal("MRN-1", key),)
    assert parsed.ineligible == 0


def test_permissive_configured_label_is_eligible_and_an_invented_odd_label_is_not() -> None:
    reply = AugmenterResponse.model_validate(
        {"entities": [{"value": "ZX-77", "label": "Ticket-ID"}, {"value": "Q-1", "label": "foo-bar"}]}
    )
    parsed = parse_response(reply, policy=_policy(), configured_labels=["first_name", "ticket-id"])
    assert parsed.proposals == (Proposal("ZX-77", "ticket-id"),)
    assert parsed.ineligible == 1


@pytest.mark.parametrize(
    ("text", "items"),
    [
        pytest.param("Call Anna today", [("Ann", "first_name"), ("Anna", "first_name")], id="Ann-then-Anna"),
        pytest.param(
            unicodedata.normalize("NFC", "Gặp Lê nhé"),
            [(unicodedata.normalize("NFD", "Lê"), "first_name"), (unicodedata.normalize("NFC", "Lê"), "first_name")],
            id="narrow-vs-exact",
        ),
    ],
)
def test_the_lowest_tier_wins_whatever_the_item_order(text: str, items: list[tuple[str, str]]) -> None:
    """Two proposals that land on the same span and label give one observation, located by the lowest tier, so the
    protect rule does not depend on the order the model wrote them in."""
    view = SourceView(
        source_text_ref=SourceTextRef(record_id="r", field_id="text"), start_position=0, end_position=len(text)
    )
    seen = []
    for order in (items, items[::-1]):
        reply = AugmenterResponse.model_validate({"entities": [{"value": v, "label": label} for v, label in order]})
        placed = place_proposals(
            canonical_text=text, source_view=view, parsed=parse_response(reply, policy=_policy()), seed_values=()
        )
        result = _to_detection_result(
            canonical_text=text,
            source_view=view,
            occurrences=placed.occurrences,
            detection_result_id="augmentation",
            source_instance="m",
        )
        seen.append([(o.span, o.label, o.locate_tier) for o in result.observations])
    assert seen[0] == seen[1]
    assert [tier for _, _, tier in seen[0]] == [LocateTier.exact]
