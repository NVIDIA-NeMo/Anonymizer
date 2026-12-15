# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from anonymizer import DEFAULT_ENTITY_LABELS, DEFAULT_LABEL_GROUPS, DetectionLabelGroup
from anonymizer.config.anonymizer_config import AnonymizerConfig, Detect
from anonymizer.config.regex import RegexRule
from anonymizer.config.replace_strategies import Redact


def test_label_groups_default_to_off() -> None:
    assert Detect().label_groups is None
    assert Detect().resolve().label_groups is None


def test_default_grouping_covers_every_default_label_once() -> None:
    labels = [label for group in DEFAULT_LABEL_GROUPS for label in group.labels]

    assert sorted(labels) == sorted(DEFAULT_ENTITY_LABELS)
    assert len({group.name for group in DEFAULT_LABEL_GROUPS}) == len(DEFAULT_LABEL_GROUPS)


@pytest.mark.parametrize("value", ["default", ["default"], DEFAULT_LABEL_GROUPS])
def test_default_accepts_the_name_and_the_constant(value: object) -> None:
    assert Detect(label_groups=value).label_groups == list(DEFAULT_LABEL_GROUPS)


def test_default_grouping_resolves_the_default_labels_without_an_other_group() -> None:
    groups = Detect(label_groups="default").resolve().label_groups

    assert groups is not None
    assert [name for name, _ in groups] == [group.name for group in DEFAULT_LABEL_GROUPS]
    assert sorted(label for _, labels in groups for label in labels) == sorted(DEFAULT_ENTITY_LABELS)


def test_resolve_keeps_effective_labels_only_and_sends_the_rest_to_other() -> None:
    detect = Detect(entity_labels=["first_name", "city", "ticket_id"], label_groups="default")

    assert detect.resolve().label_groups == (
        ("person", ("first_name",)),
        ("geo_address", ("city",)),
        ("other", ("ticket_id",)),
    )


def test_resolve_drops_excluded_labels_and_empty_groups() -> None:
    detect = Detect(
        entity_labels=["first_name", "last_name", "city"],
        excluded_entity_labels=["city"],
        label_groups=[
            DetectionLabelGroup(name="person", labels=["first_name", "last_name"]),
            DetectionLabelGroup(name="geo", labels=["city"]),
        ],
    )

    assert detect.resolve().label_groups == (("person", ("first_name", "last_name")),)


def test_a_configured_other_group_receives_the_unassigned_labels() -> None:
    detect = Detect(
        entity_labels=["first_name", "ticket_id", "city"],
        label_groups=[
            DetectionLabelGroup(name="other", labels=["city"]),
            DetectionLabelGroup(name="person", labels=["first_name"]),
        ],
    )

    assert detect.resolve().label_groups == (("other", ("city", "ticket_id")), ("person", ("first_name",)))


def test_permissive_defaults_put_custom_regex_labels_in_other() -> None:
    detect = Detect(label_groups="default", regex_rules=[RegexRule(label="ticket_id", pattern="TKT-[0-9]+")])

    groups = dict(detect.resolve().label_groups or ())
    assert groups["other"] == ("ticket_id",)


def test_group_labels_are_normalized_and_deduplicated() -> None:
    group = DetectionLabelGroup(name="person", labels=[" First_Name ", "first_name", "LAST_NAME"])

    assert group.labels == ["first_name", "last_name"]


@pytest.mark.parametrize("name", ["Person", "geo-address", "", "with space"])
def test_group_name_must_be_lowercase_snake(name: str) -> None:
    with pytest.raises(ValidationError):
        DetectionLabelGroup(name=name, labels=["first_name"])


def test_reserved_label_in_a_group_is_rejected() -> None:
    with pytest.raises(ValidationError, match="reserved"):
        DetectionLabelGroup(name="x", labels=["nagroup_g1"])


def test_duplicate_group_names_are_rejected() -> None:
    with pytest.raises(ValidationError, match="names must be unique"):
        Detect(
            label_groups=[
                DetectionLabelGroup(name="a", labels=["first_name"]),
                DetectionLabelGroup(name="a", labels=["city"]),
            ]
        )


def test_a_label_in_two_groups_is_rejected() -> None:
    with pytest.raises(ValidationError, match="one label group only"):
        Detect(
            label_groups=[
                DetectionLabelGroup(name="a", labels=["first_name"]),
                DetectionLabelGroup(name="b", labels=["first_name", "city"]),
            ]
        )


def test_an_empty_group_list_is_rejected() -> None:
    with pytest.raises(ValidationError, match="must not be empty"):
        Detect(label_groups=[])


def test_label_groups_accept_json_text() -> None:
    one = Detect(label_groups=['{"name": "person", "labels": ["first_name"]}'])
    many = Detect(label_groups=json.dumps([{"name": "person", "labels": ["first_name"]}]))

    assert one.label_groups == many.label_groups == [DetectionLabelGroup(name="person", labels=["first_name"])]


def test_label_groups_round_trip_through_config_json() -> None:
    config = AnonymizerConfig(replace=Redact(), detect=Detect(label_groups="default"))

    restored = AnonymizerConfig.model_validate_json(config.model_dump_json())

    assert restored == config
    assert restored.detect.resolve().label_groups == config.detect.resolve().label_groups
