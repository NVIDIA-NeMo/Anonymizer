# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contact evidence in the optional source check."""

from __future__ import annotations

import pytest

from anonymizer.engine.rewrite.name_evidence import mask_retained, source_names


def test_shared_domain_keeps_one_witness_per_candidate_occurrence() -> None:
    source = "Dr. Lea Ho. Write a@NORTH.example or b@north.example."
    candidate = "Lea, consult new@north.EXAMPLE, [***]@north.example or NORTH.example."
    evidence = source_names(source)
    matches = evidence.retained(candidate)
    assert [source[m.source_span.slice] for m in matches] == ["Lea", *["NORTH.example"] * 3]
    assert [candidate[m.candidate_span.slice] for m in matches] == [
        "Lea",
        "north.EXAMPLE",
        "north.example",
        "NORTH.example",
    ]
    with pytest.raises(ValueError):
        mask_retained(candidate, matches[1:])
    masked = mask_retained(candidate, matches)
    assert masked == "[***], consult new@[***], [***]@[***] or [***]."
    assert not evidence.retained(masked)


def test_whole_and_partial_addresses_are_not_counted_twice() -> None:
    source = "Use agent.tag+ops@équipe.example."
    candidate = "Agent.Tag+ops@E\u0301quipe.example and agent.tag+ops@other.example"
    matches = source_names(source).retained(candidate)
    assert [source[m.source_span.slice] for m in matches] == ["agent.tag+ops@équipe.example", "agent.tag+ops"]
    assert mask_retained(candidate, matches) == "[***] and [***]@other.example"


def test_unrelated_words_labels_and_longer_hosts_are_not_domains() -> None:
    source = "Reach contact@blue.example. See public.example. Ignore @team.example."
    candidate = (
        "Contact the blue team. contact. public.example team.example example "
        "new@pale-blue.example blue.example.net sub.blue.example other@blue.examples _blue.example"
    )
    assert not source_names(source).retained(candidate)


def test_name_inside_a_retained_address_uses_one_edit() -> None:
    candidate = "Reach Mira@north.example now."
    matches = source_names("Dr. Mira Lee uses Mira@north.example").retained(candidate)
    assert len(matches) == 2  # Two independent witnesses, one merged mask.
    assert mask_retained(candidate, matches) == "Reach [***] now."
