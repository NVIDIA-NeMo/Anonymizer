# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Only surviving uses reserve substitutes across Records."""

from __future__ import annotations

import re

import pytest

import anonymizer as a
from anonymizer import graph as g

_NAMES = re.compile("Alice|Bob|Cathy|Erin Vale")
_MASK = "[SUBSTITUTE_FIRST_NAME_1]"


def _detect(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    return tuple(a.DetectedSpan(*m.span(), "first_name", m.group()) for m in _NAMES.finditer(view.text))


def _run(texts: dict[str, str], *, reverse: bool, bound: bool = True, bob: str = "Carol") -> a.BoundResult:
    rows = [{"id": key, "text": text} for key, text in texts.items()]
    data = a.bind(rows[::-1] if reverse else rows, fields=["text"])
    identities = [
        g.Identity(data.datum(key, "text"), g.Span(*m.span()), g.SubjectKey(m.group()))
        for key, text in texts.items()
        for m in _NAMES.finditer(text)
    ]
    detect = a.Detect(entity_labels=["first_name"], builtin_regexes=False)
    analysis = data.resolve(accepted=identities if bound else []).detect(detect, detector=_detect)
    values = {"Alice": "Erin", "Bob": bob, "Cathy": "Erin", "Erin Vale": "Kim Rowe"}

    def propose(request: a.Proposal) -> dict[str, str]:
        return {entry.alias: values[entry.value] for entry in request.entries}

    return a.Anonymizer().execute(analysis.replace(a.Substitute(), proposer=propose))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("bob", ["Carol", "Robin"])
def test_surviving_name_reserves_its_value_even_with_a_refused_neighbor(reverse: bool, bob: str) -> None:
    result = _run({"a": "Alice met Bob near Carol.", "c": "Cathy saw Dale."}, reverse=reverse, bob=bob)
    alice, cathy = (_MASK, "Erin") if reverse else ("Erin", _MASK)
    neighbor = "Robin" if bob == "Robin" else ("[SUBSTITUTE_FIRST_NAME_2]" if reverse else _MASK)
    assert result.released == {
        "a": {"text": f"{alice} met {neighbor} near Carol."},
        "c": {"text": f"{cathy} saw Dale."},
    }


@pytest.mark.parametrize("reverse", [False, True])
def test_name_hidden_to_avoid_composing_an_identifier_releases_its_value(reverse: bool) -> None:
    result = _run({"a": "Alice Vale.", "c": "Cathy called.", "e": "Erin Vale called."}, reverse=reverse)
    assert result.released == {
        "a": {"text": f"{_MASK} Vale."},
        "c": {"text": "Erin called."},
        "e": {"text": "Kim Rowe called."},
    }


@pytest.mark.parametrize("reverse", [False, True])
def test_unbound_records_can_share_a_substitute(reverse: bool) -> None:
    result = _run({"a": "Alice met Bob near Carol.", "c": "Cathy saw Dale."}, reverse=reverse, bound=False)
    assert result.released == {"a": {"text": f"Erin met {_MASK} near Carol."}, "c": {"text": "Erin saw Dale."}}
