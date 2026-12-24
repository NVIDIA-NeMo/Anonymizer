# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``_answer_identifiers`` finds the call identifiers an answer copies in one pass per answer: the same stretches the
value-by-value search found, without a matcher per call identifier."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from anonymizer.engine.replace import route
from anonymizer.engine.value_matching import FoldedValues, MatchMode, count_values

IDENTIFIERS = (
    "AB00001",
    "AB00002",
    "Zoë",
    "zoe",
    "Ana María",
    "José Ortega",
    "Li",
    "ID",
    "****",
    "東京",
    "x-9",
)

FORMS = (
    "AB00001",
    "ab00001",
    "Account AB00002 and AB00001",
    "AB000012",
    "XAB00001",
    "Zoe",
    "ZOË Smith",
    "zoë",
    "ana maria",
    "Ana",
    "José",
    "Jose Ortega Ruiz",
    "Lisa",
    "Li Wei",
    "my ID card",
    "id",
    "pass ****",
    "東京都",
    "X-9 and x-9",
    "AB00001​AB00002",
    "nothing here",
    "",
)


def _reference(forms: Sequence[str], identifiers: FoldedValues) -> list[str]:
    """The value-by-value search ``_answer_identifiers`` replaced: one matcher per call identifier per answer."""
    found: dict[str, None] = {}
    for form in forms:
        if not identifiers.holds(form):
            continue
        values = [value for value in identifiers.values if FoldedValues((value,)).holds(form)]
        for leftover in count_values("", (), form, values=values, mode=MatchMode.FOLDED):
            found.update(dict.fromkeys(form[span.slice] for span in leftover.output_spans))
    return list(found)


@pytest.mark.parametrize("form", FORMS)
def test_each_answer_matches_the_value_by_value_search(form: str) -> None:
    identifiers = FoldedValues(IDENTIFIERS)
    assert route._answer_identifiers([form], identifiers) == _reference([form], identifiers)


def test_all_answers_together_match_the_value_by_value_search() -> None:
    identifiers = FoldedValues(IDENTIFIERS)
    assert route._answer_identifiers(list(FORMS), identifiers) == _reference(list(FORMS), identifiers)


def test_one_search_per_answer_whatever_the_number_of_identifiers(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[Any] = []
    counted: list[Any] = []

    class Counting(FoldedValues):
        def __init__(self, values: Any) -> None:
            built.append(values)
            super().__init__(values)

    def counting(*args: Any, **kwargs: Any) -> Any:
        counted.append(kwargs.get("values"))
        return count_values(*args, **kwargs)

    identifiers = FoldedValues(f"AB{i:05d}" for i in range(500))
    forms = [f"AB{i:05d}" for i in range(0, 500, 5)]
    monkeypatch.setattr(route, "FoldedValues", Counting)
    monkeypatch.setattr(route, "count_values", counting)

    assert route._answer_identifiers(forms, identifiers) == forms
    assert built == []
    assert len(counted) == len(forms)
    assert all(len(values) == 1 for values in counted)
