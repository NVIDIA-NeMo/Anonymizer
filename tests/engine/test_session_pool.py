# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Session alternatives are independently authorized for each delivered edit."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from unittest.mock import patch

import pytest

from anonymizer.config.replace_strategies import Substitute
from anonymizer.engine.constants import COL_REPLACED_TEXT
from anonymizer.engine.graph_core.authoring import GraphScope, Mention
from anonymizer.engine.graph_core.session import BY_VALUE, Session, SessionSnapshot, SubstituteDecision
from anonymizer.engine.graph_core.span import Span
from anonymizer.engine.replace.occurrence_plan import OccurrencePlan, SessionReads, TextRule, bind
from anonymizer.engine.replace.session_use import Receipt, SessionPlan
from anonymizer.engine.value_matching import FoldedValues, MatchMode, _term_ranges, matcher
from tests.engine.test_substitute_record_route import FN, _frame, _met, _run

MASK = "[SUBSTITUTE_FIRST_NAME_1]"


def test_a_pool_never_takes_a_later_proposal_or_a_spelling_in_an_unmarked_sibling() -> None:
    frame = _frame(("Alice", [("Alice", FN)]), ("Bob", [("Bob", FN)]), ("Ask Véra", []))
    method = Substitute(consistency="session", fallback_pool={FN: ("Vera", "Erin", "Alice Smith", "Jo")})
    result, model = _run(frame, {"Alice": "Alice", "Bob": "ERIN"}, method=method)
    _met(result)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Jo", "ERIN", "Ask Véra"]
    assert not result.placeholder_counts
    assert model.calls == 1


@pytest.mark.parametrize(
    ("alternate", "expected"),
    [((), MASK), (("jo",), MASK), (("Lee", "Jo"), "Jo")],
)
def test_shared_pool_uses_exact_intersection_in_first_label_order(alternate: tuple[str, ...], expected: str) -> None:
    frame = _frame(("Alice", [("Alice", FN)]), ("Alice", [("Alice", "name")]))
    method = Substitute(consistency="session", fallback_pool={FN: ("Jo", "Lee"), "name": alternate})
    result, _ = _run(frame, {"Alice": "Alice"}, method=method)
    _met(result)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [expected, expected]


@pytest.mark.parametrize("source", ["", " and Véra"])
def test_distinct_labels_cannot_consume_a_folded_alternative_twice(source: str) -> None:
    frame = _frame(("Alice and Bob" + source, [("Alice", FN), ("Bob", "name")]))
    method = Substitute(consistency="session", fallback_pool={FN: ("Vera", "Lee"), "name": ("VERA", "Jo")})
    result, _ = _run(frame, {"Alice": "Alice", "Bob": "Bob"}, method=method)
    _met(result)
    first = "Lee" if source else "Vera"
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [f"{first} and Jo{source}"]


def test_no_pool_index_is_built_without_a_refusal() -> None:
    method = Substitute(consistency="session", fallback_pool={FN: ("Jo",)})
    with (
        patch.object(SessionPlan, "_alternative", side_effect=AssertionError),
        patch.object(SessionPlan, "_history_allows", side_effect=AssertionError),
    ):
        result, _ = _run(_frame(("Alice", [("Alice", FN)])), {"Alice": "Vera"}, method=method)
    _met(result)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Vera"]


@pytest.mark.parametrize("forged", ["unlisted", "different eligible", "producer"])
def test_changed_pool_receipt_cannot_release_or_publish(forged: str) -> None:
    method = Substitute(consistency="session", fallback_pool={FN: ("Jo", "Lee")})
    choose = SessionPlan._alternative

    def altered(plan: SessionPlan, refused: Receipt, mentions: Sequence[Mention]) -> Receipt:
        choice = choose(plan, refused, mentions)
        assert choice and choice.pool and choice.value == "Jo" and choice.answer is None
        assert refused.answer and refused.answer.value == "Alice"
        if forged == "producer":
            return replace(choice, answer=refused.answer)
        return replace(choice, value="Lee" if forged == "different eligible" else "Vera")

    with patch.object(SessionPlan, "_alternative", altered):
        result, _ = _run(_frame(("Alice", [("Alice", FN)])), {"Alice": "Alice"}, method=method)
    assert result.outcomes and [reason.cause for reason in result.outcomes[0].reasons] == ["pool_mismatch"]
    assert not result.outcomes[0].protected
    assert result.session_changes and result.session_changes.accepted == 0


@pytest.mark.parametrize("pool", [(), ("ID AC1203", "MÁYA   Lee Green", "Jo")])
def test_restored_originals_and_compositions_restrict_pool_only(pool: tuple[str, ...]) -> None:
    session = Session(stable_replacements=True)
    seed = SubstituteDecision(
        (BY_VALUE, "", "ac1203"), "QZ1321", shaping_label="account_number", labels=("account_number",)
    )
    name = SubstituteDecision(
        (BY_VALUE, "", "lee"),
        "Rose",
        shaping_label="last_name",
        labels=("last_name",),
        composed_originals=("Máya Lee",),
    )
    session._accept([(seed, "seed"), (name, "seed")])
    restored = Session.restore(SessionSnapshot.from_bytes(session.snapshot().to_bytes()))
    target = GraphScope().datum("Alice")
    m = Mention(target, Span(0, 5), FN, "Alice")
    bindings = bind([m], (), "session")
    occurrences = OccurrencePlan.prepare([target], {target: [m]}, bindings)
    plan = SessionPlan(
        SessionReads(restored._view()),
        bindings,
        FoldedValues([]),
        {target: TextRule()},
        occurrences,
        fallback_pool={FN: pool} if pool else {},
        sources=(target.text,),
    )
    plan.prepare([target], {target: set()})
    (request,) = occurrences.requests(stable=True)
    occurrences.receive(request, {"c1": "Alice"})
    uses = plan.settle(target, Counter())
    assert uses[m][1:] == (("Jo", "pool") if pool else (MASK, "placeholder"))


@pytest.mark.parametrize("text", ["Jo Lee", " K. Ann-lee_012 ", "Jo•李明王", "Àna氏", "Alice@y.net", "🦄007!"])
def test_history_ranges_agree_with_the_literal_matcher(text: str) -> None:
    expected = set()
    search = matcher(MatchMode.EXACT)
    for start in range(len(text)):
        for end in range(start + 1, len(text) + 1):
            value = text[start:end]
            if value != value.strip():
                continue
            for found in search.match([value], text, "").values():
                if Span(start, end) in found.source:
                    expected.add((start, end))
    ranges = list(_term_ranges(text))
    assert len(set(ranges)) == len(ranges)
    assert set(ranges) == expected


def test_history_ranges_decline_over_budget_and_keep_a_single_long_word() -> None:
    reads = SessionReads(Session(stable_replacements=True)._view())
    plan = SessionPlan(reads, {}, FoldedValues([]), {}, OccurrencePlan({}, {}, {}))
    with patch.object(reads, "is_original", return_value=False) as probe:
        assert not plan._history_allows("word " * 23)
        assert probe.call_count == 256
        assert plan._history_allows("a" * 1024)
        assert probe.call_count == 257
