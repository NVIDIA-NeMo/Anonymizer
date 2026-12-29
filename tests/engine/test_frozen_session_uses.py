# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from weakref import ref

import pytest

from anonymizer.engine.edits import Edit, Edits, Gap
from anonymizer.engine.graph_core.authoring import Datum, GraphScope, Identity, Mention
from anonymizer.engine.graph_core.session import (
    BY_VALUE,
    FALLBACK,
    CompositionDecision,
    Decision,
    Session,
    SessionSnapshot,
    SubjectKey,
    SubstituteDecision,
)
from anonymizer.engine.replace.occurrence_plan import OccurrencePlan, SessionReads, TextRule, Use, bind, own_text
from anonymizer.engine.replace.session_use import FrozenUses, SessionPlan, freeze_uses
from anonymizer.engine.spans import Span
from anonymizer.engine.value_matching import FoldedValues

FN = "first_name"
LN = "last_name"
ALICE = (BY_VALUE, "", "alice")
STONE = (BY_VALUE, "", "stone")


def _settled(
    target: Datum,
    mentions: tuple[Mention, ...],
    answers: tuple[str, ...],
    *,
    session: Session | None = None,
    pool: Mapping[str, tuple[str, ...]] | None = None,
    identities: tuple[Identity, ...] = (),
) -> tuple[SessionPlan, dict[Mention, Use]]:
    bindings = bind(mentions, identities, "session")
    occurrences = OccurrencePlan.prepare([target], {target: mentions}, bindings)
    plan = SessionPlan(
        SessionReads((session or Session(stable_replacements=True))._view()),
        bindings,
        FoldedValues([]),
        {target: TextRule(own=own_text(target.text, mentions))},
        occurrences,
        fallback_pool=pool or {},
        sources=(target.text,),
    )
    plan.prepare([target], {target: set()})
    if answers:
        (request,) = occurrences.requests(stable=True)
        occurrences.receive(request, dict(zip(request.entries, answers, strict=True)))
    else:
        assert not occurrences.requests(stable=True)
    return plan, plan.settle(target, Counter())


def _render(target: Datum, frozen: FrozenUses) -> Edits:
    return Edits(target.text, (Edit(use.span, use.rendered, use.label) for use in frozen.occurrences))


def _apply(decisions: tuple[Decision, ...], session: Session | None = None) -> Session:
    session = session or Session(stable_replacements=True)
    session._accept([(decision, "receipt") for decision in decisions])
    return Session.restore(SessionSnapshot.from_bytes(session.snapshot().to_bytes()))


def test_repeated_occurrence_keeps_stored_spelling_and_its_own_pair_support() -> None:
    target = GraphScope().datum("Alice Stone saw ALICE.")
    first = Mention(target, Span(0, 5), FN)
    last = Mention(target, Span(6, 11), LN)
    repeat = Mention(target, Span(16, 21), "name")
    plan, uses = _settled(target, (first, last, repeat), ("Jo", "Winter"))
    frozen = freeze_uses(plan, dict(reversed(tuple(uses.items()))))
    plan_ref = ref(plan)
    del plan
    assert plan_ref() is None

    edits = _render(target, frozen)
    annotated = tuple(frozen.pieces(edits))
    assert "".join(piece.text if isinstance(piece, Gap) else piece.replacement for piece, _ in annotated) == (
        "Jo Winter saw JO."
    )
    assert tuple(use for _, use in annotated if use is not None) == frozen.occurrences
    assert frozen.occurrences[-1].producer == frozen.occurrences[0].producer
    assert [use.rendered for use in frozen.occurrences] == ["Jo", "Winter", "JO"]
    restored = _apply(frozen.decisions())
    assert restored._view().is_original("Alice Stone")
    primary = restored._view().assignment(ALICE)
    assert primary and primary.labels == (FN, "name")

    only_repeat = frozen.select([2])
    restored = _apply(only_repeat.decisions())
    primary = restored._view().assignment(ALICE)
    assert primary and (primary.value, primary.labels) == ("Jo", ("name",))
    assert restored._view().assignment(STONE) is None
    assert not restored._view().is_original("Alice Stone")
    assert frozen.select([]).decisions() == ()
    assert tuple(use.index for use in frozen.select([1, 0]).occurrences) == (0, 1)
    with pytest.raises(ValueError, match="unavailable occurrence"):
        only_repeat.select([0])
    with pytest.raises(ValueError, match="frozen occurrence"):
        tuple(frozen.pieces(Edits(target.text, (replace(edits[0], replacement="JP"), *edits[1:]))))


def test_homonyms_with_distinct_slots_are_selected_by_occurrence() -> None:
    target = GraphScope().datum("Alice met Alice.")
    first = Mention(target, Span(0, 5), FN)
    second = Mention(target, Span(10, 15), FN)
    customer, employee = SubjectKey("customer"), SubjectKey("employee")
    plan, uses = _settled(
        target,
        (first, second),
        ("Maya", "Jo"),
        identities=(Identity(target, first.span, customer), Identity(target, second.span, employee)),
    )
    frozen = freeze_uses(plan, uses)
    assert _render(target, frozen).apply() == "Maya met Jo."
    restored = _apply(frozen.select([1]).decisions())
    assert restored._view().lookup((customer, FN, "alice")) is None
    assert restored._view().lookup((employee, FN, "alice")) == "Jo"


def test_composed_mask_counts_as_pair_presence_but_cannot_reserve_its_hidden_answer() -> None:
    target = GraphScope().datum("Alice Stone")
    mentions = (Mention(target, Span(0, 5), FN), Mention(target, Span(6, 11), LN))
    session = _apply((Decision((BY_VALUE, "", "jo winter"), "Erin Stark"),))
    plan, uses = _settled(target, mentions, ("Jo", "Winter"), session=session)
    frozen = freeze_uses(plan, uses)
    first, last = frozen.occurrences
    assert not first.composed and last.composed
    assert last.rendered == "[SUBSTITUTE_LAST_NAME_1]"
    assert frozen.select([1]).decisions() == ()
    (full,) = frozen.decisions()
    (partial,) = frozen.select([0]).decisions()
    assert isinstance(full, SubstituteDecision) and isinstance(partial, SubstituteDecision)
    assert full.composed_originals == ("alice stone",)
    assert partial.composed_originals == ()
    restored = _apply((full,), session)
    assert restored._view().lookup(STONE) is None
    assert restored._view().is_original("Alice Stone")


@pytest.mark.parametrize("pooled", [False, True])
def test_local_reservation_does_not_replace_generic_held_assignment(pooled: bool) -> None:
    target = GraphScope().datum("Alice Stone saw Jo.")
    mentions = (Mention(target, Span(0, 5), FN), Mention(target, Span(6, 11), LN))
    session = _apply((Decision(ALICE, "Jo"), Decision(STONE, "Winter")))
    plan, uses = _settled(
        target,
        mentions,
        ("Jo" if pooled else "Maya",),
        session=session,
        pool={FN: ("Maya",)} if pooled else None,
    )
    frozen = freeze_uses(plan, uses)
    assert frozen.occurrences[0].basis == ("pool_fallback" if pooled else "fallback")
    reservation = Decision((FALLBACK, FN, "maya"), "maya")
    assert frozen.decisions() == (
        reservation,
        Decision(STONE, "Winter"),
        CompositionDecision(STONE, "Winter", composed_originals=("Alice Stone",)),
    )
    assert frozen.select([0]).decisions() == (reservation,)
    assert frozen.select([1]).decisions() == (Decision(STONE, "Winter"),)
    restored = _apply(frozen.select([0]).decisions(), session)
    assert restored._view().lookup(ALICE) == "Jo"
    assert restored._view().assigned_elsewhere("Maya", ALICE)
    assert not restored._view().is_original("Alice Stone")


def test_forged_pool_refusal_blocks_the_candidate_even_after_selection() -> None:
    target = GraphScope().datum("Alice Stone")
    first = Mention(target, Span(0, 5), FN)
    last = Mention(target, Span(6, 11), LN)
    plan, uses = _settled(target, (first, last), ("Alice", "Winter"), pool={FN: ("Maya", "Jo")})
    valid = freeze_uses(plan, uses)
    assert len(valid.decisions()) == 2
    plan.receipts[first] = replace(plan.receipts[first], value="Jo")
    uses[first] = plan.receipts[first].render(first, plan)
    forged = freeze_uses(plan, uses)
    assert forged.decisions() == ()
    assert forged.select([1]).decisions() == ()
    assert len(valid.decisions()) == 2
