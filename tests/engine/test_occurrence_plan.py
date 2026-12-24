# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixtures for the occurrence plan of Substitute (``occurrence_plan``).

Every model answer is scripted and every candidate is a hand-written string. The comparisons with the pair path
(``pair_apply``: the pair request's filter and fold, then span application) say whether a result is the same or
differs by design. The cases across calls pin current behaviour.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import pytest

from anonymizer.engine.edits import Edit
from anonymizer.engine.graph_core.authoring import Assessment, Assessor
from anonymizer.engine.graph_core.session import BY_VALUE, Decision, Session, SessionView, Slot
from anonymizer.engine.replace import occurrence_plan
from anonymizer.engine.replace.llm_replace_workflow import (
    _filter_replacement_map_to_input_entities,
    _fold_replacement_maps,
)
from anonymizer.engine.replace.occurrence_plan import (
    Binding,
    Key,
    ProposalRequest,
    Scope,
    Use,
    bind,
    build_request,
    check,
    check_answers,
    composed_names,
    first_label,
    match_answers,
    plan_uses,
    render,
    slot_of,
)
from anonymizer.engine.replace.route import _verify_patches
from anonymizer.engine.replace.strategies import ReplacementApplication, _apply_span_entries, _parse_replacements
from anonymizer.engine.schemas import EntitiesByValueSchema
from anonymizer.engine.spans import Span
from anonymizer.engine.value_matching import FoldedValues, MatchMode, count_values
from anonymizer.graph import Datum, GraphScope, Identity, Mention, ProtectionGraph, SubjectKey

S1, S2 = SubjectKey("subject-1"), SubjectKey("subject-2")
FN, LN = "first_name", "last_name"
S2_SLOT: Slot = (S2, FN, "alice")

Marks = Sequence[tuple[str, str]]  # (word, label), found left to right
Declared = Sequence[tuple[int, SubjectKey]]  # (index of the mark, subject): an identity over exactly that mark


def build(*records: tuple[str, Marks, Declared]) -> ProtectionGraph:
    """A graph with one target per record, its marks as mentions and its declared marks as identities."""
    scope = GraphScope()
    targets = tuple(scope.datum(text) for text, _, _ in records)
    mentions: list[Mention] = []
    identities: list[Identity] = []
    for target, (text, marks, declared) in zip(targets, records):
        found: list[Mention] = []
        at = 0
        for word, label in marks:
            start = text.index(word, at)
            at = start + len(word)
            found.append(Mention(target, Span(start, at), label, word))
        identities.extend(
            Identity(target, Span(found[i].span.start, found[i].span.end), subject) for i, subject in declared
        )
        mentions.extend(found)
    return ProtectionGraph(scope, targets, tuple(mentions), identities=tuple(identities))


def of(g: ProtectionGraph, target: Datum) -> tuple[Mention, ...]:
    return tuple(m for m in g.mentions if m.datum == target)


def reply(request: ProposalRequest, *answers: dict[str, str], attempt: int | None = None) -> dict[str, object]:
    return {
        "request_id": request.request_id,
        "attempt": request.attempt if attempt is None else attempt,
        "replacements": list(answers),
    }


def echo(original: str, label: str, synthetic: str) -> dict[str, str]:
    return {"original": original, "label": label, "synthetic": synthetic}


def alias(name: str, synthetic: str) -> dict[str, str]:
    return {"id": name, "synthetic": synthetic}


@dataclass(frozen=True)
class Run:
    """One scripted call (test harness only)."""

    bindings: dict[Mention, Binding]
    requests: tuple[ProposalRequest, ...]
    problems: list[tuple[str, str]]
    uses: dict[Mention, Use]
    unresolved: dict[Mention, str]


def run(
    g: ProtectionGraph,
    scope: Scope,
    answers: Mapping[int, Sequence[dict[str, str]]],
    *,
    key: Key = "value",
    view: SessionView | None = None,
    order: Sequence[int] | None = None,
    attempt: int = 1,
    call_identifiers: Sequence[str] | None = None,
) -> Run:
    bindings = bind(g.mentions, g.identities, scope)
    requests = tuple(
        build_request(f"r{i}", attempt, t, of(g, t), bindings, key=key, view=view) for i, t in enumerate(g.targets)
    )
    answered, problems = [], []
    for i, request in enumerate(requests):
        matched, found = match_answers(request, reply(request, *answers.get(i, ())))
        answered.append((request, matched))
        problems.extend(found)
    targets = g.targets if order is None else tuple(g.targets[i] for i in order)
    uses, unresolved, later = plan_uses(
        targets,
        g.mentions,
        bindings,
        answered,
        key=key,
        view=view,
        call_identifiers=None if call_identifiers is None else FoldedValues(call_identifiers),
    )
    return Run(bindings, requests, problems + later, uses, unresolved)


def own_slot(r: Run, mention: Mention) -> Slot:
    """The slot ``slot_of`` gives a resolved mention, for hand-written plans."""
    slot = slot_of(mention, r.bindings[mention])
    assert slot is not None
    return slot


def rendered(g: ProtectionGraph, i: int, uses: Mapping[Mention, Use]) -> str | None:
    target = g.targets[i]
    out = render(target.text, of(g, target), uses)
    return None if out is None else out[0].apply()


def checked(
    g: ProtectionGraph,
    i: int,
    r: Run,
    candidate: str,
    *,
    uses: Mapping[Mention, Use] | None = None,
    identifiers: Sequence[str] = (),
    view: SessionView | None = None,
    earlier: Mapping[Mention, Use] | None = None,
    key: Key = "value",
) -> list[tuple[str, Mention | None]]:
    target = g.targets[i]
    plan = r.uses if uses is None else uses
    mentions = of(g, target)
    out = render(target.text, mentions, plan)
    edits = {} if out is None else out[1]
    return check(
        target.text,
        mentions,
        r.bindings,
        plan,
        edits,
        candidate,
        identifiers,
        view,
        earlier=earlier,
        key=key,
    )


def accept(session: Session, *decisions: Decision) -> None:
    with session._hold():
        session._accept([(d, "fixture") for d in decisions])


def view_of(session: Session) -> SessionView:
    with session._hold():
        return session._view()


def pair_apply(
    g: ProtectionGraph, raw: Mapping[str, object], fold: Literal["record", "run"] | None = None
) -> tuple[str, ReplacementApplication, dict]:
    """The pair path for one record: the pair request's filter, optionally its fold, then span application."""
    target = g.targets[0]
    labels: dict[str, dict[str, None]] = {}
    for m in of(g, target):
        labels.setdefault(target.text[m.span.slice], {})[m.label] = None
    parsed = EntitiesByValueSchema.model_validate(
        {"entities_by_value": [{"value": v, "labels": list(ls)} for v, ls in labels.items()]}
    )
    rmap: dict = _filter_replacement_map_to_input_entities(raw_map=raw, parsed_entities=parsed, retry_unfilled=True)
    if fold is not None:
        rmap = _fold_replacement_maps([rmap], fold)[0]
    spans = tuple((m.span.start, m.span.end, target.text[m.span.slice], m.label) for m in of(g, target))
    text, application = _apply_span_entries(target.text, spans, _parse_replacements(rmap), allow_value_fallback=True)
    return text, application, rmap


def names(findings: Sequence[tuple[str, Mention | None]]) -> list[str]:
    return [name for name, _ in findings]


# ---------------------------------------------------------------- compared with the pair path


def test_one_echo_matches_the_pair_path() -> None:
    """Same as the pair path: text and skip counts equal ``_apply_span_entries``, and ``_verify_patches`` passes."""
    g = build(("May met May", [("May", FN), ("May", FN)], []))
    raw = {"replacements": [echo("May", FN, "Priya")]}
    r = run(g, "record", {0: raw["replacements"]})
    assert [len(q.entries) for q in r.requests] == [1]
    assert r.problems == [] and r.unresolved == {}
    ours = rendered(g, 0, r.uses)
    assert ours == "Priya met Priya"
    text, application, _ = pair_apply(g, raw)
    assert ours == text
    assert application.skipped_span_count == 0 == len(g.mentions) - len(r.uses)
    target = g.targets[0]
    verdict = _verify_patches(ours, target.text, g.mentions, raw, application.to_metrics(), Assessor(target))
    assert verdict.satisfied is True
    assert checked(g, 0, r, "Priya met Priya") == []


def test_one_value_under_two_labels() -> None:
    """Keyed by label: same as the pair path. Keyed by value: differs, by design (one slot; the first echo wins)."""
    g = build(("May called on May 3", [("May", FN), ("May", "date")], []))
    raw = {"replacements": [echo("May", FN, "Priya"), echo("May", "date", "June")]}
    pair_text, _, _ = pair_apply(g, raw, fold="record")
    assert pair_text == "Priya called on June 3"

    by_label = run(g, "record", {0: raw["replacements"]}, key="label")
    assert [len(q.entries) for q in by_label.requests] == [2] and by_label.problems == []
    assert rendered(g, 0, by_label.uses) == pair_text
    assert checked(g, 0, by_label, "Priya called on June 3", key="label") == []

    by_value = run(g, "record", {0: raw["replacements"]})
    assert [len(q.entries) for q in by_value.requests] == [1]
    assert by_value.problems == [("ignored_echo", "c1")]
    assert rendered(g, 0, by_value.uses) == "Priya called on Priya 3" != pair_text


def test_two_spellings_get_one_entry() -> None:
    """Differs, by design: one entry and one answer, recased per mention. The pair path lists two values and takes two
    answers; its fold happens to render the same text here."""
    g = build(("Alice met ALICE.", [("Alice", FN), ("ALICE", FN)], []))
    raw = {"replacements": [echo("Alice", FN, "Maya"), echo("ALICE", FN, "Nora")]}
    r = run(g, "record", {0: raw["replacements"]})
    (request,) = r.requests
    assert len(request.entries) == 1 and request.lines() == [{"id": "c1", "value": "Alice", "labels": [FN]}]
    assert r.problems == [("ignored_echo", "c1")]
    assert rendered(g, 0, r.uses) == "Maya met MAYA."
    pair_text, _, pair_map = pair_apply(g, raw, fold="record")
    assert len(pair_map["replacements"]) == 2
    assert pair_text == "Maya met MAYA."
    assert checked(g, 0, r, "Maya met MAYA.") == []


def test_a_repeated_echo_keeps_the_first_answer() -> None:
    """Same as the pair path: a repeated echoed pair keeps the first answer."""
    g = build(("May met May", [("May", FN), ("May", FN)], []))
    raw = {"replacements": [echo("May", FN, "Priya"), echo("May", FN, "June")]}
    r = run(g, "record", {0: raw["replacements"]})
    assert r.problems == [("ignored_echo", "c1")]
    pair_text, application, _ = pair_apply(g, raw)
    assert rendered(g, 0, r.uses) == pair_text == "Priya met Priya"
    assert application.skipped_span_count == 0


def test_a_no_break_space_echo_is_reconciled() -> None:
    """Same as the pair path: an echo whose original holds U+00A0 is reconciled to the detected spelling."""
    g = build(("Mary Ann called", [("Mary Ann", FN)], []))
    raw = {"replacements": [echo("Mary Ann", FN, "Rosa")]}
    r = run(g, "record", {0: raw["replacements"]})
    assert r.problems == []
    pair_text, application, _ = pair_apply(g, raw)
    assert rendered(g, 0, r.uses) == pair_text == "Rosa called"
    assert application.skipped_span_count == 0
    assert checked(g, 0, r, "Rosa called") == []


# ---------------------------------------------------------------- two bound Alices


def two_alices(*extra: tuple[str, str]) -> ProtectionGraph:
    text = "Alice met Alice" + "".join(" and Alice" for _ in extra)
    return build((text, [("Alice", FN), ("Alice", FN), *extra], [(0, S1), (1, S2)]))


def test_each_bound_alice_gets_its_own_name() -> None:
    g = two_alices()
    r = run(g, "record", {0: [alias("c1", "Maya"), alias("c2", "Nora")]})
    assert [b.status for b in r.bindings.values()] == ["bound", "bound"]
    assert [slot_of(m, r.bindings[m]) for m in g.mentions] == [(S1, FN, "alice"), (S2, FN, "alice")]
    assert r.problems == [] and r.unresolved == {}
    assert rendered(g, 0, r.uses) == "Maya met Nora"
    assert checked(g, 0, r, "Maya met Nora") == []


def test_swapped_edit_dict_fails_applicability_twice() -> None:
    g = two_alices()
    r = run(g, "record", {0: [alias("c1", "Maya"), alias("c2", "Nora")]})
    first, second = g.mentions
    swapped = {first: Edit(Span(0, 5), "Nora", FN), second: Edit(Span(10, 15), "Maya", FN)}
    target = g.targets[0]
    found = check(target.text, g.mentions, r.bindings, r.uses, swapped, "Maya met Nora", ())
    assert found == [("edit_mismatch", first), ("edit_mismatch", second), ("reconstruction_mismatch", None)]


def test_one_name_for_two_subjects_is_refused() -> None:
    g = two_alices()
    r = run(g, "record", {0: [alias("c1", "Maya"), alias("c2", "Maya")]})
    first, second = g.mentions
    assert r.unresolved == {second: "substitute_taken"}
    assert rendered(g, 0, r.uses) is None
    forged: dict[Mention, Use] = {**r.uses, second: (own_slot(r, second), "Maya", "proposal")}
    assert names(checked(g, 0, r, "Maya met Maya", uses=forged)) == ["substitute_taken"]


def test_missing_answer_and_uncovered_mention() -> None:
    g = two_alices()
    r = run(g, "record", {0: [alias("c1", "Maya")]})
    first, second = g.mentions
    assert r.problems == [("missing", "c2")]
    assert r.unresolved == {first: "record_failed", second: "bound_answer_missing"}
    complete: dict[Mention, Use] = {
        first: (own_slot(r, first), "Maya", "proposal"),
        second: (S2_SLOT, "Nora", "proposal"),
    }
    target = g.targets[0]
    partial = {first: Edit(Span(0, 5), "Maya", FN)}
    found = check(target.text, g.mentions, r.bindings, complete, partial, "Maya met Alice", ())
    assert found == [("uncovered", second)]


def test_echo_for_two_bound_alices_binds_neither() -> None:
    g = two_alices()
    r = run(g, "record", {0: [echo("Alice", FN, "Maya")]})
    assert r.problems == [("unmatched_echo", ""), ("missing", "c1"), ("missing", "c2")]
    assert r.uses == {} and set(r.unresolved.values()) == {"bound_answer_missing"}


def test_stale_answer_and_superseded_held_slot() -> None:
    g = build(("Alice called", [("Alice", FN)], [(0, S1)]))
    bindings = bind(g.mentions, g.identities, "record")
    request = build_request("r0", 2, g.targets[0], g.mentions, bindings)
    assert match_answers(request, reply(request, alias("c1", "Maya"), attempt=1)) == ({}, [("stale", "")])
    wrong = {**reply(request, alias("c1", "Maya")), "request_id": "r9"}
    assert match_answers(request, wrong) == ({}, [("stale", "")])

    session = Session(stable_replacements=True)
    accept(session, Decision((S1, FN, "alice"), "Maya"))
    before = view_of(session)
    r = run(g, "record", {}, view=before)
    assert [sorted(q.held) for q in r.requests] == [["c1"]] and r.problems == []
    (mention,) = g.mentions
    assert r.uses == {mention: ((S1, FN, "alice"), "Maya", "held")}
    assert checked(g, 0, r, "Maya called", view=before) == []
    accept(session, Decision((S1, FN, "alice"), "Nora", supersedes=True))
    assert checked(g, 0, r, "Maya called", view=view_of(session)) == [("held_mismatch", mention)]


def test_overlapping_edits_and_a_straddling_mention() -> None:
    g = two_alices()
    r = run(g, "record", {0: [alias("c1", "Maya"), alias("c2", "Nora")]})
    first, second = g.mentions
    target = g.targets[0]
    overlapping = {first: Edit(Span(0, 12), "Maya", FN), second: Edit(Span(10, 15), "Nora", FN)}
    assert "overlapping" in names(check(target.text, g.mentions, r.bindings, r.uses, overlapping, "x", ()))

    scope = GraphScope()
    bridge = scope.datum("12-345-67-890")
    a, b = SubjectKey("subject-a"), SubjectKey("subject-b")
    union = Mention(bridge, Span(0, 13), "account_number", "12-345-67-890")
    graph = ProtectionGraph(
        scope, (bridge,), (union,), identities=(Identity(bridge, Span(0, 6), a), Identity(bridge, Span(7, 13), b))
    )
    bindings = bind(graph.mentions, graph.identities, "record")
    assert bindings[graph.mentions[0]] == Binding("unresolved", reason="straddles_declaration")
    assert slot_of(graph.mentions[0], bindings[graph.mentions[0]]) is None
    uses, unresolved, _ = plan_uses(graph.targets, graph.mentions, bindings, [])
    assert uses == {} and unresolved == {graph.mentions[0]: "straddles_declaration"}


def test_undeclared_third_alice_has_its_own_slot() -> None:
    g = two_alices(("Alice", FN))
    r = run(g, "record", {0: [echo("Alice", FN, "Maya")]})
    third = g.mentions[2]
    assert r.bindings[third] == Binding("unbound", scope="record")
    (request,) = r.requests
    assert [entry[0] for entry in request.entries.values()] == [
        (S1, FN, "alice"),
        S2_SLOT,
        (BY_VALUE, "", "alice"),
    ]
    assert r.problems == [("unmatched_echo", ""), ("missing", "c1"), ("missing", "c2"), ("missing", "c3")]
    assert r.unresolved[third] == "answer_missing"


# ---------------------------------------------------------------- refusals


def test_bound_mention_never_reads_by_value() -> None:
    """The by-value rule: a bound answer that is missing never falls back to the Session's by-value slot."""
    session = Session(stable_replacements=True)
    accept(session, Decision((BY_VALUE, "", "alice"), "Kim"))
    view = view_of(session)
    g = two_alices()
    r = run(g, "session", {0: [alias("c1", "Maya")]}, view=view)
    first, second = g.mentions
    assert r.unresolved == {first: "record_failed", second: "bound_answer_missing"}
    assert all(basis != "by_value" for _, _, basis in r.uses.values())
    forged: dict[Mention, Use] = {**r.uses, second: ((BY_VALUE, "", "alice"), "Kim", "by_value")}
    found = checked(g, 0, r, "Maya met Kim", uses=forged, view=view)
    assert ("by_value_use", second) in found and ("slot_mismatch", second) in found


def test_proposal_equal_to_an_original_of_its_record() -> None:
    g = build(("Alice met Bob", [("Alice", FN), ("Bob", FN)], []))
    r = run(g, "record", {0: [alias("c1", "Bob"), alias("c2", "Carl")]})
    alice, bob = g.mentions
    assert r.unresolved == {alice: "original_value"}
    assert r.uses[bob][1] == "Carl"


def test_proposal_the_view_holds_for_another_value() -> None:
    session = Session(stable_replacements=True)
    accept(session, Decision((BY_VALUE, "", "bob"), "Maya"))
    g = build(("Alice called", [("Alice", FN)], []))
    r = run(g, "session", {0: [alias("c1", "Maya")]}, view=view_of(session))
    assert r.unresolved == {g.mentions[0]: "held_elsewhere"}


# ---------------------------------------------------------------- across records


def two_records() -> ProtectionGraph:
    return build(("Alice called", [("Alice", FN)], []), ("Alice left", [("Alice", FN)], []))


def test_first_record_in_target_order_wins() -> None:
    g = two_records()
    answers = {0: [alias("c1", "Maya")], 1: [alias("c1", "Nora")]}
    r = run(g, "call", answers)
    assert r.problems == [("later_proposal", "c1")]
    assert (rendered(g, 0, r.uses), rendered(g, 1, r.uses)) == ("Maya called", "Maya left")
    reversed_ = run(g, "call", answers, order=(1, 0))
    assert (rendered(g, 0, reversed_.uses), rendered(g, 1, reversed_.uses)) == ("Nora called", "Nora left")


def test_held_slot_needs_no_answer() -> None:
    """A held slot keeps its line, marked held; it needs no answer and reports no ``missing``."""
    session = Session(stable_replacements=True)
    accept(session, Decision((BY_VALUE, "", "alice"), "Kim"))
    g = two_records()
    view = view_of(session)
    r = run(g, "session", {}, view=view)
    assert [sorted(q.held) for q in r.requests] == [["c1"], ["c1"]]
    assert r.requests[0].lines() == [{"id": "c1", "value": "Alice", "labels": [FN], "held": True}]
    assert r.problems == []
    assert {basis for _, _, basis in r.uses.values()} == {"by_value"}
    assert (rendered(g, 0, r.uses), rendered(g, 1, r.uses)) == ("Kim called", "Kim left")
    assert checked(g, 0, r, "Kim called", view=view) == []


def test_one_answer_for_two_values() -> None:
    """Record scope: shared, same as the pair path. Call scope: Taylor Unresolved, which differs, by design (the pair
    path writes a placeholder)."""
    g = build(("Jordan met Taylor. JORDAN left.", [("Jordan", FN), ("Taylor", FN), ("JORDAN", FN)], []))
    answers = {0: [alias("c1", "Casey"), alias("c2", "Casey")]}
    pair_raw = {"replacements": [echo("Jordan", FN, "Casey"), echo("Taylor", FN, "Casey"), echo("JORDAN", FN, "CASEY")]}

    shared = run(g, "record", answers)
    assert [len(q.entries) for q in shared.requests] == [2]
    pair_text, _, _ = pair_apply(g, pair_raw, fold="record")
    assert rendered(g, 0, shared.uses) == pair_text == "Casey met Casey. CASEY left."
    assert checked(g, 0, shared, "Casey met Casey. CASEY left.") == []

    call = run(g, "call", answers)
    taylor = g.mentions[1]
    assert call.unresolved == {taylor: "substitute_taken"}
    pair_run, _, _ = pair_apply(g, pair_raw, fold="run")
    assert pair_run == "Casey met [SUBSTITUTE_FIRST_NAME_1]. CASEY left."


# ---------------------------------------------------------------- the adjacent-identifier rule


def adjacent(r0: tuple[str, Marks]) -> ProtectionGraph:
    return build((*r0, []), ("Alice Stone called", [("Alice", FN), ("Stone", LN)], []))


def per_edit_hits(source: str, substitute: str, identifiers: Sequence[str]) -> int:
    """#503's per-substitute test: whether one substitute alone holds an identifier."""
    found = count_values(source, [], substitute, values=identifiers, mode=MatchMode.FOLDED)
    return sum(x.in_output for x in found)


def test_adjacent_identifier_two_substitutes_spell_another_records_name() -> None:
    g = adjacent(("Erin Quill called", [("Erin", FN), ("Quill", LN)]))
    r0 = g.targets[0]
    identifiers = composed_names(r0.text, of(g, r0))
    assert identifiers == ["Erin Quill"]
    r = run(g, "record", {0: [alias("c1", "Kim"), alias("c2", "Rowe")], 1: [alias("c1", "Erin"), alias("c2", "Quill")]})
    assert r.unresolved == {}
    assert rendered(g, 1, r.uses) == "Erin Quill called"
    assert all(per_edit_hits(g.targets[1].text, s, identifiers) == 0 for s in ("Erin", "Quill"))
    alice, stone = of(g, g.targets[1])
    found = checked(g, 1, r, "Erin Quill called", identifiers=identifiers)
    assert found == [("identifier_in_output", alice), ("identifier_in_output", stone)]


def test_adjacent_identifier_one_span_name_from_the_input_set() -> None:
    g = adjacent(("Erin Quill called", [("Erin Quill", "name")]))
    r0 = g.targets[0]
    assert composed_names(r0.text, of(g, r0)) == []
    identifiers = ("Erin Quill",)
    r = run(g, "record", {0: [alias("c1", "Kim Rowe")], 1: [alias("c1", "Erin"), alias("c2", "Quill")]})
    alice, stone = of(g, g.targets[1])
    found = checked(g, 1, r, "Erin Quill called", identifiers=identifiers)
    assert found == [("identifier_in_output", alice), ("identifier_in_output", stone)]

    # An earlier call's full name, detected as one span, is caught through the view with no identifier set.
    session = Session(stable_replacements=True)
    accept(session, Decision((BY_VALUE, "", "erin quill"), "Kim Rowe"))
    found = checked(g, 1, r, "Erin Quill called", view=view_of(session))
    assert found == [("identifier_in_output", alice), ("identifier_in_output", stone)]


def test_adjacent_identifier_rule_checks_a_hand_supplied_fallback() -> None:
    g = adjacent(("Erin Quill called", [("Erin", FN), ("Quill", LN)]))
    r = run(g, "record", {0: [alias("c1", "Kim"), alias("c2", "Rowe")], 1: [alias("c1", "Erin"), alias("c2", "Quill")]})
    alice, stone = of(g, g.targets[1])
    identifiers = ["Erin Quill", "Rosa Vale"]

    def plan(first: str, last: str) -> dict[Mention, Use]:
        return {
            alice: (own_slot(r, alice), first, "proposal"),
            stone: (own_slot(r, stone), last, "proposal"),
        }

    placeholder = plan("Erin", "[SUBSTITUTE_LAST_NAME_1]")
    assert checked(g, 1, r, "Erin [SUBSTITUTE_LAST_NAME_1] called", uses=placeholder, identifiers=identifiers) == []
    composing = plan("Rosa", "Vale")
    found = checked(g, 1, r, "Rosa Vale called", uses=composing, identifiers=identifiers)
    assert found == [("identifier_in_output", alice), ("identifier_in_output", stone)]


def test_adjacent_identifier_control_passes() -> None:
    g = adjacent(("Erin Quill called", [("Erin", FN), ("Quill", LN)]))
    identifiers = composed_names(g.targets[0].text, of(g, g.targets[0]))
    r = run(g, "record", {0: [alias("c1", "Kim"), alias("c2", "Rowe")], 1: [alias("c1", "Erin"), alias("c2", "Marsh")]})
    assert rendered(g, 1, r.uses) == "Erin Marsh called"
    assert checked(g, 1, r, "Erin Marsh called", identifiers=identifiers) == []


# ---------------------------------------------------------------- across calls


def test_bound_then_unbound_across_calls() -> None:
    """Current behaviour: a value bound in call 1 and unbound in call 2 gets two substitutes, and each stays
    reserved against the other."""
    session = Session(stable_replacements=True)
    first = build(("Alice called", [("Alice", FN)], [(0, S1)]))
    one = run(first, "session", {0: [alias("c1", "Maya")]}, view=view_of(session))
    assert rendered(first, 0, one.uses) == "Maya called"
    accept(session, Decision((S1, FN, "alice"), "Maya"))

    second = build(("Alice left", [("Alice", FN)], []))
    view = view_of(session)
    refused = run(second, "session", {0: [alias("c1", "Maya")]}, view=view)
    assert [len(q.entries) for q in refused.requests] == [1]
    assert refused.unresolved == {second.mentions[0]: "held_elsewhere"}
    retried = run(second, "session", {0: [alias("c1", "Kim")]}, view=view, attempt=2)
    assert rendered(second, 0, retried.uses) == "Kim left"
    accept(session, Decision((BY_VALUE, "", "alice"), "Kim"))
    after = view_of(session)
    assert after.assigned_to_other_value("Maya", (BY_VALUE, "", "alice"))
    assert after.assigned_to_other_value("Kim", (S1, FN, "alice"))


def test_unbound_then_bound_across_calls() -> None:
    """Current behaviour, the mirror of the case above: the bound lookup misses, the by-value rule forbids the by-value read, Maya is
    refused and another name is used."""
    session = Session(stable_replacements=True)
    first = build(("Alice called", [("Alice", FN)], []))
    one = run(first, "session", {0: [alias("c1", "Maya")]}, view=view_of(session))
    assert rendered(first, 0, one.uses) == "Maya called"
    accept(session, Decision((BY_VALUE, "", "alice"), "Maya"))

    second = build(("Alice left", [("Alice", FN)], [(0, S1)]))
    view = view_of(session)
    refused = run(second, "session", {0: [alias("c1", "Maya")]}, view=view)
    assert [len(q.entries) for q in refused.requests] == [1]
    assert refused.unresolved == {second.mentions[0]: "held_elsewhere"}
    missing = run(second, "session", {}, view=view)
    assert missing.unresolved == {second.mentions[0]: "bound_answer_missing"}
    retried = run(second, "session", {0: [alias("c1", "Kim")]}, view=view, attempt=2)
    assert rendered(second, 0, retried.uses) == "Kim left"


# ---------------------------------------------------------------- duplicates, held slots and failed records


def test_duplicate_alias_on_a_bound_slot() -> None:
    """A repeated alias with different synthetics is ``duplicate``; the record fails, so its other proposal is
    dropped too (failed records are found before any substitute is settled)."""
    g = two_alices()
    r = run(g, "record", {0: [alias("c1", "Maya"), alias("c1", "Nora"), alias("c2", "Kim")]})
    first, second = g.mentions
    assert r.problems == [("duplicate", "c1")]
    assert r.unresolved == {first: "bound_answer_missing", second: "record_failed"}


def test_duplicate_alias_on_an_unbound_slot() -> None:
    g = build(("Alice met Bob", [("Alice", FN), ("Bob", FN)], []))
    r = run(g, "record", {0: [alias("c1", "Maya"), alias("c1", "Nora"), alias("c2", "Kim")]})
    alice, bob = g.mentions
    assert r.problems == [("duplicate", "c1")]
    assert r.unresolved == {alice: "answer_missing", bob: "record_failed"}


def test_echo_with_an_empty_id_is_an_echo() -> None:
    g = build(("May met May", [("May", FN), ("May", FN)], []))
    r = run(g, "record", {0: [{"id": "", **echo("May", FN, "Priya")}]})
    assert r.problems == []
    assert rendered(g, 0, r.uses) == "Priya met Priya"


def test_echo_with_a_null_id_is_an_echo() -> None:
    g = build(("May met May", [("May", FN), ("May", FN)], []))
    r = run(g, "record", {0: [{"id": None, **echo("May", FN, "Priya")}]})  # ty: ignore[invalid-argument-type]
    assert r.problems == []
    assert rendered(g, 0, r.uses) == "Priya met Priya"


def test_non_string_id_is_not_an_alias() -> None:
    """A non-string id never raises: without an echo pair it is ``invalid_answer``, with one it is read as an echo."""
    g = build(("May met May", [("May", FN), ("May", FN)], []))
    bare = run(g, "record", {0: [{"id": ["c1"], "synthetic": "Priya"}]})  # ty: ignore[invalid-argument-type]
    assert bare.problems == [("invalid_answer", ""), ("missing", "c1")]
    paired = run(g, "record", {0: [{"id": 7, **echo("May", FN, "Priya")}]})  # ty: ignore[invalid-argument-type]
    assert paired.problems == []
    assert rendered(g, 0, paired.uses) == "Priya met Priya"


def test_distinct_substitutes_across_records_in_call_scope() -> None:
    """The distinct-substitute rule through ``plan_uses``: two values of two Records cannot share a substitute in call scope."""
    g = build(("Alice called", [("Alice", FN)], []), ("Bob left", [("Bob", FN)], []))
    r = run(g, "call", {0: [alias("c1", "Maya")], 1: [alias("c1", "Maya")]})
    assert r.unresolved == {g.mentions[1]: "substitute_taken"}
    assert rendered(g, 0, r.uses) == "Maya called"
    shared = run(g, "record", {0: [alias("c1", "Maya")], 1: [alias("c1", "Maya")]})
    assert shared.unresolved == {}


def test_check_rechecks_distinct_substitutes_against_earlier_records() -> None:
    """A forged call-scope plan giving two Records' values one substitute fails ``check`` on the later Record, given
    the earlier Records' uses."""
    g = build(("Alice called", [("Alice", FN)], []), ("Bob left", [("Bob", FN)], []))
    r = run(g, "call", {0: [alias("c1", "Maya")], 1: [alias("c1", "Nora")]})
    alice, bob = g.mentions
    forged: dict[Mention, Use] = {**r.uses, bob: (own_slot(r, bob), "Maya", "proposal")}
    earlier = {alice: forged[alice]}
    assert checked(g, 1, r, "Maya left", uses=forged, earlier=earlier) == [("substitute_taken", bob)]
    assert checked(g, 0, r, "Maya called", uses=forged) == []
    shared = run(g, "record", {0: [alias("c1", "Maya")], 1: [alias("c1", "Maya")]})
    assert checked(g, 1, shared, "Maya left", earlier={alice: shared.uses[alice]}) == []


def test_first_answer_wins_even_when_refused() -> None:
    """The first Record's answer is the slot's assignment even when it is refused call-wide: a later Record's valid
    answer is discarded and the slot is Unresolved everywhere (stop at Unresolved)."""
    session = Session(stable_replacements=True)
    accept(session, Decision((BY_VALUE, "", "bob"), "Maya"))
    g = two_records()
    r = run(g, "session", {0: [alias("c1", "Maya")], 1: [alias("c1", "Nora")]}, view=view_of(session))
    assert r.problems == [("later_proposal", "c1")]
    assert r.uses == {}
    assert r.unresolved == {m: "held_elsewhere" for m in g.mentions}


def test_one_subject_two_values_cannot_share() -> None:
    g = build(("Alice Smith", [("Alice", FN), ("Smith", LN)], [(0, S1), (1, S1)]))
    r = run(g, "record", {0: [alias("c1", "Maya"), alias("c2", "Maya")]})
    alice, smith = g.mentions
    assert r.unresolved == {smith: "substitute_taken"}
    assert r.uses[alice][1] == "Maya"


def test_view_original_refuses_a_proposal() -> None:
    session = Session(stable_replacements=True)
    accept(session, Decision((BY_VALUE, "", "maya"), "Kim"))
    g = build(("Alice called", [("Alice", FN)], []))
    r = run(g, "session", {0: [alias("c1", "Maya")]}, view=view_of(session))
    assert r.unresolved == {g.mentions[0]: "original_value"}


def test_mention_outside_targets_is_rejected() -> None:
    g = two_records()
    bindings = bind(g.mentions, g.identities, "record")
    with pytest.raises(ValueError, match="targets"):
        plan_uses(g.targets[:1], g.mentions, bindings, [])


# ---------------------------------------------------------------- answers of the wrong shape


ECHO = echo("May", FN, "Priya")
BOUND: list[tuple[str, str]] = []  # the echo bound c1
MISSING = [("missing", "c1")]
INVALID = [("invalid_answer", ""), *MISSING]
UNMATCHED = [("unmatched_echo", ""), *MISSING]
VALUES: dict[str, object] = {"null": None, "int": 7, "bool": True, "list": ["c1"], "dict": {"c1": "x"}}


def shaped(field: str, how: str) -> dict[str, object]:
    """An echo answer for "May" with ``field`` missing, empty or of the wrong type; a ``synthetic`` case is an alias
    answer for c1, so a broken synthetic is tested on both answer shapes' common field."""
    item: dict[str, object] = dict(ECHO) if field != "synthetic" else {"id": "c1", "synthetic": "Priya"}
    if how == "missing":
        item.pop(field, None)
    else:
        item[field] = {"empty": "", "blank": " \t "}.get(how, VALUES.get(how))
    return item


def expected(field: str, how: str) -> list[tuple[str, str]]:
    if field == "id":
        return BOUND  # no usable id: the item is read as the echo it carries
    if field in ("original", "label") and how == "empty":
        return UNMATCHED  # a string pair that no entry has
    return INVALID


SHAPES = [
    *(
        (field, how, expected(field, how))
        for field in ("id", "synthetic", "original", "label")
        for how in ("missing", "empty", *VALUES)
    ),
    ("synthetic", "blank", INVALID),
]


@pytest.mark.parametrize(("field", "how", "problems"), SHAPES, ids=[f"{f}-{h}" for f, h, _ in SHAPES])
def test_answer_field_of_the_wrong_shape(field: str, how: str, problems: list[tuple[str, str]]) -> None:
    g = build(("May met May", [("May", FN), ("May", FN)], []))
    request = build_request("r0", 1, g.targets[0], g.mentions, bind(g.mentions, g.identities, "record"))
    answers, found = match_answers(request, reply(request, shaped(field, how)))  # ty: ignore[invalid-argument-type]
    assert found == problems
    assert answers == ({} if problems else {"c1": "Priya"})


ITEMS: list[tuple[str, object, list[tuple[str, str]]]] = [
    ("item-string", "c1", INVALID),
    ("item-list", ["c1", "Priya"], INVALID),
    ("item-null", None, INVALID),
    ("item-int", 7, INVALID),
]
LISTS: list[tuple[str, object, list[tuple[str, str]]]] = [
    ("replacements-string", "c1", INVALID),
    ("replacements-dict", {"id": "c1", "synthetic": "Priya"}, INVALID),
    ("replacements-int", 7, INVALID),
    ("replacements-null", None, MISSING),
]


@pytest.mark.parametrize(("name", "item", "problems"), ITEMS, ids=[n for n, _, _ in ITEMS])
def test_answer_item_that_is_not_a_mapping(name: str, item: object, problems: list[tuple[str, str]]) -> None:
    g = build(("May met May", [("May", FN), ("May", FN)], []))
    request = build_request("r0", 1, g.targets[0], g.mentions, bind(g.mentions, g.identities, "record"))
    assert match_answers(request, reply(request, item)) == ({}, problems)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(("name", "replacements", "problems"), LISTS, ids=[n for n, _, _ in LISTS])
def test_replacements_that_are_not_a_list(name: str, replacements: object, problems: list[tuple[str, str]]) -> None:
    g = build(("May met May", [("May", FN), ("May", FN)], []))
    request = build_request("r0", 1, g.targets[0], g.mentions, bind(g.mentions, g.identities, "record"))
    response = {"request_id": "r0", "attempt": 1, "replacements": replacements}
    assert match_answers(request, response) == ({}, problems)


# ---------------------------------------------------------------- one test per remaining name


def test_unknown_alias_is_counted_and_ignored() -> None:
    g = build(("May met May", [("May", FN), ("May", FN)], []))
    r = run(g, "record", {0: [alias("c9", "Priya")]})
    assert r.problems == [("unknown_alias", "c9"), ("missing", "c1")]


def test_extra_edit() -> None:
    g = two_records()
    r = run(g, "record", {0: [alias("c1", "Maya")], 1: [alias("c1", "Nora")]})
    mine, other = g.mentions
    edits = {mine: Edit(Span(0, 5), "Maya", FN), other: Edit(Span(6, 12), "x", FN)}
    found = check(g.targets[0].text, (mine,), r.bindings, r.uses, edits, "Maya x", ())
    assert found == [("extra_edit", None)]


def test_misplaced_edit() -> None:
    g = two_alices()
    r = run(g, "record", {0: [alias("c1", "Maya"), alias("c2", "Nora")]})
    first, second = g.mentions
    edits = {first: Edit(Span(0, 4), "Maya", FN), second: Edit(Span(10, 15), "Nora", FN)}
    found = check(g.targets[0].text, g.mentions, r.bindings, r.uses, edits, "Mayae met Nora", ())
    assert found == [("misplaced_edit", first)]


def test_out_of_bounds_edit() -> None:
    g = two_alices()
    r = run(g, "record", {0: [alias("c1", "Maya"), alias("c2", "Nora")]})
    first, second = g.mentions
    edits = {first: Edit(Span(0, 5), "Maya", FN), second: Edit(Span(10, 20), "Nora", FN)}
    found = check(g.targets[0].text, g.mentions, r.bindings, r.uses, edits, "Maya met Nora", ())
    assert found == [("out_of_bounds", None), ("misplaced_edit", second)]


def test_unresolved_edited() -> None:
    g = two_alices()
    r = run(g, "record", {0: [alias("c1", "Maya")]})
    first, second = g.mentions
    edits = {first: Edit(Span(0, 5), "Maya", FN), second: Edit(Span(10, 15), "Nora", FN)}
    assert r.unresolved == {first: "record_failed", second: "bound_answer_missing"}
    found = check(g.targets[0].text, g.mentions, r.bindings, r.uses, edits, "Maya met Nora", ())
    assert found == [("unresolved_edited", first), ("unresolved_edited", second)]


def test_dotless_i_recase_under_a_view() -> None:
    """Under both policies, the upper-case form of Yıldız has the same value key as its original spelling."""
    g = build(("Alice met ALICE.", [("Alice", FN), ("ALICE", FN)], []))
    answers = {0: [alias("c1", "Y\u0131ld\u0131z")]}
    plain = run(g, "record", answers)
    assert rendered(g, 0, plain.uses) == "Y\u0131ld\u0131z met YILDIZ."
    guarded = run(g, "session", answers, view=view_of(Session(stable_replacements=True)))
    assert rendered(g, 0, guarded.uses) == "Y\u0131ld\u0131z met YILDIZ."


def test_invalid_declarations_are_rejected() -> None:
    g = two_alices()
    first, second = g.mentions
    with pytest.raises(ValueError, match="scope"):
        bind(g.mentions, g.identities, "run")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="binding"):
        Binding("bound")
    with pytest.raises(ValueError, match="another entry"):
        ProposalRequest("r0", 1, g.targets[0], {"c1": (S2_SLOT, (first,), "Alice"), "c2": (S2_SLOT, (first,), "A")})
    with pytest.raises(ValueError, match="another entry"):
        ProposalRequest("r0", 1, two_records().targets[0], {"c1": (S2_SLOT, (second,), "Alice")})
    with pytest.raises(ValueError, match="Held aliases"):
        ProposalRequest("r0", 1, g.targets[0], {"c1": (S2_SLOT, (first,), "Alice")}, frozenset({"c2"}))


# ---------------------------------------------------------------- held entries, second pass, same-synthetic duplicates


def held_alice(holds: str = "Bob") -> SessionView:
    session = Session(stable_replacements=True)
    accept(session, Decision((BY_VALUE, "", "alice"), holds))
    return view_of(session)


def held_then_collides() -> ProtectionGraph:
    return build(("Alice called", [("Alice", FN)], []), ("Alice met Bob", [("Alice", FN), ("Bob", FN)], []))


def test_held_entry_answer_is_optional() -> None:
    view = held_alice("Kim")
    g = build(("Alice called", [("Alice", FN)], []))
    (request,) = run(g, "session", {}, view=view).requests
    assert request.held == frozenset({"c1"})
    assert match_answers(request, reply(request)) == ({}, [])
    answered = run(g, "session", {0: [alias("c1", "Nora")]}, view=view)
    assert answered.problems == [] and rendered(g, 0, answered.uses) == "Kim called"


def test_held_collision_falls_back_to_the_records_own_proposal() -> None:
    """The held substitute Bob is an original of record 1, so record 1 uses its own proposal (basis ``fallback``);
    record 0 keeps the held substitute."""
    view = held_alice()
    g = held_then_collides()
    r = run(g, "session", {1: [alias("c1", "Kim"), alias("c2", "Nora")]}, view=view)
    a0, a1, bob = g.mentions
    assert r.problems == [] and r.unresolved == {}
    assert r.uses[a0] == ((BY_VALUE, "", "alice"), "Bob", "by_value")
    assert r.uses[a1] == ((BY_VALUE, "", "alice"), "Kim", "fallback")
    assert (rendered(g, 0, r.uses), rendered(g, 1, r.uses)) == ("Bob called", "Kim met Nora")
    assert checked(g, 1, r, "Kim met Nora", view=view, earlier={a0: r.uses[a0]}) == []
    forged: dict[Mention, Use] = {**r.uses, a0: ((BY_VALUE, "", "alice"), "Kim", "fallback")}
    assert checked(g, 0, r, "Kim called", uses=forged, view=view) == [("fallback_unwarranted", a0)]


def test_held_collision_without_a_usable_proposal_stays_unresolved() -> None:
    view = held_alice()
    g = held_then_collides()
    a0, a1, bob = g.mentions
    unanswered = run(g, "session", {1: [alias("c2", "Nora")]}, view=view)
    assert unanswered.problems == []
    assert unanswered.unresolved == {a1: "original_value"}
    refused = run(g, "session", {1: [alias("c1", "Bob"), alias("c2", "Nora")]}, view=view)
    assert refused.unresolved == {a1: "original_value"}
    assert refused.uses[bob][1] == "Nora"


def test_fallback_equal_to_a_view_original_is_refused() -> None:
    """A fallback is a proposal: it is refused when the view holds it as an original (here Carl's)."""
    session = Session(stable_replacements=True)
    accept(session, Decision((BY_VALUE, "", "alice"), "Bob"), Decision((BY_VALUE, "", "carl"), "Dana"))
    view = view_of(session)
    g = held_then_collides()
    a0, a1, bob = g.mentions
    r = run(g, "session", {1: [alias("c1", "Carl"), alias("c2", "Nora")]}, view=view)
    assert r.unresolved == {a1: "original_value"}


def test_failed_records_proposals_are_dropped_before_settling() -> None:
    """Second pass: a record that fails (an answer missing) takes no substitute, so a later record of the call can
    use the same one."""
    g = build(("Alice met Bob", [("Alice", FN), ("Bob", FN)], []), ("Carl left", [("Carl", FN)], []))
    r = run(g, "call", {0: [alias("c1", "Maya")], 1: [alias("c1", "Maya")]})
    alice, bob, carl = g.mentions
    assert r.unresolved == {alice: "record_failed", bob: "answer_missing"}
    assert rendered(g, 1, r.uses) == "Maya left"


def test_failed_records_proposal_does_not_assign_a_shared_slot() -> None:
    """Second pass: a failed record's answer for a call-scope slot is dropped, so the next surviving record's answer
    is the slot's assignment and no ``later_proposal`` is counted."""
    g = build(("Alice met Bob", [("Alice", FN), ("Bob", FN)], []), ("Alice left", [("Alice", FN)], []))
    r = run(g, "call", {0: [alias("c1", "Maya")], 1: [alias("c1", "Nora")]})
    assert r.problems == [("missing", "c2")]
    assert rendered(g, 1, r.uses) == "Nora left"


def test_straddling_record_fails_and_its_proposal_is_dropped() -> None:
    scope = GraphScope()
    r0, r1 = scope.datum("12-345-67-890 Alice"), scope.datum("Carl left")
    mentions = (
        Mention(r0, Span(0, 13), "account_number", "12-345-67-890"),
        Mention(r0, Span(14, 19), FN, "Alice"),
        Mention(r1, Span(0, 4), FN, "Carl"),
    )
    identities = (Identity(r0, Span(0, 6), S1), Identity(r0, Span(7, 13), S2))
    g = ProtectionGraph(scope, (r0, r1), mentions, identities=identities)
    r = run(g, "call", {0: [alias("c1", "Maya")], 1: [alias("c1", "Maya")]})
    bridge, alice, carl = g.mentions
    assert r.unresolved == {bridge: "straddles_declaration", alice: "record_failed"}
    assert rendered(g, 1, r.uses) == "Maya left"


def test_unrendered_record_takes_no_substitute() -> None:
    """A record left unrendered by a refusal keeps its uses out of the call's index, so they block no later record."""
    g = build(("Alice met Bob", [("Alice", FN), ("Bob", FN)], []), ("Carl left", [("Carl", FN)], []))
    r = run(g, "call", {0: [alias("c1", "Maya"), alias("c2", "Alice")], 1: [alias("c1", "Maya")]})
    alice, bob, carl = g.mentions
    assert r.unresolved == {bob: "original_value"}
    assert rendered(g, 0, r.uses) is None
    assert rendered(g, 1, r.uses) == "Maya left"


def test_duplicate_id_with_the_same_synthetic_binds() -> None:
    g = two_alices()
    r = run(g, "record", {0: [alias("c1", "Maya"), alias("c1", "Maya"), alias("c2", "Nora")]})
    assert r.problems == []
    assert rendered(g, 0, r.uses) == "Maya met Nora"


# ---------------------------------------------------------------- forged plans


def test_check_earlier_holds_rendered_records_only() -> None:
    """``plan_uses`` returns an unrendered Record's partial uses, but they take no substitute; ``earlier`` must hold
    rendered Records' uses only, or ``check`` disagrees with the plan."""
    g = build(("Alice met Bob", [("Alice", FN), ("Bob", FN)], []), ("Carl left", [("Carl", FN)], []))
    r = run(g, "call", {0: [alias("c1", "Maya"), alias("c2", "Alice")], 1: [alias("c1", "Maya")]})
    alice, bob, carl = g.mentions
    assert r.unresolved == {bob: "original_value"} and r.uses[alice][1] == "Maya"
    assert rendered(g, 0, r.uses) is None and rendered(g, 1, r.uses) == "Maya left"
    assert checked(g, 1, r, "Maya left", earlier={}) == []
    assert checked(g, 1, r, "Maya left", earlier={alice: r.uses[alice]}) == [("substitute_taken", carl)]


def test_check_flags_a_proposal_used_for_a_held_slot() -> None:
    """A held entry's own answer may be used only as a fallback; used as a proposal it is ``held_bypassed``."""
    view = held_alice("Kim")
    g = build(("Alice called", [("Alice", FN)], []))
    r = run(g, "session", {0: [alias("c1", "Nora")]}, view=view)
    (a,) = g.mentions
    assert r.uses[a] == ((BY_VALUE, "", "alice"), "Kim", "by_value")
    forged: dict[Mention, Use] = {a: ((BY_VALUE, "", "alice"), "Nora", "proposal")}
    assert checked(g, 0, r, "Nora called", uses=forged, view=view) == [("held_bypassed", a)]


def test_record_scope_forged_fallback_is_unwarranted() -> None:
    """In record scope the mention may not read the view, so nothing is held for it and no fallback is warranted,
    even though the view holds the by-value slot."""
    view = held_alice("Kim")
    g = build(("Alice called", [("Alice", FN)], []))
    r = run(g, "record", {0: [alias("c1", "Nora")]}, view=view)
    (a,) = g.mentions
    assert r.uses[a] == ((BY_VALUE, "", "alice"), "Nora", "proposal")
    forged: dict[Mention, Use] = {a: ((BY_VALUE, "", "alice"), "Nora", "fallback")}
    assert checked(g, 0, r, "Nora called", uses=forged, view=view) == [("fallback_unwarranted", a)]


# ---------------------------------------------------------------- check re-verifies every plan_uses rule


def forged_check(
    g: ProtectionGraph,
    i: int,
    r: Run,
    forged: Mapping[Mention, Use],
    candidate: str,
    *,
    view: SessionView | None = None,
    earlier: Mapping[Mention, Use] | None = None,
) -> list[tuple[str, Mention | None]]:
    return checked(g, i, r, candidate, uses={**r.uses, **forged}, view=view, earlier=earlier)


def test_forged_record_original_is_refused_by_check() -> None:
    g = build(("Alice met Bob", [("Alice", FN), ("Bob", FN)], []))
    r = run(g, "record", {0: [alias("c1", "Kim"), alias("c2", "Carl")]})
    alice, bob = g.mentions
    forged: dict[Mention, Use] = {alice: (own_slot(r, alice), "Bob", "proposal")}
    assert forged_check(g, 0, r, forged, "Bob met Carl") == [("original_value", alice)]


def test_forged_view_original_is_refused_by_check() -> None:
    session = Session(stable_replacements=True)
    accept(session, Decision((BY_VALUE, "", "maya"), "Kim"))
    view = view_of(session)
    g = build(("Alice called", [("Alice", FN)], []))
    r = run(g, "session", {0: [alias("c1", "Nora")]}, view=view)
    (a,) = g.mentions
    forged: dict[Mention, Use] = {a: (own_slot(r, a), "Maya", "proposal")}
    assert forged_check(g, 0, r, forged, "Maya called", view=view) == [("original_value", a)]


def test_forged_reserved_substitute_is_refused_by_check() -> None:
    session = Session(stable_replacements=True)
    accept(session, Decision((BY_VALUE, "", "bob"), "Maya"))
    view = view_of(session)
    g = build(("Alice called", [("Alice", FN)], []))
    r = run(g, "session", {0: [alias("c1", "Nora")]}, view=view)
    (a,) = g.mentions
    forged: dict[Mention, Use] = {a: (own_slot(r, a), "Maya", "proposal")}
    assert forged_check(g, 0, r, forged, "Maya called", view=view) == [("held_elsewhere", a)]


def test_forged_by_value_use_with_another_value() -> None:
    view = held_alice("Kim")
    g = build(("Alice called", [("Alice", FN)], []))
    r = run(g, "session", {}, view=view)
    (a,) = g.mentions
    forged: dict[Mention, Use] = {a: (own_slot(r, a), "Nora", "by_value")}
    assert forged_check(g, 0, r, forged, "Nora called", view=view) == [("held_mismatch", a)]


def test_forged_view_read_in_record_scope() -> None:
    """In record scope the mention may not read the view: a by-value or held use is refused even when the view holds
    the slot with that value."""
    view = held_alice("Kim")
    g = build(("Alice called", [("Alice", FN)], []))
    r = run(g, "record", {0: [alias("c1", "Nora")]}, view=view)
    (a,) = g.mentions
    by_value: dict[Mention, Use] = {a: (own_slot(r, a), "Kim", "by_value")}
    assert forged_check(g, 0, r, by_value, "Kim called", view=view) == [("held_mismatch", a), ("by_value_use", a)]
    held: dict[Mention, Use] = {a: (own_slot(r, a), "Kim", "held")}
    assert forged_check(g, 0, r, held, "Kim called", view=view) == [("held_mismatch", a)]


def test_forged_basis_of_the_wrong_kind() -> None:
    """A by-value slot read from the view has basis ``by_value``; ``held`` is for a bound subject's slot."""
    view = held_alice("Kim")
    g = build(("Alice called", [("Alice", FN)], []))
    r = run(g, "session", {}, view=view)
    (a,) = g.mentions
    forged: dict[Mention, Use] = {a: (own_slot(r, a), "Kim", "held")}
    assert forged_check(g, 0, r, forged, "Kim called", view=view) == [("held_mismatch", a)]


def test_forged_split_slot_within_a_record() -> None:
    """One slot has one assignment: two mentions of it with different substitutes are ``slot_split``."""
    g = build(("May met May", [("May", FN), ("May", FN)], []))
    r = run(g, "record", {0: [alias("c1", "Priya")]})
    first, second = g.mentions
    forged: dict[Mention, Use] = {second: (own_slot(r, second), "June", "proposal")}
    assert forged_check(g, 0, r, forged, "Priya met June") == [("slot_split", second)]


def test_forged_split_slot_across_records() -> None:
    """A call-scope slot's assignment is the first answer: a later Record using another proposal is ``slot_split``;
    in record scope each Record owns its slot and may differ."""
    g = two_records()
    r = run(g, "call", {0: [alias("c1", "Maya")], 1: [alias("c1", "Nora")]})
    a0, a1 = g.mentions
    forged: dict[Mention, Use] = {a1: (own_slot(r, a1), "Nora", "proposal")}
    earlier = {a0: r.uses[a0]}
    assert forged_check(g, 1, r, forged, "Nora left", earlier=earlier) == [("slot_split", a1)]
    own = run(g, "record", {0: [alias("c1", "Maya")], 1: [alias("c1", "Nora")]})
    assert checked(g, 1, own, "Nora left", earlier={a0: own.uses[a0]}) == []


# ---------------------------------------------------------------- slot assignments under recasing

YILDIZ = "Yıldız"


def test_unforged_recase_passes_check_within_a_record() -> None:
    """The verifier recomputes each recased value against its source."""
    g = build(("Alice met ALICE.", [("Alice", FN), ("ALICE", FN)], []))
    r = run(g, "record", {0: [alias("c1", YILDIZ)]})
    assert rendered(g, 0, r.uses) == f"{YILDIZ} met YILDIZ."
    assert checked(g, 0, r, f"{YILDIZ} met YILDIZ.") == []


def test_unforged_recase_passes_check_across_records() -> None:
    g = build(("Alice called", [("Alice", FN)], []), ("ALICE left", [("ALICE", FN)], []))
    r = run(g, "call", {0: [alias("c1", YILDIZ)], 1: [alias("c1", YILDIZ)]})
    a0, a1 = g.mentions
    assert rendered(g, 1, r.uses) == "YILDIZ left"
    assert checked(g, 1, r, "YILDIZ left", earlier={a0: r.uses[a0]}) == []


def test_fallback_value_is_a_stated_limit() -> None:
    """Pins a limit: ``check`` receives no answers, so a fallback whose value is not the Record's own answer (Kim) is
    not detected. The warrant is still checked: the held Bob is an original here."""
    view = held_alice()
    g = build(("Alice met Bob", [("Alice", FN), ("Bob", FN)], []))
    r = run(g, "session", {0: [alias("c1", "Kim"), alias("c2", "Nora")]}, view=view)
    a, bob = g.mentions
    assert r.uses[a] == ((BY_VALUE, "", "alice"), "Kim", "fallback")
    forged: dict[Mention, Use] = {a: (own_slot(r, a), "Zed", "fallback")}
    assert forged_check(g, 0, r, forged, "Zed met Nora", view=view) == []


# ---------------------------------------------------------------- what check cannot see


def test_recase_reference_from_an_unrendered_record_is_a_limit() -> None:
    """Pins a limit: record 0 supplies the shown spelling "Alice" but is unrendered (Bob refused as an original), so
    it is left out of ``earlier``. Record 1's reference is then its own first use, already recased to "MCDONALD", and
    recasing that back for "Alice" gives "Mcdonald", not "McDonald": ``slot_split`` on an unforged plan. The route
    never reaches this state, since a refusal there becomes a placeholder and the Record renders."""
    g = build(
        ("Alice met Bob", [("Alice", FN), ("Bob", FN)], []),
        ("ALICE and Alice left", [("ALICE", FN), ("Alice", FN)], []),
    )
    r = run(g, "call", {0: [alias("c1", "McDonald"), alias("c2", "Alice")], 1: [alias("c1", "McDonald")]})
    alice, bob, upper, lower = g.mentions
    assert r.unresolved == {bob: "original_value"}
    assert rendered(g, 1, r.uses) == "MCDONALD and McDonald left"
    assert checked(g, 1, r, "MCDONALD and McDonald left", earlier={}) == [("slot_split", lower)]


def test_earlier_must_be_in_target_order() -> None:
    """``earlier`` in target order passes; the same uses listed in reverse break the contract, and the reference
    becomes the recased "MCDONALD", so an unforged record 2 is flagged."""
    g = build(
        ("Alice called", [("Alice", FN)], []),
        ("ALICE called", [("ALICE", FN)], []),
        ("Alice called", [("Alice", FN)], []),
    )
    r = run(g, "call", {i: [alias("c1", "McDonald")] for i in range(3)})
    a0, a1, a2 = g.mentions
    assert [r.uses[m][1] for m in g.mentions] == ["McDonald", "MCDONALD", "McDonald"]
    assert checked(g, 2, r, "McDonald called", earlier={a0: r.uses[a0], a1: r.uses[a1]}) == []
    reversed_ = {a1: r.uses[a1], a0: r.uses[a0]}
    assert checked(g, 2, r, "McDonald called", earlier=reversed_) == [("slot_split", a2)]


def test_view_read_casing_is_a_limit() -> None:
    """Pins a limit: a view read is compared with the view by fold, so a forged by-value use "kIM" for the held "Kim"
    gives no finding."""
    view = held_alice("Kim")
    g = build(("Alice called", [("Alice", FN)], []))
    r = run(g, "session", {}, view=view)
    (a,) = g.mentions
    forged: dict[Mention, Use] = {a: (own_slot(r, a), "kIM", "by_value")}
    assert forged_check(g, 0, r, forged, "kIM called", view=view) == []


def test_occurrence_plan_loads_without_the_map_workflow() -> None:
    """The occurrence plan reads recasing and the space translation from ``substitute_text``, so importing it does not
    load ``llm_replace_workflow``, which imports the plan at module level."""
    code = (
        "import sys, anonymizer.engine.replace.occurrence_plan\n"
        "assert 'anonymizer.engine.replace.llm_replace_workflow' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_first_label_of_a_multi_label_slot() -> None:
    """A slot keyed by value can carry two labels; within one Record the slot reports its first mention's label, by
    position, whatever order the mentions are given in."""
    for text, marks, label in (
        ("May called on May 3", [("May", FN), ("May", "date")], FN),
        ("On May 3 May called", [("May", "date"), ("May", FN)], "date"),
    ):
        g = build((text, marks, []))
        r = run(g, "record", {})
        ((_, mentions, _),) = r.requests[0].entries.values()
        assert first_label(mentions) == first_label(tuple(reversed(mentions))) == label


def test_first_label_across_records_takes_the_first_record() -> None:
    """Mentions in target order, then position: the first Record's earliest mention gives the label, even when a later
    Record's mention starts earlier in its own text (the minimum start across Records would pick ``first_name``)."""
    g = build(("On May 3 we met", [("May", "date")], []), ("May called", [("May", FN)], []))
    ordered = [*of(g, g.targets[0]), *of(g, g.targets[1])]
    assert min(ordered, key=lambda m: m.span.start).label == FN  # the minimum start across Records
    assert first_label(ordered) == "date"
    assert first_label(list(reversed(ordered))) == FN  # target order is the caller's contract
    with pytest.raises(ValueError):
        first_label([])


def test_record_share_rule_is_one_constant(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two values of one Record answered with one substitute share it while ``RECORD_VALUES_MAY_SHARE`` is on (the default);
    with the constant off the later value is refused, while a value of a Record rendered earlier still shares it."""
    g = build(("Lee left", [("Lee", FN)], []), ("Jordan met Taylor", [("Jordan", FN), ("Taylor", FN)], []))
    answers = {0: [alias("c1", "Casey")], 1: [alias("c1", "Casey"), alias("c2", "Casey")]}
    lee, jordan, taylor = g.mentions
    shared = run(g, "record", answers)
    assert shared.unresolved == {}
    assert {m: shared.uses[m][1] for m in g.mentions} == {lee: "Casey", jordan: "Casey", taylor: "Casey"}
    monkeypatch.setattr(occurrence_plan, "RECORD_VALUES_MAY_SHARE", False)
    distinct = run(g, "record", answers)
    assert distinct.unresolved == {taylor: "substitute_taken"}
    assert distinct.uses[jordan][1] == "Casey"  # Lee's Casey, in another Record, does not refuse it


def test_check_answers_reads_which_answer_won_and_placeholder_warrant() -> None:
    """``check_answers``: a proposal must be its slot's answer recased; a placeholder must replace a refused answer
    and carry the slot's first label."""
    g = build(("Jordan met Amman", [("Jordan", FN), ("Amman", "city")], []))
    jordan, amman = g.mentions
    bindings = bind(g.mentions, (), "record")
    s_jordan, s_amman = slot_of(jordan, bindings[jordan]), slot_of(amman, bindings[amman])
    assert s_jordan is not None and s_amman is not None
    honest: dict[Mention, Use] = {jordan: (s_jordan, "Casey", "proposal"), amman: (s_amman, "Paris", "proposal")}
    answers: dict[Slot, tuple[str, str]] = {s_jordan: ("Casey", "Jordan"), s_amman: ("Paris", "Amman")}
    assert check_answers(g.mentions, bindings, honest, answers) == []
    other: dict[Mention, Use] = {**honest, jordan: (s_jordan, "Riley", "proposal")}
    assert check_answers(g.mentions, bindings, other, answers) == [("answer_mismatch", jordan)]
    token = "[SUBSTITUTE_FIRST_NAME_1]"
    placeholder: dict[Mention, Use] = {**honest, jordan: (s_jordan, token, "placeholder")}
    assert check_answers(g.mentions, bindings, placeholder, answers) == [("placeholder_unwarranted", jordan)]
    refused: dict[Slot, tuple[str, str]] = {
        **answers,
        s_jordan: ("Amman", "Jordan"),
    }  # an original of the Record: the placeholder is warranted
    assert check_answers(g.mentions, bindings, placeholder, refused) == []
    wrong_label: dict[Mention, Use] = {**honest, jordan: (s_jordan, "[SUBSTITUTE_CITY_1]", "placeholder")}
    assert check_answers(g.mentions, bindings, wrong_label, refused) == [("placeholder_label", jordan)]


def test_check_answers_reads_a_slot_as_refused_when_one_spelling_is() -> None:
    """Only the upper-case spelling holds the protected name. Its refusal applies to the whole slot."""
    ids = FoldedValues(["Irmak Bell"])
    g = build(("kim met irmak. KIM left.", [("kim", FN), ("irmak", FN), ("KIM", FN)], []))
    kim, irmak, upper = g.mentions
    bindings = bind(g.mentions, (), "record")
    s_kim, s_irmak = slot_of(kim, bindings[kim]), slot_of(irmak, bindings[irmak])
    assert s_kim is not None and s_irmak is not None
    answers: dict[Slot, tuple[str, str]] = {s_kim: ("ırmak Bell", "kim"), s_irmak: ("Deniz", "irmak")}
    token = "[SUBSTITUTE_FIRST_NAME_1]"
    route_plan: dict[Mention, Use] = {
        kim: (s_kim, token, "placeholder"),
        irmak: (s_irmak, "Deniz", "proposal"),
        upper: (s_kim, token, "placeholder"),
    }
    assert check_answers(g.mentions, bindings, route_plan, answers, call_identifiers=ids) == []
    split: dict[Mention, Use] = {**route_plan, kim: (s_kim, "ırmak Bell", "proposal")}
    assert check_answers(g.mentions, bindings, split, answers, call_identifiers=ids) == [("placeholder_missing", kim)]
    numbered: dict[Mention, Use] = {**route_plan, kim: (s_kim, "[SUBSTITUTE_FIRST_NAME_EXTRA_1]", "placeholder")}
    assert check_answers(g.mentions, bindings, numbered, answers, call_identifiers=ids) == [("placeholder_label", kim)]


# ---------------------------------------------------------------- the call-identifier rule


def test_a_proposal_holding_a_call_identifier_is_refused() -> None:
    """A substitute that holds another record's identifier as a whole word, case folded, is ``foreign_identifier``;
    one that only shares a word with it is kept."""
    g = build(("Alice left", [("Alice", FN)], []), ("Bob left", [("Bob", FN)], []))
    alice, bob = g.mentions
    answers = {0: [alias("c1", "zed ERIN QUILL")], 1: [alias("c1", "Erin")]}
    r = run(g, "record", answers, call_identifiers=["Erin Quill"])
    assert r.unresolved == {alice: "foreign_identifier"}
    assert r.uses[bob][1] == "Erin"


def test_without_call_identifiers_the_rule_refuses_nothing() -> None:
    g = build(("Alice left", [("Alice", FN)], []))
    r = run(g, "record", {0: [alias("c1", "Erin Quill")]}, call_identifiers=[])
    assert r.unresolved == {}
    assert r.uses[g.mentions[0]][1] == "Erin Quill"


def test_check_and_check_answers_reverify_the_call_identifier_rule() -> None:
    """A forged proposal holding a call identifier is flagged by ``check``; ``check_answers`` reads the slot as
    refused, so the placeholder is warranted under the identifiers and unwarranted without them. A placeholder use
    is exempt, like the pair fold's minted placeholders."""
    g = build(("Alice left", [("Alice", FN)], []))
    (a,) = g.mentions
    bindings = bind(g.mentions, (), "record")
    slot = slot_of(a, bindings[a])
    assert slot is not None
    ids = FoldedValues(["Erin Quill", "FIRST_NAME_1"])
    forged: dict[Mention, Use] = {a: (slot, "Erin Quill", "proposal")}
    edits = {a: Edit(a.span, "Erin Quill", a.label)}
    source = g.targets[0].text
    assert check(source, g.mentions, bindings, forged, edits, "Erin Quill left", (), call_identifiers=ids) == [
        ("foreign_identifier", a)
    ]
    answers: dict[Slot, tuple[str, str]] = {slot: ("Erin Quill", "Alice")}
    assert check_answers(g.mentions, bindings, forged, answers, call_identifiers=ids) == [("placeholder_missing", a)]
    token = "[SUBSTITUTE_FIRST_NAME_1]"
    placeholder: dict[Mention, Use] = {a: (slot, token, "placeholder")}
    assert check_answers(g.mentions, bindings, placeholder, answers, call_identifiers=ids) == []
    assert check_answers(g.mentions, bindings, placeholder, answers) == [("placeholder_unwarranted", a)]
    edits = {a: Edit(a.span, token, a.label)}
    assert check(source, g.mentions, bindings, placeholder, edits, f"{token} left", (), call_identifiers=ids) == []


# ---------------------------------------------------------------- substitutes that compose another Record's name

EQ = ("Erin Quill called", [("Erin", FN), ("Quill", LN)])
AS = ("Alice Stone called", [("Alice", FN), ("Stone", LN)])
P_FN, P_LN = "[SUBSTITUTE_FIRST_NAME_1]", "[SUBSTITUTE_LAST_NAME_1]"


def _route(
    other: tuple[str, Marks],
    record: tuple[str, Marks],
    answers: Sequence[dict[str, str]],
    ids: Sequence[str],
    *,
    order: Sequence[int] | None = None,
    planned_with: Sequence[str] | None = None,
    verified_with: Sequence[str] | None = None,
    text: str | None = None,
) -> tuple[str, Assessment]:
    """The record-mode route over two Records, the second answered ``answers``: its map-step outputs under
    ``planned_with`` (default ``ids``) and the patch verifier's verdict on ``text`` (default: those outputs applied)
    under ``verified_with`` (default ``ids``)."""
    from collections import Counter

    from anonymizer.engine.replace import route

    g = build((*other, []), (*record, []))
    first = [alias(f"c{n}", f"Zed{n}") for n in range(1, len(other[1]) + 1)]
    r = run(g, "record", {0: first, 1: answers}, call_identifiers=ids, order=order)
    mentions = of(g, g.targets[1])
    given = {a["id"]: a["synthetic"] for a in answers}
    planned = FoldedValues(ids if planned_with is None else planned_with)
    out = route._record_outputs(
        mentions, r.bindings, r.uses, r.unresolved, (r.requests[1], given), Counter(), planned, ()
    )
    assert isinstance(out, dict)
    plan, _ = route._record_plan(mentions, out["uses"])
    candidate = rendered(g, 1, plan) if text is None else text
    assert candidate is not None
    verdict = route._verify_slot_uses(
        candidate,
        g.targets[1].text,
        mentions,
        out["replacement_map"],
        out["uses"],
        {"skipped_span_count": 0},
        Assessor(g.targets[1]),
        FoldedValues(ids if verified_with is None else verified_with),
    )
    return candidate, verdict


def test_two_substitutes_composing_another_records_name_are_rejected_by_the_route() -> None:
    """A map step that saw no identifiers leaves "Erin Quill" in place; the verifier, holding the call's identifiers
    itself, still fails the row."""
    text, verdict = _route(EQ, AS, [alias("c1", "Erin"), alias("c2", "Quill")], ["Erin Quill"], planned_with=[])
    assert text == "Erin Quill called"
    assert (verdict.satisfied, verdict.reason) == (False, "identifier_in_output")


def test_a_clean_adjacent_pair_is_accepted_by_the_route() -> None:
    text, verdict = _route(EQ, AS, [alias("c1", "Jo"), alias("c2", "Park")], ["Erin Quill"])
    assert (text, verdict.satisfied) == ("Jo Park called", True)


@pytest.mark.parametrize("order", [None, [1, 0]], ids=["other-first", "other-second"])
@pytest.mark.parametrize("reversed_answers", [False, True], ids=["answers-in-order", "answers-reversed"])
def test_the_last_of_two_composing_substitutes_takes_a_placeholder(
    order: Sequence[int] | None, reversed_answers: bool
) -> None:
    answers = [alias("c1", "Erin"), alias("c2", "Quill")]
    text, verdict = _route(EQ, AS, answers[::-1] if reversed_answers else answers, ["Erin Quill"], order=order)
    assert (text, verdict.satisfied) == (f"Erin {P_LN} called", True)


@pytest.mark.parametrize(
    ("record", "answer", "expected"),
    [
        (("Alice Quill called", [("Alice", FN)]), "Erin", f"{P_FN} Quill called"),
        (("Erin Stone called", [("Stone", LN)]), "Quill", f"Erin {P_LN} called"),
    ],
    ids=["kept-text-right", "kept-text-left"],
)
def test_a_substitute_composing_a_name_with_kept_text_takes_a_placeholder(
    record: tuple[str, Marks], answer: str, expected: str
) -> None:
    text, verdict = _route(EQ, record, [alias("c1", answer)], ["Erin Quill"])
    assert (text, verdict.satisfied) == (expected, True)


def test_every_mention_of_the_refused_slot_takes_the_placeholder() -> None:
    record = ("Alice Stone called. Stone left.", [("Alice", FN), ("Stone", LN), ("Stone", LN)])
    text, verdict = _route(EQ, record, [alias("c1", "Erin"), alias("c2", "Quill")], ["Erin Quill"])
    assert (text, verdict.satisfied) == (f"Erin {P_LN} called. {P_LN} left.", True)


EMQ = ("Erin May Quill called", [("Erin", FN), ("May", "middle_name"), ("Quill", LN)])
AJS = ("Alice Jo Stone called", [("Alice", FN), ("Jo", "middle_name"), ("Stone", LN)])
EMQ_ANSWERS = [alias("c1", "Erin"), alias("c2", "May"), alias("c3", "Quill")]


@pytest.mark.parametrize(
    ("ids", "expected"),
    [
        (["Erin May Quill"], f"Erin May {P_LN} called"),
        (["Erin May Quill", "Erin May"], f"Erin [SUBSTITUTE_MIDDLE_NAME_1] {P_LN} called"),
    ],
    ids=["three-word-name", "shorter-name-left-after-the-first-round"],
)
def test_a_match_over_three_slots_is_rechecked_until_clean(ids: list[str], expected: str) -> None:
    text, verdict = _route(EMQ, AJS, EMQ_ANSWERS, ids)
    assert (text, verdict.satisfied) == (expected, True)


@pytest.mark.parametrize(
    ("record", "answers", "expected"),
    [
        (AS, [alias("c1", "ÉRIN"), alias("c2", "quill")], f"ÉRIN {P_LN} called"),
        (("Alice\nStone called", [("Alice", FN), ("Stone", LN)]), None, f"Erin\n{P_LN} called"),
    ],
    ids=["case-and-accent-variant", "line-break"],
)
def test_a_folded_or_line_broken_composition_is_caught(
    record: tuple[str, Marks], answers: list[dict[str, str]] | None, expected: str
) -> None:
    answers = answers or [alias("c1", "Erin"), alias("c2", "Quill")]
    text, verdict = _route(EQ, record, answers, ["Erin Quill"])
    assert (text, verdict.satisfied) == (expected, True)


def test_a_placeholder_for_a_composed_name_is_unwarranted_without_the_identifiers() -> None:
    _, verdict = _route(EQ, AS, [alias("c1", "Erin"), alias("c2", "Quill")], ["Erin Quill"], verified_with=[])
    assert (verdict.satisfied, verdict.reason) == (False, "placeholder_unwarranted")


def test_a_name_in_kept_text_alone_is_not_a_composition() -> None:
    """No edit lies under the match, so no slot is refused and the row is released. Nothing reports it: the name is
    kept text the detector missed, and the advisory checks read only the Record's own detected values."""
    record = ("Erin Quill met Alice", [("Alice", FN)])
    text, verdict = _route(EQ, record, [alias("c1", "Kim")], ["Erin Quill"])
    assert (text, verdict.satisfied) == ("Erin Quill met Kim", True)


def test_a_match_with_no_editable_slot_left_fails_the_row() -> None:
    """An identifier that kept text spells with a slot already at its placeholder leaves nothing to refuse: the map
    step stops, and the verifier fails the row rather than release it."""
    ids = ["Erin Quill", f"Erin {P_LN}"]
    text, verdict = _route(EQ, ("Erin Stone called", [("Stone", LN)]), [alias("c1", "Quill")], ids)
    assert text == f"Erin {P_LN} called"
    assert (verdict.satisfied, verdict.reason) == (False, "identifier_in_output")


def test_adjacent_refusals_ends_within_one_round_per_slot() -> None:
    """Every round refuses a slot not refused before, so a chain of nested identifiers over n slots ends after at most
    n refusals; the placeholder function is called once per refusal."""
    words = ["Ann", "Bea", "Cy", "Di", "Ed"]
    text = " ".join(words)
    g = build((text, [(w, FN) for w in words], []))
    mentions = of(g, g.targets[0])
    values = {m: f"N{n}" for n, m in enumerate(mentions)}
    keys = {m: n for n, m in enumerate(mentions)}
    ids = FoldedValues(" ".join(f"N{n}" for n in range(k)) for k in range(2, 6))
    calls: list[int] = []

    def placeholder(key: int) -> str:
        calls.append(key)
        return f"[P{key}]"

    refused = occurrence_plan.adjacent_refusals(text, mentions, values, keys, ids, placeholder)
    assert refused == calls == [4, 3, 2, 1]


def test_retry_keeps_the_original_homonym_inventory_off_the_wire() -> None:
    graph = two_alices()
    bindings = bind(graph.mentions, graph.identities, "record")
    request = build_request("r", 0, graph.targets[0], graph.mentions, bindings)
    retry = request.subset(["c2"], 1)
    assert retry.lines() == [{"id": "c2", "value": "Alice", "labels": [FN]}]
    answer, problems = match_answers(
        retry, {"request_id": "r", "attempt": 1, "replacements": [echo("Alice", FN, "Nora")]}
    )
    assert answer == {}
    assert problems == [("unmatched_echo", ""), ("missing", "c2")]


def test_declared_record_and_bound_label_determine_the_winner() -> None:
    scope = GraphScope()
    first, second = scope.datum("Alice May"), scope.datum("ALICE May")
    mentions = (
        Mention(first, Span(0, 5), " FIRST_NAME "),
        Mention(second, Span(0, 5), FN),
        Mention(first, Span(6, 9), "city"),
        Mention(second, Span(6, 9), "month"),
    )
    graph = ProtectionGraph(
        scope,
        (first, second),
        mentions,
        identities=tuple(Identity(t, Span(0, 5), S1) for t in (first, second)),
        records=(scope.record((second, first)),),
    )
    bindings = bind(mentions, graph.identities, "record", record_of=graph.record_of)
    assert [slot_of(m, bindings[m]) for m in mentions[:2]] == [(S1, FN, "alice")] * 2
    requests = [build_request(str(i), 0, t, mentions, bindings) for i, t in enumerate(graph.targets)]
    settlement = occurrence_plan.Settlement(attempts={("0", "c1"): 1})
    uses, unresolved, _ = plan_uses(
        graph.targets,
        mentions,
        bindings,
        [(requests[1], {"c1": "Nora", "c2": "June"}), (requests[0], {"c1": "Maya", "c2": "April"})],
        settlement=settlement,
    )
    assert not unresolved
    assert [uses[m][1] for m in mentions] == ["Maya", "MAYA", "April", "April"]
    assert settlement.answers[mentions[1]] == occurrence_plan.WinningAnswer(first, "0", 1, "c1", "Alice", "Maya")
