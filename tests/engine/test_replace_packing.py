# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Physical Substitute requests preserve the logical plan, guard, attempt and source offsets."""

from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import pytest
from data_designer.config.column_configs import LLMStructuredColumnConfig
from data_designer.config.run_config import RunConfig
from data_designer.engine.models.clients.types import ChatCompletionRequest

from anonymizer.engine.constants import (
    COL_ENTITY_EXAMPLES,
    COL_REPLACEMENT_MAP,
    COL_REPLACEMENT_RETRY_CONTEXT,
    COL_SLOT_REDRAW_FORBIDDEN,
    COL_SLOTS_FOR_REPLACE,
    COL_TAGGED_TEXT,
)
from anonymizer.engine.detection.views import ViewRange, split_views
from anonymizer.engine.graph_core.authoring import Datum
from anonymizer.engine.ndd.context_budget import DeploymentBudget, deployment_budgets
from anonymizer.engine.ndd.prompt_size import PROMPT_CHAR_LIMIT, rendered_prompt_chars
from anonymizer.engine.replace import llm_replace_workflow as llm
from anonymizer.engine.replace import occurrence_plan as plan
from anonymizer.engine.replace.packing import Packed, Part, Refusal, pack, slot_fits
from anonymizer.engine.schemas.replace import SlotReplacementMap
from anonymizer.engine.value_matching import FoldedValues
from tests.engine import test_occurrence_plan as cases
from tests.engine.test_context_budget import _count, _model


def _request(name: str = "row") -> plan.ProposalRequest:
    g = cases.build(("Ada Ana Ada Bob Cal", [(word, cases.FN) for word in "Ada Ana Ada Bob Cal".split()], []))
    return plan.build_request(name, 0, g.targets[0], g.mentions, plan.bind(g.mentions, (), "record"))


def _whole(*requests: plan.ProposalRequest) -> dict[Datum, list[ViewRange]]:
    return {q.target: split_views(q.target.text, max_chars=0, overlap_chars=0) for q in requests}


def _replies(packed: Packed) -> list[tuple[int, dict[str, object]]]:
    return [
        (i, cases.reply(p.request, *(cases.alias(a, f"alt-{a}") for a in p.aliases)))
        for i, p in enumerate(packed.parts)
    ]


def test_one_or_four_parts_preserve_the_same_checked_candidate() -> None:
    req = _request()
    target = req.target
    views = {target: [ViewRange(0, 0, 15, 0, 8), ViewRange(1, 4, 19, 8, 19)]}
    one = pack([req], _whole(req), lambda _: True)
    four = pack([req], views, lambda p: len(p.aliases) == 1)
    assert [p.view.index for p in four.parts] == [0, 0, 1, 1]
    assert len(four.parts[0].request.entries["c1"][1]) == 2
    mentions = sorted((m for _, ms, _ in req.entries.values() for m in ms), key=lambda m: m.span.start)
    bindings = plan.bind(mentions, (), "record")
    guards = FoldedValues(["Outsider"])
    text = plan.TextRule(plan.own_text(target.text, mentions), plan.missing_texts(["Absent"]))

    def settle(packed: Packed) -> str:
        (row,) = packed.gather(reversed(_replies(packed)))
        assert not row.missing_parts and not row.problems and tuple(row.answers) == tuple(req.entries)
        uses, unresolved, later = plan.plan_uses(
            [target], mentions, bindings, [(req, row.answers)], call_identifiers=guards, texts={target: text}
        )
        assert not unresolved and not later
        rendered = plan.render(target.text, mentions, uses)
        assert rendered
        edits, by_mention = rendered
        result = edits.apply()
        assert not plan.check(
            target.text,
            mentions,
            bindings,
            uses,
            by_mention,
            result,
            guards.values,
            call_identifiers=guards,
            texts=text,
        )
        return result

    assert settle(one) == settle(four) == "alt-c1 alt-c2 alt-c1 alt-c3 alt-c4"


def test_overlapping_read_can_cover_a_cut_spelling_but_a_partial_read_cannot() -> None:
    q = _request()
    views = [ViewRange(0, 0, 5, 0, 5), ViewRange(1, 4, 19, 5, 19)]
    kept = pack([q], {q.target: views}, lambda _: True)
    assert [part.aliases for part in kept.parts] == [("c1",), ("c2", "c3", "c4")]
    cut = pack([q], {q.target: [views[0], replace(views[1], read_start=5)]}, lambda _: True)
    assert cut.refused == (Refusal(0, "c2", "no_complete_view"),)
    assert cut.parts[1].aliases == ("c3", "c4")
    for bad in [views[:1], [views[0], replace(views[1], own_start=6)]]:
        with pytest.raises(ValueError):
            pack([q], {q.target: bad}, lambda _: pytest.fail("uncovered region"))


def test_oversize_alias_and_empty_request_do_not_drop_siblings() -> None:
    a, b = _request("a"), _request("b")
    rows = [a, b, replace(a, entries={}, request_id="empty")]
    mixed = pack(rows, _whole(a, b), lambda p: p.parent == 1 or "c1" not in p.aliases)
    assert mixed.refused == (Refusal(0, "c1", "over_limit"),)
    replies = _replies(mixed)
    i, _ = replies[-1]
    replies[-1] = i, cases.reply(mixed.parts[i].request, cases.alias("c1", "other"))
    left, right, empty = mixed.gather(reversed(replies))
    assert list(left.answers) == ["c2", "c3", "c4"] and right.answers == {"c1": "other"} and not empty.answers
    refused = pack(rows, _whole(a, b), lambda _: False)
    assert not refused.parts and len(refused.refused) == 8
    assert not pack([rows[-1]], {}, lambda _: pytest.fail("empty row rendered")).parts


def test_unknown_budget_requires_explicit_estimate_and_known_limit_wins() -> None:
    req = _request()
    with pytest.raises(ValueError, match="estimate"):
        pack([req], _whole(req), lambda _: None)
    estimated = pack([req], _whole(req), lambda _: None, estimate=lambda p: len(p.aliases) <= 2)
    assert len(estimated.parts) == 2 and all(p.unknown_budget for p in estimated.parts)
    uncertain = pack([req], _whole(req), lambda _: None, estimate=lambda _: False)
    assert not uncertain.refused and len(uncertain.parts) == 4 and all(p.unknown_budget for p in uncertain.parts)
    known = pack([req], _whole(req), lambda _: False, estimate=lambda _: pytest.fail("known width"))
    assert not known.parts and len(known.refused) == 4


def test_alias_echo_ambiguity_survives_splitting_and_retry() -> None:
    g = cases.build(("Ada Ada", [("Ada", cases.FN)] * 2, [(0, cases.S1), (1, cases.S2)]))
    q = plan.build_request("names", 0, g.targets[0], g.mentions, plan.bind(g.mentions, g.identities, "session"))
    for req in [q, q.subset(("c2",), 1)]:
        packed = pack([req], _whole(req), lambda p: len(p.aliases) == 1)
        echo = cases.echo("Ada", cases.FN, "Alt")
        (row,) = packed.gather((i, cases.reply(p.request, echo)) for i, p in enumerate(packed.parts))
        assert not row.answers and row.problems.count(("unmatched_echo", "")) == len(req.entries)


def test_gather_correlates_position_request_and_attempt() -> None:
    req = _request()
    packed = pack([req], _whole(req), lambda p: len(p.aliases) == 1)
    first, second, third, last = _replies(packed)
    (row,) = packed.gather([first, first, (1, third[1]), (2, second[1])])
    assert not row.answers and row.problems == (("stale", ""),) * 3 and row.missing_parts == (3,)
    (malformed,) = packed.gather([(0, dict(first[1], request_id=pd.NA)), second, third, last])
    assert tuple(malformed.answers) == ("c2", "c3", "c4") and malformed.problems == (("stale", ""),)
    for attempt in [False, 0.0, 1]:
        (row,) = packed.gather([(0, dict(first[1], attempt=attempt)), second, third, last])
        assert "c1" not in row.answers and row.problems == (("stale", ""),)
    other = pack([req], _whole(req), lambda _: True)
    (row,) = other.gather([first])
    assert not row.answers and row.problems == (("stale", ""),)
    with pytest.raises(ValueError, match="physical row"):
        packed.gather([(4, first[1])])


def test_completeness_retry_can_apply_existing_duplicate_recovery() -> None:
    q = _request().subset(["c2"], 1)
    packed = pack([q], _whole(q), lambda _: True)
    response = cases.reply(packed.parts[0].request, cases.alias("c2", "first"), cases.alias("c2", "second"))
    (plain,) = packed.gather([(0, response)])
    assert not plain.answers and plain.problems == (("duplicate", "c2"),)
    (recovered,) = packed.gather([(0, response)], on_duplicate=llm._first_answers)
    assert recovered.answers == {"c2": "first"}
    assert recovered.problems == (*plain.problems, ("duplicate_first_answer", "c2"))
    malformed = dict(
        response,
        replacements=[{"id": [], "synthetic": "invalid"}, cases.alias("c2", "first"), cases.alias("c2", "second")],
    )
    (isolated,) = packed.gather([(0, malformed)], on_duplicate=llm._first_answers)
    assert isolated.answers == recovered.answers and ("invalid_answer", "") in isolated.problems


@pytest.mark.parametrize(
    "other,label,bound",
    [("Ada", cases.FN, False), ("ADA", cases.FN, False), ("Ada", cases.LN, False), ("Ada", cases.FN, True)],
)
def test_only_an_identical_later_use_can_supply_a_complete_read(other: str, label: str, bound: bool) -> None:
    g = cases.build((f"Ada {other}", [("Ada", cases.FN), (other, label)], [(1, cases.S2)] if bound else []))
    req = plan.build_request("later", 0, g.targets[0], g.mentions, plan.bind(g.mentions, g.identities, "session"))
    views = [ViewRange(0, 0, 1, 0, 1), ViewRange(1, 1, 7, 1, 7)]
    packed = pack([req], {req.target: views}, lambda _: True)
    if other == "Ada" and label == cases.FN and not bound:
        assert not packed.refused and packed.parts[0].view == views[1]
        assert packed.parts[0].request.entries == req.entries
    else:
        assert packed.refused == (Refusal(0, "c1", "no_complete_view"),)


def _column(attempt: int) -> LLMStructuredColumnConfig:
    return LLMStructuredColumnConfig(
        name=COL_REPLACEMENT_MAP,
        model_alias="augmenter",
        output_format=SlotReplacementMap,
        system_prompt="Protect the record.",
        prompt=llm._get_replacement_mapping_prompt(
            entities_column=COL_SLOTS_FOR_REPLACE,
            entity_heading=llm._SLOT_HEADING,
            entity_line=llm._SLOT_LINE,
            retry=attempt == 1,
            redraw=attempt == llm.REDRAW_ATTEMPT,
        ),
    )


def _row(part: Part) -> dict[str, object]:
    req = part.request
    row: dict[str, object] = {
        COL_TAGGED_TEXT: req.target.text[part.view.read_start : part.view.read_end],
        COL_SLOTS_FOR_REPLACE: llm._slot_lines(req),
        COL_ENTITY_EXAMPLES: llm._create_entity_examples(llm._slot_entities(req)),
    }
    if req.attempt == 1:
        row[COL_REPLACEMENT_RETRY_CONTEXT] = json.dumps(
            {"replacements": [{"original": "Other", "synthetic": "Accepted"}]}
        )
    if req.attempt == llm.REDRAW_ATTEMPT:
        row[COL_SLOT_REDRAW_FORBIDDEN] = ["Forbidden"]
    return row


@pytest.mark.parametrize("attempt", [0, 1, llm.REDRAW_ATTEMPT])
@pytest.mark.parametrize("keep", [True, False])
def test_final_recipe_reply_and_reasoning_are_sized_on_every_attempt(attempt: int, keep: bool) -> None:
    g = cases.build(("1.10 and 2.30", [("1.10", cases.FN), ("2.30", cases.FN)], []))
    q = plan.build_request("budget", attempt, g.targets[0], g.mentions, plan.bind(g.mentions, (), "record"))
    facade, calls = _model()
    column = _column(attempt)
    counted: list[ChatCompletionRequest] = []

    def count(request: ChatCompletionRequest) -> int:
        counted.append(request)
        return _count(request)

    def fit(part: Part) -> bool | None:
        return slot_fits(facade, column, _row(part), run_config=RunConfig(keep_template_scalar_strings=keep))

    def measure(limit: int) -> Packed:
        budget = DeploymentBudget(limit, count, reply_tokens=1, additional_reasoning_tokens=7)
        with deployment_budgets({facade.model_alias: budget}):
            return pack([q], _whole(q), fit)

    (part,) = measure(100_000).parts
    assert not part.unknown_budget
    (first,) = counted
    assert first.extra_body and first.extra_body["max_tokens"] == 25
    body = str(first.messages)
    assert "Protect the record." in body and "replacements" in body
    assert ('"1.10"' in body) == keep
    assert ("Accepted" in body) == (attempt == 1)
    assert ("Forbidden" in body) == (attempt == llm.REDRAW_ATTEMPT)
    exact = _count(first) + 25 + 7
    assert len(measure(exact).parts) == 1
    split = measure(exact - 1)
    assert [p.aliases for p in split.parts] == [("c1",), ("c2",)]
    assert len(counted) == 5 and all(_count(r) + 25 + 7 < exact for r in counted[-2:])
    small = measure(1)
    assert not small.parts and len(small.refused) == 2
    assert not calls


def test_secure_render_ceiling_and_unknown_contract_are_distinct() -> None:
    req = _request()
    column = _column(0)
    facade, calls = _model()
    row = _row(pack([req], _whole(req), lambda _: True).parts[0])
    chars = rendered_prompt_chars(column.prompt, row)
    assert chars
    row[COL_TAGGED_TEXT] = str(row[COL_TAGGED_TEXT]) + "x" * (PROMPT_CHAR_LIMIT - chars)
    assert slot_fits(facade, column, row) is None
    row[COL_TAGGED_TEXT] = str(row[COL_TAGGED_TEXT]) + "x"
    assert slot_fits(facade, column, row) is False
    assert slot_fits(facade, column, row, run_config=RunConfig(jinja_rendering_engine="native")) is None
    assert not calls


def test_bad_template_input_cannot_fail_another_request() -> None:
    a, b = _request("a"), _request("b")
    facade, calls = _model()
    col = _column(0)

    def fit(part: Part) -> bool | None:
        row = _row(part)
        if part.parent == 0:
            row[COL_TAGGED_TEXT] = "7" * 6000
        return slot_fits(facade, col, row)

    with deployment_budgets({facade.model_alias: DeploymentBudget(100_000, _count)}):
        result = pack([a, b], _whole(a, b), fit)
    assert [p.parent for p in result.parts] == [1]
    assert result.refused == tuple(Refusal(0, alias, "unrenderable") for alias in a.entries)
    assert not calls


def test_input_must_have_distinct_ids_and_unresolved_owners() -> None:
    req = _request()
    with pytest.raises(ValueError, match="distinct"):
        pack([req, req], _whole(req), lambda _: True)
    slot, mentions, shown = req.entries["c1"]
    wrong = replace(req, entries={"c1": (slot, mentions[:1], shown), "c2": (slot, mentions[1:], shown)})
    for bad in [wrong, replace(req, held=frozenset({"c1"})), replace(req, attempt=-1)]:
        with pytest.raises(ValueError):
            pack([bad], _whole(req), lambda _: True)
