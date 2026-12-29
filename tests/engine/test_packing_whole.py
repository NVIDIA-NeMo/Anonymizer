# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A complete map is a per-request option, constrained by ownership and final rendered fit."""

from __future__ import annotations

from dataclasses import replace

import pytest
from data_designer.engine.models.clients.types import ChatCompletionRequest

from anonymizer.engine.detection.views import ViewRange, split_views
from anonymizer.engine.ndd.context_budget import DeploymentBudget, deployment_budgets
from anonymizer.engine.replace import occurrence_plan as plan
from anonymizer.engine.replace.llm_replace_workflow import REDRAW_ATTEMPT
from anonymizer.engine.replace.packing import Packed, Part, Refusal, _RenderFailure, pack, slot_fits
from tests.engine import test_occurrence_plan as cases
from tests.engine.test_context_budget import _count, _model
from tests.engine.test_replace_packing import _column, _replies, _request, _row, _whole


def _authorized(parent: int, request: plan.ProposalRequest, covers_source: bool) -> bool:
    return covers_source


@pytest.mark.parametrize("attempt", [0, 1, REDRAW_ATTEMPT])
def test_whole_exact_deployment_fit_or_original_reads_with_the_same_owners(attempt: int) -> None:
    names = ["Ada", "Ana", "Bob", "Cal", "Eve"]
    text = (" " + "x" * 9000 + " ").join(names)
    graph = cases.build((text, [(word, cases.FN) for word in names], []))
    target = graph.targets[0]
    request = plan.build_request("row", attempt, target, graph.mentions, plan.bind(graph.mentions, (), "record"))
    views = {target: split_views(text, max_chars=12_000, overlap_chars=1200)}
    model, sent = _model()
    column = _column(attempt)
    counts: list[int] = []
    probes: list[Part] = []

    def count(row: ChatCompletionRequest) -> int:
        counts.append(_count(row))
        return counts[-1]

    def fit(part: Part) -> bool | None:
        probes.append(part)
        return slot_fits(model, column, _row(part))

    def choose(window: int) -> Packed:
        with deployment_budgets({model.model_alias: DeploymentBudget(window, count, additional_reasoning_tokens=7)}):
            return pack([request], views, fit, whole=_authorized)

    one = choose(100_000)
    assert len(probes) == len(counts) == 1 and one.parts == tuple(probes)
    assert one.parts[0].view == ViewRange(0, 0, len(text), 0, len(text))
    exact = counts[0] + 25 + 7
    same = choose(exact)
    assert len(probes) == len(counts) == 2 and same.parts == one.parts
    many = choose(exact - 1)
    assert len(many.parts) > 1 and not many.refused and not sent
    assert len(probes) == len(counts) == 3 + len(many.parts)
    assert all(p.view in views[target] for p in many.parts)
    assert all(p.request.attempt == attempt for p in many.parts)
    assert len({p.request.request_id for p in probes}) == len(probes)
    assert one.gather(_replies(one)) == many.gather(reversed(_replies(many)))
    assert not one.gather(_replies(same))[0].answers


@pytest.mark.parametrize("end", [18, 19])
def test_union_of_occupied_reads_can_reach_an_unoccupied_tail(end: int) -> None:
    request = _request()
    # Each shown alias is fully in the first two partitions. The last character of Cal may be
    # outside its own partition, so leave the final full alias out of this request.
    request = request.subset(["c1", "c2", "c3"], 0)
    views = [ViewRange(0, 0, 9, 0, 8), ViewRange(1, 7, end, 8, 17), ViewRange(2, 16, 19, 17, 19)]
    packed = pack([request], {request.target: views}, lambda _: True, whole=_authorized)
    assert len(packed.parts) == (1 if end == 19 else 2)
    assert not packed.refused


def test_sparse_intervals_require_contiguous_coverage_not_total_width() -> None:
    request = _request()
    # The two selected reads contain more than 19 characters combined but miss the middle.
    views = [
        ViewRange(0, 0, 7, 0, 4),
        ViewRange(1, 0, 10, 4, 8),
        ViewRange(2, 8, 12, 8, 12),
        ViewRange(3, 11, 19, 12, 19),
    ]
    probed: list[Part] = []

    def measure(part: Part) -> bool:
        probed.append(part)
        return True

    packed = pack([request], {request.target: views}, measure, whole=_authorized)
    assert [p.view.index for p in packed.parts] == [0, 1, 3]
    assert tuple(probed) == packed.parts


@pytest.mark.parametrize("accepted", [True, False])
def test_complete_read_can_rescue_an_uncovered_owner_without_truncating(accepted: bool) -> None:
    request = _request().subset(["c2"], 0)
    views = [ViewRange(0, 0, 5, 0, 5), ViewRange(1, 5, 19, 5, 19)]
    probes: list[Part] = []

    def measure(part: Part) -> bool:
        probes.append(part)
        return accepted

    packed = pack([request], {request.target: views}, measure, whole=_authorized)
    assert len(probes) == 1 and probes[0].view == ViewRange(0, 0, 19, 0, 19)
    if accepted:
        assert packed.parts == tuple(probes) and not packed.refused
    else:
        assert not packed.parts and packed.refused == (Refusal(0, "c2", "no_complete_view"),)


@pytest.mark.parametrize("unknown", [True, False])
def test_declined_complete_probe_preserves_unknown_singleton_and_does_not_repeat(unknown: bool) -> None:
    request = _request().subset(["c3"], 0)
    views = [ViewRange(0, 0, 9, 0, 8), ViewRange(1, 7, 19, 8, 19)]
    probes: list[Part] = []

    def measure(part: Part) -> None:
        probes.append(part)
        if not unknown and part.view.read_start == 0:
            raise _RenderFailure("Bad input")

    packed = pack([request], {request.target: views}, measure, whole=lambda *_: True, estimate=lambda _: False)
    assert len(probes) == 2 and probes[0].view.read_start == 0
    assert len(packed.parts) == 1 and packed.parts[0].unknown_budget and packed.parts[0].view == views[1]


def test_whole_authorization_is_per_parent_even_when_a_retry_shares_the_target() -> None:
    request = _request()
    retry = replace(request.subset(["c2", "c4"], 1), request_id="retry")
    views = [ViewRange(0, 0, 9, 0, 8), ViewRange(1, 7, 19, 8, 19)]
    candidates = [request, retry]
    for ordered in (candidates, candidates[::-1]):
        packed = pack(
            ordered,
            {request.target: views},
            lambda _: True,
            whole=lambda i, req, covers: covers and ordered[i] is req and req.attempt == 0,
        )
        physical = [part for part in packed.parts if part.request.attempt == 1]
        assert [p.view for p in physical] == views
        assert [p.aliases for p in physical] == [("c2",), ("c4",)]
        assert len(packed.parts) == 3 and not packed.refused


def test_no_optional_probe_on_invalid_empty_or_already_whole_input() -> None:
    request = _request()
    empty = replace(request, entries={}, request_id="empty")

    def unexpected(*args: object) -> bool:
        pytest.fail("Unnecessary whole probe")

    packed = pack([request, empty], _whole(request), lambda _: True, whole=unexpected)
    assert len(packed.parts) == 1
    with pytest.raises(ValueError, match="partition"):
        pack([request], {request.target: [ViewRange(0, 1, 4, 1, 4)]}, unexpected, whole=unexpected)
    with pytest.raises(ValueError, match="unresolved owner"):
        pack([replace(request, held=frozenset({"c2"}))], _whole(request), unexpected, whole=unexpected)


def test_repetition_outside_the_occupied_source_does_not_expand_the_map() -> None:
    # No new alias is required for the repeated Ada at the end.
    graph = cases.build(("Ada Bob Ada", [(word, cases.FN) for word in ("Ada", "Bob", "Ada")], []))
    target = graph.targets[0]
    req = plan.build_request("repeated", 0, target, graph.mentions, plan.bind(graph.mentions, (), "record"))
    reads = [ViewRange(0, 0, 8, 0, 8), ViewRange(1, 7, 11, 8, 11)]
    packed = pack([req], {target: reads}, lambda _: True, whole=_authorized)
    assert len(packed.parts) == 1 and packed.parts[0].view == reads[0]
    assert len(packed.parts[0].request.entries["c1"][1]) == 2


@pytest.mark.parametrize("decision", ["fit", "unknown", "overflow", "unrenderable"])
def test_optional_overlap_needs_exact_fit_after_whole_declined(decision: str) -> None:
    request = _request().subset(["c1", "c2"], 0)
    left, right = ViewRange(0, 0, 12, 0, 4), ViewRange(1, 4, 19, 4, 19)
    probes: list[Part] = []

    def measure(part: Part) -> bool | None:
        probes.append(part)
        if part.view.read_end - part.view.read_start == 19:
            return False
        if len(part.aliases) == 1:
            return True
        if decision == "unrenderable":
            raise _RenderFailure()
        return None if decision == "unknown" else decision == "fit"

    packed = pack(
        [request],
        {request.target: [left, right]},
        measure,
        estimate=lambda _: True,
        whole=_authorized,
        max_shared_chars=12,
    )
    assert [p.view for p in probes[:2]] == [ViewRange(0, 0, 19, 0, 19), left]
    assert [p.view for p in packed.parts] == ([left] if decision == "fit" else [left, right])
    assert [a for p in packed.parts for a in p.aliases] == ["c1", "c2"]
    assert not packed.refused
