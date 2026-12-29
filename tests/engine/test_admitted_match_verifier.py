# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The admitted-match verifier reads set-aside claims and applied edits; it detects and searches nothing."""

from __future__ import annotations

import pytest

from anonymizer.engine.detection.detect_step import DetectionClaims
from anonymizer.engine.graph_core.authoring import GraphScope
from anonymizer.engine.graph_core.verdicts import Assessor
from anonymizer.engine.replace.edit_evidence import EditEvidence
from anonymizer.engine.replace.route import _verify_admitted_covered
from anonymizer.engine.spans import Span
from tests.engine.test_detection_candidates import _candidate

_SOURCE = "12345678901"


def _claims(*set_aside: tuple[int, int, str]) -> DetectionClaims:
    return DetectionClaims(
        discarded=tuple(
            _candidate(
                result_id=f"result-{index}",
                observation_id=f"observation-{index}",
                value=_SOURCE[start:end],
                label="k",
                start=start,
                end=end,
                source_kind=kind,
                source_instance="rule",
                score=None,
            )
            for index, (start, end, kind) in enumerate(set_aside)
        )
    )


def _evidence(*edits: tuple[int, int, str]) -> EditEvidence:
    spans = [(Span(start, end), "k") for start, end, _ in edits]
    replacements = [{"original": _SOURCE[start:end], "label": "k", "synthetic": new} for start, end, new in edits]
    return EditEvidence.from_map(_SOURCE, spans, {"replacements": replacements})


def _verdict(claims: DetectionClaims | None, evidence: EditEvidence, text: str | None = None) -> tuple[object, str]:
    assess = Assessor(GraphScope().datum(_SOURCE))
    rendered = evidence.exact.apply() if text is None else text
    result = _verify_admitted_covered(rendered, _SOURCE, claims, evidence, assess)
    return result.satisfied, result.reason


@pytest.mark.parametrize(
    ("set_aside", "edits", "expected"),
    [
        pytest.param([(3, 7, "regex_user")], [(0, 5, "A"), (5, 11, "B")], (True, ""), id="two-edits-cover-a-bridge"),
        pytest.param(
            [(3, 7, "regex_builtin")], [(0, 4, "A"), (5, 11, "B")], (False, "uncovered_admitted_match"), id="gap"
        ),
        pytest.param([(0, 5, "regex_user")], [(3, 9, "A")], (False, "uncovered_admitted_match"), id="prefix-open"),
        pytest.param([(6, 11, "regex_user")], [(3, 9, "A")], (False, "uncovered_admitted_match"), id="suffix-open"),
        pytest.param([(4, 6, "regex_user")], [(3, 9, "A")], (True, ""), id="nested"),
        pytest.param(
            [(3, 7, "regex_user")], [(3, 7, "4567")], (False, "uncovered_admitted_match"), id="unchanged-edit"
        ),
        pytest.param([(0, 5, "initial_detector")], [(3, 9, "A")], (True, ""), id="model-match-is-out-of-scope"),
        pytest.param([(0, 5, "augmenter")], [(3, 9, "A")], (True, ""), id="augmenter-match-is-out-of-scope"),
        pytest.param([], [], (True, ""), id="nothing-set-aside"),
        pytest.param([(0, 5, "regex_user")], [], (False, "uncovered_admitted_match"), id="no-edit-at-all"),
    ],
)
def test_set_aside_regex_matches_must_lie_under_applied_edits(
    set_aside: list[tuple[int, int, str]], edits: list[tuple[int, int, str]], expected: tuple[bool, str]
) -> None:
    assert _verdict(_claims(*set_aside), _evidence(*edits)) == expected


def test_claims_without_lineage_name_nothing_to_check() -> None:
    # A caller's detector or an older claims cell: no candidate offsets exist, so no interval can be owed.
    assert _verdict(None, _evidence((3, 9, "A"))) == (True, "")
    assert _verdict(DetectionClaims(), _evidence((3, 9, "A"))) == (True, "")


def test_edits_that_do_not_rebuild_the_candidate_cover_nothing() -> None:
    evidence = _evidence((0, 5, "A"), (5, 11, "B"))
    assert _verdict(_claims((3, 7, "regex_user")), evidence, text="A something else") == (
        False,
        "reconstruction_mismatch",
    )


def test_many_matches_and_edits_stay_near_linear() -> None:
    # 20,000 one-character edits and as many set-aside matches: merged once, then one bisect per match.
    import time

    size = 20_000
    source = "ab" * size
    spans = [(Span(i, i + 1), "k") for i in range(0, 2 * size, 2)]
    replacements = {"replacements": [{"original": "a", "label": "k", "synthetic": "X"}]}
    evidence = EditEvidence.from_map(source, spans, replacements)
    claims = DetectionClaims(
        discarded=tuple(
            _candidate(
                result_id=f"r{i}",
                observation_id=f"o{i}",
                value="a",
                label="k",
                start=i,
                end=i + 1,
                source_kind="regex_user",
                source_instance="rule",
                score=None,
            )
            for i in range(0, 2 * size, 2)
        )
    )
    assess = Assessor(GraphScope().datum(source))
    text = evidence.exact.apply()
    started = time.perf_counter()
    result = _verify_admitted_covered(text, source, claims, evidence, assess)
    assert result.satisfied is True and time.perf_counter() - started < 5.0
