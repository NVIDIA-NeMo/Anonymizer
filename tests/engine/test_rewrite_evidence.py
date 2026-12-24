# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Only evidence for the evaluated candidate can authorize another repair or a final release."""

from __future__ import annotations

import pandas as pd
import pytest

from anonymizer.config.rewrite import EvaluationCriteria
from anonymizer.engine.constants import (
    COL_ANY_HIGH_LEAKED,
    COL_LEAKAGE_MASS,
    COL_PRIVACY_ITEMS_OMITTED,
    COL_PRIVACY_QA_REANSWER,
    COL_REPAIR_ITERATIONS,
    COL_REWRITTEN_TEXT,
    COL_SENSITIVITY_DISPOSITION,
    COL_TEXT,
    COL_UTILITY_SCORE,
    COL_WEIGHTED_LEAKAGE_RATE,
)
from anonymizer.engine.rewrite.evaluate import PrivacyAttempt
from anonymizer.engine.rewrite.rewrite_workflow import RewriteUnavailable, _review_entry, _review_run

_TURN = PrivacyAttempt(1, 0, 0, ((0, "no", 0.8),), "valid", 0)


def _row() -> dict[str, object]:
    return {
        COL_TEXT: "Source.",
        COL_REWRITTEN_TEXT: "Summary.",
        COL_SENSITIVITY_DISPOSITION: {"sensitivity_disposition": []},
        COL_REPAIR_ITERATIONS: 0,
        COL_UTILITY_SCORE: 0.85,
        COL_ANY_HIGH_LEAKED: False,
        COL_LEAKAGE_MASS: 0.0,
        COL_WEIGHTED_LEAKAGE_RATE: 0.0,
        COL_PRIVACY_ITEMS_OMITTED: False,
        COL_PRIVACY_QA_REANSWER: {"answers": [{"id": 1, "answer": "no", "confidence": 0.8}]},
    }


@pytest.mark.parametrize(
    ("column", "changed"),
    [
        (COL_REWRITTEN_TEXT, "Another summary."),
        (COL_PRIVACY_QA_REANSWER, {"answers": [{"id": True, "answer": "no", "confidence": 0.8}]}),
        (COL_PRIVACY_QA_REANSWER, {"answers": [{"id": 1.0, "answer": "no", "confidence": 0.8}]}),
        (COL_REPAIR_ITERATIONS, False),
        (COL_REPAIR_ITERATIONS, pd.NA),
        (COL_REPAIR_ITERATIONS, 0.0),
        (COL_REPAIR_ITERATIONS, 1),
        (COL_LEAKAGE_MASS, 0.01),
        (COL_UTILITY_SCORE, 1.0),
        (COL_ANY_HIGH_LEAKED, 0),
        (COL_WEIGHTED_LEAKAGE_RATE, 0.1),
    ],
)
def test_projection_cannot_change_the_evaluated_row(column: str, changed: object) -> None:
    review = _review_run(EvaluationCriteria())
    row = _row()
    review.record_privacy(0, 0, "Summary.", (_TURN,))
    assert not review.observe(0, row, 0, generated=True)
    assert isinstance(_review_entry(row, review, 0), dict)
    row[column] = changed
    assert isinstance(_review_entry(row, review, 0), RewriteUnavailable)


@pytest.mark.parametrize("fault", ["missing", "duplicate", "wrong candidate", "changed answer", "repeated ID"])
def test_a_generated_verdict_requires_one_matching_privacy_turn(fault: str) -> None:
    review = _review_run(EvaluationCriteria())
    row = _row()
    if fault != "missing":
        review.record_privacy(0, 0, "Other" if fault == "wrong candidate" else "Summary.", (_TURN,))
    if fault == "duplicate":
        review.record_privacy(0, 0, "Summary.", (_TURN,))
    if fault == "changed answer":
        row[COL_PRIVACY_QA_REANSWER] = {"answers": [{"id": 1, "answer": "yes", "confidence": 0.8}]}
    if fault == "repeated ID":
        row[COL_PRIVACY_QA_REANSWER] = {"answers": [{"id": 1, "answer": "no", "confidence": 0.8}] * 2}
    assert not review.observe(0, row, 0, generated=True)
    assert isinstance(_review_entry(row, review, 0), RewriteUnavailable)


def test_only_one_repair_per_revision_even_if_the_text_stays_identical() -> None:
    review = _review_run(EvaluationCriteria(max_repair_iterations=1))
    row = _row()
    row[COL_ANY_HIGH_LEAKED] = True
    row[COL_LEAKAGE_MASS] = 1.0
    review.record_privacy(0, 0, "Summary.", (_TURN,))
    assert review.observe(0, row, 0, generated=True)
    claimed = review.claim(0, 0, row)
    assert claimed is not None
    assert review.claim(0, 0, row) is None
    assert isinstance(_review_entry(row, review, 0), RewriteUnavailable)
    claimed[1].next_candidate = "Summary."
    row[COL_REPAIR_ITERATIONS] = 1
    review.record_privacy(0, 1, "Summary.", (_TURN,))
    assert review.observe(0, row, 1, generated=True)
    assert review.claim(0, 1, row) is None
    assert [item.attempts_left for item in review.history(0)] == [1, 0]


@pytest.mark.parametrize("phase", ["evaluate", "repair"])
@pytest.mark.parametrize("timing", ["before", "return", "exception"])
def test_cancellation_stops_local_review_and_followup_repairs(phase: str, timing: str) -> None:
    from anonymizer.config.anonymizer_config import Rewrite
    from anonymizer.config.rewrite_review import RewriteFinding, RewriteReview
    from anonymizer.engine.graph_core.authoring import GraphScope
    from anonymizer.engine.graph_core.kernel import run_in_frame
    from anonymizer.engine.graph_core.public_kernel import CancelToken
    from anonymizer.engine.ndd.backend import WorkflowCancelled
    from anonymizer.engine.rewrite.review import ReviewScope

    token = CancelToken()
    calls = []

    def visit(name: str) -> None:
        calls.append(name)
        if name == phase:
            token.cancel()
            if timing == "exception":
                raise ValueError("callback failed while cancelling")

    def evaluate(view: RewriteReview) -> RewriteFinding:
        visit("evaluate")
        return view.finding(False, reason="revise", repair=True)

    def repair(candidate: str, finding: RewriteFinding, remaining: int) -> str:
        visit("repair")
        return "Revised."

    config = Rewrite(max_repair_iterations=1, evaluator=evaluate, repair=repair)
    review = _review_run(config.evaluation, config)
    review.scopes[0] = ReviewScope(GraphScope().datum("Source."))
    review.record_privacy(0, 0, "Summary.", (_TURN,))

    def attempt() -> None:
        row = _row()
        if phase == "evaluate" and timing == "before":
            token.cancel()
        assert review.observe(0, row, 0, generated=True)
        claimed = review.claim(0, 0, row)
        assert claimed is not None
        if phase == "repair" and timing == "before":
            token.cancel()
        review.repair(claimed[0])

    with pytest.raises(WorkflowCancelled):
        run_in_frame(attempt, token=token)
    assert calls == (["evaluate"] if phase == "repair" else []) + ([] if timing == "before" else [phase])
