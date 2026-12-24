# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import itertools
import json
from typing import Any
from unittest.mock import Mock

import pytest
from data_designer.config.column_configs import CustomColumnConfig
from data_designer.config.models import ModelConfig
from data_designer.engine.models.errors import ModelGenerationValidationFailureError
from data_designer.engine.models.recipes.response_recipes import PydanticResponseRecipe

from anonymizer.config.models import RewriteModelSelection
from anonymizer.config.rewrite import SENSITIVITY_WEIGHTS, EvaluationCriteria
from anonymizer.engine.constants import (
    COL_PRIVACY_ITEMS_OMITTED,
    COL_PRIVACY_QA,
    COL_PRIVACY_QA_REANSWER,
    COL_REWRITTEN_TEXT,
    COL_UTILITY_SCORE,
)
from anonymizer.engine.ndd.model_response import RunStop, run_stop
from anonymizer.engine.rewrite import evaluate
from anonymizer.engine.rewrite.evaluate import (
    EvaluateWorkflow,
    _normalize_answer_items,
    compute_any_high_leaked,
    compute_leakage_mass,
    compute_utility_score,
    compute_weighted_leakage_rate,
)
from anonymizer.engine.rewrite.repair import _leaked_items_text
from anonymizer.engine.schemas.rewrite import (
    PrivacyAnswerItemSchema,
    PrivacyAnswersSchema,
    PrivacyQAPairsSchema,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def privacy_qa_high_and_low() -> dict:
    return {
        "items": [
            {
                "id": 1,
                "question": "Can the first_name 'Alice' be deduced?",
                "sensitivity": "high",
                "entity_label": "first_name",
                "entity_value": "Alice",
                "category": "direct_identifier",
            },
            {
                "id": 2,
                "question": "Can the city 'Seattle' be deduced?",
                "sensitivity": "low",
                "low_sensitivity_reason": "The retained detail adds no meaningful linkage in this synthetic context.",
                "entity_label": "city",
                "entity_value": "Seattle",
                "category": "quasi_identifier",
            },
        ]
    }


def _privacy_answer(
    item_id: int, answer: str, confidence: float = 1.0, reason: str = "evidence in text"
) -> PrivacyAnswerItemSchema:
    return PrivacyAnswerItemSchema(id=item_id, answer=answer, confidence=confidence, reason=reason)


# ---------------------------------------------------------------------------
# compute_leakage_mass
# ---------------------------------------------------------------------------


class TestComputeLeakageMass:
    def test_no_leaks(self, privacy_qa_high_and_low: dict) -> None:
        answers = [_privacy_answer(1, "no"), _privacy_answer(2, "no")]
        qa = PrivacyQAPairsSchema.model_validate(privacy_qa_high_and_low)
        assert compute_leakage_mass(answers, qa, dict(SENSITIVITY_WEIGHTS)) == 0.0

    def test_high_leak_only(self, privacy_qa_high_and_low: dict) -> None:
        answers = [_privacy_answer(1, "yes"), _privacy_answer(2, "no")]
        qa = PrivacyQAPairsSchema.model_validate(privacy_qa_high_and_low)
        assert compute_leakage_mass(answers, qa, dict(SENSITIVITY_WEIGHTS)) == 1.0

    def test_low_leak_only(self, privacy_qa_high_and_low: dict) -> None:
        answers = [_privacy_answer(1, "no"), _privacy_answer(2, "yes")]
        qa = PrivacyQAPairsSchema.model_validate(privacy_qa_high_and_low)
        assert compute_leakage_mass(answers, qa, dict(SENSITIVITY_WEIGHTS)) == 0.3

    def test_both_leaked(self, privacy_qa_high_and_low: dict) -> None:
        answers = [_privacy_answer(1, "yes"), _privacy_answer(2, "yes")]
        qa = PrivacyQAPairsSchema.model_validate(privacy_qa_high_and_low)
        assert compute_leakage_mass(answers, qa, dict(SENSITIVITY_WEIGHTS)) == pytest.approx(1.3)

    def test_custom_weights(self, privacy_qa_high_and_low: dict) -> None:
        answers = [_privacy_answer(1, "yes"), _privacy_answer(2, "yes")]
        qa = PrivacyQAPairsSchema.model_validate(privacy_qa_high_and_low)
        assert compute_leakage_mass(answers, qa, {"high": 2.0, "medium": 1.0, "low": 0.5}) == pytest.approx(2.5)

    def test_empty_answers(self, privacy_qa_high_and_low: dict) -> None:
        qa = PrivacyQAPairsSchema.model_validate(privacy_qa_high_and_low)
        assert compute_leakage_mass([], qa, dict(SENSITIVITY_WEIGHTS)) == 0.0

    def test_confidence_weights_leakage_mass(self, privacy_qa_high_and_low: dict) -> None:
        answers = [_privacy_answer(1, "yes", confidence=0.4), _privacy_answer(2, "yes", confidence=0.5)]
        qa = PrivacyQAPairsSchema.model_validate(privacy_qa_high_and_low)
        assert compute_leakage_mass(answers, qa, dict(SENSITIVITY_WEIGHTS)) == pytest.approx(0.55)


# ---------------------------------------------------------------------------
# compute_weighted_leakage_rate
# ---------------------------------------------------------------------------


def test_weighted_leakage_rate_positive_when_any_leak_present(privacy_qa_high_and_low: dict) -> None:
    qa = PrivacyQAPairsSchema.model_validate(privacy_qa_high_and_low)
    answers = [_privacy_answer(1, "no"), _privacy_answer(2, "yes")]
    leakage_mass = compute_leakage_mass(answers, qa, dict(SENSITIVITY_WEIGHTS))
    weighted_leakage_rate = compute_weighted_leakage_rate(leakage_mass, qa, dict(SENSITIVITY_WEIGHTS))
    assert weighted_leakage_rate > 0.0
    assert weighted_leakage_rate == pytest.approx(0.3 / 1.3)


class TestComputeWeightedLeakageRate:
    def test_normalizes_to_unit_interval(self, privacy_qa_high_and_low: dict) -> None:
        qa = PrivacyQAPairsSchema.model_validate(privacy_qa_high_and_low)
        assert compute_weighted_leakage_rate(0.65, qa, dict(SENSITIVITY_WEIGHTS)) == pytest.approx(0.5)

    def test_zero_when_no_mass(self, privacy_qa_high_and_low: dict) -> None:
        qa = PrivacyQAPairsSchema.model_validate(privacy_qa_high_and_low)
        assert compute_weighted_leakage_rate(0.0, qa, dict(SENSITIVITY_WEIGHTS)) == 0.0

    def test_zero_when_no_possible_weight(self, privacy_qa_high_and_low: dict) -> None:
        qa = PrivacyQAPairsSchema.model_validate(privacy_qa_high_and_low)
        assert compute_weighted_leakage_rate(1.0, qa, {"high": 0.0, "medium": 0.0, "low": 0.0}) == 0.0


# ---------------------------------------------------------------------------
# compute_any_high_leaked
# ---------------------------------------------------------------------------


class TestComputeAnyHighLeaked:
    def test_high_leaked(self, privacy_qa_high_and_low: dict) -> None:
        answers = [_privacy_answer(1, "yes"), _privacy_answer(2, "no")]
        qa = PrivacyQAPairsSchema.model_validate(privacy_qa_high_and_low)
        assert compute_any_high_leaked(answers, qa) is True

    def test_only_low_leaked(self, privacy_qa_high_and_low: dict) -> None:
        answers = [_privacy_answer(1, "no"), _privacy_answer(2, "yes")]
        qa = PrivacyQAPairsSchema.model_validate(privacy_qa_high_and_low)
        assert compute_any_high_leaked(answers, qa) is False

    def test_no_leaks(self, privacy_qa_high_and_low: dict) -> None:
        answers = [_privacy_answer(1, "no"), _privacy_answer(2, "no")]
        qa = PrivacyQAPairsSchema.model_validate(privacy_qa_high_and_low)
        assert compute_any_high_leaked(answers, qa) is False


# ---------------------------------------------------------------------------
# compute_utility_score
# ---------------------------------------------------------------------------


class TestComputeUtilityScore:
    def test_perfect_scores(self) -> None:
        assert compute_utility_score([1.0, 1.0, 1.0]) == 1.0

    def test_mixed_scores(self) -> None:
        assert compute_utility_score([0.8, 0.6]) == pytest.approx(0.7)

    def test_empty(self) -> None:
        assert compute_utility_score([]) == 0.0

    def test_single_score(self) -> None:
        assert compute_utility_score([0.5]) == 0.5

    def test_weighted_critical_scores_higher(self) -> None:
        # critical unit scored 1.0, important scored 0.0 → (2.0 + 0.0) / 3.0
        assert compute_utility_score([1.0, 0.0], ["critical", "important"]) == pytest.approx(2 / 3)

    def test_weighted_order_matters(self) -> None:
        # reversed scores, same importances → different results
        assert compute_utility_score([0.0, 1.0], ["critical", "important"]) != compute_utility_score(
            [1.0, 0.0], ["critical", "important"]
        )

    def test_mismatched_importance_falls_back_to_flat_mean(self) -> None:
        assert compute_utility_score([0.0, 1.0], ["critical"]) == pytest.approx(0.5)

    def test_none_importance_falls_back_to_flat_mean(self) -> None:
        assert compute_utility_score([0.0, 1.0], None) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# EvaluateWorkflow.columns()
# ---------------------------------------------------------------------------


def test_evaluate_columns_pipeline(
    stub_model_configs: list[ModelConfig],
    stub_rewrite_model_selection: RewriteModelSelection,
) -> None:
    wf = EvaluateWorkflow(adapter=Mock())
    cols = wf.columns(
        selected_models=stub_rewrite_model_selection,
        evaluation=EvaluationCriteria(),
    )

    assert len(cols) == 5
    for col in cols:
        assert isinstance(col, CustomColumnConfig)
    assert cols[3].name == COL_UTILITY_SCORE


def test_normalize_answer_items_fills_missing_privacy_answers_conservatively() -> None:
    normalized = _normalize_answer_items(
        [{"id": 1, "answer": "no", "confidence": 0.0, "reason": "not inferable"}],
        expected_ids=[1, 2],
        label="privacy answer",
        default_item_factory=lambda item_id: {
            "id": item_id,
            "answer": "yes",
            "confidence": 1.0,
            "reason": "Model omitted this item; defaulted to highest-confidence leak.",
        },
    )
    assert normalized == [
        {"id": 1, "answer": "no", "confidence": 0.0, "reason": "not inferable"},
        {
            "id": 2,
            "answer": "yes",
            "confidence": 1.0,
            "reason": "Model omitted this item; defaulted to highest-confidence leak.",
        },
    ]


def test_normalize_answer_items_drops_extra_and_duplicate_ids() -> None:
    normalized = _normalize_answer_items(
        [
            {"id": 1, "answer": "first"},
            {"id": 1, "answer": "duplicate"},
            {"id": 99, "answer": "extra"},
        ],
        expected_ids=[1, 2],
        label="quality answer",
        default_item_factory=lambda item_id: {"id": item_id, "answer": "unknown"},
    )
    assert normalized == [{"id": 1, "answer": "first"}, {"id": 2, "answer": "unknown"}]


# ---------------------------------------------------------------------------
# Privacy omission marker
# ---------------------------------------------------------------------------

_TWO_ITEMS = {
    "items": [
        {
            "id": i,
            "question": "Q?",
            "sensitivity": "high",
            "entity_label": "x",
            "entity_value": "v",
            "category": "direct_identifier",
        }
        for i in (1, 2)
    ]
}


def _answer(item_id: int, answer: str | None = "no") -> dict[str, Any]:
    return {"id": item_id, "answer": answer, "confidence": 0.9, "reason": "Absent.", "evidence": []}


class _Model:
    """Parses ``reply`` with the column's parser, as the facade does; ``None`` never parses."""

    def __init__(self, reply: str | None) -> None:
        self._reply = reply

    async def agenerate(self, *, parser: Any, **_: Any) -> Any:
        if self._reply is None:
            raise ModelGenerationValidationFailureError("unparsed")
        return parser(self._reply), []


def _marker(monkeypatch: pytest.MonkeyPatch, reply: str | None, text: str | None = "A rewrite.") -> Any:
    monkeypatch.setattr(evaluate, "_render_privacy_reanswer_prompt", lambda row, ids=None: "prompt")
    column = evaluate._make_privacy_reanswer_column("evaluator")
    row = {COL_PRIVACY_QA: _TWO_ITEMS, COL_REWRITTEN_TEXT: text}
    return asyncio.run(column(row, None, {"evaluator": _Model(reply)}))


@pytest.mark.parametrize(
    ("answers", "marker"),
    [
        ([_answer(1), _answer(2)], False),
        ([_answer(1)], True),  # item 2 omitted
        ([_answer(1), _answer(2, None)], True),  # an explicit null answer counts as omitted
        ([_answer(1), _answer(2), _answer(3, None)], False),  # a null for an id not asked is dropped
        ([_answer(1), _answer(2), _answer(2, None)], True),  # a null in a later copy leaves the id unanswered
        ([_answer(1), _answer(2, None), _answer(2)], True),  # and in the first copy
    ],
    ids=[
        "complete",
        "omitted",
        "null-answer",
        "null-for-an-id-not-asked",
        "null-in-a-later-copy",
        "null-in-the-first-copy",
    ],
)
def test_privacy_column_marks_a_response_that_leaves_a_question_unanswered(
    monkeypatch: pytest.MonkeyPatch, answers: list[dict[str, Any]], marker: bool
) -> None:
    row = _marker(monkeypatch, json.dumps({"answers": answers}))
    assert row[COL_PRIVACY_ITEMS_OMITTED] is marker
    assert [a["answer"] for a in row[COL_PRIVACY_QA_REANSWER]["answers"]] == ["no", "yes" if marker else "no"]


@pytest.mark.parametrize(("reply", "text"), [(None, "A rewrite."), ("unused", None)], ids=["unavailable", "no-text"])
def test_privacy_column_marks_nothing_when_no_response_was_used(
    monkeypatch: pytest.MonkeyPatch, reply: str | None, text: str | None
) -> None:
    row = _marker(monkeypatch, reply, text)
    assert row[COL_PRIVACY_QA_REANSWER] is None
    assert row[COL_PRIVACY_ITEMS_OMITTED] is None


def _privacy_column(selection: RewriteModelSelection) -> Any:
    """The privacy column's generator, as ``EvaluateWorkflow`` declares it."""
    columns = EvaluateWorkflow(adapter=Mock()).columns(selected_models=selection, evaluation=EvaluationCriteria())
    (column,) = [c for c in columns if isinstance(c, CustomColumnConfig) and c.name == COL_PRIVACY_QA_REANSWER]
    return column.generator_function


class _Responses(_Model):
    """Responds to each request with the next of ``responses``, parsed by the column's parser; records the ids each
    request asked."""

    def __init__(self, *responses: list[dict[str, Any]]) -> None:
        super().__init__(None)
        self._responses = list(responses)
        self.asked: list[list[int]] = []

    async def agenerate(self, *, parser: Any, **_: Any) -> Any:
        asked, _defaulted = parser(json.dumps({"answers": []}))  # the parser fills every id the request asked
        self.asked.append([item.id for item in asked.answers])
        return parser(json.dumps({"answers": self._responses.pop(0)})), []


def _ask_privacy(model: _Responses, selection: RewriteModelSelection) -> dict[str, Any]:
    row = {COL_PRIVACY_QA: _TWO_ITEMS, COL_REWRITTEN_TEXT: "A rewrite."}
    return asyncio.run(_privacy_column(selection)(row, None, {selection.evaluator: model}))


@pytest.mark.parametrize("unanswered", [[_answer(1)], [_answer(1), _answer(2, None)]], ids=["omitted", "null-answer"])
def test_privacy_column_asks_an_unanswered_question_again(
    unanswered: list[dict[str, Any]], stub_rewrite_model_selection: RewriteModelSelection
) -> None:
    model = _Responses(unanswered, [{**_answer(2), "reason": "Asked again."}])
    row = _ask_privacy(model, stub_rewrite_model_selection)
    assert row[COL_PRIVACY_ITEMS_OMITTED] is False
    assert [(a["id"], a["answer"]) for a in row[COL_PRIVACY_QA_REANSWER]["answers"]] == [(1, "no"), (2, "no")]
    assert row[COL_PRIVACY_QA_REANSWER]["answers"][1]["reason"] == "Asked again."
    assert model.asked == [[1, 2], [2]]  # the second request asks only the unanswered id


def test_privacy_column_asks_again_once(stub_rewrite_model_selection: RewriteModelSelection) -> None:
    model = _Responses([_answer(1)], [], [_answer(2)])
    row = _ask_privacy(model, stub_rewrite_model_selection)
    assert row[COL_PRIVACY_ITEMS_OMITTED] is True
    assert [a["answer"] for a in row[COL_PRIVACY_QA_REANSWER]["answers"]] == ["no", "yes"]
    assert model.asked == [[1, 2], [2]]


class _OmitThenUnreadable:
    """For rows evaluated one after another: each first privacy response omits id 2, and the response to asking
    again never parses."""

    def __init__(self) -> None:
        self.requests = 0

    async def agenerate(self, *, parser: Any, **_: Any) -> Any:
        self.requests += 1
        if self.requests % 2 == 0:
            raise ModelGenerationValidationFailureError("unparsed")
        return parser(json.dumps({"answers": [_answer(1)]})), []


def test_an_unreadable_second_privacy_request_does_not_stop_the_step(
    stub_rewrite_model_selection: RewriteModelSelection,
) -> None:
    """Each row counts once toward the step's stop: its first response is usable, so no row is refused."""
    column = _privacy_column(stub_rewrite_model_selection)
    alias = stub_rewrite_model_selection.evaluator
    stop = RunStop(window=4, rate=0.5, row_key="key")
    model = _OmitThenUnreadable()

    async def evaluate_rows() -> list[dict[str, Any]]:
        rows = [{"key": f"r{i}", COL_PRIVACY_QA: _TWO_ITEMS, COL_REWRITTEN_TEXT: f"Rewrite {i}."} for i in range(4)]
        with run_stop(stop):
            return [await column(row, None, {alias: model}) for row in rows]

    rows = asyncio.run(evaluate_rows())
    assert stop.stopped == []
    assert stop.refusals.as_dict() == {}
    assert [row[COL_PRIVACY_ITEMS_OMITTED] for row in rows] == [True] * 4  # kept, with item 2 scored as leaked
    assert model.requests == 8


def test_copies_that_differ_only_in_reason_or_evidence_give_one_repair_prompt_in_every_order() -> None:
    """Copies that agree on answer and confidence keep the first in canonical (reason, evidence) order, so the
    repair prompt is the same for every order of the reply."""
    copies = [
        {"id": 1, "answer": "yes", "confidence": 0.9, "reason": reason, "evidence": evidence}
        for reason, evidence in [("R2.", ["b"]), ("R1.", ["a"]), ("R1.", []), ("R2.", [])]
    ]
    parser = evaluate._make_privacy_answer_parser(PydanticResponseRecipe(data_type=PrivacyAnswersSchema), [1, 2])
    qa = PrivacyQAPairsSchema.model_validate(_TWO_ITEMS)
    prompts = set()
    for order in itertools.permutations(copies):
        value, defaulted = parser(json.dumps({"answers": [*order, _answer(2)]}))
        assert not defaulted
        prompts.add(_leaked_items_text(value.answers, qa))
    assert prompts == {'- [HIGH] x: "v" -- Q? (confidence_leakage_occurred: 0.90; reason: R1.)'}


@pytest.mark.parametrize(
    "reason",
    [
        evaluate.NULL_PRIVACY_ANSWER_REASON,
        evaluate._OMITTED_PRIVACY_ANSWER_REASON,
        evaluate._CONFLICTING_PRIVACY_ANSWER_REASON,
    ],
)
def test_a_reason_cannot_authorize_overwriting_an_answer_to_another_question(reason: str) -> None:
    model = _Responses(
        [{**_answer(1, "yes"), "reason": reason}, _answer(2, "yes"), _answer(2)],
        [_answer(1), _answer(2)],
    )
    history: list[evaluate.PrivacyAttempt] = []
    row = {COL_PRIVACY_QA: _TWO_ITEMS, COL_REWRITTEN_TEXT: "Candidate"}
    response = asyncio.run(evaluate._ask_privacy(model, row, [1, 2], history=history))
    assert response.value and [item.answer for item in response.value.answers] == ["yes", "no"]
    assert model.asked == [[1, 2], [2]]
    assert [(a.question, a.request, a.status, a.scoring_ordinal) for a in history] == [
        (1, 0, "valid", 0),
        (2, 0, "conflicting", None),
        (2, 1, "valid", 1),
    ]
    assert history[1].entries == ((1, "yes", 0.9), (2, "no", 0.9))


# ---------------------------------------------------------------------------
# Conflicting quality scores
# ---------------------------------------------------------------------------


def _compared(*items: tuple[int, float, str]) -> tuple[list[tuple[int, float, str]], bool]:
    parser = evaluate._make_qa_compare_parser(PydanticResponseRecipe(data_type=evaluate.QACompareResultsSchema), [1, 2])
    reply = {"per_item": [{"id": i, "score": score, "reason": reason} for i, score, reason in items]}
    parsed, defaulted = parser(json.dumps(reply))
    return [(item.id, item.score, item.reason) for item in parsed.per_item], defaulted


@pytest.mark.parametrize("scores", [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0, 0.5)])
def test_conflicting_scores_for_one_id_default_conservatively_in_any_order(scores: tuple[float, ...]) -> None:
    items, defaulted = _compared(*[(1, score, "copy") for score in scores], (2, 1.0, "kept"))
    assert items == [(1, 0.0, evaluate._CONFLICTING_COMPARISON_REASON), (2, 1.0, "kept")]
    assert defaulted


def test_repeated_scores_that_agree_are_one_answer_whatever_their_reasons() -> None:
    items, defaulted = _compared((1, 1.0, "first"), (1, 1.0, "second"), (2, 0.5, "kept"))
    assert items == [(1, 1.0, "first"), (2, 0.5, "kept")]
    assert not defaulted


def test_a_conflict_on_an_id_that_was_not_asked_changes_nothing() -> None:
    items, defaulted = _compared((1, 1.0, "a"), (2, 1.0, "b"), (9, 1.0, "x"), (9, 0.0, "y"))
    assert items == [(1, 1.0, "a"), (2, 1.0, "b")]
    assert not defaulted


def test_an_omitted_score_keeps_its_own_reason() -> None:
    items, defaulted = _compared((1, 1.0, "a"))
    assert items == [(1, 1.0, "a"), (2, 0.0, evaluate._OMITTED_COMPARISON_REASON)]
    assert defaulted
