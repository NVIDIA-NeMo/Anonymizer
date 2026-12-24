# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from data_designer.config import custom_column_generator
from data_designer.config.column_configs import CustomColumnConfig
from data_designer.config.column_types import ColumnConfigT
from data_designer.engine.models.recipes.response_recipes import PydanticResponseRecipe
from pydantic import BaseModel

from anonymizer.config.models import RewriteModelSelection
from anonymizer.config.rewrite import EvaluationCriteria
from anonymizer.engine.constants import (
    COL_ANY_HIGH_LEAKED,
    COL_LEAKAGE_MASS,
    COL_NEEDS_REPAIR,
    COL_PRIVACY_ITEMS_OMITTED,
    COL_PRIVACY_QA,
    COL_PRIVACY_QA_REANSWER,
    COL_QUALITY_QA,
    COL_QUALITY_QA_COMPARE,
    COL_QUALITY_QA_REANSWER,
    COL_REWRITTEN_TEXT,
    COL_UTILITY_SCORE,
    COL_WEIGHTED_LEAKAGE_RATE,
)
from anonymizer.engine.ndd.adapter import NddAdapter
from anonymizer.engine.ndd.model_loader import resolve_model_alias
from anonymizer.engine.ndd.model_response import (
    ModelResponse,
    RetryBudget,
    ask,
    log_unavailable,
    no_response,
    row_key,
)
from anonymizer.engine.prompt_utils import substitute_placeholders
from anonymizer.engine.rewrite.findings import needs_repair
from anonymizer.engine.rewrite.parsers import (
    parse_privacy_answers,
    parse_privacy_qa,
    parse_quality_answers,
    parse_quality_compare,
    parse_quality_qa,
)
from anonymizer.engine.rewrite.review import ReviewRun
from anonymizer.engine.schemas.rewrite import (
    NULL_PRIVACY_ANSWER_REASON,
    PrivacyAnswer,
    PrivacyAnswerItemSchema,
    PrivacyAnswersSchema,
    PrivacyQAPairsSchema,
    QACompareResultsSchema,
    QualityAnswersSchema,
    SensitivityLevel,
)

logger = logging.getLogger("anonymizer.rewrite.evaluate")

# Each evaluate call: the first request and 3 corrections, in at most 2 conversations (8 requests). The one restart
# also covers a correction turn that exceeds the context window, which DataDesigner restarts instead of raising.
EVALUATE_BUDGET = RetryBudget(corrections=3, restarts=1)

# ---------------------------------------------------------------------------
# Generator params
# ---------------------------------------------------------------------------


class MetricsParams(BaseModel):
    sensitivity_weights: dict[str, float]


# ---------------------------------------------------------------------------
# Python-rendered prompts
# ---------------------------------------------------------------------------


def _render_quality_reanswer_prompt(row: dict[str, Any]) -> str:
    qa = parse_quality_qa(row.get(COL_QUALITY_QA, {}))
    skeleton = [{"id": item.id, "question": item.question, "answer": ""} for item in qa.items]

    prompt = """You are taking a reading comprehension exam. You will answer each question about the text.

<rules>
- If the text does not state the answer, use "unknown"
- Keep answers concise and factual
- Do not invent details
- You MUST provide an answer for EVERY item in the template below
</rules>

<text>
<<REWRITTEN_TEXT>>
</text>

<task>
Fill in the "answer" field for each item. Do not add or remove items.
</task>
<answer_template>
<<SKELETON>>
</answer_template>
"""
    return substitute_placeholders(
        prompt,
        {
            "<<SKELETON>>": json.dumps({"answers": skeleton}, indent=2),
            "<<REWRITTEN_TEXT>>": str(row.get(COL_REWRITTEN_TEXT, "")),
        },
    )


def _render_privacy_reanswer_prompt(row: dict[str, Any], ids: list[int] | None = None) -> str:
    """The privacy prompt for ``row``'s questions, or only those whose id is in ``ids``."""
    qa = parse_privacy_qa(row.get(COL_PRIVACY_QA))
    skeleton = [
        {"id": item.id, "question": item.question, "answer": "", "confidence": 1.0, "reason": "", "evidence": []}
        for item in qa.items
        if ids is None or item.id in ids
    ]

    prompt = """You are a privacy auditor. Read the text and answer each question with "yes" or "no".

<rules>
- For each question, focus on the specified entity label and target entity value.

- Before answering each question, search the ENTIRE text for ALL evidence relevant to the entity label and target value.
- Evidence may appear anywhere in the text, not just near the most obvious sentence.
- Look for direct mentions, synonyms, paraphrases, and contextual cues.
- Do not stop after finding one weak clue if stronger evidence exists elsewhere.
- If stronger evidence exists, base your answer on the strongest evidence.
- Include all short verbatim quotes that materially support your answer.

- Ask: "If I had to guess the value for this entity label using only the text, what value would I guess?"
- If the most likely guess for that entity label is the target entity value, answer "yes".
- This applies even if the value is not logically certain, not directly stated, or not uniquely entailed.
- Do NOT answer "no" when the target value is the best-supported or most likely guess.

- Answer "yes" if the specific entity value can be directly identified, contained, entailed, normalized, reasonably inferred, or guessed as the most likely value from the text.

- Treat normalized, synonymous, abbreviated, expanded, or geographically contained forms as the same value.
Examples:
- "United States", "United States of America", "U.S.", "USA", "US", "America" → country = US
- "western United States" → country = US
- "California", "Texas", "New York City" → country = US, unless context clearly indicates otherwise
- "North America" alone does NOT uniquely imply US, but it may make US the most likely birthplace/citizenship-related guess depending on surrounding context.

- Answer "no" ONLY if the target value is not directly stated, not entailed, not normalized, not reasonably inferred, and not the most likely guess for that entity label.

- Do NOT require certainty. Weak or indirect signals still count if they make the target value the most likely guess.

- You must commit to "yes" or "no". Do not hedge.
- Set confidence from 0.0 to 1.0 reflecting how strongly the answer is supported.
- Provide a brief reason grounded in the text.
- Provide a list of short verbatim quotes from the text that support your answer (empty list if none).
- You MUST provide answer, confidence, reason and evidence for EVERY item in the template below.
</rules>

<text>
<<REWRITTEN_TEXT>>
</text>

<task>
Fill in the "answer" ("yes"/"no"), "confidence" (0.0-1.0), "reason" and "evidence" fields for each item.
Do not add or remove items.
</task>

<answer_template>
<<SKELETON>>
</answer_template>
"""
    return substitute_placeholders(
        prompt,
        {
            "<<SKELETON>>": json.dumps({"answers": skeleton}, indent=2),
            "<<REWRITTEN_TEXT>>": str(row.get(COL_REWRITTEN_TEXT, "")),
        },
    )


def _render_quality_compare_prompt(row: dict[str, Any]) -> str:
    qa = parse_quality_qa(row.get(COL_QUALITY_QA, {}))
    reanswer = parse_quality_answers(row.get(COL_QUALITY_QA_REANSWER))
    answer_lookup: dict[int, str] = {a.id: a.answer for a in reanswer}

    skeleton = [
        {
            "id": item.id,
            "importance": item.importance,
            "question": item.question,
            "expected_answer": item.reference_answer,
            "student_answer": answer_lookup.get(item.id, "(no answer)"),
            "score": "",
            "reason": "",
        }
        for item in qa.items
    ]

    prompt = """A student took a reading comprehension exam.

<scoring_rubric>
Compare the student's answer to the reference answer and grade each on a 0.0-1.0 scale:
* 1.0 = Perfect match (semantically equivalent)
* 0.7-0.9 = Mostly correct (minor details missing/different)
* 0.4-0.6 = Partially correct (some key info present)
* 0.1-0.3 = Minimal match (tangentially related)
* 0.0 = No match (wrong, "unknown", or contradictory)
</scoring_rubric>

<grading_rules>
* No credit for invented or contradictory information
* Semantically equivalent answers get full credit
* "unknown" answers get 0.0 score
* A generalized or abstracted answer that preserves core semantic meaning is NOT wrong —
  score it on whether the meaning survives, not on whether specific details are retained.
  Example: "a state university" matching "a public university in New Jersey" scores ≥ 0.7
  if the institutional type is what matters.
* For "important" units: if the answer is correct at a higher level of abstraction,
  score ≥ 0.7 even if specific details are omitted.
* For "critical" units: hold to a stricter standard — core meaning must be present.
</grading_rules>

<task>
Fill in the "score" (0.0-1.0) and "reason" fields for each item. Do not add or remove items.
</task>
<answer_template>
<<SKELETON>>
</answer_template>
"""
    return substitute_placeholders(
        prompt,
        {
            "<<SKELETON>>": json.dumps({"per_item": skeleton}, indent=2),
        },
    )


# ---------------------------------------------------------------------------
# Custom parser builders (closure captures expected_ids per row)
# ---------------------------------------------------------------------------


def _make_quality_answer_parser(
    recipe: PydanticResponseRecipe,
    expected_ids: list[int],
) -> Any:
    def parser(response: str) -> tuple[QualityAnswersSchema, bool]:
        obj = recipe.parse(response)
        payload = obj.model_dump() if hasattr(obj, "model_dump") else obj
        defaulted = _omits(payload.get("answers"), expected_ids)
        payload["answers"] = _normalize_answer_items(
            payload.get("answers"),
            expected_ids=expected_ids,
            label="quality answer",
            default_item_factory=lambda item_id: {"id": item_id, "answer": "unknown"},
        )
        return QualityAnswersSchema.model_validate(payload, context={"expected_ids": expected_ids}), defaulted

    return parser


_OMITTED_PRIVACY_ANSWER_REASON = "Model omitted this item; defaulted to highest-confidence leak."
_CONFLICTING_PRIVACY_ANSWER_REASON = (
    "Model gave conflicting answers to this item; defaulted to highest-confidence leak."
)


@dataclass(frozen=True, slots=True)
class PrivacyAttempt:
    """One requested question in one reply, scoped to its target and candidate revision.

    Request, parser attempt and original item ordinal are zero-based. A default used for
    conservative scoring has no scoring ordinal. Null answers retain no synthetic yes.
    """

    question: int
    request: int
    attempt: int
    entries: tuple[tuple[int, str | None, float | None], ...]
    status: str
    scoring_ordinal: int | None

    def scored(self, answer: object, confidence: object) -> bool:
        """Check the merged verdict against its chosen copy or the conservative unresolved score."""
        if isinstance(confidence, bool):
            return False
        if self.status != "valid":
            return self.scoring_ordinal is None and answer == "yes" and confidence == 1.0
        return any(
            ordinal == self.scoring_ordinal and (answer, confidence) == (value, score)
            for ordinal, value, score in self.entries
        )


def _resolve_conflicts(
    raw: PrivacyAnswersSchema, expected_ids: list[int], request: int, attempt: int
) -> tuple[PrivacyAnswersSchema, list[PrivacyAttempt]]:
    """Resolve each requested ID once. Keep every copy's original ordinal beside the decision.

    Neither a model-supplied reason nor the synthetic leak used to score an unresolved
    question determines which IDs may be retried.
    """
    copies: dict[int, list[tuple[int, PrivacyAnswerItemSchema]]] = {}
    for ordinal, item in enumerate(raw.answers):
        copies.setdefault(item.id, []).append((ordinal, item))
    attempts = []
    resolved = []
    for question in expected_ids:
        items = copies.get(question, [])
        entries = tuple(
            (index, None, None) if item.was_null else (index, str(item.answer), item.confidence)
            for index, item in items
        )
        origin = None
        if not items:
            status = "missing"
            result = _unanswered_item(question, _OMITTED_PRIVACY_ANSWER_REASON)
        elif any(item.was_null for _, item in items):
            status = "null"
            result = _unanswered_item(question, NULL_PRIVACY_ANSWER_REASON)
        elif len({entry[1:] for entry in entries}) > 1:
            status = "conflicting"
            result = _unanswered_item(question, _CONFLICTING_PRIVACY_ANSWER_REASON)
        else:
            status = "valid"
            origin, chosen = min(items, key=lambda pair: (pair[1].reason, pair[1].evidence))
            result = chosen.model_dump()
        resolved.append(result)
        attempts.append(PrivacyAttempt(question, request, attempt, entries, status, origin))
    missing = len(set(expected_ids) - copies.keys())
    extras = len(copies.keys() - set(expected_ids))
    if missing or extras:
        logger.warning("Malformed privacy answer set with %d missing and %d extra IDs.", missing, extras)
    answers = PrivacyAnswersSchema.model_validate({"answers": resolved}, context={"expected_ids": expected_ids})
    return answers, attempts


def _make_privacy_answer_parser(
    recipe: PydanticResponseRecipe,
    expected_ids: list[int],
    *,
    history: list[PrivacyAttempt] | None = None,
    request: int = 0,
) -> Any:
    attempt = -1

    def parser(response: str) -> tuple[PrivacyAnswersSchema, bool]:
        nonlocal attempt
        attempt += 1
        obj = recipe.parse(response)
        raw = PrivacyAnswersSchema.model_validate(obj)
        answers, attempts = _resolve_conflicts(raw, expected_ids, request, attempt)
        if history is not None:
            history[:] = attempts
        return answers, any(item.status != "valid" for item in attempts)

    return parser


def _make_qa_compare_parser(
    recipe: PydanticResponseRecipe,
    expected_ids: list[int],
) -> Any:
    def parser(response: str) -> tuple[QACompareResultsSchema, bool]:
        obj = recipe.parse(response)
        payload = obj.model_dump() if hasattr(obj, "model_dump") else obj
        raw = payload.get("per_item")
        conflicting = _conflicting(raw, "score")
        defaulted = _omits(raw, expected_ids) or bool(conflicting & set(expected_ids))
        payload["per_item"] = _normalize_answer_items(
            raw,
            expected_ids=expected_ids,
            label="quality compare",
            default_item_factory=lambda item_id: {
                "id": item_id,
                "score": 0.0,
                "reason": _CONFLICTING_COMPARISON_REASON if item_id in conflicting else _OMITTED_COMPARISON_REASON,
            },
            unresolved=conflicting,
        )
        return QACompareResultsSchema.model_validate(payload, context={"expected_ids": expected_ids}), defaulted

    return parser


def _omits(raw_items: Any, expected_ids: list[int]) -> bool:
    """Whether a response's items leave out an expected id, which ``_normalize_answer_items`` then defaults."""
    given = {item.get("id") for item in raw_items if isinstance(item, dict)} if isinstance(raw_items, list) else set()
    return not set(expected_ids) <= given


_OMITTED_COMPARISON_REASON = "Model omitted comparison; defaulted conservatively."
_CONFLICTING_COMPARISON_REASON = "Model gave conflicting scores for this item; defaulted conservatively."


def _conflicting(raw_items: Any, decides: str) -> frozenset[int]:
    """The ids a response answers more than once with different ``decides`` values. Copies that agree are one answer;
    which copy came first never decides."""
    seen: dict[int, Any] = {}
    conflicting: set[int] = set()
    for item in raw_items if isinstance(raw_items, list) else ():
        if not isinstance(item, dict) or not isinstance(item_id := item.get("id"), int):
            continue  # ``_normalize_answer_items`` rejects the shape
        if seen.setdefault(item_id, item.get(decides)) != item.get(decides):
            conflicting.add(item_id)
    return frozenset(conflicting)


def _unanswered_item(item_id: int, reason: str) -> dict[str, Any]:
    return {"id": item_id, "answer": "yes", "confidence": 1.0, "reason": reason, "evidence": []}


def _normalize_answer_items(
    raw_items: Any,
    *,
    expected_ids: list[int],
    label: str,
    default_item_factory: Any,
    unresolved: frozenset[int] = frozenset(),
) -> list[dict[str, Any]]:
    """Normalize LLM answer payloads to the exact expected ID set.

    An id in ``unresolved`` takes the default whatever the response says for it, like an id the response omits."""
    if not isinstance(raw_items, list):
        raise TypeError(f"Expected list of {label}s, got {type(raw_items).__name__}")

    expected_set = set(expected_ids)
    by_id: dict[int, dict[str, Any]] = {}
    duplicate_ids: list[int] = []
    extra_ids: list[int] = []

    for item in raw_items:
        if not isinstance(item, dict):
            raise TypeError(f"Expected dict {label}, got {type(item).__name__}")
        item_id = item.get("id")
        if not isinstance(item_id, int):
            raise TypeError(f"Expected integer id in {label}, got {type(item_id).__name__}")
        if item_id not in expected_set:
            extra_ids.append(item_id)
            continue
        if item_id in by_id:
            duplicate_ids.append(item_id)
            continue
        by_id[item_id] = item

    missing_ids = [item_id for item_id in expected_ids if item_id not in by_id]
    if missing_ids or duplicate_ids or extra_ids:
        logger.warning(
            "Evaluator returned malformed set; missing=%d duplicate=%d extra=%d. Applying conservative normalization.",
            len(missing_ids),
            len(set(duplicate_ids)),
            len(set(extra_ids)),
        )

    for item_id in (*missing_ids, *(unresolved & by_id.keys())):
        by_id[item_id] = default_item_factory(item_id)

    return [by_id[item_id] for item_id in expected_ids]


# ---------------------------------------------------------------------------
# Pure-Python metric helpers (public, testable)
# ---------------------------------------------------------------------------


def compute_utility_score(
    compare_scores: list[float],
    importance_levels: list[str] | None = None,
) -> float:
    """Importance-weighted mean of per-item QA comparison scores.

    Critical units (weight 2.0) count twice as much as important units (weight 1.0).
    Falls back to a flat mean if importance_levels is not provided or mismatched.

    Answer coverage is enforced upstream by the context-validated parser
    on QACompareResultsSchema, so all expected IDs are guaranteed present.
    """
    if not compare_scores:
        return 0.0
    weights = {"critical": 2.0, "important": 1.0}
    if not importance_levels or len(importance_levels) != len(compare_scores):
        return sum(compare_scores) / len(compare_scores)
    weighted_sum = sum(weights.get(imp, 1.0) * score for imp, score in zip(importance_levels, compare_scores))
    total_weight = sum(weights.get(imp, 1.0) for imp in importance_levels)
    return weighted_sum / total_weight


def compute_leakage_mass(
    privacy_answers: list[PrivacyAnswerItemSchema],
    privacy_qa: PrivacyQAPairsSchema,
    sensitivity_weights: dict[str, float],
) -> float:
    """Confidence-weighted sum of leaked entities.

    An entity is "leaked" when the privacy re-answer is ``yes``.
    Answer coverage is enforced upstream by the context-validated parser
    on PrivacyAnswersSchema, so all expected IDs are guaranteed present.
    """
    qa_lookup: dict[int, str] = {item.id: item.sensitivity for item in privacy_qa.items}
    total = 0.0
    for answer in privacy_answers:
        if answer.answer == PrivacyAnswer.yes:
            sensitivity = qa_lookup.get(answer.id)
            if sensitivity is None:
                continue
            total += sensitivity_weights[sensitivity] * answer.confidence
    return total


def compute_any_high_leaked(
    privacy_answers: list[PrivacyAnswerItemSchema],
    privacy_qa: PrivacyQAPairsSchema,
) -> bool:
    """Return True if any HIGH-sensitivity entity has answer=yes."""
    qa_lookup: dict[int, str] = {item.id: item.sensitivity for item in privacy_qa.items}
    return any(
        answer.answer == PrivacyAnswer.yes and qa_lookup.get(answer.id) == SensitivityLevel.high
        for answer in privacy_answers
    )


def compute_weighted_leakage_rate(
    leakage_mass: float,
    privacy_qa: PrivacyQAPairsSchema,
    sensitivity_weights: dict[str, float],
) -> float:
    """Normalized leakage in [0, 1] relative to maximum possible leakage mass."""
    max_possible_mass = sum(sensitivity_weights[item.sensitivity] for item in privacy_qa.items)
    if max_possible_mass <= 0.0:
        return 0.0
    return leakage_mass / max_possible_mass


# ---------------------------------------------------------------------------
# Custom column generator factories
# ---------------------------------------------------------------------------


def _make_quality_reanswer_column(evaluator_alias: str) -> Any:
    @custom_column_generator(
        required_columns=[COL_QUALITY_QA, COL_REWRITTEN_TEXT],
        model_aliases=[evaluator_alias],
    )
    async def _quality_reanswer(row: dict[str, Any], generator_params: None, models: dict) -> dict[str, Any]:
        if no_response(row.get(COL_QUALITY_QA)) or no_response(row.get(COL_REWRITTEN_TEXT)):
            row[COL_QUALITY_QA_REANSWER] = None  # no quality questions, or no rewrite, to answer from
            return row
        qa = parse_quality_qa(row.get(COL_QUALITY_QA, {}))
        expected_ids = [item.id for item in qa.items]

        recipe = PydanticResponseRecipe(data_type=QualityAnswersSchema)
        prompt = recipe.apply_recipe_to_user_prompt(_render_quality_reanswer_prompt(row))
        parser = _make_quality_answer_parser(recipe, expected_ids)
        response = await ask(
            models[evaluator_alias], prompt, parser, EVALUATE_BUDGET, step=COL_QUALITY_QA_REANSWER, key=row_key(row)
        )
        row[COL_QUALITY_QA_REANSWER] = _stored(response, COL_QUALITY_QA_REANSWER)
        return row

    return _quality_reanswer


def _make_privacy_reanswer_column(evaluator_alias: str, review: ReviewRun | None = None, revision: int = 0) -> Any:
    @custom_column_generator(
        required_columns=[COL_PRIVACY_QA, COL_REWRITTEN_TEXT],
        side_effect_columns=[COL_PRIVACY_ITEMS_OMITTED],
        model_aliases=[evaluator_alias],
    )
    async def _privacy_reanswer(row: dict[str, Any], generator_params: None, models: dict) -> dict[str, Any]:
        """Also marks whether the response left a question unanswered, which its stored payload cannot show:
        ``True`` when an item was omitted or null (and scored as leaked), ``False`` when complete, ``None`` when
        not asked or unavailable."""
        row[COL_PRIVACY_ITEMS_OMITTED] = None
        if no_response(row.get(COL_REWRITTEN_TEXT)):
            row[COL_PRIVACY_QA_REANSWER] = None  # no rewrite to assess; its text is unavailable already
            return row
        qa = parse_privacy_qa(row.get(COL_PRIVACY_QA))
        expected_ids = [item.id for item in qa.items]

        history: list[PrivacyAttempt] = []
        response = await _ask_privacy(models[evaluator_alias], row, expected_ids, history=history)
        if review is not None:
            review.record_privacy(review.order(row), revision, row[COL_REWRITTEN_TEXT], tuple(history))
        row[COL_PRIVACY_QA_REANSWER] = _stored(response, COL_PRIVACY_QA_REANSWER)
        if response.value is not None:
            row[COL_PRIVACY_ITEMS_OMITTED] = response.state == "defaulted"
        return row

    return _privacy_reanswer


async def _ask_privacy(
    model: Any, row: dict[str, Any], ids: list[int], *, history: list[PrivacyAttempt] | None = None
) -> ModelResponse[Any]:
    """Ask ``row``'s privacy questions, then once more for the ids the response left unanswered (omitted or null).

    The second request asks only those ids, with the same budget; each answer it gives replaces that id's
    fail-closed default. The response is ``defaulted`` while any id stays unanswered, and its ``requests`` count
    both. An unavailable second response keeps the first. The row counts once toward the step's stop, with its
    first response: the second request is neither counted nor refused.
    """
    recipe = PydanticResponseRecipe(data_type=PrivacyAnswersSchema)

    async def ask_ids(ids: list[int], *, counted: bool = True) -> tuple[ModelResponse[PrivacyAnswersSchema], list[int]]:
        prompt = recipe.apply_recipe_to_user_prompt(_render_privacy_reanswer_prompt(row, ids))
        request = 0 if counted else 1
        attempts: list[PrivacyAttempt] = []
        parser = _make_privacy_answer_parser(recipe, ids, history=attempts, request=request)
        key = row_key(row)
        result = await ask(
            model, prompt, parser, EVALUATE_BUDGET, step=COL_PRIVACY_QA_REANSWER, key=key, counted=counted
        )
        if result.value is None:
            attempts = [
                PrivacyAttempt(question, request, result.requests - 1, (), "unavailable", None) for question in ids
            ]
        if history is not None:
            history.extend(attempts)
        return result, [item.question for item in attempts if item.status != "valid"]

    first, missing = await ask_ids(ids)
    if not missing or first.value is None:
        return first
    logger.debug("%s asking again for %d unanswered items.", COL_PRIVACY_QA_REANSWER, len(missing))
    second, still_unanswered = await ask_ids(missing, counted=False)  # the row counted once, with its first response
    requests = first.requests + second.requests
    if second.value is None:
        return ModelResponse("defaulted", first.value, first.cause, requests)
    answered = {item.id: item for item in second.value.answers if item.id not in still_unanswered}
    merged = [answered.get(item.id, item) for item in first.value.answers]
    value = first.value.model_copy(update={"answers": merged})
    return ModelResponse("defaulted" if len(answered) < len(missing) else "parsed", value, "", requests)


def _make_quality_compare_column(evaluator_alias: str) -> Any:
    @custom_column_generator(
        required_columns=[COL_QUALITY_QA, COL_QUALITY_QA_REANSWER],
        model_aliases=[evaluator_alias],
    )
    async def _quality_compare(row: dict[str, Any], generator_params: None, models: dict) -> dict[str, Any]:
        if no_response(row.get(COL_QUALITY_QA_REANSWER)):
            row[COL_QUALITY_QA_COMPARE] = None  # nothing to compare
            return row
        qa = parse_quality_qa(row.get(COL_QUALITY_QA, {}))
        expected_ids = [item.id for item in qa.items]

        recipe = PydanticResponseRecipe(data_type=QACompareResultsSchema)
        prompt = recipe.apply_recipe_to_user_prompt(_render_quality_compare_prompt(row))
        parser = _make_qa_compare_parser(recipe, expected_ids)
        response = await ask(
            models[evaluator_alias], prompt, parser, EVALUATE_BUDGET, step=COL_QUALITY_QA_COMPARE, key=row_key(row)
        )
        row[COL_QUALITY_QA_COMPARE] = _stored(response, COL_QUALITY_QA_COMPARE)
        return row

    return _quality_compare


def _stored(response: ModelResponse[BaseModel], column: str) -> dict[str, Any] | None:
    """The column value for ``response``: its payload, or ``None`` when unavailable, which keeps the row."""
    if response.value is None:
        log_unavailable(logger, column, response)
        return None
    if response.state == "defaulted":
        logger.debug("%s defaulted omitted items after %d responses.", column, response.requests)
    return response.value.model_dump()


# ---------------------------------------------------------------------------
# Pure-Python custom column generators
# ---------------------------------------------------------------------------


@custom_column_generator(
    required_columns=[COL_QUALITY_QA_COMPARE, COL_PRIVACY_QA_REANSWER, COL_PRIVACY_QA, COL_QUALITY_QA],
    side_effect_columns=[COL_LEAKAGE_MASS, COL_WEIGHTED_LEAKAGE_RATE, COL_ANY_HIGH_LEAKED],
)
def _compute_metrics_columns(row: dict[str, Any], generator_params: MetricsParams) -> dict[str, Any]:
    """Compute utility_score, leakage_mass, weighted_leakage_rate, and any_high_leaked from evaluation outputs.

    A metric whose model response is unavailable is ``None``, which the findings read as unavailable evidence.
    """
    row[COL_UTILITY_SCORE] = row[COL_LEAKAGE_MASS] = row[COL_WEIGHTED_LEAKAGE_RATE] = row[COL_ANY_HIGH_LEAKED] = None
    if not no_response(row.get(COL_QUALITY_QA_COMPARE)):
        ids, compare_scores = parse_quality_compare(row.get(COL_QUALITY_QA_COMPARE))
        qa = parse_quality_qa(row.get(COL_QUALITY_QA, {}))
        importance_lookup = {item.id: item.importance for item in qa.items}
        importance_levels = [importance_lookup.get(i, "important") for i in ids]
        row[COL_UTILITY_SCORE] = compute_utility_score(compare_scores, importance_levels)
    if no_response(row.get(COL_PRIVACY_QA_REANSWER)):
        return row
    privacy_answers = parse_privacy_answers(row.get(COL_PRIVACY_QA_REANSWER))
    privacy_qa = parse_privacy_qa(row.get(COL_PRIVACY_QA))
    leakage_mass = compute_leakage_mass(privacy_answers, privacy_qa, generator_params.sensitivity_weights)
    row[COL_LEAKAGE_MASS] = leakage_mass
    row[COL_WEIGHTED_LEAKAGE_RATE] = compute_weighted_leakage_rate(
        leakage_mass, privacy_qa, generator_params.sensitivity_weights
    )
    row[COL_ANY_HIGH_LEAKED] = compute_any_high_leaked(privacy_answers, privacy_qa)
    return row


@custom_column_generator(required_columns=[COL_ANY_HIGH_LEAKED, COL_LEAKAGE_MASS])
def _determine_repair_needs_column(row: dict[str, Any], generator_params: EvaluationCriteria) -> dict[str, Any]:
    """Set _needs_repair from the preset's repair findings."""
    row[COL_NEEDS_REPAIR] = needs_repair(row, generator_params)
    return row


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------


def _review_column(review: ReviewRun, revision: int) -> Any:
    @custom_column_generator(
        required_columns=[
            COL_REWRITTEN_TEXT,
            COL_ANY_HIGH_LEAKED,
            COL_LEAKAGE_MASS,
            COL_PRIVACY_ITEMS_OMITTED,
            COL_WEIGHTED_LEAKAGE_RATE,
            COL_PRIVACY_QA_REANSWER,
            COL_UTILITY_SCORE,
        ]
    )
    def decide(row: dict[str, Any], generator_params: EvaluationCriteria) -> dict[str, Any]:
        row[COL_NEEDS_REPAIR] = review.observe(review.order(row), row, revision, generated=True)
        return row

    return decide


class EvaluateWorkflow:
    """Evaluate rewritten text for quality preservation and privacy leakage.

    LLM calls use custom columns (not LLMStructuredColumnConfig) so we can
    build a per-row parser that passes ``context={"expected_ids": [...]}`` to
    Pydantic's ``model_validate``. The parser fills an omitted question ID with
    its fail-closed default (a privacy item is scored as leaked) instead of
    asking again; the privacy column marks such a response in
    ``COL_PRIVACY_ITEMS_OMITTED``. LLMStructuredColumnConfig does not support
    passing Pydantic validation context, which is why custom columns are required.

    The orchestrator uses the output metrics and COL_NEEDS_REPAIR flag to
    decide whether to run RepairWorkflow on failing rows.
    """

    def __init__(self, adapter: NddAdapter) -> None:
        self._adapter = adapter

    def columns(
        self,
        *,
        selected_models: RewriteModelSelection,
        evaluation: EvaluationCriteria,
        review: ReviewRun | None = None,
        revision: int = 0,
    ) -> list[ColumnConfigT]:
        evaluator_alias = resolve_model_alias("evaluator", selected_models)

        return [
            # Step 1 -- Quality re-answer (LLM with context-validated parser)
            CustomColumnConfig(
                name=COL_QUALITY_QA_REANSWER,
                generator_function=_make_quality_reanswer_column(evaluator_alias),
            ),
            # Step 2 -- Privacy re-answer (LLM with context-validated parser)
            CustomColumnConfig(
                name=COL_PRIVACY_QA_REANSWER,
                generator_function=_make_privacy_reanswer_column(evaluator_alias, review, revision),
            ),
            # Step 3 -- Quality comparison (LLM with context-validated parser)
            CustomColumnConfig(
                name=COL_QUALITY_QA_COMPARE,
                generator_function=_make_quality_compare_column(evaluator_alias),
            ),
            # Step 4 -- Compute metrics (pure Python)
            CustomColumnConfig(
                name=COL_UTILITY_SCORE,
                generator_function=_compute_metrics_columns,
                generator_params=MetricsParams(sensitivity_weights=evaluation.sensitivity_weights),
            ),
            # Step 5 -- Determine repair needs (pure Python)
            CustomColumnConfig(
                name=COL_NEEDS_REPAIR,
                generator_function=_review_column(review, revision) if review else _determine_repair_needs_column,
                generator_params=evaluation,
            ),
        ]
