# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ask a decision model about each candidate span and turn the answers into keep / drop / relabel decisions.

One request per candidate, every candidate of a record in parallel. Each request asks a ``noul`` keep question
(one per label family for ``typed_all``) and a ``choice`` label question over the run's labels. The rule is
documented on :class:`anonymizer.config.decision.DecisionProfile`. With the ``typed`` question set, a candidate
whose top label is in another family gets a second, keep-only request with that family's question.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from anonymizer.config.decision import DecisionProfile
from anonymizer.engine.detection.decision.client import SystemOneClient
from anonymizer.engine.detection.decision.labels import family_of, label_criteria
from anonymizer.engine.detection.decision.questions import FAMILY_KEEP, LABEL_QUESTION, LABEL_RULES, TYPED_KEEP

Decision = Literal["keep", "drop", "reclass"]


@dataclass(frozen=True)
class SpanQuery:
    """One candidate span to judge: ``text[start:end] == value``."""

    value: str
    label: str
    start: int
    end: int


@dataclass(frozen=True)
class SpanDecision:
    """A decision for one span: ``label`` is the final label (the proposed one unless ``reclass``)."""

    decision: Decision
    label: str
    p_keep: float
    requests: int


@dataclass(frozen=True)
class LabelMenu:
    """The label options for a run and the examples shown with them."""

    labels: tuple[str, ...]
    examples: dict[str, list[str]]


def excerpt(text: str, span: SpanQuery, window: int) -> str:
    """The span marked ``[[like this]]`` with up to ``window`` characters on each side."""
    before = ("…" if span.start > window else "") + text[max(0, span.start - window) : span.start]
    after = text[span.end : span.end + window] + ("…" if span.end + window < len(text) else "")
    return f"{before}[[{text[span.start : span.end]}]]{after}"


def typed_keep_question(label: str) -> str:
    return TYPED_KEEP[family_of(label)].format(label=label) + LABEL_RULES.get(label, "")


def label_questions(proposed: str, menu: LabelMenu, max_options: int | None) -> dict[str, Any]:
    """One choice question over the menu (plus the proposed label), or several when the route caps the options.

    Split questions each carry the proposed label as a shared anchor so their answers can be merged.
    """
    labels = list(menu.labels) if proposed in menu.labels else [*menu.labels, proposed]
    criteria = label_criteria(labels, menu.examples)
    if max_options is None or len(criteria) <= max_options:
        return {"label": {"type": "choice", "instructions": LABEL_QUESTION, "criteria": criteria}}
    others = [label for label in criteria if label != proposed]
    size = max_options - 1
    return {
        f"label_{index // size}": {
            "type": "choice",
            "instructions": LABEL_QUESTION,
            "criteria": {label: criteria[label] for label in [proposed, *others[index : index + size]]},
        }
        for index in range(0, len(others), size)
    }


def label_probabilities(answers: dict[str, Any], proposed: str) -> dict[str, float]:
    """The label distribution; split answers are merged by their odds against the proposed label."""
    if "label" in answers:
        return dict(answers["label"].get("probabilities") or {})
    odds = {proposed: 1.0}
    for key, answer in answers.items():
        if key.startswith("label_"):
            probabilities = answer.get("probabilities") or {}
            anchor = max(probabilities.get(proposed, 0.0), 1e-9)
            odds.update({label: p / anchor for label, p in probabilities.items() if label != proposed})
    total = sum(odds.values())
    return {label: value / total for label, value in odds.items()}


def _top_label(answers: dict[str, Any], proposed: str) -> str:
    probabilities = label_probabilities(answers, proposed)
    return max(probabilities, key=lambda label: probabilities[label]) if probabilities else proposed


def _state(text: str, span: SpanQuery, label: str, window: int) -> dict[str, Any]:
    return {"excerpt": excerpt(text, span, window), "marked_span": span.value, "detector_label": label}


def first_questions(span: SpanQuery, menu: LabelMenu, profile: DecisionProfile) -> dict[str, Any]:
    if profile.question_set == "typed_all":
        questions: dict[str, Any] = {
            f"keep_{family}": {"type": "noul", "instructions": question} for family, question in FAMILY_KEEP.items()
        }
    else:
        questions = {"keep": {"type": "noul", "instructions": typed_keep_question(span.label)}}
    return questions | label_questions(span.label, menu, profile.max_label_options)


def recheck_label(answers: dict[str, Any], proposed: str, profile: DecisionProfile) -> str | None:
    """The new label to re-ask the keep question for, when the top label moved to another family (``typed``)."""
    if profile.question_set != "typed":
        return None
    top = _top_label(answers, proposed)
    return top if top != proposed and family_of(top) != family_of(proposed) else None


def apply_rule(
    span: SpanQuery,
    answers: dict[str, Any],
    profile: DecisionProfile,
    recheck: tuple[str, dict[str, Any]] | None = None,
) -> SpanDecision:
    """Keep / drop / relabel from the first answers and, when one was asked, the recheck answers."""
    probabilities = label_probabilities(answers, span.label)
    top = max(probabilities, key=lambda label: probabilities[label]) if probabilities else span.label
    beats = probabilities.get(top, 0.0) - probabilities.get(span.label, 0.0) > profile.relabel_margin
    final = top if top != span.label and beats else span.label
    if profile.question_set == "typed_all":
        p_keep = float(answers[f"keep_{family_of(final)}"]["noul"])
    elif recheck is not None and recheck[0] == final:
        p_keep = float(recheck[1]["keep"]["noul"])
    else:
        p_keep = float(answers["keep"]["noul"])
    requests = 2 if recheck is not None else 1
    if p_keep < profile.keep_threshold:
        return SpanDecision("drop", span.label, p_keep, requests)
    return SpanDecision("keep" if final == span.label else "reclass", final, p_keep, requests)


async def decide_spans(
    *,
    text: str,
    spans: list[SpanQuery],
    menu: LabelMenu,
    profile: DecisionProfile,
    client: SystemOneClient,
) -> list[SpanDecision]:
    """Decide every span of one record; results are in input order. A failed request raises."""
    if not spans:
        return []
    window = profile.context_chars
    async with httpx.AsyncClient() as http:

        async def one(span: SpanQuery) -> SpanDecision:
            answers = await client.decide(
                http, state=_state(text, span, span.label, window), questions=first_questions(span, menu, profile)
            )
            new_label = recheck_label(answers, span.label, profile)
            if new_label is None:
                return apply_rule(span, answers, profile)
            recheck_answers = await client.decide(
                http,
                state=_state(text, span, new_label, window),
                questions={"keep": {"type": "noul", "instructions": typed_keep_question(new_label)}},
            )
            return apply_rule(span, answers, profile, (new_label, recheck_answers))

        # Let every request finish before the HTTP client closes, then surface the first failure.
        results = await asyncio.gather(*(one(span) for span in spans), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return [result for result in results if isinstance(result, SpanDecision)]
