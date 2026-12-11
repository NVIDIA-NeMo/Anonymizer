# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from anonymizer.config.anonymizer_config import Detect
from anonymizer.config.decision import DecisionProfile, calibrated_decision_profile, resolve_decision_profile
from anonymizer.config.models import DetectionModelSelection
from anonymizer.engine.constants import (
    AUGMENTATION_DETECTION_RESULT_ID,
    COL_AUGMENTATION_DETECTION_RESULT,
    COL_REGEX_DETECTION_RESULTS,
    COL_REPEAT_DETECTION_RESULT,
    COL_SEED_DETECTION_RESULT,
    COL_TEXT,
    COL_VALIDATION_DECISIONS,
    COL_VALIDATION_INVENTORIES,
    RECORD_ID_COLUMN,
    SEED_DETECTION_RESULT_ID,
    SOURCE_KIND_AUGMENTER,
    SOURCE_KIND_REPEAT,
)
from anonymizer.engine.detection.backend import load_candidate_detection_results
from anonymizer.engine.detection.custom_columns import admit_validation_decisions
from anonymizer.engine.detection.decision.client import (
    DecisionModelError,
    SystemOneClient,
    resolve_api_key,
    system_one_url,
)
from anonymizer.engine.detection.decision.judge import (
    LabelMenu,
    SpanQuery,
    apply_rule,
    excerpt,
    label_probabilities,
    label_questions,
)
from anonymizer.engine.detection.decision.repeats import build_repeat_detection_result
from anonymizer.engine.detection.decision.validation import DecisionValidationParams, decision_validate_row_async
from anonymizer.engine.schemas import (
    AdmissionResults,
    AdmissionRoute,
    AdmissionStatus,
    DetectionResult,
    DetectionResultBatch,
    Observation,
    SourceTextRef,
    SourceView,
)

TYPED = DecisionProfile(question_set="typed", keep_threshold=0.5, relabel_margin=0.2)
REF = SourceTextRef(record_id="rec-1", field_id=COL_TEXT)


def _view(text: str) -> SourceView:
    return SourceView(source_text_ref=REF, start_position=0, end_position=len(text))


def _observation(
    text: str,
    value: str,
    label: str,
    *,
    result_id: str,
    index: int,
    source_kind: str,
    occurrence: int = 0,
    route: AdmissionRoute = AdmissionRoute.llm_validation,
) -> Observation:
    start = -1
    for _ in range(occurrence + 1):
        start = text.index(value, start + 1)
    return Observation(
        detection_result_id=result_id,
        observation_id=f"o{index}",
        source_text_ref=REF,
        value=value,
        label=label,
        start_position=start,
        end_position=start + len(value),
        source_kind=source_kind,
        source_instance="test",
        admission_route=route,
    )


def _result(text: str, result_id: str, source_kind: str, observations: list[Observation]) -> DetectionResult:
    return DetectionResult(
        detection_result_id=result_id,
        source_view=_view(text),
        source_kind=source_kind,
        source_instance="test",
        observations=tuple(observations),
    )


def _answers(p_keep: float, labels: dict[str, float]) -> dict[str, Any]:
    return {"keep": {"type": "noul", "noul": p_keep}, "label": {"type": "choice", "probabilities": labels}}


# --- decision rule -------------------------------------------------------------------------------------------------


def test_keep_when_p_keep_reaches_threshold() -> None:
    span = SpanQuery("Alice", "first_name", 0, 5)
    decision = apply_rule(span, _answers(0.5, {"first_name": 0.9, "last_name": 0.1}), TYPED)
    assert (decision.decision, decision.label) == ("keep", "first_name")


def test_drop_when_p_keep_below_threshold() -> None:
    span = SpanQuery("Doctor", "first_name", 0, 6)
    decision = apply_rule(span, _answers(0.49, {"first_name": 0.9}), TYPED)
    assert decision.decision == "drop"


def test_relabel_only_when_top_label_beats_proposed_by_margin() -> None:
    span = SpanQuery("Smith", "first_name", 0, 5)
    near = apply_rule(span, _answers(0.9, {"first_name": 0.45, "last_name": 0.55}), TYPED)
    far = apply_rule(span, _answers(0.9, {"first_name": 0.2, "last_name": 0.8}), TYPED)
    assert (near.decision, near.label) == ("keep", "first_name")
    assert (far.decision, far.label) == ("reclass", "last_name")


def test_recheck_answer_decides_keep_after_family_change() -> None:
    span = SpanQuery("Paris", "first_name", 0, 5)
    first = _answers(0.2, {"first_name": 0.1, "city": 0.9})
    recheck = ("city", {"keep": {"type": "noul", "noul": 0.95}})
    decision = apply_rule(span, first, TYPED, recheck)
    assert (decision.decision, decision.label, decision.requests) == ("reclass", "city", 2)


def test_typed_all_uses_final_label_family_question() -> None:
    profile = DecisionProfile(question_set="typed_all")
    span = SpanQuery("Paris", "first_name", 0, 5)
    answers = {
        "keep_name": {"noul": 0.1},
        "keep_location": {"noul": 0.8},
        "keep_value": {"noul": 0.0},
        "keep_attribute": {"noul": 0.0},
        "label": {"probabilities": {"first_name": 0.1, "city": 0.9}},
    }
    decision = apply_rule(span, answers, profile)
    assert (decision.decision, decision.label) == ("reclass", "city")


def test_excerpt_marks_span_and_elides_long_context() -> None:
    text = "x" * 20 + "Alice" + "y" * 20
    assert excerpt(text, SpanQuery("Alice", "first_name", 20, 25), 5) == "…xxxxx[[Alice]]yyyyy…"


def test_split_label_questions_merge_back_to_one_distribution() -> None:
    menu = LabelMenu(labels=("first_name", "last_name", "city", "country"), examples={})
    questions = label_questions("first_name", menu, max_options=3)
    assert len(questions) == 2
    assert all("first_name" in question["criteria"] for question in questions.values())
    answers = {
        "label_0": {"probabilities": {"first_name": 0.5, "last_name": 0.25, "city": 0.25}},
        "label_1": {"probabilities": {"first_name": 0.5, "country": 0.5}},
    }
    merged = label_probabilities(answers, "first_name")
    assert merged["country"] == pytest.approx(2 * merged["last_name"])
    assert sum(merged.values()) == pytest.approx(1.0)


# --- repeat candidates ---------------------------------------------------------------------------------------------


def test_repeats_are_exact_spelling_whole_word_and_routed_to_validation() -> None:
    text = "Mr May called. Mr May may call again. Mayday. MAY"
    seed = _result(
        text,
        SEED_DETECTION_RESULT_ID,
        "initial_detector",
        [
            _observation(
                text, "May", "last_name", result_id=SEED_DETECTION_RESULT_ID, index=1, source_kind="initial_detector"
            )
        ],
    )
    repeats = build_repeat_detection_result(
        canonical_text=text, batch=DetectionResultBatch(results=(seed,)), source_view=_view(text)
    )
    assert [(o.start_position, o.value, o.label) for o in repeats.observations] == [(18, "May", "last_name")]
    assert all(o.admission_route is AdmissionRoute.llm_validation for o in repeats.observations)
    assert repeats.source_kind == SOURCE_KIND_REPEAT


def test_repeats_skip_occurrences_inside_existing_candidates() -> None:
    text = "John Smith met Smith."
    seed = _result(
        text,
        SEED_DETECTION_RESULT_ID,
        "initial_detector",
        [
            _observation(text, "John Smith", "full_name", result_id="r1", index=1, source_kind="initial_detector"),
            _observation(
                text, "Smith", "last_name", result_id="r1", index=2, source_kind="initial_detector", occurrence=1
            ),
        ],
    )
    repeats = build_repeat_detection_result(
        canonical_text=text, batch=DetectionResultBatch(results=(seed,)), source_view=_view(text)
    )
    assert repeats.observations == ()


def test_repeats_match_unspaced_script_values_as_substrings() -> None:
    text = "王小明来了。王小明走了。"
    seed = _result(
        text,
        SEED_DETECTION_RESULT_ID,
        "initial_detector",
        [_observation(text, "王小明", "full_name", result_id="r1", index=1, source_kind="initial_detector")],
    )
    repeats = build_repeat_detection_result(
        canonical_text=text, batch=DetectionResultBatch(results=(seed,)), source_view=_view(text)
    )
    assert [o.start_position for o in repeats.observations] == [6]


# --- validation column feeding admission ---------------------------------------------------------------------------


class _FakeClient:
    """Answers by marked span: keeps names and drops the verb "may"."""

    def __init__(self, keep: dict[str, float], labels: dict[str, dict[str, float]] | None = None) -> None:
        self.keep = keep
        self.labels = labels or {}
        self.calls: list[dict[str, Any]] = []

    async def decide(self, http: httpx.AsyncClient, *, state: dict[str, Any], questions: dict[str, Any]) -> dict:
        self.calls.append({"state": state, "questions": questions})
        value = state["marked_span"]
        label = state["detector_label"]
        answers: dict[str, Any] = {"keep": {"type": "noul", "noul": self.keep[value]}}
        if "label" in questions:
            answers["label"] = {"probabilities": self.labels.get(value, {label: 1.0})}
        return answers


def _row(text: str, seed: list[Observation], augmented: list[Observation]) -> dict[str, Any]:
    return {
        RECORD_ID_COLUMN: "rec-1",
        COL_TEXT: text,
        COL_SEED_DETECTION_RESULT: _result(text, SEED_DETECTION_RESULT_ID, "initial_detector", seed).model_dump(
            mode="json"
        ),
        COL_REGEX_DETECTION_RESULTS: [],
        COL_AUGMENTATION_DETECTION_RESULT: _result(
            text, AUGMENTATION_DETECTION_RESULT_ID, SOURCE_KIND_AUGMENTER, augmented
        ).model_dump(mode="json"),
    }


def _params() -> DecisionValidationParams:
    return DecisionValidationParams(profile=TYPED, labels=["first_name", "last_name", "city"])


def test_every_source_and_repeat_is_judged_and_admitted_by_decision() -> None:
    text = "Ann Lee wrote. Lee may visit. Ann Lee again."
    row = _row(
        text,
        seed=[_observation(text, "Ann", "first_name", result_id="r1", index=1, source_kind="initial_detector")],
        augmented=[
            _observation(text, "Lee", "last_name", result_id="r2", index=1, source_kind=SOURCE_KIND_AUGMENTER),
            _observation(text, "may", "last_name", result_id="r2", index=2, source_kind=SOURCE_KIND_AUGMENTER),
        ],
    )
    client = _FakeClient(keep={"Ann": 0.9, "Lee": 0.8, "may": 0.1})
    row = asyncio.run(decision_validate_row_async(row, _params(), client))  # ty: ignore[invalid-argument-type]

    repeats = DetectionResult.model_validate(row[COL_REPEAT_DETECTION_RESULT])
    assert sorted(o.start_position for o in repeats.observations) == [15, 30, 34]  # "Lee", "Ann", "Lee"
    assert len(client.calls) == 6  # 3 found by detector / augmenter + 3 repeats

    row = admit_validation_decisions(row)
    batch = load_candidate_detection_results(row)
    statuses = {
        (o.value, o.start_position): result.status
        for result in AdmissionResults.model_validate(row["_admission_results"]).results
        for o in batch.observations
        if o.ref == result.observation_ref
    }
    assert statuses[("may", 19)] is AdmissionStatus.rejected
    assert {key for key, status in statuses.items() if status is AdmissionStatus.accepted} == {
        ("Ann", 0),
        ("Lee", 4),
        ("Lee", 15),
        ("Ann", 30),
        ("Lee", 34),
    }


def test_relabel_reaches_admission_as_reclass() -> None:
    text = "Paris called."
    row = _row(
        text,
        seed=[_observation(text, "Paris", "city", result_id="r1", index=1, source_kind="initial_detector")],
        augmented=[],
    )
    client = _FakeClient(keep={"Paris": 0.9}, labels={"Paris": {"city": 0.1, "first_name": 0.9}})
    row = asyncio.run(decision_validate_row_async(row, _params(), client))  # ty: ignore[invalid-argument-type]
    row = admit_validation_decisions(row)
    (result,) = AdmissionResults.model_validate(row["_admission_results"]).results
    assert (result.status, result.effective_label) == (AdmissionStatus.accepted, "first_name")


def test_record_without_candidates_makes_no_requests() -> None:
    row = _row("Nothing here.", seed=[], augmented=[])
    client = _FakeClient(keep={})
    row = asyncio.run(decision_validate_row_async(row, _params(), client))  # ty: ignore[invalid-argument-type]
    assert client.calls == []
    assert row[COL_VALIDATION_INVENTORIES] == []
    assert row[COL_VALIDATION_DECISIONS] == {"responses": []}
    assert admit_validation_decisions(row)["_admission_results"] == {"results": []}


def test_failed_request_fails_the_row() -> None:
    text = "Ann wrote."

    class _Failing(_FakeClient):
        async def decide(self, http: httpx.AsyncClient, *, state: dict[str, Any], questions: dict[str, Any]) -> dict:
            raise DecisionModelError("decision-model request failed with HTTP 500")

    row = _row(
        text,
        seed=[_observation(text, "Ann", "first_name", result_id="r1", index=1, source_kind="initial_detector")],
        augmented=[],
    )
    with pytest.raises(DecisionModelError):
        asyncio.run(decision_validate_row_async(row, _params(), _Failing(keep={})))  # ty: ignore[invalid-argument-type]


# --- client --------------------------------------------------------------------------------------------------------


@pytest.mark.real_decision_client
def test_client_retries_transient_errors_and_sends_key_only_in_header(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("anonymizer.engine.detection.decision.client.asyncio.sleep", _no_sleep)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if len(seen) == 1:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"answers": {"keep": {"noul": 0.7}}})

    client = SystemOneClient(url="https://example.test/v1/systemone", model="m", api_key="sk-test")

    async def run() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            return await client.decide(http, state={"excerpt": "x"}, questions={})

    assert asyncio.run(run()) == {"keep": {"noul": 0.7}}
    assert len(seen) == 2
    assert seen[-1].headers["Authorization"] == "Bearer sk-test"
    assert b"sk-test" not in seen[-1].content


@pytest.mark.real_decision_client
def test_client_raises_on_non_retryable_status_without_key() -> None:
    client = SystemOneClient(url="https://example.test/v1/systemone", model="m", api_key="sk-secret")

    async def run() -> dict:
        transport = httpx.MockTransport(lambda request: httpx.Response(401, text="unauthorized"))
        async with httpx.AsyncClient(transport=transport) as http:
            return await client.decide(http, state={}, questions={})

    with pytest.raises(DecisionModelError) as info:
        asyncio.run(run())
    assert "401" in str(info.value) and "sk-secret" not in str(info.value)


async def _no_sleep(_: float) -> None:
    return None


def test_endpoint_and_key_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    assert system_one_url("https://openrouter.ai/api/v1/") == "https://openrouter.ai/api/v1/systemone"
    assert system_one_url("http://127.0.0.1:8000/v1/systemone") == "http://127.0.0.1:8000/v1/systemone"
    monkeypatch.setenv("DECIDER_KEY", "resolved")
    assert resolve_api_key("DECIDER_KEY") == "resolved"
    assert resolve_api_key("literal-key") == "literal-key"
    assert resolve_api_key("EMPTY") is None


# --- config --------------------------------------------------------------------------------------------------------


def test_calibrated_profile_lookup_ignores_provider_prefix() -> None:
    assert calibrated_decision_profile("perplexity/pplx-decider-v1.2") == calibrated_decision_profile(
        "pplx-decider-v1.2"
    )
    assert calibrated_decision_profile("someone/unknown-decider") is None


def test_uncalibrated_model_needs_explicit_profile() -> None:
    with pytest.raises(ValueError, match="no calibrated profile"):
        resolve_decision_profile("someone/unknown-decider", None)
    override = DecisionProfile(keep_threshold=0.3)
    assert resolve_decision_profile("someone/unknown-decider", override) is override


def test_detect_rejects_removed_validation_fields() -> None:
    with pytest.raises(ValidationError, match="no longer exist"):
        Detect.model_validate({"validation_max_entities_per_call": 50})


def test_model_selection_rejects_entity_validator() -> None:
    with pytest.raises(ValidationError, match="entity_validator no longer exists"):
        DetectionModelSelection.model_validate(
            {"entity_detector": "g", "entity_validator": "v", "entity_augmenter": "a", "latent_detector": "l"}
        )
