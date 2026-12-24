# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The augmenter called once per view of a long Record, with a scripted augmenter."""

from __future__ import annotations

import asyncio
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from data_designer.config.models import ModelConfig
from data_designer.engine.models.clients import factory as client_factory
from data_designer.engine.models.clients.types import AssistantMessage, ChatCompletionRequest, ChatCompletionResponse
from data_designer.engine.models.errors import ModelGenerationValidationFailureError
from data_designer.interface import DataDesigner

from anonymizer.config.anonymizer_config import Detect
from anonymizer.config.models import DetectionModelSelection
from anonymizer.engine.constants import (
    COL_AUGMENTATION_ATTEMPTS,
    COL_AUGMENTATION_DETECTION_RESULT,
    COL_AUGMENTED_ENTITIES,
    COL_DETECTED_ENTITIES,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection import augmentation
from anonymizer.engine.detection.admission import apply_validation_admission
from anonymizer.engine.detection.augmentation import augment_row_async
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.detection.view_calls import ViewCallError
from anonymizer.engine.detection.views import split_views, view_overlap_chars
from anonymizer.engine.ndd.adapter import NddAdapter
from anonymizer.engine.schemas import (
    AdmissionReason,
    AdmissionStatus,
    AugmenterResponse,
    DetectionResult,
    DetectionResultBatch,
    EffectiveLabelPolicy,
    LocateTier,
    RawValidationDecisionSchema,
    ValidationChoice,
    ValidationInventoryEntry,
    ValidationRequestDecisionSet,
    ValidationRequestDecisionSets,
    ValidationRequestInventory,
)
from tests.conftest import detection_context
from tests.scripted_models import PROVIDER, model

_VIEW_CHARS = 1000
_NAME = re.compile(r"Person\d{3}")
_FOUND = re.compile(r"Person\d{3}|Ann Lee")
_TEMPLATE = "Source: {{ " + COL_TEXT + " }}"
_SHORT = "Person001 wrote to Person002."


def _long_text(lines: int = 60) -> str:
    return "".join(f"Line {n:03d}: a note that mentions Person{n:03d} in passing today.\n" for n in range(lines))


def _views(text: str) -> list[Any]:
    return split_views(text, max_chars=_VIEW_CHARS, overlap_chars=view_overlap_chars(_VIEW_CHARS))


def _source(prompt: str) -> str:
    return prompt.split("Source: ", 1)[1].split("\n\n* Your response", 1)[0]


class _Facade:
    """Answers each prompt with every PersonNNN in the text it shows, as ``label``; ``fail`` maps a marker to
    (times, error): a prompt holding the marker raises ``error`` that many times before it is answered."""

    def __init__(self, *, label: str = "first_name", fail: dict[str, tuple[int, Exception]] | None = None) -> None:
        self.label = label
        self.fail = dict(fail or {})
        self.prompts: list[str] = []

    async def agenerate(self, **kwargs: Any) -> tuple[AugmenterResponse, list[Any]]:
        source = _source(kwargs["prompt"])
        self.prompts.append(source)
        for marker, (times, error) in self.fail.items():
            if marker in source and self.prompts.count(source) <= times:
                raise error
        values = dict.fromkeys(m.group() for m in _FOUND.finditer(source))
        return AugmenterResponse.model_validate({"entities": [{"value": v, "label": self.label} for v in values]}), []


def _augment(text: str, facade: _Facade, *, view_chars: int | None = _VIEW_CHARS, **row: Any) -> dict[str, Any]:
    return asyncio.run(
        augment_row_async(
            row={RECORD_ID_COLUMN: "r0", COL_TEXT: text, **row},
            prompt_template=_TEMPLATE,
            model_alias="augmenter-model",
            facade=facade,
            allowed_entity_labels=None,
            excluded_entity_labels=[],
            view_chars=view_chars,
        )
    )


def _observations(row: dict[str, Any]) -> list[tuple[str, str, int, int]]:
    result = DetectionResult.model_validate(row[COL_AUGMENTATION_DETECTION_RESULT])
    return [(o.value, o.label, o.start_position, o.end_position) for o in result.observations]


def test_a_record_at_or_under_the_view_size_makes_one_call_as_a_single_call_does() -> None:
    viewed, whole = _Facade(), _Facade()
    by_views = _augment(_SHORT, viewed)
    single = _augment(_SHORT, whole, view_chars=None)

    assert viewed.prompts == whole.prompts == [_SHORT]
    for column in (COL_AUGMENTED_ENTITIES, COL_AUGMENTATION_DETECTION_RESULT):
        assert by_views[column] == single[column]


def test_each_view_is_one_call_showing_its_read_range_and_values_land_once_at_record_offsets() -> None:
    text = _long_text()
    views = _views(text)
    assert len(views) > 3
    facade = _Facade()

    row = _augment(text, facade)

    assert facade.prompts == [text[v.read_start : v.read_end] for v in views]
    expected = [(m.group(), "first_name", m.start(), m.end()) for m in _NAME.finditer(text)]
    assert _observations(row) == expected  # every value once, though overlaps show some twice
    trace = row[COL_AUGMENTED_ENTITIES]
    assert [e["value"] for e in trace["entities"]] == [m.group() for m in _NAME.finditer(text)]  # view order
    assert all(e["occurrences"] == 1 for e in trace["entities"])
    assert trace["items"] == sum(len(set(_NAME.findall(text[v.read_start : v.read_end]))) for v in views)


def test_a_value_straddling_a_cut_is_read_whole_by_the_overlap() -> None:
    text = "abc " * 700  # no line end, so cuts fall after a space
    cut = _views(text)[0].own_end
    assert text[cut - 1] == " "
    at = cut - 4
    text = text[:at] + "Ann Lee" + text[at + 7 :]  # same spaces, so the same cuts
    views = _views(text)
    assert views[0].own_end == cut and at < cut < at + 7

    row = _augment(text, _Facade())

    assert _observations(row) == [("Ann Lee", "first_name", at, at + 7)]


def test_a_repeated_value_in_the_overlap_is_published_once_per_occurrence() -> None:
    text = _long_text().replace("Person010", "Person777").replace("Person011", "Person777")
    views = _views(text)
    shown = [v.index for v in views if "Person777" in text[v.read_start : v.read_end]]
    assert len(shown) >= 1

    row = _augment(text, _Facade())

    spans = [(start, end) for value, _, start, end in _observations(row) if value == "Person777"]
    assert spans == [(m.start(), m.end()) for m in re.finditer("Person777", text)]
    assert len(spans) == len(set(spans)) == 2
    assert [e["occurrences"] for e in row[COL_AUGMENTED_ENTITIES]["entities"] if e["value"] == "Person777"] == [2]


def test_a_malformed_reply_in_one_view_is_asked_again_once() -> None:
    text = _long_text()
    facade = _Facade(fail={"Line 030:": (1, ModelGenerationValidationFailureError("unparsed"))})
    marker_views = [v for v in _views(text) if "Line 030:" in text[v.read_start : v.read_end]]

    row = _augment(text, facade)

    assert len(facade.prompts) == len(_views(text)) + len(marker_views)
    reads = json.loads(row[COL_AUGMENTATION_ATTEMPTS])
    assert len(reads) == len(facade.prompts)
    assert [r["index"] for r in reads if not r["answered"]] == [v.index for v in marker_views]
    assert [r["index"] for r in reads if r["answered"]] == list(range(len(_views(text))))
    assert all(not r["support"] for r in reads if not r["answered"])
    assert {i for r in reads for i in r["support"]} == set(range(len(_observations(row))))
    for r in reads:
        for i in r["support"]:
            _, _, start, end = _observations(row)[i]
            assert r["read_start"] <= start < end <= r["read_end"]
    assert _observations(row) == [(m.group(), "first_name", m.start(), m.end()) for m in _NAME.finditer(text)]


def test_a_view_malformed_on_both_attempts_fails_the_record_naming_the_step_only() -> None:
    text = _long_text()
    facade = _Facade(fail={"Line 030:": (100, ModelGenerationValidationFailureError("unparsed Person030"))})

    with pytest.raises(ViewCallError) as raised:
        _augment(text, facade)

    message = str(raised.value)
    assert message.startswith(f"{COL_AUGMENTED_ENTITIES}: view ")
    assert raised.value.attempts == 2
    for leak in ("Person030", "Line 030", "unparsed"):
        assert leak not in message


def test_a_malformed_reply_on_a_short_record_is_not_asked_again_here() -> None:
    facade = _Facade(fail={"Person001": (100, ModelGenerationValidationFailureError("unparsed"))})

    with pytest.raises(ModelGenerationValidationFailureError):
        _augment(_SHORT, facade)
    assert len(facade.prompts) == 1


@pytest.mark.parametrize("text", [_SHORT, _long_text()])
def test_a_provider_error_propagates_unchanged(text: str) -> None:
    error = ConnectionError("provider down")
    facade = _Facade(fail={"Person001": (100, error)})

    with pytest.raises(ConnectionError) as raised:
        _augment(text, facade)
    assert raised.value is error
    assert sum("Person001" in p for p in facade.prompts) == 1


def test_a_person_name_variant_label_is_mapped_in_every_view() -> None:
    text = _long_text()
    row = _augment(text, _Facade(label="full_name"))

    labels = {label for _, label, _, _ in _observations(row)}
    assert labels == {"first_name"}
    assert row[COL_AUGMENTED_ENTITIES]["ineligible"] == 0


def test_a_value_the_detector_found_is_still_known_in_every_view(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(augmentation, "_seed_values", lambda row: frozenset({"Acme Corp"}))

    class _Known(_Facade):
        async def agenerate(self, **kwargs: Any) -> tuple[AugmenterResponse, list[Any]]:
            self.prompts.append(_source(kwargs["prompt"]))
            return AugmenterResponse.model_validate({"entities": [{"value": "Acme Corp", "label": "first_name"}]}), []

    facade = _Known()
    row = _augment(_long_text(), facade)

    assert len(facade.prompts) > 1
    assert [(e["value"], e["placement"]) for e in row[COL_AUGMENTED_ENTITIES]["entities"]] == [("Acme Corp", "known")]
    assert _observations(row) == []


# --- end to end through DataDesigner -----------------------------------------------------------------------------------

_DETECTOR, _VALIDATOR, _AUGMENTER = "scripted-detector", "scripted-validator", "scripted-augmenter"


def _prompt(request: ChatCompletionRequest) -> str:
    content = request.messages[-1]["content"]
    if isinstance(content, list):
        return "".join(part["text"] for part in content if part.get("type") == "text")
    return str(content)


class _Client:
    """The detector finds nothing; the validator keeps every candidate; the augmenter names every PersonNNN in the
    input text it is shown, or answers non-JSON when the prompt holds ``garbage``."""

    def __init__(self, alias: str, log: dict[str, list[str]], garbage: str | None) -> None:
        self._alias, self._log, self._garbage = alias, log, garbage

    def _reply(self, request: ChatCompletionRequest) -> str:
        prompt = _prompt(request)
        if self._alias == _DETECTOR:
            return '{"entities": []}'
        if self._alias == _VALIDATOR:
            ids = re.findall(r"'id': '([^']+)', 'conflict_group_id'", json.dumps(request.messages, default=str))
            return json.dumps(
                {"decisions": [{"id": i, "decision": "keep", "proposed_label": None, "reason": "t"} for i in ids]}
            )
        self._log[_AUGMENTER].append(prompt)
        if self._garbage is not None and self._garbage in prompt:
            return "not json"
        source = prompt.split("Input text:", 1)[-1]
        values = dict.fromkeys(m.group() for m in _NAME.finditer(source))
        return "```json\n" + json.dumps({"entities": [{"value": v, "label": "first_name"} for v in values]}) + "\n```"

    def completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        return ChatCompletionResponse(message=AssistantMessage(content=self._reply(request)))

    async def acompletion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        return self.completion(request)

    def supports_chat_completion(self) -> bool:
        return True

    def close(self) -> None:
        return None

    async def aclose(self) -> None:
        return None


def _run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, texts: list[str], *, garbage: str | None = None, **detect: Any
) -> tuple[Any, dict[str, list[str]]]:
    log: dict[str, list[str]] = defaultdict(list)

    def create_model_client(model_config: ModelConfig, *args: Any, **kwargs: Any) -> _Client:
        return _Client(model_config.alias, log, garbage)

    monkeypatch.setattr(client_factory, "create_model_client", create_model_client)
    adapter = NddAdapter(data_designer=DataDesigner(artifact_path=tmp_path, model_providers=[PROVIDER]))
    frame = pd.DataFrame({COL_TEXT: texts, RECORD_ID_COLUMN: [f"r{i}" for i in range(len(texts))]})
    selection = DetectionModelSelection(
        entity_detector=_DETECTOR,
        entity_validator=[_VALIDATOR],
        entity_augmenter=_AUGMENTER,
        latent_detector=_AUGMENTER,
    )
    result = EntityDetectionWorkflow(adapter=adapter).detect_and_validate_entities(
        frame,
        options=Detect(entity_labels=["first_name"], detector_view_chars=_VIEW_CHARS, **detect).resolve(),
        context=detection_context([model(_DETECTOR), model(_VALIDATOR), model(_AUGMENTER)], selection),
    )
    return result, log


@pytest.mark.parametrize("augmenter_values", ["protect", "validate"])
def test_augmenter_values_reach_admission_through_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, augmenter_values: str
) -> None:
    text = _long_text()

    result, log = _run(tmp_path, monkeypatch, [text], augmenter_values=augmenter_values)

    assert result.failed_records == []
    assert len(log[_AUGMENTER]) == len(_views(text))
    entities = result.dataframe[COL_DETECTED_ENTITIES].iloc[0]["entities"]
    found = sorted((e["value"], e["start_position"], e["end_position"]) for e in entities)
    assert found == sorted((m.group(), m.start(), m.end()) for m in _NAME.finditer(text))


def test_a_view_failing_every_attempt_fails_the_record_at_the_augmenter_with_no_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _run(tmp_path, monkeypatch, [_long_text(), _SHORT], garbage="Line 030:")

    assert [f.record_id for f in result.failed_records] == ["r0"]
    failed = result.failed_records[0]
    assert COL_AUGMENTED_ENTITIES in failed.reason
    for leak in ("Line 030", "Person030", "not json"):
        assert leak not in failed.reason and leak not in failed.step


def test_one_span_from_two_views_at_different_tiers_is_admitted_as_the_protected_one() -> None:
    """View 1 reads "Ann" (word tier, snapped to "Anna"), view 2 reads "Anna" exactly with its context: the span is
    published once, at the exact tier, so a validator drop leaves it protected. Picking by view order or score (the
    detector's merge keeps the earlier view on a tie) would publish the word-tier one, which the drop rejects."""
    base = "abcd " * 400
    views = _views(base)
    at = views[0].own_end + 10  # inside the overlap: both views read it
    assert views[1].read_start <= at and at + 4 <= views[0].read_end and base[at : at + 4] == "abcd"
    text = base[:at] + "Anna" + base[at + 4 :]

    class _TwoReadings(_Facade):
        async def agenerate(self, **kwargs: Any) -> tuple[AugmenterResponse, list[Any]]:
            source = _source(kwargs["prompt"])
            self.prompts.append(source)
            if source == text[views[0].read_start : views[0].read_end]:
                item = {"value": "Ann", "label": "first_name"}
            elif "Anna" in source:
                item = {"value": "Anna", "label": "first_name", "context_before": "abcd ", "context_after": " abcd"}
            else:
                return AugmenterResponse.model_validate({"entities": []}), []
            return AugmenterResponse.model_validate({"entities": [item]}), []

    row = _augment(text, _TwoReadings())

    result = DetectionResult.model_validate(row[COL_AUGMENTATION_DETECTION_RESULT])
    [observation] = result.observations
    assert (observation.start_position, observation.end_position) == (at, at + 4)
    assert (observation.locate_tier, observation.context_verified) == (LocateTier.exact, True)

    policy = EffectiveLabelPolicy.from_labels(allowed_labels=None, excluded_labels=[])
    inventory = ValidationRequestInventory(
        request_id="validation-request-1",
        source_text_ref=result.source_view.source_text_ref,
        context_view=result.source_view,
        source_context=text,
        effective_label_policy=policy,
        entries=(
            ValidationInventoryEntry(
                alias="c1",
                observation_ref=observation.ref,
                value=observation.value,
                label=observation.label,
                start_position=observation.start_position,
                end_position=observation.end_position,
            ),
        ),
    )
    [admitted] = apply_validation_admission(
        detection_result=DetectionResultBatch(results=(result,)),
        inventories=(inventory,),
        decision_sets=ValidationRequestDecisionSets(
            responses=(
                ValidationRequestDecisionSet(
                    request_id=inventory.request_id,
                    decisions=(
                        RawValidationDecisionSchema(id="c1", decision=ValidationChoice.drop, proposed_label=""),
                    ),
                ),
            )
        ),
        effective_label_policy=policy,
        regex_constrained_entity_labels=[],
        protected_labels=["first_name"],
    )
    assert (admitted.status, admitted.reason) == (AdmissionStatus.accepted, AdmissionReason.augmenter_protected)


def _drop_admission(result: DetectionResult, text: str) -> list[Any]:
    """Admission of every augmenter observation after a validator drop, with ``first_name`` protected."""
    policy = EffectiveLabelPolicy.from_labels(allowed_labels=None, excluded_labels=[])
    entries = tuple(
        ValidationInventoryEntry(
            alias=f"c{i}",
            observation_ref=o.ref,
            value=o.value,
            label=o.label,
            start_position=o.start_position,
            end_position=o.end_position,
        )
        for i, o in enumerate(result.observations, 1)
    )
    inventory = ValidationRequestInventory(
        request_id="validation-request-1",
        source_text_ref=result.source_view.source_text_ref,
        context_view=result.source_view,
        source_context=text,
        effective_label_policy=policy,
        entries=entries,
    )
    decisions = tuple(
        RawValidationDecisionSchema(id=e.alias, decision=ValidationChoice.drop, proposed_label="") for e in entries
    )
    return list(
        apply_validation_admission(
            detection_result=DetectionResultBatch(results=(result,)),
            inventories=(inventory,),
            decision_sets=ValidationRequestDecisionSets(
                responses=(ValidationRequestDecisionSet(request_id=inventory.request_id, decisions=decisions),)
            ),
            effective_label_policy=policy,
            regex_constrained_entity_labels=[],
            protected_labels=["first_name"],
        )
    )


def test_a_value_matching_part_of_a_word_cut_at_a_read_edge_is_not_published() -> None:
    """ "Ann" matches the first letters of "Annual" where view 1's read range ends inside it; the edge is not a word
    boundary, so that match is dropped, and the verified "Ann" elsewhere does not promote it. A whole-text call
    publishes only the real "Ann"."""
    base = "abcd " * 500
    text = base[:50] + "Ann Smith" + base[59:]
    edge = _views(text)[0].read_end
    at = edge - 3
    text = text[: at - 1] + " Annual " + text[at + 7 :]
    assert [(v.read_start, v.read_end) for v in _views(text)] == [(v.read_start, v.read_end) for v in _views(base)]

    class _Reader(_Facade):
        async def agenerate(self, **kwargs: Any) -> tuple[AugmenterResponse, list[Any]]:
            source = _source(kwargs["prompt"])
            self.prompts.append(source)
            if "Ann Smith" not in source:
                return AugmenterResponse.model_validate({"entities": []}), []
            item = {"value": "Ann", "label": "first_name", "context_before": "abcd ", "context_after": " Smith abcd"}
            return AugmenterResponse.model_validate({"entities": [item]}), []

    viewed = DetectionResult.model_validate(_augment(text, _Reader())[COL_AUGMENTATION_DETECTION_RESULT])
    whole = DetectionResult.model_validate(
        _augment(text, _Reader(), view_chars=None)[COL_AUGMENTATION_DETECTION_RESULT]
    )

    spans = [(o.start_position, o.end_position, o.locate_tier, o.context_verified) for o in viewed.observations]
    assert spans == [(o.start_position, o.end_position, o.locate_tier, o.context_verified) for o in whole.observations]
    assert spans == [(50, 53, LocateTier.exact, True)]
    assert [a.reason for a in _drop_admission(viewed, text)] == [AdmissionReason.augmenter_protected]


def test_one_span_from_two_views_is_admitted_as_the_protected_one_when_the_exact_reading_comes_first() -> None:
    """The mirror of the test above: view 1 reads "Anna" exactly, view 2 reads "Ann" (word tier). Later-view-wins
    would publish the word-tier one; with the first test, both view-order rules fail."""
    base = "abcd " * 400
    views = _views(base)
    at = views[0].own_end + 10
    text = base[:at] + "Anna" + base[at + 4 :]

    class _TwoReadings(_Facade):
        async def agenerate(self, **kwargs: Any) -> tuple[AugmenterResponse, list[Any]]:
            source = _source(kwargs["prompt"])
            self.prompts.append(source)
            if source == text[views[0].read_start : views[0].read_end]:
                item = {"value": "Anna", "label": "first_name", "context_before": "abcd ", "context_after": " abcd"}
            elif "Anna" in source:
                item = {"value": "Ann", "label": "first_name"}
            else:
                return AugmenterResponse.model_validate({"entities": []}), []
            return AugmenterResponse.model_validate({"entities": [item]}), []

    result = DetectionResult.model_validate(_augment(text, _TwoReadings())[COL_AUGMENTATION_DETECTION_RESULT])

    [observation] = result.observations
    assert (observation.start_position, observation.locate_tier, observation.context_verified) == (
        at,
        LocateTier.exact,
        True,
    )
    assert [a.reason for a in _drop_admission(result, text)] == [AdmissionReason.augmenter_protected]


def test_a_pair_verified_in_one_view_marks_its_exact_occurrence_in_a_view_that_did_not_verify_it() -> None:
    base = "abcd " * 400
    views = _views(base)
    first, second = 100, views[-1].own_start + 100  # one in the first view only, one in the last view only
    assert second >= views[0].read_end
    text = base[:first] + "Anna" + base[first + 4 : second] + "Anna" + base[second + 4 :]

    class _Contexts(_Facade):
        async def agenerate(self, **kwargs: Any) -> tuple[AugmenterResponse, list[Any]]:
            source = _source(kwargs["prompt"])
            self.prompts.append(source)
            if "Anna" not in source:
                return AugmenterResponse.model_validate({"entities": []}), []
            if source.startswith(text[:20]):
                item = {"value": "Anna", "label": "first_name", "context_before": "abcd ", "context_after": " abcd"}
            else:
                item = {"value": "Anna", "label": "first_name", "context_before": "zz ", "context_after": " zz"}
            return AugmenterResponse.model_validate({"entities": [item]}), []

    row = _augment(text, _Contexts())

    observations = DetectionResult.model_validate(row[COL_AUGMENTATION_DETECTION_RESULT]).observations
    assert [(o.start_position, o.locate_tier, o.context_verified) for o in observations] == [
        (first, LocateTier.exact, True),
        (second, LocateTier.exact, True),
    ]
    [pair] = row[COL_AUGMENTED_ENTITIES]["entities"]
    assert (pair["occurrences"], pair["context_verified"]) == (2, True)
