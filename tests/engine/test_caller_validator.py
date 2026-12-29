# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A caller's own EntityValidator on Detect.validator: the config contract, the column, admission of its answers, and
a run through the real DataDesigner engine with a scripted detector."""

from __future__ import annotations

import copy
import gc
import json
import logging
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pandas as pd
import pytest
from data_designer.config.models import ModelConfig
from data_designer.engine.models.clients import factory as client_factory
from data_designer.interface.data_designer import DataDesigner
from pydantic import ValidationError

from anonymizer.config.anonymizer_config import Detect, DetectionScope
from anonymizer.config.models import DetectionModelSelection
from anonymizer.config.options import AugmenterValues
from anonymizer.config.validator import EntityDecision, EntityValidator, LLMValidator, ValidationCandidate
from anonymizer.engine.constants import (
    CALLER_VALIDATOR_DUPLICATE_ANSWERS,
    CALLER_VALIDATOR_INVALID_RETURN,
    CALLER_VALIDATOR_RAISED,
    COL_ADMISSION_RESULTS,
    COL_AUGMENTATION_DETECTION_RESULT,
    COL_DETECTED_ENTITIES,
    COL_SEED_DETECTION_RESULT,
    COL_TEXT,
    COL_VALIDATION_DECISIONS,
    COL_VALIDATION_INVENTORIES,
)
from anonymizer.engine.detection.caller_validation import (
    CallerValidatorError,
    caller_validate_row,
    register_caller_validator,
    resolve_caller_validator,
)
from anonymizer.engine.detection.custom_columns import admit_validation_decisions
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow, _validation_column
from anonymizer.engine.ndd.adapter import NddAdapter
from anonymizer.engine.schemas import (
    AdmissionReason,
    AdmissionResults,
    AdmissionRoute,
    AdmissionStatus,
    DetectionResult,
    Observation,
    SourceTextRef,
    SourceView,
)
from anonymizer.engine.workflow_columns.detection.config import CallerValidationConfig, ChunkedValidationConfig
from anonymizer.measurement.metrics.llm_calls import _validation_chunk_count
from anonymizer.measurement.records.run import _detect_config_metadata
from tests.conftest import detection_context
from tests.scripted_models import MESSAGE_COUNTS, OTHER_TEXT, PROVIDER, ScriptedClient, model

SECRET = "zqxSECRET"
TEXT = "Ana met Ana."


class Scripted(EntityValidator):
    """Answers with what ``answer(text, candidates)`` returns, and records each call."""

    def validate_candidates(self, text: str, candidates: tuple[ValidationCandidate, ...]) -> Any:
        calls.append((text, candidates))
        return answer(text, candidates)


calls: list[tuple[str, tuple[ValidationCandidate, ...]]] = []
answer: Any = None


@pytest.fixture(autouse=True)
def _reset() -> None:
    calls.clear()


def _observation(observation_id: str, value: str, label: str, start: int, end: int) -> Observation:
    return Observation(
        detection_result_id="r1",
        observation_id=observation_id,
        source_text_ref=SourceTextRef(record_id="record-1", field_id=COL_TEXT),
        value=value,
        label=label,
        start_position=start,
        end_position=end,
        source_kind="initial_detector",
        source_instance="gliner-pii-detector",
        admission_route=AdmissionRoute.llm_validation,
        native_score=0.9,
    )


def _row(text: str, observations: list[Observation]) -> dict[str, Any]:
    source_text_ref = SourceTextRef(record_id="record-1", field_id=COL_TEXT)
    result = DetectionResult(
        detection_result_id="r1",
        source_view=SourceView(source_text_ref=source_text_ref, start_position=0, end_position=len(text)),
        source_kind="initial_detector",
        source_instance="gliner-pii-detector",
        observations=tuple(observations),
    )
    return {COL_TEXT: text, COL_SEED_DETECTION_RESULT: result.model_dump(mode="json")}


def _two_anas() -> dict[str, Any]:
    return _row(TEXT, [_observation("o1", "Ana", "first_name", 0, 3), _observation("o2", "Ana", "first_name", 8, 11)])


def _run(row: dict[str, Any], respond: Any) -> dict[str, Any]:
    global answer
    answer = respond
    caller_validate_row(row, validator=Scripted(), allowed_entity_labels=None, excluded_entity_labels=[])
    return row


def _admitted(row: dict[str, Any]) -> dict[str, tuple[AdmissionStatus, AdmissionReason, str | None, float | None]]:
    admit_validation_decisions(row)
    results = AdmissionResults.model_validate(row[COL_ADMISSION_RESULTS]).results
    return {r.observation_ref.observation_id: (r.status, r.reason, r.effective_label, r.score) for r in results}


# --- config ---


def test_a_subclass_instance_survives_resolve_and_dumps_only_its_kind() -> None:
    detect = Detect(validator=Scripted())
    assert type(detect.validator) is Scripted
    assert type(detect.resolve().validator) is Scripted
    assert detect.model_dump()["validator"] == {"kind": "custom"}


@pytest.mark.parametrize("value", [{"kind": "custom"}, {"kind": "CUSTOM"}])
def test_a_mapping_cannot_select_a_caller_validator(value: dict[str, str]) -> None:
    with pytest.raises(ValidationError, match="subclass EntityValidator and pass an instance"):
        Detect(validator=value)


def test_the_base_class_and_a_subclass_without_the_method_are_refused() -> None:
    class Incomplete(EntityValidator):
        pass

    with pytest.raises(ValidationError, match="subclass EntityValidator and pass an instance"):
        EntityValidator()
    with pytest.raises(ValidationError, match="must implement validate_candidates"):
        Incomplete()


def test_a_decision_score_outside_zero_to_one_is_refused() -> None:
    with pytest.raises(ValidationError):
        EntityDecision(id="c1", decision="keep", score=1.5)


def test_the_llm_validator_still_builds_the_chunked_column() -> None:
    scope = Mock(allowed=None, excluded=[], labels=["first_name"])
    options = Detect().resolve()
    assert isinstance(options.validator, LLMValidator)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("anonymizer.engine.detection.detection_workflow._get_validation_prompt", lambda **_: "prompt")
        column = _validation_column(options=options, context=Mock(), scope=scope, aliases=Mock(validators=["v"]))
    assert isinstance(column, ChunkedValidationConfig)
    caller = _validation_column(
        options=Detect(validator=Scripted()).resolve(), context=Mock(), scope=scope, aliases=Mock(validators=["v"])
    )
    assert isinstance(caller, CallerValidationConfig)
    assert caller.name == COL_VALIDATION_DECISIONS
    assert caller.get_model_aliases() == []
    assert COL_AUGMENTATION_DETECTION_RESULT in caller.required_columns


@pytest.mark.parametrize("method", ["build_detection_config", "build_detection_builder_for_seed"])
def test_an_exported_workflow_refuses_a_caller_validator(method: str) -> None:
    workflow = EntityDetectionWorkflow(adapter=Mock())
    kwargs: dict[str, Any] = {"seed_path": "seed.parquet", "options": Detect(validator=Scripted()).resolve()}
    kwargs["context"] = Mock()
    args = (pd.DataFrame(),) if method == "build_detection_config" else ()
    with pytest.raises(ValueError, match="cannot carry a caller's EntityValidator"):
        getattr(workflow, method)(*args, **kwargs)


# --- what the validator is given ---


def test_the_validator_gets_the_whole_text_and_code_point_offsets_into_it() -> None:
    text = "Café owner Zoë Ruiz."
    _run(_row(text, [_observation("o1", "Zoë Ruiz", "full_name", 11, 19)]), lambda t, c: [])
    ((given_text, (candidate,)),) = calls
    assert given_text == text
    assert given_text[candidate.start : candidate.end] == candidate.value == "Zoë Ruiz"
    assert (candidate.label, candidate.source) == ("full_name", "initial_detector")


def test_ids_are_opaque_and_local_and_identical_spellings_get_their_own_decisions() -> None:
    row = _run(
        _two_anas(),
        lambda t, c: [
            EntityDecision(id=c[0].id, decision="keep", score=0.8),
            EntityDecision(id=c[1].id, decision="drop"),
        ],
    )
    ((_, candidates),) = calls
    ids = [candidate.id for candidate in candidates]
    assert len(set(ids)) == 2
    assert not any(part in candidate_id for candidate_id in ids for part in ("Ana", "first_name", "0", "8", "o1"))
    admitted = _admitted(row)
    assert admitted["o1"] == (AdmissionStatus.accepted, AdmissionReason.validator_keep, "first_name", 0.8)
    assert admitted["o2"][0] is AdmissionStatus.rejected


def test_reclass_maps_its_label_and_a_blank_reclass_stays_protected() -> None:
    row = _run(
        _two_anas(),
        lambda t, c: [
            EntityDecision(id=c[0].id, decision="reclass", label="last_name"),
            EntityDecision(id=c[1].id, decision="reclass", label=None),
        ],
    )
    admitted = _admitted(row)
    assert admitted["o1"][:3] == (AdmissionStatus.accepted, AdmissionReason.validator_reclass, "last_name")
    assert admitted["o2"][:2] == (AdmissionStatus.fallback_protected, AdmissionReason.unusable_reclass_fallback)


def test_a_row_without_candidates_makes_no_call() -> None:
    row = _run(_row("Nothing here.", []), lambda t, c: pytest.fail("called"))
    assert calls == []
    assert row[COL_VALIDATION_INVENTORIES] == []
    assert _admitted(row) == {}


# --- misbehaviour never releases a candidate ---


def test_an_omitted_answer_keeps_the_candidate_protected() -> None:
    row = _run(_two_anas(), lambda t, c: [EntityDecision(id=c[0].id, decision="drop")])
    admitted = _admitted(row)
    assert admitted["o2"][:2] == (AdmissionStatus.fallback_protected, AdmissionReason.missing_decision_fallback)


def test_a_foreign_answer_is_ignored_and_the_candidates_stay_protected(caplog: pytest.LogCaptureFixture) -> None:
    row = _run(_two_anas(), lambda t, c: [EntityDecision(id="Ana", decision="drop")])
    with caplog.at_level(logging.WARNING):
        admitted = _admitted(row)
    assert {status for status, *_ in admitted.values()} == {AdmissionStatus.fallback_protected}
    assert "ignored 1 entries with unknown aliases" in caplog.text


def test_duplicate_answers_fail_the_row() -> None:
    with pytest.raises(CallerValidatorError, match=CALLER_VALIDATOR_DUPLICATE_ANSWERS):
        _run(
            _two_anas(),
            lambda t, c: [EntityDecision(id=c[0].id, decision="keep"), EntityDecision(id=c[0].id, decision="drop")],
        )


def test_an_exception_fails_the_row_without_its_text() -> None:
    def boom(text: str, candidates: Any) -> Any:
        raise RuntimeError(f"cannot judge {SECRET}")

    with pytest.raises(CallerValidatorError) as raised:
        _run(_two_anas(), boom)
    assert str(raised.value) == CALLER_VALIDATOR_RAISED
    assert raised.value.__cause__ is None and raised.value.__context__ is None


@pytest.mark.parametrize(
    "returned",
    [None, "keep", [{"id": "c1", "decision": "keep"}], {"c1": "keep"}],
    ids=["none", "string", "dicts", "mapping"],
)
def test_a_return_value_that_is_not_decisions_fails_the_row(returned: Any) -> None:
    with pytest.raises(CallerValidatorError, match=CALLER_VALIDATOR_INVALID_RETURN):
        _run(_two_anas(), lambda t, c: returned)


def test_an_async_validator_fails_the_row() -> None:
    async def later(text: str, candidates: Any) -> list[EntityDecision]:
        return []

    with pytest.raises(CallerValidatorError, match=CALLER_VALIDATOR_INVALID_RETURN):
        _run(_two_anas(), later)


# --- through the real DataDesigner run ---

_DETECTOR = "scripted-detector"
_VALIDATOR = "scripted-validator"
_AUGMENTER = "scripted-augmenter"
_E2E_TEXT = "Ana met Bo."
_DETECTOR_REPLY = json.dumps(
    {
        "entities": [
            {"text": "Ana", "label": "first_name", "start": 0, "end": 3, "score": 0.9},
            {"text": "Bo", "label": "first_name", "start": 8, "end": 10, "score": 0.9},
        ]
    }
)


@pytest.fixture
def script() -> dict[str, list[str]]:
    return {
        _DETECTOR: [_DETECTOR_REPLY],
        _AUGMENTER: ['```json\n{"entities": []}\n```'],
        _VALIDATOR: ["unused"],
    }


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch, script: dict[str, list[str]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    MESSAGE_COUNTS.clear()

    def create_model_client(model_config: ModelConfig, *args: Any, **kwargs: Any) -> ScriptedClient:
        return ScriptedClient(model_config.alias, script, counts)

    monkeypatch.setattr(client_factory, "create_model_client", create_model_client)
    return counts


def _detect(
    tmp_path: Path,
    respond: Any,
    *,
    policy: AugmenterValues | None = None,
    text: str = _E2E_TEXT,
    others: tuple[str, ...] = (OTHER_TEXT,),
):
    global answer
    answer = respond
    selection = DetectionModelSelection(
        entity_detector=_DETECTOR,
        entity_validator=[_VALIDATOR],
        entity_augmenter=_AUGMENTER,
        latent_detector=_AUGMENTER,
    )
    adapter = NddAdapter(data_designer=DataDesigner(artifact_path=tmp_path, model_providers=[PROVIDER]))
    return EntityDetectionWorkflow(adapter=adapter).detect_and_validate_entities(
        pd.DataFrame({COL_TEXT: [text, *others]}),
        options=Detect(validator=Scripted(), augmenter_values=policy).resolve(),
        context=detection_context([model(_DETECTOR), model(_VALIDATOR), model(_AUGMENTER)], selection),
    )


def _values(result: Any) -> list[str]:
    entities = result.dataframe[COL_DETECTED_ENTITIES].iloc[0]["entities"]
    return sorted(entity["value"] for entity in entities)


def test_a_run_keeps_and_drops_by_the_callers_answers_and_calls_no_validator_model(
    tmp_path: Path, scripted: dict[str, int]
) -> None:
    result = _detect(
        tmp_path,
        lambda t, c: [EntityDecision(id=x.id, decision="keep" if x.value == "Ana" else "drop") for x in c],
    )
    assert result.failed_records == []
    assert _values(result) == ["Ana"]
    assert scripted[_VALIDATOR] == 0


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        (None, []),
        (AugmenterValues.VALIDATE, []),
        (AugmenterValues.PROTECT, ["Ana", "Ana", "Cy"]),
    ],
)
def test_a_caller_judges_detector_and_augmenter_candidates_together(
    tmp_path: Path,
    script: dict[str, list[str]],
    scripted: dict[str, int],
    policy: AugmenterValues | None,
    expected: list[str],
) -> None:
    script[_AUGMENTER] = [
        json.dumps(
            {
                "entities": [
                    {"value": "Ana", "label": "first_name", "context_before": "", "context_after": " met Bo."},
                    {"value": "Cy", "label": "first_name", "context_before": "Ana met ", "context_after": "."},
                ]
            }
        )
    ]
    result = _detect(
        tmp_path,
        lambda t, c: [EntityDecision(id=x.id, decision="drop") for x in c],
        policy=policy,
        text="Ana met Bo. Ana met Cy.",
    )
    assert result.failed_records == []
    ((_, candidates),) = calls
    # The first Ana has the same span and label from both sources, so the detector's decision covers both.
    assert [(x.value, x.start, x.source) for x in candidates] == [
        ("Ana", 0, "initial_detector"),
        ("Bo", 8, "initial_detector"),
        ("Ana", 12, "augmenter"),
        ("Cy", 20, "augmenter"),
    ]
    assert _values(result) == expected
    assert scripted[_VALIDATOR] == 0


def test_a_caller_gets_an_augmenter_only_candidate_and_an_omitted_answer_keeps_it(
    tmp_path: Path, script: dict[str, list[str]], scripted: dict[str, int]
) -> None:
    script[_DETECTOR] = ['{"entities": []}']
    script[_AUGMENTER] = [
        '{"entities": [{"value": "Bo", "label": "first_name", "context_before": "Ana met ", "context_after": "."}]}'
    ]
    result = _detect(tmp_path, lambda t, c: [])
    assert result.failed_records == []
    ((_, (candidate,)),) = calls
    assert (candidate.value, candidate.source) == ("Bo", "augmenter")
    assert _values(result) == ["Bo"]
    assert scripted[_VALIDATOR] == 0


def test_a_run_keeps_an_unanswered_candidate(tmp_path: Path, scripted: dict[str, int]) -> None:
    result = _detect(tmp_path, lambda t, c: [EntityDecision(id=x.id, decision="drop") for x in c if x.value == "Bo"])
    assert result.failed_records == []
    assert _values(result) == ["Ana"]


class _RaisingSequence(Sequence[EntityDecision]):
    """A Sequence whose every access raises with the marker in its message."""

    def __len__(self) -> int:
        raise RuntimeError(f"len {SECRET}")

    def __getitem__(self, index: Any) -> Any:
        raise RuntimeError(f"get {SECRET}")

    def __iter__(self) -> Iterator[EntityDecision]:
        raise RuntimeError(f"iter {SECRET}")


def _constructed(candidate_id: str, **fields: Any) -> EntityDecision:
    """An EntityDecision built without validation, so it passes isinstance but holds an invalid field."""
    values: dict[str, Any] = {"id": candidate_id, "decision": "keep", "label": None, "score": None, **fields}
    return EntityDecision.model_construct(None, **values)


@pytest.mark.parametrize(
    ("respond", "reason"),
    [
        (lambda t, c: (_ for _ in ()).throw(RuntimeError(SECRET)), "raised an exception"),
        (lambda t, c: [EntityDecision(id=c[0].id, decision="keep")] * 2, "more than once"),
        (lambda t, c: SECRET, "did not return a sequence of EntityDecision"),
        (lambda t, c: _RaisingSequence(), "did not return a sequence of EntityDecision"),
        (lambda t, c: [_constructed(c[0].id, decision=SECRET)], "did not return a sequence of EntityDecision"),
        (lambda t, c: [_constructed(c[0].id, score=SECRET)], "did not return a sequence of EntityDecision"),
    ],
    ids=["raises", "duplicate", "invalid", "raising-sequence", "unvalidated-decision", "unvalidated-score"],
)
def test_a_misbehaving_validator_fails_the_record_with_a_fixed_reason(
    tmp_path: Path,
    scripted: dict[str, int],
    respond: Any,
    reason: str,
    capfd: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    result = _detect(tmp_path, respond)
    assert list(result.dataframe[COL_TEXT]) == [OTHER_TEXT]
    (failed,) = result.failed_records
    assert failed.step == "entity-detection"
    assert reason in failed.reason and "No text from this record was released" in failed.reason
    assert SECRET not in failed.reason
    captured = capfd.readouterr()
    assert SECRET not in captured.err + captured.out
    assert not [record for record in caplog.records if SECRET in record.getMessage()]


@pytest.mark.parametrize(
    "respond",
    [
        lambda t, c: _RaisingSequence(),
        lambda t, c: [_constructed(c[0].id, decision=SECRET)],
        lambda t, c: [_constructed(c[0].id, score=SECRET)],
    ],
    ids=["raising-sequence", "unvalidated-decision", "unvalidated-score"],
)
def test_reading_a_bad_return_fails_with_a_fixed_error_and_no_chain(respond: Any) -> None:
    with pytest.raises(CallerValidatorError) as raised:
        _run(_two_anas(), respond)
    assert str(raised.value) == CALLER_VALIDATOR_INVALID_RETURN
    assert raised.value.__context__ is None and raised.value.__cause__ is None


# --- run metadata ---


def test_run_metadata_records_the_kind_and_no_llm_validation_chunks() -> None:
    detect = Detect(validator=Scripted())
    assert DetectionScope.of(detect.resolve()).augmenter_values is AugmenterValues.VALIDATE
    caller = _detect_config_metadata(detect)
    assert caller["augmenter_values"] == "validate"
    assert _detect_config_metadata(Detect())["augmenter_values"] == "protect"
    assert caller["validator_kind"] == "custom"
    assert caller["validation_max_entities_per_call"] is None
    assert _detect_config_metadata(Detect())["validator_kind"] == "llm"
    assert _validation_chunk_count(5, validation_max_entities_per_call=None) == 0
    assert _validation_chunk_count(5, validation_max_entities_per_call=2) == 3


# --- logging and the validator registry ---


class _BrokenHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        raise OSError("handler broke")


def test_a_failing_log_handler_neither_leaks_the_exception_text_nor_replaces_the_error(
    capfd: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    def boom(text: str, candidates: Any) -> Any:
        raise RuntimeError(f"cannot judge {SECRET}")

    handler = _BrokenHandler()
    target = logging.getLogger("anonymizer.engine.detection.caller_validation")
    target.addHandler(handler)
    try:
        with caplog.at_level(logging.WARNING), pytest.raises(CallerValidatorError) as raised:
            _run(_two_anas(), boom)
    finally:
        target.removeHandler(handler)
    assert str(raised.value) == CALLER_VALIDATOR_RAISED
    assert raised.value.__context__ is None
    captured = capfd.readouterr()
    assert SECRET not in captured.err + captured.out + caplog.text


class _Falsy(EntityValidator):
    def __bool__(self) -> bool:
        return False

    def __len__(self) -> int:
        return 0

    def validate_candidates(self, text: str, candidates: tuple[ValidationCandidate, ...]) -> list[EntityDecision]:
        return []


class _Slotted(EntityValidator):
    __slots__ = ()

    def validate_candidates(self, text: str, candidates: tuple[ValidationCandidate, ...]) -> list[EntityDecision]:
        return []


def test_a_falsy_validator_resolves() -> None:
    validator = _Falsy()
    assert resolve_caller_validator(register_caller_validator(validator)) is validator


def test_each_live_instance_gets_its_own_id_and_reregistering_is_stable() -> None:
    first, second = Scripted(), Scripted()
    first_id = register_caller_validator(first)
    assert register_caller_validator(first) == first_id
    assert register_caller_validator(second) != first_id
    assert resolve_caller_validator(first_id) is first
    copied = copy.deepcopy(first)
    copied_id = register_caller_validator(copied)
    assert copied_id != first_id
    assert resolve_caller_validator(copied_id) is copied


def test_a_validator_without_weakref_support_takes_the_strong_fallback() -> None:
    validator = _Slotted()
    validator_id = register_caller_validator(validator)
    assert resolve_caller_validator(validator_id) is validator


def test_a_collected_validator_is_not_registered() -> None:
    validator_id = register_caller_validator(Scripted())
    gc.collect()
    with pytest.raises(ValueError, match="not registered"):
        resolve_caller_validator(validator_id)


def test_a_failing_log_handler_still_gives_the_fixed_failed_record(
    tmp_path: Path, scripted: dict[str, int], capfd: pytest.CaptureFixture[str]
) -> None:
    def boom(text: str, candidates: Any) -> Any:
        raise RuntimeError(f"cannot judge {SECRET}")

    handler = _BrokenHandler()
    target = logging.getLogger("anonymizer.engine.detection.caller_validation")
    target.addHandler(handler)
    try:
        result = _detect(tmp_path, boom)
    finally:
        target.removeHandler(handler)
    (failed,) = result.failed_records
    assert "raised an exception" in failed.reason
    captured = capfd.readouterr()
    assert SECRET not in captured.err + captured.out


@pytest.mark.parametrize(
    ("respond", "reason"),
    [
        (lambda t, c: (_ for _ in ()).throw(RuntimeError(SECRET)), "raised an exception"),
        (lambda t, c: [EntityDecision(id=c[0].id, decision="keep")] * 2, "more than once"),
        (lambda t, c: None, "did not return a sequence of EntityDecision"),
    ],
    ids=["raises", "duplicate", "invalid"],
)
@pytest.mark.parametrize("size", [1, 2])
def test_all_caller_failures_still_report_each_record(
    tmp_path: Path, scripted: dict[str, int], respond: Any, reason: str, size: int
) -> None:
    result = _detect(tmp_path, respond, others=(_E2E_TEXT,) * (size - 1))
    assert result.dataframe.empty
    assert len(result.failed_records) == size
    assert len({record.record_id for record in result.failed_records}) == size
    for record in result.failed_records:
        assert record.step == "entity-detection"
        assert reason in record.reason and "No text from this record was released" in record.reason
        assert SECRET not in record.reason
    assert len(calls) == size
    assert scripted[_VALIDATOR] == 0
