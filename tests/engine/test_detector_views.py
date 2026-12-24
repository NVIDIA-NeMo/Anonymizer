# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The detector called once per view of a long Record, through the real DataDesigner run with a scripted model."""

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
from data_designer.engine.models.clients.errors import ProviderError, ProviderErrorKind
from data_designer.engine.models.clients.types import AssistantMessage, ChatCompletionRequest, ChatCompletionResponse
from data_designer.interface import DataDesigner
from pydantic import ValidationError

from anonymizer.config.anonymizer_config import DEFAULT_DETECTOR_VIEW_CHARS, Detect
from anonymizer.config.models import DetectionModelSelection
from anonymizer.engine.constants import (
    COL_AUGMENTATION_ATTEMPTS,
    COL_DETECTED_ENTITIES,
    COL_DETECTOR_VIEW_ATTEMPTS,
    COL_RAW_DETECTED,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.detection.view_calls import ViewCallError, ViewOutcome, ViewReplyError, call_per_view, view_trace
from anonymizer.engine.detection.views import (
    ViewRange,
    parse_raw_entities,
    shift_view_entities,
    split_views,
    view_overlap_chars,
)
from anonymizer.engine.errors import AnonymizerWorkflowError
from anonymizer.engine.ndd.adapter import NddAdapter
from anonymizer.engine.ndd.context_budget import DeploymentBudget, deployment_budgets
from tests.conftest import detection_context
from tests.scripted_models import PROVIDER, model

_DETECTOR = "scripted-detector"
_VALIDATOR = "scripted-validator"
_AUGMENTER = "scripted-augmenter"
_NAME = re.compile(r"Person\d{3}")
_VIEW_CHARS = 1000
_SHORT = "Person001 wrote to Person002."


def _long_text(lines: int = 60) -> str:
    return "".join(f"Line {n:03d}: a note that mentions Person{n:03d} in passing today.\n" for n in range(lines))


# --- the per-view helper -----------------------------------------------------------------------------------------------


def _views(count: int) -> list[ViewRange]:
    return [
        ViewRange(index=i, read_start=i * 10, read_end=i * 10 + 10, own_start=i * 10, own_end=i * 10 + 10)
        for i in range(count)
    ]


def test_one_call_per_view_gathered_in_view_order() -> None:
    calls: list[int] = []

    async def call(view: ViewRange) -> int:
        calls.append(view.index)
        await asyncio.sleep(0.001 * (5 - view.index))  # later views finish first
        return view.index * 2

    outcomes = asyncio.run(call_per_view(_views(5), call, step="s", max_parallel=5))

    assert sorted(calls) == [0, 1, 2, 3, 4]
    assert [(o.view.index, o.value, o.attempts) for o in outcomes] == [(i, i * 2, 1) for i in range(5)]


def test_a_failed_view_is_called_again() -> None:
    tries: dict[int, int] = defaultdict(int)

    async def call(view: ViewRange) -> int:
        tries[view.index] += 1
        if view.index == 1 and tries[1] == 1:
            raise ViewReplyError("ValueError")
        return view.index

    outcomes = asyncio.run(call_per_view(_views(3), call, step="s"))

    assert [o.attempts for o in outcomes] == [1, 2, 1]


def test_a_view_failing_every_attempt_names_the_step_and_view_only() -> None:
    async def call(view: ViewRange) -> int:
        if view.index == 2:
            raise ViewReplyError("JSONDecodeError")
        return 0

    with pytest.raises(ViewCallError) as raised:
        asyncio.run(call_per_view(_views(4), call, step="detector"))

    assert str(raised.value) == "detector: view 3 of 4 failed after 2 attempt(s) (ViewReplyError)"
    assert raised.value.attempts == 2


def test_any_other_error_is_not_retried_and_propagates_unchanged() -> None:
    calls: list[int] = []
    error = ProviderError(ProviderErrorKind.TIMEOUT, "timed out")

    async def call(view: ViewRange) -> int:
        calls.append(view.index)
        if view.index == 1:
            raise error
        await asyncio.sleep(0.05)
        return 0

    with pytest.raises(ProviderError) as raised:
        asyncio.run(call_per_view(_views(3), call, step="detector", max_parallel=3))

    assert raised.value is error
    assert calls.count(1) == 1


def test_a_reply_that_is_not_the_detector_shape_raises() -> None:
    assert parse_raw_entities('{"entities": [{"start": 1}, 3]}') == [{"start": 1}]
    with pytest.raises(ValueError, match="entities list"):
        parse_raw_entities("[]")
    with pytest.raises(ValueError):
        parse_raw_entities("not json")


# --- the setting -------------------------------------------------------------------------------------------------------


def test_view_size_default_and_derived_overlap() -> None:
    assert Detect().detector_view_chars == DEFAULT_DETECTOR_VIEW_CHARS == 8000
    assert Detect().resolve().detector_view_chars == 8000
    assert view_overlap_chars(8000) == 800
    # The derived overlap always satisfies the split's rule (overlap * 2 < size), so no setting can fail it at run time.
    for size in (1000, 1001, 8000, 123_457):
        assert view_overlap_chars(size) * 2 < size
        split_views("x " * size, max_chars=size, overlap_chars=view_overlap_chars(size))


def test_view_size_none_never_splits_and_is_the_only_non_number() -> None:
    assert Detect(detector_view_chars=None).resolve().detector_view_chars is None
    with pytest.raises(ValidationError, match="detector_view_chars"):
        Detect(detector_view_chars="big")


@pytest.mark.parametrize("value", [0, -1, 999])
def test_view_size_below_the_minimum_is_rejected(value: int) -> None:
    with pytest.raises(ValidationError, match="detector_view_chars"):
        Detect(detector_view_chars=value)


# --- end to end through DataDesigner -----------------------------------------------------------------------------------


def _selection() -> DetectionModelSelection:
    return DetectionModelSelection(
        entity_detector=_DETECTOR,
        entity_validator=[_VALIDATOR],
        entity_augmenter=_AUGMENTER,
        latent_detector=_AUGMENTER,
    )


def _prompt(request: ChatCompletionRequest) -> str:
    content = request.messages[-1]["content"]
    if isinstance(content, list):
        return "".join(part["text"] for part in content if part.get("type") == "text")
    return str(content)


class _Client:
    """The detector spans every PersonNNN in the text it is sent; ``fail`` maps a marker to (times, kind): each
    distinct prompt holding the marker gets that failure ``times`` times before it is answered. Kind "garbage"
    answers non-JSON; "timeout" and "auth" raise the provider error. The validator keeps every candidate; the augmenter adds
    none, or is refused for context width on every call when ``fail`` has the key "augmenter"."""

    def __init__(self, alias: str, log: dict[str, list[str]], fail: dict[str, tuple[int, str]]) -> None:
        self._alias = alias
        self._log = log
        self._fail = fail

    def _reply(self, request: ChatCompletionRequest) -> str:
        prompt = _prompt(request)
        if self._alias == _DETECTOR:
            self._log[_DETECTOR].append(prompt)
            for marker, (times, kind) in self._fail.items():
                if marker in prompt and self._log[_DETECTOR].count(prompt) <= times:
                    if kind == "garbage":
                        return f"not json near {marker}"
                    provider_kind = ProviderErrorKind.TIMEOUT if kind == "timeout" else ProviderErrorKind.AUTHENTICATION
                    raise ProviderError(provider_kind, f"scripted failure near {marker}")
            return json.dumps(
                {
                    "entities": [
                        {"text": m.group(), "label": "first_name", "start": m.start(), "end": m.end(), "score": 0.9}
                        for m in _NAME.finditer(prompt)
                    ]
                }
            )
        if self._alias == _VALIDATOR:
            ids = re.findall(r"'id': '([^']+)', 'conflict_group_id'", json.dumps(request.messages, default=str))
            return json.dumps(
                {"decisions": [{"id": i, "decision": "keep", "proposed_label": None, "reason": "t"} for i in ids]}
            )
        if "augmenter" in self._fail:
            raise ProviderError(ProviderErrorKind.CONTEXT_WINDOW_EXCEEDED, "scripted failure in the augmenter")
        return '```json\n{"entities": []}\n```'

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
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    texts: list[str],
    *,
    fail: dict[str, tuple[int, str]] | None = None,
    view_chars: int | None = _VIEW_CHARS,
) -> tuple[Any, dict[str, list[str]]]:
    log: dict[str, list[str]] = defaultdict(list)
    failures = dict(fail or {})

    def create_model_client(model_config: ModelConfig, *args: Any, **kwargs: Any) -> _Client:
        return _Client(model_config.alias, log, failures)

    monkeypatch.setattr(client_factory, "create_model_client", create_model_client)
    adapter = NddAdapter(data_designer=DataDesigner(artifact_path=tmp_path, model_providers=[PROVIDER]))
    frame = pd.DataFrame({COL_TEXT: texts, RECORD_ID_COLUMN: [f"r{i}" for i in range(len(texts))]})
    result = EntityDetectionWorkflow(adapter=adapter).detect_and_validate_entities(
        frame,
        options=Detect(entity_labels=["first_name"], detector_view_chars=view_chars).resolve(),
        context=detection_context([model(_DETECTOR), model(_VALIDATOR), model(_AUGMENTER)], _selection()),
    )
    return result, log


def _found(result: Any, row: int) -> list[tuple[str, int, int]]:
    entities = result.dataframe[COL_DETECTED_ENTITIES].iloc[row]["entities"]
    return sorted((e["value"], e["start_position"], e["end_position"]) for e in entities)


def test_a_record_at_or_under_the_view_size_makes_one_call_and_publishes_the_reply_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, log = _run(tmp_path, monkeypatch, [_SHORT])

    assert result.failed_records == []
    assert log[_DETECTOR] == [_SHORT]  # the whole text, as the plain detector column sends it
    expected_reply = json.dumps(
        {
            "entities": [
                {"text": "Person001", "label": "first_name", "start": 0, "end": 9, "score": 0.9},
                {"text": "Person002", "label": "first_name", "start": 19, "end": 28, "score": 0.9},
            ]
        }
    )
    assert result.dataframe[COL_RAW_DETECTED].iloc[0] == expected_reply
    assert list(result.dataframe[COL_DETECTOR_VIEW_ATTEMPTS].iloc[0]) == [1]


def test_n_views_make_n_calls_and_offsets_land_on_the_record_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = _long_text()
    views = split_views(text, max_chars=_VIEW_CHARS, overlap_chars=view_overlap_chars(_VIEW_CHARS))
    assert len(views) > 3

    result, log = _run(tmp_path, monkeypatch, [text])

    assert result.failed_records == []
    assert sorted(log[_DETECTOR]) == sorted(text[v.read_start : v.read_end] for v in views)
    expected = sorted((m.group(), m.start(), m.end()) for m in _NAME.finditer(text))
    assert _found(result, 0) == expected
    assert all(text[start:end] == value for value, start, end in _found(result, 0))
    assert list(result.dataframe[COL_DETECTOR_VIEW_ATTEMPTS].iloc[0]) == [1] * len(views)


def test_a_failing_view_is_retried_and_the_record_releases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = _long_text()
    views = split_views(text, max_chars=_VIEW_CHARS, overlap_chars=view_overlap_chars(_VIEW_CHARS))
    # A marker only the third view's own range holds.
    marker = next(
        f"Line {n:03d}:" for n in range(60) if f"Line {n:03d}:" in text[views[2].own_start : views[2].own_end]
    )
    marker_views = [v.index for v in views if marker in text[v.read_start : v.read_end]]

    result, log = _run(tmp_path, monkeypatch, [text], fail={marker: (1, "garbage")})

    assert result.failed_records == []
    assert len(log[_DETECTOR]) == len(views) + len(marker_views)
    attempts = list(result.dataframe[COL_DETECTOR_VIEW_ATTEMPTS].iloc[0])
    assert [i for i, a in enumerate(attempts) if a == 2] == marker_views
    reads = json.loads(result.dataframe[f"{COL_DETECTOR_VIEW_ATTEMPTS}__reads"].iloc[0])
    assert [(r["index"], r["attempt"]) for r in reads] == [
        (i, attempt) for i, n in enumerate(attempts) for attempt in range(1, n + 1)
    ]
    assert [r["index"] for r in reads if not r["answered"]] == marker_views
    assert all(not r["support"] for r in reads if not r["answered"])
    assert {i for r in reads for i in r["support"]} == set(range(len(_NAME.findall(text))))
    assert _found(result, 0) == sorted((m.group(), m.start(), m.end()) for m in _NAME.finditer(text))


def test_a_view_failing_every_attempt_fails_the_record_with_no_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = _long_text()
    marker = "Line 030:"

    result, _ = _run(tmp_path, monkeypatch, [text, _SHORT], fail={marker: (100, "garbage")})

    assert [f.record_id for f in result.failed_records] == ["r0"]
    failed = result.failed_records[0]
    assert COL_RAW_DETECTED in failed.reason
    for leak in (marker, "Person030", "scripted failure", text[:40]):
        assert leak not in failed.reason and leak not in failed.step
    assert _found(result, 0) == [("Person001", 0, 9), ("Person002", 19, 28)]


def test_a_batch_of_only_long_records_whose_view_fails_every_attempt_returns_failed_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = _long_text()
    marker = "Line 030:"

    result, _ = _run(tmp_path, monkeypatch, [text], fail={marker: (100, "garbage")})

    assert [(f.record_id, f.step) for f in result.failed_records] == [("r0", "entity-detection")]
    failed = result.failed_records[0]
    assert COL_RAW_DETECTED in failed.reason
    for leak in (marker, "Person030", "scripted failure", text[:40]):
        assert leak not in failed.reason and leak not in failed.step
    assert len(result.dataframe) == 0


def test_an_augmenter_request_over_the_context_width_fails_a_lone_record_instead_of_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the model refuses a single augmenter view for context width and the
    record is the only one in the run, the record fails; the run does not raise."""
    text = _long_text()

    result, _ = _run(tmp_path, monkeypatch, [text], fail={"augmenter": (100, "context")})

    assert [(f.record_id, f.step) for f in result.failed_records] == [("r0", "entity-detection")]
    failed = result.failed_records[0]
    assert "context width" in failed.reason
    for leak in ("Person030", "scripted failure", text[:40]):
        assert leak not in failed.reason and leak not in failed.step
    assert len(result.dataframe) == 0


def test_a_provider_error_in_a_view_of_a_batch_of_only_long_records_still_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(AnonymizerWorkflowError):
        _run(tmp_path, monkeypatch, [_long_text()], fail={"Line 030:": (100, "auth")})


def test_a_malformed_reply_on_a_short_record_retries_and_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result, log = _run(tmp_path, monkeypatch, [_SHORT], fail={"Person001": (100, "garbage")})

    assert [f.record_id for f in result.failed_records] == ["r0"]
    assert len(log[_DETECTOR]) == 2
    assert result.dataframe.empty


@pytest.mark.parametrize(
    ("kind", "calls", "reason"),
    [
        ("timeout", 3, "The model request timed out"),
        ("auth", 1, "The API key is invalid or expired"),
    ],
)
def test_a_provider_error_on_a_short_record_is_handled_as_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, calls: int, reason: str
) -> None:
    """Main's plain detector column: TIMEOUT is retried by the scheduler (3 calls), AUTHENTICATION is not (1)."""
    result, log = _run(tmp_path, monkeypatch, [_SHORT, "Nothing here."], fail={"Person001": (100, kind)})

    assert len([p for p in log[_DETECTOR] if "Person001" in p]) == calls
    assert [f.record_id for f in result.failed_records] == ["r0"]
    assert f"{COL_RAW_DETECTED}: {reason}" in result.failed_records[0].reason
    assert "scripted failure" not in result.failed_records[0].reason


def test_a_provider_error_in_one_view_reaches_the_scheduler_unwrapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _run(tmp_path, monkeypatch, [_long_text(), "Nothing here."], fail={"Line 030:": (100, "auth")})

    assert [f.record_id for f in result.failed_records] == ["r0"]
    assert "The API key is invalid or expired" in result.failed_records[0].reason


def test_a_value_shorter_than_a_fifth_of_the_view_size_is_read_whole() -> None:
    size = 1009  # not divisible by 10
    overlap = view_overlap_chars(size)
    assert overlap == 101 and overlap * 2 < size
    longest = -(-size // 5) - 1  # the longest value shorter than a fifth of the size
    text = "".join(("a" * (n % 7 + 1)) + " " for n in range(2000))
    views = split_views(text, max_chars=size, overlap_chars=overlap)
    for start in range(0, len(text) - longest, 37):
        end = start + longest
        kept = [
            v
            for v in views
            if v.read_start <= start
            and end <= v.read_end
            and shift_view_entities(
                v, [{"start": start - v.read_start, "end": end - v.read_start}], text_length=len(text)
            )[0]
        ]
        assert kept, (start, end)


def test_duplicate_view_reply_cannot_cover_another_read() -> None:
    views = _views(2)
    first = ViewOutcome(views[0], None, 2)
    with pytest.raises(ValueError, match="original read plan"):
        view_trace(views, [first, first], [[], []])


@pytest.mark.parametrize("alias", [_DETECTOR, _AUGMENTER])
def test_deployment_limit_replans_before_dispatch_and_preserves_coordinates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alias: str
) -> None:
    text = _long_text(51)
    planned: list[int] = []
    sent: list[str] = []
    reply = _Client._reply

    def count(request: ChatCompletionRequest) -> int:
        lines = len(re.findall(r"Line \d{3}:", _prompt(request)))
        planned.append(lines)
        return 1000 * lines

    def observe(self: _Client, request: ChatCompletionRequest) -> str:
        if self._alias == alias:
            sent.append(_prompt(request))
        return reply(self, request)

    monkeypatch.setattr(_Client, "_reply", observe)
    budget = DeploymentBudget(window=25_000, count_prompt=count, reply_tokens=64)
    with deployment_budgets({alias: budget}):
        result, _ = _run(tmp_path, monkeypatch, [text], view_chars=2000)
    assert not result.failed_records
    assert max(planned) > 25
    expected = split_views(text, max_chars=1000, overlap_chars=view_overlap_chars(1000))
    assert len(sent) == len(expected) > 1
    assert expected[-1].read_end - expected[-1].read_start < 1000
    column = f"{COL_DETECTOR_VIEW_ATTEMPTS}__reads" if alias == _DETECTOR else COL_AUGMENTATION_ATTEMPTS
    reads = json.loads(result.dataframe[column].iloc[0])
    assert [(r["index"], r["read_start"], r["read_end"], r["own_start"], r["own_end"]) for r in reads] == [
        (v.index, v.read_start, v.read_end, v.own_start, v.own_end) for v in expected
    ]
    for v in expected:
        assert sum(text[v.read_start : v.read_end] in prompt for prompt in sent) == 1
    assert _found(result, 0) == [(m.group(), m.start(), m.end()) for m in _NAME.finditer(text)]


@pytest.mark.parametrize("alias", [_DETECTOR, _AUGMENTER, _VALIDATOR])
@pytest.mark.parametrize("view_chars", [None, _VIEW_CHARS])
def test_refused_request_is_not_sent_and_only_its_record_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alias: str, view_chars: int | None
) -> None:
    marker = "Person777"
    blocked = f"{marker} arrived."
    sent: list[str] = []
    reply = _Client._reply

    def count(request: ChatCompletionRequest) -> int:
        return 200_000 if marker in _prompt(request) else 100

    def observe(self: _Client, request: ChatCompletionRequest) -> str:
        if self._alias == alias:
            sent.append(_prompt(request))
        return reply(self, request)

    monkeypatch.setattr(_Client, "_reply", observe)
    budget = DeploymentBudget(window=100_000, count_prompt=count, reply_tokens=64)
    with deployment_budgets({alias: budget}):
        result, _ = _run(tmp_path, monkeypatch, [blocked, _SHORT], view_chars=view_chars)
    assert [failed.record_id for failed in result.failed_records] == ["r0"]
    assert marker not in result.failed_records[0].reason
    assert len(sent) == 1 and marker not in sent[0]
    assert _found(result, 0) == [("Person001", 0, 9), ("Person002", 19, 28)]


def test_validator_budget_splits_inventory_before_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reply = _Client._reply
    sent: list[int] = []
    planned: list[int] = []

    def members(request: ChatCompletionRequest) -> int:
        return _prompt(request).count("'conflict_group_id'")

    def count(request: ChatCompletionRequest) -> int:
        planned.append(members(request))
        return 100_000 * planned[-1]

    def observe(self: _Client, request: ChatCompletionRequest) -> str:
        if self._alias == _VALIDATOR:
            sent.append(members(request))
        return reply(self, request)

    monkeypatch.setattr(_Client, "_reply", observe)
    budget = DeploymentBudget(window=150_000, count_prompt=count, reply_tokens=64)
    with deployment_budgets({_VALIDATOR: budget}):
        result, _ = _run(tmp_path, monkeypatch, [_SHORT])
    assert not result.failed_records and max(planned) == 2
    assert sent == [1, 1]
    assert _found(result, 0) == [("Person001", 0, 9), ("Person002", 19, 28)]


@pytest.mark.parametrize("offset, support", [(780, (0,)), (820, (0, 1))])
def test_public_read_support_keeps_actual_overlaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offset: int, support: tuple[int, ...]
) -> None:
    from anonymizer.engine.detection.origins import read_origins

    text = "x " * (offset // 2) + "Person001" + " y" * 250
    result, log = _run(tmp_path, monkeypatch, [text])
    assert len(log[_DETECTOR]) == 2
    assert _found(result, 0) == [("Person001", offset, offset + 9)]
    (index,) = read_origins(result.dataframe)
    (reads,) = index.values()
    assert tuple(r.view.index for r in reads if r.view is not None) == support
    assert all(r.attempt == 1 and r.stage == "detector" for r in reads)


@pytest.mark.parametrize("support", [(0,), (1,), (0, 1)])
def test_observation_preserves_only_supporting_reads_across_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, support: tuple[int, ...]
) -> None:
    import anonymizer as a

    text = "x " * 410 + "Person001" + " y" * 250
    calls: list[str] = []
    log: dict[str, list[str]] = defaultdict(list)

    class Client(_Client):
        def _reply(self, request: ChatCompletionRequest) -> str:
            calls.append(self._alias)
            answer = super()._reply(request)
            if self._alias == _DETECTOR:
                index = int("x " * 200 not in _prompt(request))
                if index not in support:
                    return '{"entities": []}'
            return answer

    def create(model_config: ModelConfig, *args: Any, **kwargs: Any) -> Client:
        return Client(model_config.alias, log, {})

    monkeypatch.setattr(client_factory, "create_model_client", create)
    sdk = a.Anonymizer(data_designer=DataDesigner(artifact_path=tmp_path, model_providers=[PROVIDER]))
    monkeypatch.setattr(sdk, "_model_configs", [model(name) for name in (_DETECTOR, _VALIDATOR, _AUGMENTER)])
    monkeypatch.setattr(sdk._selected_models, "detection", _selection())
    data = a.bind([{"id": 1, "body": text}], fields=["body"])
    plan = data.detect(a.Detect(entity_labels=["first_name"], detector_view_chars=_VIEW_CHARS))
    observed = sdk.execute(plan)
    assert isinstance(observed, a.Observation)
    source = observed.field(1, "body")
    assert isinstance(source, a.ObservedField)
    assert calls.count(_DETECTOR) == calls.count(_AUGMENTER) == 2
    before = tuple(calls)
    assessed = sdk.execute(plan.assess(lambda item: item.coverage), observation=observed)
    protected = sdk.execute(plan.replace(a.Redact()), observation=observed)
    assert tuple(calls) == before
    assert protected.released[1]["body"] == text.replace("Person001", "[REDACTED_FIRST_NAME]")
    for field in (source, assessed.field(1, "body"), protected.field(1, "body")):
        (mention,) = field.mentions
        assert mention.datum == data.datum(1, "body")
        assert (mention.span.start, mention.span.end) == (820, 829)
        reads = field.origins(mention)
        assert tuple(r.view.index for r in reads if r.view is not None) == support
        assert all(r.stage == "detector" and r.attempt == 1 for r in reads)


def test_trimmed_overlap_has_one_observation_with_the_best_score_and_both_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anonymizer.engine.detection.origins import read_origins

    text = "x " * 410 + "Person001" + " y" * 250
    original = _Client._reply

    def reply(self: _Client, request: ChatCompletionRequest) -> str:
        response = original(self, request)
        if self._alias != _DETECTOR:
            return response
        (report,) = json.loads(response)["entities"]
        if report["start"] < 100:  # The second read includes the surrounding spaces in the offsets.
            report.update(start=report["start"] - 1, end=report["end"] + 1, score="0.98")
        return json.dumps({"entities": [report]})

    monkeypatch.setattr(_Client, "_reply", reply)
    result, _ = _run(tmp_path, monkeypatch, [text])
    assert not result.failed_records
    (raw,) = json.loads(result.dataframe[COL_RAW_DETECTED].iloc[0])["entities"]
    assert (raw["start"], raw["end"], raw["score"]) == (819, 830, "0.98")
    assert _found(result, 0) == [("Person001", 820, 829)]
    (entity,) = result.dataframe[COL_DETECTED_ENTITIES].iloc[0]["entities"]
    assert entity["score"] == 0.98
    (index,) = read_origins(result.dataframe)
    (reads,) = index.values()
    assert [r.view.index for r in reads if r.view is not None] == [0, 1]
