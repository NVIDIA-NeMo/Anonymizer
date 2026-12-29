# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A detector reply that does not parse, through the real DataDesigner run with a scripted model."""

from __future__ import annotations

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

from anonymizer.config.anonymizer_config import Detect
from anonymizer.config.models import DetectionModelSelection
from anonymizer.config.regex import RegexRule
from anonymizer.engine.constants import COL_DETECTED_ENTITIES, COL_RAW_DETECTED, COL_TEXT, RECORD_ID_COLUMN
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.detection.detector_reply import DetectorReplyError, validate_detector_reply
from anonymizer.engine.ndd.adapter import NddAdapter
from tests.conftest import detection_context
from tests.scripted_models import PROVIDER, model

_DETECTOR = "scripted-detector"
_VALIDATOR = "scripted-validator"
_AUGMENTER = "scripted-augmenter"
_NAME = re.compile(r"Person\d{3}")
_SHORT = "Person001 wrote to Person002."
_CONTROL = "Person003 called."
_LONG = "".join(f"Line {n:03d}: a note that mentions Person{n:03d} in passing today.\n" for n in range(200))

_MALFORMED = {
    "garbage": "not json near Person001",
    "empty": "",
    "truncated": '{"entities": [{"text": "Person001", "label": "first_name", "st',
    "not_an_object": '[{"text": "Person001"}]',
    "entities_not_a_list": '{"entities": "Person001"}',
    "error_body": '{"detail": "GLiNER2 is not loaded"}',
}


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
    """The detector spans every PersonNNN in its text. ``fail`` maps a marker to (times, kind): a prompt holding the
    marker gets that failure ``times`` times before it is answered. A kind in ``_MALFORMED`` answers that reply;
    "timeout" and "auth" raise the provider error. The validator keeps every candidate; the augmenter adds none."""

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
                    if kind in _MALFORMED:
                        return _MALFORMED[kind]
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
    detect: Detect | None = None,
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
        options=(detect or Detect(entity_labels=["first_name"])).resolve(),
        context=detection_context([model(_DETECTOR), model(_VALIDATOR), model(_AUGMENTER)], _selection()),
    )
    return result, log


def _found(result: Any, record_id: str) -> list[tuple[str, int, int]]:
    row = result.dataframe.set_index(RECORD_ID_COLUMN).loc[record_id]
    return sorted((e["value"], e["start_position"], e["end_position"]) for e in row[COL_DETECTED_ENTITIES]["entities"])


def _spans(text: str) -> list[tuple[str, int, int]]:
    return sorted((m.group(), m.start(), m.end()) for m in _NAME.finditer(text))


def test_a_valid_reply_is_published_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result, log = _run(tmp_path, monkeypatch, [_SHORT])

    assert result.failed_records == []
    assert log[_DETECTOR] == [_SHORT]
    expected = json.dumps(
        {
            "entities": [
                {"text": "Person001", "label": "first_name", "start": 0, "end": 9, "score": 0.9},
                {"text": "Person002", "label": "first_name", "start": 19, "end": 28, "score": 0.9},
            ]
        }
    )
    assert result.dataframe[COL_RAW_DETECTED].iloc[0] == expected
    assert _found(result, "r0") == _spans(_SHORT)


@pytest.mark.parametrize("kind", sorted(_MALFORMED))
@pytest.mark.parametrize("text", [_SHORT, _LONG], ids=["short", "long"])
def test_a_reply_that_never_parses_fails_the_record_at_the_detector_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, text: str
) -> None:
    result, log = _run(tmp_path, monkeypatch, [text, _CONTROL], fail={"Person001": (100, kind)})

    assert len([p for p in log[_DETECTOR] if "Person001" in p]) == 2
    assert [f.record_id for f in result.failed_records] == ["r0"]
    failed = result.failed_records[0]
    assert COL_RAW_DETECTED in failed.reason
    for leak in ("Person001", "not json", text[:20]):
        assert leak not in failed.reason and leak not in failed.step
    assert list(result.dataframe[RECORD_ID_COLUMN]) == ["r1"]
    assert _found(result, "r1") == _spans(_CONTROL)


@pytest.mark.parametrize("kind", sorted(_MALFORMED))
def test_a_reply_that_parses_on_the_retry_publishes_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    result, log = _run(tmp_path, monkeypatch, [_SHORT, _CONTROL], fail={"Person001": (1, kind)})

    assert result.failed_records == []
    assert log[_DETECTOR].count(_SHORT) == 2
    assert _found(result, "r0") == _spans(_SHORT)
    assert _found(result, "r1") == _spans(_CONTROL)


@pytest.mark.parametrize(
    ("kind", "calls", "reason"),
    [
        ("timeout", 3, "The model request timed out"),
        ("auth", 1, "The API key is invalid or expired"),
    ],
)
def test_a_provider_error_keeps_its_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, calls: int, reason: str
) -> None:
    """TIMEOUT is retried by the scheduler (3 calls) and AUTHENTICATION is not (1), as before."""
    result, log = _run(tmp_path, monkeypatch, [_SHORT, _CONTROL], fail={"Person001": (100, kind)})

    assert len([p for p in log[_DETECTOR] if "Person001" in p]) == calls
    assert [f.record_id for f in result.failed_records] == ["r0"]
    assert f"{COL_RAW_DETECTED}: {reason}" in result.failed_records[0].reason
    assert "scripted failure" not in result.failed_records[0].reason


_REASON = "the detector reply did not parse after 2 attempt(s)"


@pytest.mark.parametrize("text", [_SHORT, _LONG], ids=["short", "long"])
def test_the_failed_reason_says_the_reply_did_not_parse_and_holds_no_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    result, _ = _run(tmp_path, monkeypatch, [text, _CONTROL], fail={"Person001": (100, "garbage")})

    [failed] = result.failed_records
    assert failed.reason.endswith(f"{COL_RAW_DETECTED}: {_REASON}")
    for leak in ("Person", "not json", "Line 0", text[:20]):
        assert leak not in failed.reason


@pytest.mark.parametrize("reply", ["{}", '{"entities": null}', "null", "3", '"text"'])
def test_the_validator_rejects_a_reply_without_an_entities_list(reply: str) -> None:
    with pytest.raises(DetectorReplyError):
        validate_detector_reply(reply)


@pytest.mark.parametrize(
    "reply",
    [
        '{"entities": [], "model": "x", "elapsed": 0.1}',
        '{"entities": [1, "a", null, {"text": "Person001"}]}',
        {"entities": []},
    ],
    ids=["extra-keys", "non-dict-items", "dict"],
)
def test_the_validator_accepts_an_entities_list_as_main_publishes_it(reply: object) -> None:
    assert isinstance(validate_detector_reply(reply), list)


def test_no_model_labels_publishes_an_empty_reply_without_a_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    detect = Detect(
        entity_labels=["ticket"],
        regex_rules=[
            RegexRule(
                label="ticket", pattern=r"TKT-\d+", validate_matches_with_llm=False, detect_additional_matches=False
            )
        ],
    )
    result, log = _run(tmp_path, monkeypatch, ["TKT-123 filed.", _CONTROL], detect=detect)

    assert result.failed_records == []
    assert log[_DETECTOR] == []
    assert list(result.dataframe[COL_RAW_DETECTED]) == ["", ""]
