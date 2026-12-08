# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A validator response that copies the prompt's worked example never decides real candidates.

These run the real detection workflow against a scripted chat-completions backend: GLiNER finds two names, so the
validation request assigns ids c1 and c2, and the scripted validator's response includes the worked example from its
prompt.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from data_designer.config.models import ModelConfig
from data_designer.interface.data_designer import DataDesigner

from anonymizer.config.anonymizer_config import Detect
from anonymizer.config.models import DetectionModelSelection
from anonymizer.engine.constants import (
    COL_ADMISSION_RESULTS,
    COL_DETECTED_ENTITIES,
    COL_SEED_DETECTION_RESULT,
    COL_TEXT,
)
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.ndd.adapter import NddAdapter
from anonymizer.engine.schemas import (
    AdmissionReason,
    AdmissionResult,
    AdmissionResults,
    AdmissionStatus,
    DetectionResult,
)
from tests.conftest import detection_context
from tests.engine.ndd.stub_provider import Reply, stub_provider

_TEXT = "Alice met Bob."
_HEALTHY = "The sky is blue."  # no candidates, so no validation call; it keeps the run alive when _TEXT fails
_ENTITIES = [
    {"text": "Alice", "label": "first_name", "start": 0, "end": 5, "score": 0.9},
    {"text": "Bob", "label": "first_name", "start": 10, "end": 13, "score": 0.9},
]
_DROP_ALICE = [{"id": "c1", "decision": "drop"}, {"id": "c2", "decision": "keep"}]


def _prompt_text(messages: str) -> str:
    """Join the text of every content part of every message."""
    texts: list[str] = []
    for message in json.loads(messages):
        content = message.get("content", "")
        if isinstance(content, str):
            texts.append(content)
        else:
            texts.extend(part["text"] for part in content if "text" in part)
    return "\n".join(texts)


def _worked_example_answer(prompt: str) -> dict[str, list[dict[str, str]]]:
    example = prompt.split("Example:")[-1].split("---")[0]
    answer, _end = json.JSONDecoder().raw_decode(example.split("Output: ", 1)[1])
    return answer


def _detect(tmp_path: Path, *, real_answer: list[dict[str, str]]) -> tuple[DetectionFrame, list[str]]:
    """Run detection; the validator's response holds the worked example's decisions followed by ``real_answer``."""
    validator_replies: list[str] = []

    def script(model: str, messages: str, _earlier: int) -> Reply:
        if model == "gliner":
            return 200, json.dumps({"entities": _ENTITIES if _TEXT in messages else []}), "stop"
        prompt = _prompt_text(messages)
        if model == "validator" and "Template:" in prompt:
            example = _worked_example_answer(prompt)["decisions"]
            answer = {"decisions": [*example, *real_answer]}
            validator_replies.append(json.dumps(answer))
            return 200, json.dumps(answer), "stop"
        return 200, json.dumps({"entities": [], "decisions": []}), "stop"

    with stub_provider(script) as provider:
        data_designer = DataDesigner(
            artifact_path=tmp_path / "artifacts", model_providers=[provider], auto_configure_logging=False
        )
        result = EntityDetectionWorkflow(NddAdapter(data_designer)).detect_and_validate_entities(
            pd.DataFrame({COL_TEXT: [_TEXT, _HEALTHY]}),
            options=Detect(
                gliner_threshold=0.3,
                entity_labels=["first_name", "age", "country", "city", "state"],
                builtin_regexes=False,
            ).resolve(),
            context=detection_context(
                [
                    ModelConfig(alias=alias, model=alias, provider="stub")
                    for alias in ("gliner", "validator", "augmenter")
                ],
                DetectionModelSelection(
                    entity_detector="gliner",
                    entity_validator="validator",
                    entity_augmenter="augmenter",
                    latent_detector="augmenter",
                ),
            ),
        )
    return result, validator_replies


def _final_values(result: DetectionFrame) -> list[str]:
    frame = result.dataframe
    entities = frame.loc[frame[COL_TEXT] == _TEXT, COL_DETECTED_ENTITIES].item()
    if isinstance(entities, str):
        entities = json.loads(entities)
    return sorted(entity["value"] for entity in entities["entities"])


def _admissions_by_value(result: DetectionFrame) -> dict[str, AdmissionResult]:
    frame = result.dataframe
    row = frame.loc[frame[COL_TEXT] == _TEXT].iloc[0]
    detection = row[COL_SEED_DETECTION_RESULT]
    admissions = row[COL_ADMISSION_RESULTS]
    detection = (
        DetectionResult.model_validate_json(detection)
        if isinstance(detection, str)
        else DetectionResult.model_validate(detection)
    )
    admissions = (
        AdmissionResults.model_validate_json(admissions)
        if isinstance(admissions, str)
        else AdmissionResults.model_validate(admissions)
    )
    values_by_ref = {observation.ref: observation.value for observation in detection.observations}
    return {values_by_ref[admission.observation_ref]: admission for admission in admissions.results}


def test_a_pure_copy_of_the_example_leaves_candidates_to_the_protected_fallback(tmp_path: Path) -> None:
    result, replies = _detect(tmp_path, real_answer=[])

    assert len(replies) == 1
    assert "Amy is the first name of the speaker" in replies[0]
    assert result.failed_records == []
    # Its example "drop" decisions are not applied: both names stay protected.
    assert _final_values(result) == ["Alice", "Bob"]
    admissions = _admissions_by_value(result)
    assert set(admissions) == {"Alice", "Bob"}
    for admission in admissions.values():
        assert admission.status is AdmissionStatus.fallback_protected
        assert admission.reason is AdmissionReason.missing_decision_fallback
        assert admission.effective_label == "first_name"


def test_a_real_answer_after_a_copied_example_is_applied(tmp_path: Path) -> None:
    result, replies = _detect(tmp_path, real_answer=_DROP_ALICE)

    assert len(replies) == 1
    assert result.failed_records == []
    assert _final_values(result) == ["Bob"]


def test_a_partial_real_answer_after_a_copied_example_preserves_the_omitted_candidate(tmp_path: Path) -> None:
    result, replies = _detect(tmp_path, real_answer=[{"id": "c1", "decision": "drop"}])

    assert len(replies) == 1
    assert result.failed_records == []
    assert _final_values(result) == ["Bob"]
    admissions = _admissions_by_value(result)
    assert set(admissions) == {"Alice", "Bob"}
    assert admissions["Alice"].status is AdmissionStatus.rejected
    assert admissions["Alice"].reason is AdmissionReason.validator_drop
    assert admissions["Alice"].effective_label is None
    assert admissions["Bob"].status is AdmissionStatus.fallback_protected
    assert admissions["Bob"].reason is AdmissionReason.missing_decision_fallback
    assert admissions["Bob"].effective_label == "first_name"
