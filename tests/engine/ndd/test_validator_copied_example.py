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

from anonymizer.config.models import DetectionModelSelection
from anonymizer.engine.constants import COL_DETECTED_ENTITIES, COL_TEXT
from anonymizer.engine.detection.detection_workflow import EntityDetectionResult, EntityDetectionWorkflow
from anonymizer.engine.ndd.adapter import NddAdapter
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


def _detect(tmp_path: Path, *, real_answer: list[dict[str, str]]) -> tuple[EntityDetectionResult, list[str]]:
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
            model_configs=[
                ModelConfig(alias=alias, model=alias, provider="stub") for alias in ("gliner", "validator", "augmenter")
            ],
            selected_models=DetectionModelSelection(
                entity_detector="gliner",
                entity_validator="validator",
                entity_augmenter="augmenter",
                latent_detector="augmenter",
            ),
            gliner_detection_threshold=0.3,
            entity_labels=["first_name", "age", "country", "city", "state"],
            builtin_regexes=False,
        )
    return result, validator_replies


def _final_values(result: EntityDetectionResult) -> list[str]:
    frame = result.dataframe
    entities = frame.loc[frame[COL_TEXT] == _TEXT, COL_DETECTED_ENTITIES].item()
    if isinstance(entities, str):
        entities = json.loads(entities)
    return sorted(entity["value"] for entity in entities["entities"])


def test_a_pure_copy_of_the_example_leaves_candidates_to_the_protected_fallback(tmp_path: Path) -> None:
    result, replies = _detect(tmp_path, real_answer=[])

    assert len(replies) == 1
    assert "Amy is the first name of the speaker" in replies[0]
    assert result.failed_records == []
    # Its example "drop" decisions are not applied: both names stay protected.
    assert _final_values(result) == ["Alice", "Bob"]


def test_a_real_answer_after_a_copied_example_is_applied(tmp_path: Path) -> None:
    result, replies = _detect(tmp_path, real_answer=_DROP_ALICE)

    assert len(replies) == 1
    assert result.failed_records == []
    assert _final_values(result) == ["Bob"]
