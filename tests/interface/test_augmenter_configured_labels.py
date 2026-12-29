# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A configured augmenter label of any shape reaches the validator through the real detection wiring."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from data_designer.config.models import ModelConfig
from data_designer.engine.models.clients import factory as client_factory
from data_designer.interface.data_designer import DataDesigner

from anonymizer.config.anonymizer_config import Detect
from anonymizer.config.models import DetectionModelSelection
from anonymizer.config.regex import RegexRule
from anonymizer.engine.constants import COL_AUGMENTED_ENTITIES, COL_DETECTED_ENTITIES, COL_TEXT, RECORD_ID_COLUMN
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.ndd.adapter import NddAdapter
from tests.conftest import detection_context
from tests.scripted_models import PROVIDER, ScriptedClient, model

_DETECTOR, _VALIDATOR, _AUGMENTER = "scripted-detector", "scripted-validator", "scripted-augmenter"


@pytest.mark.parametrize(
    ("detect", "label"),
    [
        pytest.param(Detect(entity_labels=["first_name", "Patient-ID"]), "patient-id", id="strict-hyphen"),
        pytest.param(
            Detect(regex_rules=[RegexRule(label="ticket-id", pattern="TKT-[0-9]+")]), "ticket-id", id="permissive-regex"
        ),
    ],
)
def test_a_configured_odd_shaped_label_is_detected_through_the_workflow(
    detect: Detect, label: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reply = json.dumps({"entities": [{"value": "MRN-482", "label": label}]})
    script = {_DETECTOR: ['{"entities": []}'], _AUGMENTER: [reply], _VALIDATOR: ['{"decisions": []}']}
    calls: dict[str, int] = defaultdict(int)

    def create_model_client(model_config: ModelConfig, *args: Any, **kwargs: Any) -> ScriptedClient:
        return ScriptedClient(model_config.alias, script, calls)

    monkeypatch.setattr(client_factory, "create_model_client", create_model_client)
    selection = DetectionModelSelection(
        entity_detector=_DETECTOR,
        entity_validator=[_VALIDATOR],
        entity_augmenter=_AUGMENTER,
        latent_detector=_AUGMENTER,
    )
    adapter = NddAdapter(data_designer=DataDesigner(artifact_path=tmp_path, model_providers=[PROVIDER]))
    frame = pd.DataFrame({COL_TEXT: ["Seen MRN-482 today", "Nothing to see."], RECORD_ID_COLUMN: ["r1", "clean"]})
    result = EntityDetectionWorkflow(adapter=adapter).detect_and_validate_entities(
        frame,
        options=detect.resolve(),
        context=detection_context([model(_DETECTOR), model(_VALIDATOR), model(_AUGMENTER)], selection),
    )

    assert result.failed_records == []
    row = result.dataframe.set_index(RECORD_ID_COLUMN).loc["r1"]
    trace = row[COL_AUGMENTED_ENTITIES]
    assert trace["ineligible"] == 0
    assert [e["placement"] for e in trace["entities"]] == ["located"]
    detected = [(e["value"], e["label"]) for e in row[COL_DETECTED_ENTITIES]["entities"]]
    assert ("MRN-482", label) in detected
