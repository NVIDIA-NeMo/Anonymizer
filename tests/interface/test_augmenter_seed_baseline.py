# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The seed entity column stays the pre-augmenter baseline, so measurement credits the augmenter's values."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import pandas as pd
import pytest
from data_designer.config.models import ModelConfig
from data_designer.engine.models.clients import factory as client_factory
from data_designer.interface.data_designer import DataDesigner

from anonymizer.config.anonymizer_config import Detect
from anonymizer.config.models import DetectionModelSelection
from anonymizer.engine.constants import COL_SEED_ENTITIES_JSON, COL_TEXT, RECORD_ID_COLUMN
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.ndd.adapter import NddAdapter
from tests.conftest import detection_context
from tests.scripted_models import OTHER_TEXT, PROVIDER, ScriptedClient, model

_DETECTOR, _VALIDATOR, _AUGMENTER = "scripted-detector", "scripted-validator", "scripted-augmenter"
_TEXT = "Alice paid; card ending in 7312 will be charged."
_ANALYZER = Path(__file__).resolve().parents[2] / "tools/measurement/analyze_detection_artifacts.py"


@pytest.mark.parametrize("mode", ["protect", "validate"])
def test_seed_entities_exclude_augmenter_values(
    mode: Literal["protect", "validate"],
    load_tool: Callable[..., ModuleType],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keep = {"decision": "keep", "proposed_label": "", "reason": ""}
    script = {
        _DETECTOR: [
            json.dumps({"entities": [{"text": "Alice", "label": "first_name", "start": 0, "end": 5, "score": 0.9}]})
        ],
        _VALIDATOR: [json.dumps({"decisions": [{"id": "c1", **keep}, {"id": "c2", **keep}]})],
        _AUGMENTER: [json.dumps({"entities": [{"value": "7312", "label": "card_last_four"}]})],
    }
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
    artifacts = tmp_path / "artifacts"
    adapter = NddAdapter(data_designer=DataDesigner(artifact_path=artifacts, model_providers=[PROVIDER]))
    frame = pd.DataFrame({COL_TEXT: [_TEXT, OTHER_TEXT], RECORD_ID_COLUMN: ["r1", "other"]})
    result = EntityDetectionWorkflow(adapter=adapter).detect_and_validate_entities(
        frame,
        options=Detect(augmenter_values=mode).resolve(),
        context=detection_context([model(_DETECTOR), model(_VALIDATOR), model(_AUGMENTER)], selection),
    )

    assert result.failed_records == []
    row = result.dataframe.set_index(RECORD_ID_COLUMN).loc["r1"]
    assert [entity["value"] for entity in json.loads(row[COL_SEED_ENTITIES_JSON])] == ["Alice"]

    analysis = load_tool("seed_baseline_detection_analyzer", _ANALYZER).analyze_artifacts(artifacts)
    by_row = {r.row_index: r for r in analysis.rows if r.seed_entity_count or r.augmented_entity_count}
    assert len(by_row) == 1
    measured = next(iter(by_row.values()))
    assert measured.augmented_new_value_count == 1
    assert measured.augmented_duplicate_seed_value_count == 0
