# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local plans use the same detection lifecycle without acquiring unrelated models."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import Mock

import pytest
from data_designer.engine.models.registry import ModelRegistry

import anonymizer as a
from anonymizer.engine.constants import COL_RAW_DETECTED, COL_TEXT, RECORD_ID_COLUMN
from anonymizer.engine.detection.chunked_validation import ChunkedValidationParams, chunked_validate_row_async
from anonymizer.engine.detection.custom_columns import parse_detected_entities
from anonymizer.engine.errors import AnonymizerWorkflowError
from anonymizer.engine.ndd.model_loader import load_default_model_selection, resolve_model_aliases


def _policy(*, validate: bool = False, additional: bool = False) -> a.Detect:
    return a.Detect(
        entity_labels=["email"],
        regex_rules=[
            a.BuiltinRegex(label="email", validate_matches_with_llm=validate, detect_additional_matches=additional)
        ],
    )


def test_local_plan_needs_no_facade_and_preserves_next_health_checks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("DATA_DESIGNER_SKIP_MODEL_HEALTH_CHECKS", raising=False)
    client = a.Anonymizer(artifact_path=tmp_path, data_designer_run_config=a.RunConfig(otel_metrics_port=None))
    data = a.bind([{"id": "t", "note": "📩 ops@example.org"}, {"id": "u", "note": "OK"}], fields=["note"])
    checks = []

    async def refuse(self: ModelRegistry, model_aliases: list[str]) -> None:
        checks.append(set(model_aliases))
        raise RuntimeError("readiness failure")

    fetch = Mock(side_effect=AssertionError("Unexpected model lookup"))
    monkeypatch.setattr(ModelRegistry, "arun_health_check", refuse)
    monkeypatch.setattr(ModelRegistry, "get_model", fetch)
    local = data.detect(_policy())
    observed = client.execute(local)
    assert observed.field("t", "note").coverage == "complete"
    result = client.execute(local.replace(a.Redact()), observation=observed)
    assert result.released == {"t": {"note": "📩 [REDACTED_EMAIL]"}, "u": {"note": "OK"}}
    custom = a.RegexRule(
        label="inbox", pattern=r"ops@example\.org", detect_additional_matches=False, validate_matches_with_llm=False
    )
    local_custom = a.Detect(entity_labels=["inbox"], builtin_regexes=False, regex_rules=[custom])
    custom_observation = client.observe(data=data, detect=local_custom)
    assert [m.label for m in custom_observation.field("t", "note").mentions] == ["inbox"]
    assert "Failed to parse GLiNER" not in caplog.text
    assert not checks
    fetch.assert_not_called()

    for active in (_policy(validate=True), _policy(additional=True)):
        with pytest.raises(AnonymizerWorkflowError, match="readiness failure"):
            client.execute(data.detect(active))
    models = load_default_model_selection().detection
    validators = set(resolve_model_aliases("entity_validator", models))
    assert checks == [validators, validators | {models.entity_detector, models.entity_augmenter}]
    assert client.execute(local.replace(a.Redact())).released == result.released
    fetch.assert_not_called()


@pytest.mark.parametrize(("skipped", "raw", "warning"), [(True, "", False), (False, "", True), (True, "broken", True)])
def test_only_the_planned_empty_detector_reply_is_silent(
    skipped: bool, raw: str, warning: bool, caplog: pytest.LogCaptureFixture
) -> None:
    row = {COL_TEXT: "note", RECORD_ID_COLUMN: "t", COL_RAW_DETECTED: raw}
    parse_detected_entities(row, detection_result_id="seed", source_instance="detector", detector_skipped=skipped)
    assert ("Failed to parse GLiNER JSON output" in caplog.text) is warning
    assert row[COL_RAW_DETECTED] == raw


def test_disabled_validator_cannot_silently_accept_an_unexpected_request() -> None:
    row = parse_detected_entities(
        {
            COL_TEXT: "Ada",
            RECORD_ID_COLUMN: "t",
            COL_RAW_DETECTED: '{"entities":[{"text":"Ada","label":"first_name","start":0,"end":3}]}',
        },
        detection_result_id="seed",
        source_instance="detector",
    )
    params = ChunkedValidationParams(
        pool=["validator"], max_entities_per_call=1, excerpt_window_chars=10, prompt_template="unused"
    )
    with pytest.raises(ValueError, match="Validation required"):
        asyncio.run(chunked_validate_row_async(row, params, None))
