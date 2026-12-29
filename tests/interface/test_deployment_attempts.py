# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public deployment limits follow the validator alias through corrections and private tracing."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest
from data_designer.config.models import ModelConfig
from data_designer.config.run_config import RunConfig
from data_designer.engine.models.clients.types import ChatCompletionRequest

import anonymizer as a
from anonymizer.measurement.config import MeasurementConfig
from anonymizer.measurement.session import configured_measurement_session
from tests.engine import test_detector_views as views
from tests.scripted_models import PROVIDER

_FIRST = views._VALIDATOR
_BACKUP = "backup-validator"


@pytest.mark.parametrize("tracing", [False, True])
@pytest.mark.parametrize("window", [15, 16])
def test_validation_charges_only_sent_attempts_to_the_right_alias(
    tracing: bool, window: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sends: list[str] = []
    decisions: list[a.RequestSize] = []

    class Client(views._Client):
        def _reply(self, request: ChatCompletionRequest) -> str:
            if self._alias in (_FIRST, _BACKUP):
                sends.append(self._alias)
                if len(sends) == 1:
                    return "invalid"
                return views._Client(_FIRST, defaultdict(list), {})._reply(request)
            return super()._reply(request)

    def create(config: ModelConfig, *args: object, **kwargs: object) -> Client:
        return Client(config.alias, defaultdict(list), {})

    def count(body: dict[str, Any]) -> int:
        assert body["max_tokens"] == 5
        return 11 if any(m["role"] == "assistant" for m in body["messages"]) else 10

    monkeypatch.setattr(views.client_factory, "create_model_client", create)
    selection = views._selection()
    selection.entity_validator = [_FIRST, _BACKUP]
    models = [
        dict(
            alias=alias,
            model=alias,
            provider=PROVIDER.name,
            skip_health_check=True,
            inference_parameters={"max_tokens": 5},
        )
        for alias in (views._DETECTOR, views._AUGMENTER, _FIRST, _BACKUP)
    ]
    config = json.dumps({"model_configs": models, "selected_models": {"detection": selection.model_dump()}})
    sdk = a.Anonymizer(
        model_configs=config,
        model_providers=[PROVIDER],
        artifact_path=tmp_path,
        data_designer_run_config=RunConfig(
            otel_metrics_port=None, max_conversation_correction_steps=1, max_conversation_restarts=0
        ),
    )
    limits = {
        alias: a.DeploymentBudget(window=limit, count_payload=count, observe=decisions.append, revision=alias)
        for alias, limit in ((_FIRST, window), (_BACKUP, 16))
    }
    trace = tmp_path / "trace.jsonl"
    measurement = MeasurementConfig(
        output_path=tmp_path / "usage.jsonl",
        dd_trace="all_messages" if tracing else "none",
        dd_trace_path=trace if tracing else None,
    )
    data = a.bind([{"id": 1, "body": "Person001 called."}], fields=["body"])
    policy = a.AnonymizerConfig(
        detect=a.Detect(entity_labels=["first_name"], builtin_regexes=False), replace=a.Redact(), emit_telemetry=False
    )
    with configured_measurement_session(measurement), a.deployment_budgets(limits):
        result = sdk.run(data=data, config=policy)
    assert result.released == {1: {"body": "[REDACTED_FIRST_NAME] called."}}
    assert sends == [_FIRST, _FIRST if window == 16 else _BACKUP]
    expected = [(_FIRST, 10, True), (_FIRST, 11, window == 16)]
    if window == 15:
        expected.append((_BACKUP, 10, True))
    assert [(x.alias, x.prompt_tokens, x.fits) for x in decisions] == expected
    assert all(x.revision == x.alias and x.reply_tokens == 5 for x in decisions)
    usage = [
        json.loads(row)["model_usage"]
        for row in Path(measurement.output_path).read_text().splitlines()
        if "model_usage" in json.loads(row)
    ]
    assert usage
    for alias in limits:
        assert sum(u.get(alias, {}).get("request_usage", {}).get("total_requests", 0) for u in usage) == sends.count(
            alias
        )
    if tracing:
        events = [json.loads(row) for row in trace.read_text().splitlines()]
        assert [e["model_alias"] for e in events if e["model_alias"] in limits and e["status"] == "completed"] == sends
