# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise real DataDesigner scheduling, rendering and correction using an offline model client."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import pytest
from data_designer.config.column_configs import LLMStructuredColumnConfig
from data_designer.config.models import ModelConfig
from data_designer.config.run_config import RunConfig
from data_designer.engine.models.clients import factory
from data_designer.engine.models.clients.types import ChatCompletionRequest, ChatCompletionResponse
from data_designer.interface import DataDesigner

from anonymizer.engine.constants import COL_REPLACEMENT_MAP, COL_TAGGED_TEXT, RECORD_ID_COLUMN, _jinja
from anonymizer.engine.ndd.adapter import NddAdapter, _DataDesignerUsageProbe
from anonymizer.engine.ndd.context_budget import DeploymentBudget, deployment_budgets
from anonymizer.engine.ndd.prompt_size import PROMPT_CHAR_LIMIT
from anonymizer.engine.ndd.slot_column import slot_column
from anonymizer.engine.schemas.replace import SlotReplacementMap
from tests.scripted_models import PROVIDER, ScriptedClient

_ALIAS = "slot"
_REPLY = '```json\n{"replacements":[{"id":"c1","synthetic":"Zoe"}]}\n```'
_ROW: dict[str, object] = {RECORD_ID_COLUMN: "source", COL_TAGGED_TEXT: "1.10"}
_COLUMN = slot_column(
    name=COL_REPLACEMENT_MAP,
    model_alias=_ALIAS,
    prompt="Substitute " + _jinja(COL_TAGGED_TEXT),
    system_prompt="Return the requested slots.",
    output_format=SlotReplacementMap,
)


@dataclass
class _Calls:
    replies: list[str] = field(default_factory=lambda: [_REPLY])
    checked: list[ChatCompletionRequest] = field(default_factory=list)
    sent: list[ChatCompletionRequest] = field(default_factory=list)
    closed: int = 0

    def count(self, request: ChatCompletionRequest) -> int:
        self.checked.append(request)
        return len(str(request.messages))


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> _Calls:
    calls = _Calls()

    class Client(ScriptedClient):
        async def acompletion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
            calls.sent.append(request)
            return await super().acompletion(request)

        def completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
            raise AssertionError("Sizing sent a synchronous request")

        def close(self) -> None:
            calls.closed += 1

    def client(config: ModelConfig, *args: Any, **kwargs: Any) -> Client:
        return Client(config.alias, {config.alias: calls.replies}, defaultdict(int))

    monkeypatch.setattr(factory, "create_model_client", client)
    return calls


def _adapter(tmp_path: Path, *, restarts: int = 0) -> NddAdapter:
    provider = PROVIDER.model_copy(update={"extra_body": {"max_tokens": 29}})
    designer = DataDesigner(artifact_path=tmp_path, model_providers=[provider])
    designer.set_run_config(
        RunConfig(
            otel_metrics_port=None,
            max_conversation_correction_steps=1,
            max_conversation_restarts=restarts,
            keep_template_scalar_strings=True,
        )
    )
    return NddAdapter(designer)


def _model(api: Literal["chat-completions", "responses"] = "chat-completions") -> ModelConfig:
    return ModelConfig(
        alias=_ALIAS,
        model="test",
        provider=PROVIDER.name,
        skip_health_check=True,
        api=api,
        inference_parameters={"max_tokens": 7},
    )


@pytest.mark.parametrize("api", ["chat-completions", "responses"])
@pytest.mark.parametrize("restarts", [0, 1])
def test_exact_fit_rechecks_correction_and_restart(
    calls: _Calls, tmp_path: Path, api: Literal["chat-completions", "responses"], restarts: int
) -> None:
    adapter = _adapter(tmp_path, restarts=restarts)
    models = [_model(api)]
    calls.replies.insert(0, "invalid")
    with (
        deployment_budgets({_ALIAS: DeploymentBudget(100_000, calls.count)}),
        adapter.slot_budget(_COLUMN, models, PROMPT_CHAR_LIMIT) as fits,
    ):
        assert fits(_ROW) is True
    (initial,) = calls.checked
    assert not calls.sent and calls.closed == 1
    assert initial.api == api
    window = len(str(initial.messages)) + 29
    with deployment_budgets({_ALIAS: DeploymentBudget(window, calls.count)}):
        result = adapter.run_workflow(
            pd.DataFrame([_ROW]), columns=[_COLUMN], model_configs=models, workflow_name="slots"
        )
    assert calls.sent == [initial] * (1 + restarts)
    assert calls.checked[:2] == [initial, initial]
    assert len(calls.checked[2].messages) > len(initial.messages)
    assert calls.checked[3:] == [initial] * restarts
    assert len(result.failed_records) == 1 - restarts
    assert len(result.dataframe) == restarts


@pytest.mark.parametrize("private_trace", [False, True])
def test_slot_and_native_columns_share_the_configured_guard(
    calls: _Calls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, private_trace: bool
) -> None:
    if private_trace:
        # Mixed workflows install a private facade wrapper for custom columns alongside native traces.
        monkeypatch.setattr(_DataDesignerUsageProbe, "_private_trace_enabled", lambda self: True)
    adapter = _adapter(tmp_path)
    frame = pd.DataFrame([_ROW])
    ordinary = LLMStructuredColumnConfig.model_validate(dict(_COLUMN))
    with deployment_budgets({_ALIAS: DeploymentBudget(1, calls.count)}):
        refused = adapter.run_workflow(
            frame, columns=[_COLUMN], model_configs=[_model()], workflow_name="slots", preview_num_records=1
        )
        assert not calls.sent and len(calls.checked) == 1
        assert refused.dataframe.empty and "context width" in refused.failed_records[0].reason
        assert refused.observed_requests in (0, None)
        native = adapter.run_workflow(
            frame, columns=[ordinary], model_configs=[_model()], workflow_name="native", preview_num_records=1
        )
        assert not calls.sent and len(calls.checked) == 2
        assert native.dataframe.empty and "context width" in native.failed_records[0].reason
        assert native.observed_requests in (0, None)
    allowed = adapter.run_workflow(
        frame, columns=[ordinary], model_configs=[_model()], workflow_name="native", preview_num_records=1
    )
    assert len(allowed.dataframe) == 1 and not allowed.failed_records
    assert len(calls.sent) == 1 and calls.sent * 2 == calls.checked


def test_unknown_budget_retains_secure_limit_and_closes_on_error(calls: _Calls, tmp_path: Path) -> None:
    adapter = _adapter(tmp_path)
    with pytest.raises(RuntimeError, match="interrupted"), adapter.slot_budget(_COLUMN, [_model()], 100) as fits:
        assert fits(_ROW) is None
        assert fits({COL_TAGGED_TEXT: "x" * 100}) is False
        raise RuntimeError("interrupted")
    assert not calls.sent and calls.closed == 1
