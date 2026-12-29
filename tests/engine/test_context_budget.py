# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Any, Literal
from unittest.mock import Mock

import pytest
from data_designer.config.models import ModelConfig
from data_designer.engine.model_provider import ModelProviderRegistry
from data_designer.engine.models.clients.types import ChatCompletionRequest, ChatCompletionResponse
from data_designer.engine.models.facade import ModelFacade
from data_designer.errors import DataDesignerError

from anonymizer.engine.detection import augmentation
from anonymizer.engine.ndd.adapter import _DataDesignerUsageProbe, _PrivateFacadeTraceColumn
from anonymizer.engine.ndd.context_budget import (
    ContextBudgetExceeded,
    DeploymentBudget,
    deployment_budgets,
    guarded_agenerate,
    reject_oversize,
    request_fits,
)
from tests.scripted_models import PROVIDER, ScriptedClient

_ALIAS = "augmenter"
_VALID = '```json\n{"entities": []}\n```'


def _model(
    *, api: Literal["chat-completions", "responses"] = "chat-completions", malformed: bool = False
) -> tuple[ModelFacade, list[ChatCompletionRequest]]:
    requests: list[ChatCompletionRequest] = []

    class Client(ScriptedClient):
        async def acompletion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
            requests.append(request)
            return await super().acompletion(request)

    model = ModelConfig(
        alias=_ALIAS,
        model="synthetic",
        provider=PROVIDER.name,
        api=api,
        inference_parameters={"max_tokens": 20, "extra_body": {"max_tokens": 21}},
    )
    provider = PROVIDER.model_copy(update={"extra_body": {"max_tokens": 25}})
    registry = ModelProviderRegistry(providers=[provider])
    client: Any = Client(_ALIAS, {_ALIAS: ["invalid", _VALID] if malformed else [_VALID]}, defaultdict(int))
    return ModelFacade(model, registry, client=client), requests


def _request() -> dict[str, Any]:
    return augmentation._request(
        recipe=augmentation._RECIPE,
        prompt="7" * 200,
        system_prompt="policy",
        response_format=augmentation._RESPONSE_FORMAT,
        max_correction_steps=1,
        extra_body={"max_tokens": 24, "chat_template_kwargs": {"enable_thinking": False}},
    )


def _count(request: ChatCompletionRequest) -> int:
    """Synthetic template charging for generation, role separators and every rendered character."""
    return 4 + sum(3 + len(m["role"]) + len(str(m["content"])) for m in request.messages)


@pytest.mark.parametrize("api", ["chat-completions", "responses"])
def test_correction_refused_before_transport_on_an_exact_fit_first_request(
    api: Literal["chat-completions", "responses"],
) -> None:
    baseline, sent = _model(api=api, malformed=True)
    asyncio.run(baseline.agenerate(**_request()))
    first, correction = sent
    assert first.api == api
    assert first.messages[0]["role"] == "system"
    assert "entities" in str(first.messages)
    assert first.response_format and first.extra_body
    assert first.extra_body["max_tokens"] == 25
    assert _count(correction) > _count(first)

    facade, calls = _model(api=api, malformed=True)
    client = facade._client
    counted = []

    def counter(request: ChatCompletionRequest) -> int:
        counted.append(request)
        return _count(request)

    window = _count(first) + 25
    with deployment_budgets({_ALIAS: DeploymentBudget(window, counter)}):
        assert request_fits(facade, **_request()) is True
        assert not calls
        with pytest.raises(ContextBudgetExceeded):
            asyncio.run(guarded_agenerate(facade, **_request()))
    assert counted == [first, first, correction]
    assert facade._client is client
    assert calls == [first]
    assert facade.usage_stats.request_usage.total_requests == 1

    with deployment_budgets({_ALIAS: DeploymentBudget(window - 1, counter)}):
        assert request_fits(facade, **_request()) is False
        with pytest.raises(ContextBudgetExceeded):
            asyncio.run(guarded_agenerate(facade, **_request()))
        with pytest.raises(ContextBudgetExceeded, match="exceed its supported context width"):
            reject_oversize(facade)
    assert calls == [first]
    assert facade.usage_stats.request_usage.total_requests == 1


def test_refused_correction_preserves_one_allowed_conversation_restart() -> None:
    facade, calls = _model(malformed=True)
    # The scripted reply changes on the next actual attempt.
    with deployment_budgets({_ALIAS: DeploymentBudget(26, lambda request: 1 if len(request.messages) == 2 else 2)}):
        asyncio.run(guarded_agenerate(facade, **_request(), max_conversation_restarts=1))
    assert len(calls) == 2 and calls[0] == calls[1]
    assert facade.usage_stats.request_usage.total_requests == 2


def test_unknown_deployment_and_simultaneous_scopes_reusing_one_facade() -> None:
    facade, calls = _model()

    async def invoke(window: int) -> bool:
        with deployment_budgets({_ALIAS: DeploymentBudget(window, _count)}):
            await asyncio.sleep(0)
            try:
                await guarded_agenerate(facade, **_request())
            except ContextBudgetExceeded:
                return False
            return True

    async def both() -> list[bool]:
        return list(await asyncio.gather(invoke(1), invoke(100000)))

    with deployment_budgets({"unrelated": DeploymentBudget(1, _count)}):
        assert request_fits(facade, **_request()) is None
        assert asyncio.run(both()) == [False, True]
        assert len(calls) == 1
        assert request_fits(facade, **_request()) is None
    asyncio.run(guarded_agenerate(facade, **_request()))
    assert len(calls) == 2


@pytest.mark.parametrize("cap", ["max_tokens", "max_output_tokens", "max_completion_tokens"])
def test_reply_limit_includes_reasoning_unless_separate(cap: str) -> None:
    request = ChatCompletionRequest("model", [], extra_body={cap: 25, "reasoning_effort": "high"})
    assert DeploymentBudget(35, lambda _: 10, reply_tokens=100).fits(request)
    assert not DeploymentBudget(35, lambda _: 10, additional_reasoning_tokens=1).fits(request)
    request.extra_body = None
    assert DeploymentBudget(35, lambda _: 10, reply_tokens=25).fits(request)
    with pytest.raises(ValueError, match="reply token limit"):
        DeploymentBudget(35, lambda _: 10).fits(request)


def test_unavailable_tokenizer_is_a_failure_without_source_text_or_dispatch() -> None:
    facade, calls = _model()

    def broken(request: ChatCompletionRequest) -> int:
        raise RuntimeError("private input")

    with deployment_budgets({_ALIAS: DeploymentBudget(10000, broken)}):
        with pytest.raises(ValueError, match="could not count"):
            request_fits(facade, **_request())
        with pytest.raises(DataDesignerError, match="could not count") as error:
            asyncio.run(guarded_agenerate(facade, **_request()))
    assert "private input" not in str(error.value)
    assert not calls
    assert facade.usage_stats.request_usage.total_requests == 0


def test_provider_adapter_sets_the_effective_reserve() -> None:
    budget = DeploymentBudget(30, lambda _: 10, reply_tokens=20)
    request = ChatCompletionRequest("model", [{"role": "user", "content": "test"}])
    anthropic = PROVIDER.model_copy(update={"provider_type": "anthropic"})
    assert not budget.fits(request, provider=anthropic)
    request.extra_body = {"max_tokens": 20}
    assert budget.fits(request, provider=anthropic)
    request.max_tokens = 100
    request.extra_body = {"max_completion_tokens": 20}
    openai = PROVIDER.model_copy(update={"endpoint": "https://api.openai.com/v1"})
    assert budget.fits(request, provider=openai)
    with pytest.raises(ValueError, match="conflicting"):
        budget.fits(request, provider=PROVIDER)
    request.api = "responses"
    with pytest.raises(ValueError, match="conflicting"):
        budget.fits(request, provider=openai)


def test_counter_cannot_modify_the_request_or_receive_headers() -> None:
    def counter(request: ChatCompletionRequest) -> int:
        assert request.extra_headers is None
        request.messages.clear()
        return 1

    request = ChatCompletionRequest(
        "model", [{"role": "user", "content": "test"}], max_tokens=1, extra_headers={"private": "test"}
    )
    assert DeploymentBudget(2, counter).fits(request)
    assert request.messages and request.extra_headers


@pytest.mark.parametrize("api", ["chat-completions", "responses"])
def test_private_tracing_checks_corrections_and_records_only_sent_messages(
    api: Literal["chat-completions", "responses"],
) -> None:
    facade, sent = _model(api=api, malformed=True)
    collector = Mock(dd_trace_enabled=True, dd_trace_mode="all_messages")
    designer = Mock()
    probe = _DataDesignerUsageProbe(
        designer,
        enabled=True,
        collector=collector,
        workflow_name="detection",
        private_trace_columns=[_PrivateFacadeTraceColumn(column_name=_ALIAS)],
    )
    before = set(vars(facade))
    checked = []

    def count(request: ChatCompletionRequest) -> int:
        checked.append(request)
        return 1 if len(request.messages) == 2 else 2

    with deployment_budgets({_ALIAS: DeploymentBudget(26, count)}):
        with probe:
            probe._patch_model_facade(facade)
            asyncio.run(guarded_agenerate(facade, **_request(), max_conversation_restarts=1))
            probe.flush_private_trace_records()
        assert set(vars(facade)) == before
        assert len(checked) == 3 and checked[0] == checked[2]
        assert sent == [checked[0], checked[2]]
        assert facade.usage_stats.request_usage.total_requests == 2
        traces = collector.record_dd_message_trace.call_args_list
        assert len(traces) == 2
        assert all(call.kwargs["status"] == "completed" and call.kwargs["column_name"] == _ALIAS for call in traces)

    with deployment_budgets({_ALIAS: DeploymentBudget(1, count)}), pytest.raises(ContextBudgetExceeded):
        asyncio.run(guarded_agenerate(facade, **_request()))
    assert len(sent) == 2
