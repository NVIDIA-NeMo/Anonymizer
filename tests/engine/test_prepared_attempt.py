# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The planned initial attempt and the actual DataDesigner client share one sizing decision."""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any, Literal
from unittest.mock import Mock

import pytest
from data_designer.config.models import ManualDistribution, ManualDistributionParams
from data_designer.engine.models.clients import factory as client_factory
from data_designer.engine.models.clients.types import ChatCompletionRequest

from anonymizer.engine.ndd.context_budget import (
    ContextBudgetExceeded,
    DeploymentBudget,
    deployment_budgets,
    guarded_agenerate,
    install_guard,
    prepare_attempt,
    should_trace,
)
from anonymizer.engine.ndd.request_size import RequestSize
from tests.engine.test_context_budget import _ALIAS, _model, _request


@pytest.mark.parametrize("api", ["chat-completions", "responses"])
def test_prepare_has_no_usage_trace_client_or_parser_effects(
    api: Literal["chat-completions", "responses"], caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    planner, unused = _model(api=api)
    sender, sent = _model(api=api)
    factory = Mock(side_effect=AssertionError("No client creation during planning"))
    monkeypatch.setattr(client_factory, "create_model_client", factory)
    parser = Mock()
    checked: list[ChatCompletionRequest] = []
    observed: list[RequestSize] = []
    options: dict[str, Any] = {
        **_request(),
        "parser": parser,
        "not_forwarded": "private",
        "extra_headers": {"X-Test": "private"},
        "n": 4,
    }

    def count(request: ChatCompletionRequest) -> int:
        checked.append(request)
        return 10

    with deployment_budgets({_ALIAS: DeploymentBudget(35, count, observe=observed.append)}):
        with caplog.at_level(logging.DEBUG):
            prepared = prepare_attempt(planner, **options)
        assert prepared.fits and prepared.size is not None
        assert not unused and not observed and not parser.called and not factory.called and len(checked) == 1
        assert not planner._warned_dropped_kwargs
        assert planner.usage_stats.request_usage.total_requests == 0
        assert not any("messages" in vars(r) or "not_forwarded" in r.getMessage() for r in caplog.records)
        assert "private" not in repr(prepared)
        cleanup = install_guard(sender)
        try:
            asyncio.run(guarded_agenerate(sender, prepared=prepared, **options))
        finally:
            cleanup()
    assert len(sent) == 1 and sent[0].n is None and sent[0].extra_headers
    assert checked == [replace(sent[0], extra_headers=None)]
    assert observed == [prepared.size] and parser.call_count == 1
    assert sender.usage_stats.request_usage.total_requests == 1


@pytest.mark.parametrize("installed", [True, False])
def test_refused_correction_and_allowed_restart_each_checked_once(installed: bool) -> None:
    model, sent = _model(malformed=True)
    checked: list[ChatCompletionRequest] = []
    observed: list[RequestSize] = []

    def count(request: ChatCompletionRequest) -> int:
        checked.append(request)
        return 10 if len(request.messages) == 2 else 11

    with deployment_budgets({_ALIAS: DeploymentBudget(35, count, observe=observed.append)}):
        original = vars(model).copy()
        cleanup = install_guard(model) if installed else None
        prepared = prepare_attempt(model, **_request())
        asyncio.run(guarded_agenerate(model, prepared=prepared, **_request(), max_conversation_restarts=1))
        if cleanup:
            cleanup()
    assert [s.fits for s in observed] == [True, False, True]
    assert len(checked) == 3 and checked[0] == checked[2]
    assert sent == [checked[0], checked[2]]
    assert model.usage_stats.request_usage.total_requests == 2
    assert vars(model) == original


@pytest.mark.parametrize("drift", ["payload", "provider", "order", "scope", "type", "size", "unicode"])
def test_stale_preparation_cannot_authorize_a_later_attempt(drift: str) -> None:
    model, sent = _model()
    observed: list[RequestSize] = []
    count = Mock(side_effect=[10, 11])
    contract = DeploymentBudget(35, count, observe=observed.append)
    options = _request()
    if drift == "unicode":
        options["prompt"] = "\ud83d\ude03"
    extra = options["extra_body"]
    extra["options"] = {"A": [1], "B": True}

    with deployment_budgets({_ALIAS: contract}):
        prepared = prepare_attempt(model, **options)
        assert prepared.size is not None and prepared.fits
        if drift == "payload":
            options["prompt"] += "!"
        elif drift == "unicode":
            options["prompt"] = "\U0001f603"
        elif drift == "provider":
            model.model_provider.endpoint = "http://other.invalid/v1"
        elif drift == "order":
            extra["options"] = {"B": True, "A": [1]}
        elif drift == "type":
            extra["options"]["A"] = (1,)
        elif drift == "size":
            prepared = replace(prepared, size=replace(prepared.size, prompt_tokens=0))
        if drift != "scope":
            with pytest.raises(ContextBudgetExceeded):
                asyncio.run(guarded_agenerate(model, **options, prepared=prepared))
    if drift == "scope":
        with deployment_budgets({_ALIAS: contract}), pytest.raises(ContextBudgetExceeded):
            asyncio.run(guarded_agenerate(model, **options, prepared=prepared))
    assert not sent and count.call_count == 2
    assert [s.fits for s in observed] == [False]
    assert model.usage_stats.request_usage.total_requests == 0


@pytest.mark.parametrize("field", ["temperature", "top_p"])
def test_dynamic_sampling_is_deferred_to_the_actual_attempt(field: str, monkeypatch: pytest.MonkeyPatch) -> None:
    model, sent = _model()
    distribution = ManualDistribution(params=ManualDistributionParams(values=[0.25, 0.75]))
    setattr(model._model_config.inference_parameters, field, distribution)
    sample = Mock(return_value=0.75)
    monkeypatch.setattr(ManualDistribution, "sample", sample)
    count = Mock(return_value=10)
    with deployment_budgets({_ALIAS: DeploymentBudget(35, count)}):
        prepared = prepare_attempt(model, **_request())
        assert prepared.fits is None and not sample.called and not count.called
        asyncio.run(guarded_agenerate(model, **_request(), prepared=prepared))
    assert sample.call_count == count.call_count == len(sent) == 1
    assert getattr(sent[0], field) == 0.75 and count.call_args.args[0] == sent[0]


def test_sync_and_async_calls_share_one_guard_and_do_not_depend_on_worker_context(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model, sent = _model()
    count = Mock(side_effect=[11, None, 10])
    observe = Mock(side_effect=RuntimeError("private"))
    with deployment_budgets({_ALIAS: DeploymentBudget(35, count, observe=observe)}):
        client = model._client
        cleanup = install_guard(model)
        install_guard(model)()

        def worker() -> None:
            with pytest.raises(ContextBudgetExceeded):
                model.generate(**_request())
            assert not should_trace(model)
            model.generate(**_request())
            assert should_trace(model)
            asyncio.run(model.agenerate(**_request()))

        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(worker).result()
        cleanup()
        assert model._client is client
    assert count.call_count == observe.call_count == 3
    assert [call.args[0].fits for call in observe.call_args_list] == [False, None, True]
    assert model.usage_stats.request_usage.total_requests == 2 and len(sent) == 1
    assert "private" not in caplog.text
    assert len({id(r) for r in caplog.records if r.getMessage() == "A deployment size observer failed."}) == 1


def test_competing_tasks_never_charge_a_sibling_for_a_refused_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    model, sent = _model()
    ready = asyncio.Event()
    resume = asyncio.Event()
    actual = model._client.acompletion

    async def pause(request: ChatCompletionRequest) -> Any:
        ready.set()
        await resume.wait()
        return await actual(request)

    monkeypatch.setattr(model._client, "acompletion", pause)

    async def main() -> None:
        passing = asyncio.create_task(model.agenerate(**_request()))
        await ready.wait()
        with pytest.raises(ContextBudgetExceeded):
            await model.agenerate(**_request())
        assert not should_trace(model)
        resume.set()
        await passing

    with deployment_budgets({_ALIAS: DeploymentBudget(35, Mock(side_effect=[10, 11]))}):
        cleanup = install_guard(model)
        asyncio.run(asyncio.wait_for(main(), timeout=5))
        cleanup()
    assert len(sent) == model.usage_stats.request_usage.total_requests == 1


@pytest.mark.parametrize("alias", [None, 1, " ", ""])
def test_invalid_deployment_aliases_are_rejected(alias: Any) -> None:
    with pytest.raises(ValueError, match="nonblank"), deployment_budgets({alias: DeploymentBudget()}):
        pytest.fail("The alias must be rejected before entering the scope.")


def test_preflight_cannot_acquire_tools() -> None:
    model, sent = _model()
    registry = Mock()
    model._mcp_registry = registry
    count = Mock(return_value=10)
    with deployment_budgets({_ALIAS: DeploymentBudget(35, count)}), pytest.raises(ValueError, match="tools"):
        prepare_attempt(model, **_request(), tool_alias="external")
    assert not registry.mock_calls and not sent and not count.called


def test_mutating_shared_template_options_cannot_change_the_admitted_body() -> None:
    model, sent = _model()
    options = _request()
    template = options["extra_body"]["chat_template_kwargs"]
    calls: list[bool] = []

    def count(body: dict[str, Any]) -> int:
        calls.append(body["chat_template_kwargs"]["enable_thinking"])
        template["enable_thinking"] = True
        return 10

    def observe(size: RequestSize) -> None:
        template["enable_thinking"] = False

    with deployment_budgets({_ALIAS: DeploymentBudget(35, count_payload=count, observe=observe)}):
        prepared = prepare_attempt(model, **options)
        asyncio.run(guarded_agenerate(model, prepared=prepared, **options))
    assert calls == [False, True]
    assert sent[0].extra_body and sent[0].extra_body["chat_template_kwargs"]["enable_thinking"] is True
