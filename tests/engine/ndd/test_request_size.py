# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any, Literal

import pytest
from data_designer.engine.models.clients.types import ChatCompletionRequest

import anonymizer as a
from tests.scripted_models import PROVIDER


def _request(api: Literal["chat-completions", "responses"] = "chat-completions") -> ChatCompletionRequest:
    return ChatCompletionRequest(
        "example",
        [{"role": "system", "content": "private system"}, {"role": "user", "content": "private source"}],
        api=api,
        extra_headers={"Authorization": "private key"},
    )


@pytest.mark.parametrize(
    ("provider", "api", "key", "cap"),
    [
        ("openai", "chat-completions", "max_tokens", 20),
        ("hosted", "chat-completions", "max_completion_tokens", 20),
        ("openai", "responses", "max_output_tokens", 20),
        ("anthropic", "chat-completions", "max_tokens", 4096),
    ],
)
def test_count_translated_attempt_without_observation(
    provider: str, api: Literal["chat-completions", "responses"], key: str, cap: int
) -> None:
    events: list[a.RequestSize] = []
    bodies: list[dict[str, Any]] = []

    def count(payload: dict[str, Any]) -> int:
        bodies.append(payload.copy())
        payload.clear()
        return 10

    request = _request(api)
    if provider != "anthropic":
        request.max_tokens = 20
    model = PROVIDER.model_copy(
        update={"endpoint": "https://api.openai.com/v1"} if provider == "hosted" else {"provider_type": provider}
    )
    budget = a.DeploymentBudget(
        window=cap + 12, count_payload=count, additional_reasoning_tokens=2, revision="v1", observe=events.append
    )
    attempt = budget.resolve(request, provider=model, alias="validator")
    assert not events
    assert bodies == [attempt.payload] and bodies[0][key] == cap
    assert "private key" not in str(attempt.payload)
    assert attempt.fits is True
    assert attempt.size.alias == "validator" and attempt.size.revision == "v1"
    assert attempt.size.count_basis == attempt.size.reply_basis == "payload"
    assert attempt.size.prompt_tokens == 10 and attempt.size.reply_tokens == cap
    assert "private" not in str(asdict(attempt.size)) + repr(attempt)
    assert replace(budget, window=cap + 11).resolve(request, provider=model).fits is False
    assert len(bodies) == 2 and not events


def test_incomplete_facts_do_not_guess_or_change_the_body() -> None:
    request = _request()
    base = a.DeploymentBudget(window=20, count_payload=lambda _: 10, reply_tokens=10)
    attempt = base.resolve(request)
    assert attempt.fits and attempt.size.reply_basis == "deployment"
    assert "max_tokens" not in attempt.payload
    for budget, reason in [
        (replace(base, window=None), "unknown_window"),
        (replace(base, count_payload=None), "unknown_prompt"),
        (replace(base, count_payload=lambda _: None), "unknown_prompt"),
        (replace(base, reply_tokens=None), "unknown_reply"),
    ]:
        unknown = budget.resolve(request)
        assert unknown.fits is None and unknown.size.reason == reason
        assert unknown.payload == attempt.payload


@pytest.mark.parametrize("bad", [-1, True])
def test_invalid_measurement_is_not_an_admission(bad: int) -> None:
    with pytest.raises(ValueError, match="invalid count"):
        a.DeploymentBudget(window=100, count_payload=lambda _: bad).resolve(_request())


def test_deployment_facts_do_not_accept_ambiguous_counters() -> None:
    with pytest.raises(ValueError, match="only one"):
        a.DeploymentBudget(window=100, count_prompt=lambda _: 9, count_payload=lambda _: 10)


def test_deployment_callbacks_are_synchronous() -> None:
    async def observe(size: a.RequestSize) -> None:
        pass

    class Counter:
        async def __call__(self, body: dict[str, Any]) -> int:
            return 1

    with pytest.raises(TypeError, match="synchronous"):
        a.DeploymentBudget(observe=observe)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="synchronous"):
        a.DeploymentBudget(count_payload=Counter())  # ty: ignore[invalid-argument-type]
