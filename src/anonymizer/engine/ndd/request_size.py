# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve one deployment's translated completion body and token reservation without transport."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from inspect import iscoroutinefunction
from types import SimpleNamespace
from typing import Any, Literal, cast

from data_designer.config.models import ModelProvider
from data_designer.engine.models.clients.adapters.anthropic import AnthropicClient
from data_designer.engine.models.clients.adapters.anthropic_translation import build_anthropic_payload
from data_designer.engine.models.clients.adapters.openai_compatible import (
    OpenAICompatibleClient,
    translate_openai_compatible_messages,
)
from data_designer.engine.models.clients.adapters.openai_responses import build_responses_payload
from data_designer.engine.models.clients.types import ChatCompletionRequest, TransportKwargs

_LIMITS = ("max_tokens", "max_completion_tokens", "max_output_tokens")


def resolve_payload(request: ChatCompletionRequest, provider: ModelProvider | None) -> dict[str, Any]:
    """Use DataDesigner 1.2's pure translations, without a client, credentials or an HTTP request."""
    if getattr(provider, "provider_type", None) == "anthropic":
        body = build_anthropic_payload(request)
        body.update(TransportKwargs.from_request(request, exclude=AnthropicClient._TRANSPORT_EXCLUDE).body)
        return body
    if request.api == "responses":
        # Normalize the multi-cap diagnostic without relying on provider error text.
        reply_limit(TransportKwargs.from_request(request).body)
        return build_responses_payload(request)
    messages = translate_openai_compatible_messages(
        request.messages, provider_name=getattr(provider, "name", ""), model_name=request.model
    )
    # The adapter's pure body translator reads only the endpoint. Constructing a real client
    # here would initialize transport resources during planning.
    adapter = cast(OpenAICompatibleClient, SimpleNamespace(_endpoint=getattr(provider, "endpoint", "") or ""))
    body = OpenAICompatibleClient._adapt_chat_body(adapter, TransportKwargs.from_request(request).body)
    return {"model": request.model, "messages": messages, **body}


def reply_limit(payload: Mapping[str, Any], default: int | None = None) -> int | None:
    """Read the adapter's effective maximum. A deployment default never changes the payload."""
    limits = [payload[key] for key in _LIMITS if key in payload]
    if len(limits) > 1:
        raise ValueError("The configured deployment has conflicting reply token limits.")
    if not limits:
        return default
    value = limits[0]
    if type(value) is not int or value <= 0:
        raise ValueError("The configured deployment needs a valid reply token limit.")
    return value


@dataclass(frozen=True)
class RequestSize:
    """Attempt metadata only. None for fits means the deployment cannot decide locally."""

    alias: str
    revision: str | None
    window: int | None
    prompt_tokens: int | None
    reply_tokens: int | None
    additional_reasoning_tokens: int
    count_basis: Literal["payload", "canonical", "unknown"]
    fits: bool | None
    reason: str
    api: str
    reply_basis: Literal["payload", "deployment", "unknown"]


@dataclass(frozen=True, repr=False, eq=False)
class ResolvedAttempt:
    """One translated attempt. Its private body may contain sensitive source text."""

    _payload: dict[str, Any]
    size: RequestSize

    @property
    def payload(self) -> dict[str, Any]:
        return deepcopy(self._payload)

    @property
    def fits(self) -> bool | None:
        return self.size.fits


@dataclass(frozen=True)
class DeploymentBudget:
    """Explicit deployment facts for a model alias.

    Prefer count_payload for the translated provider body. The compatibility counter
    count_prompt receives the canonical request. Configure at most one. A counter must
    be pure, count the complete templated prompt and return None if it cannot do so.
    Only include reasoning tokens outside the reply cap. The optional observer receives
    count-only facts for dispatch decisions, including local refusals.
    """

    window: int | None = None
    count_prompt: Callable[[ChatCompletionRequest], int | None] | None = field(default=None, repr=False)
    reply_tokens: int | None = None
    additional_reasoning_tokens: int = 0
    count_payload: Callable[[dict[str, Any]], int | None] | None = field(default=None, kw_only=True, repr=False)
    revision: str | None = field(default=None, kw_only=True)
    observe: Callable[[RequestSize], None] | None = field(default=None, kw_only=True, repr=False)

    def __post_init__(self) -> None:
        if self.window is not None and (type(self.window) is not int or self.window <= 0):
            raise ValueError("A deployment window must be a positive integer.")
        if self.reply_tokens is not None and (type(self.reply_tokens) is not int or self.reply_tokens <= 0):
            raise ValueError("The deployment reply limit must be a positive integer.")
        if type(self.additional_reasoning_tokens) is not int or self.additional_reasoning_tokens < 0:
            raise ValueError("The extra reasoning allowance must be a nonnegative integer.")
        if self.revision is not None and (not isinstance(self.revision, str) or not self.revision.strip()):
            raise ValueError("Expected a nonblank deployment revision.")
        if self.count_prompt is not None and self.count_payload is not None:
            raise ValueError("Provide only one deployment counter.")
        for callback in (self.count_prompt, self.count_payload, self.observe):
            if callback is None:
                continue
            if (
                not callable(callback)
                or iscoroutinefunction(callback)
                or iscoroutinefunction(getattr(callback, "__call__", None))
            ):
                raise TypeError("Deployment counters and observers must be synchronous callables.")

    def resolve(
        self, request: ChatCompletionRequest, *, provider: ModelProvider | None = None, alias: str = ""
    ) -> ResolvedAttempt:
        """Resolve an isolated snapshot. No observation, usage, transport or state changes."""
        snapshot = deepcopy(replace(request, extra_headers=None))
        body = resolve_payload(snapshot, provider)
        reply = reply_limit(body, self.reply_tokens)
        tokens: int | None = None
        basis: Literal["payload", "canonical", "unknown"] = "unknown"
        try:
            if self.count_payload is not None:
                tokens = self.count_payload(deepcopy(body))
                basis = "payload"
            elif self.count_prompt is not None:
                tokens = self.count_prompt(deepcopy(snapshot))
                basis = "canonical"
        except Exception:
            raise ValueError("The deployment tokenizer could not count this request.") from None
        if tokens is not None and (type(tokens) is not int or tokens < 0):
            raise ValueError("The deployment tokenizer returned an invalid count.")
        fits = None
        if self.window is None:
            reason = "unknown_window"
        elif tokens is None:
            reason = "unknown_prompt"
        elif reply is None:
            reason = "unknown_reply"
        else:
            fits = tokens + reply + self.additional_reasoning_tokens <= self.window
            reason = "fits" if fits else "context_window_exceeded"
        size = RequestSize(
            alias=alias,
            revision=self.revision,
            window=self.window,
            prompt_tokens=tokens,
            reply_tokens=reply,
            additional_reasoning_tokens=self.additional_reasoning_tokens,
            count_basis=basis,
            fits=fits,
            reason=reason,
            api="messages" if getattr(provider, "provider_type", None) == "anthropic" else request.api,
            reply_basis="unknown" if reply is None else "payload" if any(k in body for k in _LIMITS) else "deployment",
        )
        return ResolvedAttempt(body, size)

    def fits(self, request: ChatCompletionRequest, *, provider: ModelProvider | None = None) -> bool | None:
        """Compatibility check. Legacy canonical counters require an explicit or adapter reply limit."""
        resolved = self.resolve(request, provider=provider)
        if self.count_prompt is not None and resolved.size.reply_tokens is None:
            raise ValueError("The configured deployment needs a valid reply token limit.")
        return resolved.fits
