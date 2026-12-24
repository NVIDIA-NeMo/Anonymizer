# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Internal deployment sizing for DataDesigner's async detection calls.

A model name alone gives neither the active server window nor its chat template.
Only explicit deployment contracts can authorize a local size decision.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from inspect import signature
from typing import Any, NoReturn
from urllib.parse import urlparse

from data_designer.config.models import ModelProvider
from data_designer.engine.models.clients.adapters.anthropic_translation import build_anthropic_payload
from data_designer.engine.models.clients.errors import ProviderError, ProviderErrorKind
from data_designer.engine.models.clients.types import ChatCompletionRequest, ChatCompletionResponse, TransportKwargs
from data_designer.engine.models.errors import ModelContextWindowExceededError, handle_llm_exceptions
from data_designer.engine.models.facade import ModelFacade
from data_designer.engine.models.utils import prompt_to_messages

ContextBudgetExceeded = ModelContextWindowExceededError


@dataclass(frozen=True)
class DeploymentBudget:
    """Limits for one deployment. The counter applies its tokenizer and chat template.

    Count the full canonical request, including provider-specific formatting, schema,
    generation prompt and any replay data. A request limit overrides the deployment's
    default reply allowance. Only reserve extra reasoning if it falls outside that cap.
    """

    window: int
    count_prompt: Callable[[ChatCompletionRequest], int]
    reply_tokens: int | None = None
    additional_reasoning_tokens: int = 0

    def __post_init__(self) -> None:
        if type(self.window) is not int or self.window <= 0:
            raise ValueError("A deployment window must be a positive integer.")
        if self.reply_tokens is not None and (type(self.reply_tokens) is not int or self.reply_tokens <= 0):
            raise ValueError("The deployment reply limit must be a positive integer.")
        if type(self.additional_reasoning_tokens) is not int or self.additional_reasoning_tokens < 0:
            raise ValueError("The extra reasoning allowance must be a nonnegative integer.")

    def fits(self, request: ChatCompletionRequest, *, provider: ModelProvider | None = None) -> bool:
        reply = _reply_limit(request, provider, self.reply_tokens)
        if type(reply) is not int or reply <= 0:
            raise ValueError("The configured deployment needs a valid reply token limit.")
        try:
            # Do not pass credentials or let a counter change the request that will be sent.
            tokens = self.count_prompt(deepcopy(replace(request, extra_headers=None)))
        except Exception:
            raise ValueError("The deployment tokenizer could not count this request.") from None
        if type(tokens) is not int or tokens < 0:
            raise ValueError("The deployment tokenizer returned an invalid count.")
        return tokens + reply + self.additional_reasoning_tokens <= self.window


def _reply_limit(request: ChatCompletionRequest, provider: ModelProvider | None, default: int | None) -> int | None:
    """Respect adapter-level defaults and overrides after the model, call and provider merge."""
    body = TransportKwargs.from_request(request).body
    if provider is not None and provider.provider_type == "anthropic":
        # The Messages adapter always specifies a cap even when none was configured.
        return body["max_tokens"] if "max_tokens" in body else build_anthropic_payload(request)["max_tokens"]
    if request.api == "chat-completions" and provider and urlparse(provider.endpoint).hostname == "api.openai.com":
        # Hosted Chat Completions renames max_tokens and preserves an explicit max_completion_tokens.
        if "max_completion_tokens" in body:
            body.pop("max_tokens", None)
    limits = [body[key] for key in ("max_tokens", "max_completion_tokens", "max_output_tokens") if key in body]
    if len(limits) > 1:
        raise ValueError("The configured deployment has conflicting reply token limits.")
    return limits[0] if limits else default


_BUDGETS: ContextVar[Mapping[str, DeploymentBudget] | None] = ContextVar("deployment_budgets", default=None)


@contextmanager
def deployment_budgets(by_alias: Mapping[str, DeploymentBudget]) -> Generator[None, None, None]:
    """Scope deployed limits to this workflow and its DataDesigner workers."""
    contracts = dict(by_alias)
    if any(not isinstance(limit, DeploymentBudget) for limit in contracts.values()):
        raise TypeError("Each configured alias needs a deployment budget.")
    token = _BUDGETS.set(contracts)
    try:
        yield
    finally:
        _BUDGETS.reset(token)


def _budget_for(facade: Any) -> DeploymentBudget | None:
    budgets = _BUDGETS.get()
    if not budgets:
        return None
    budget = budgets.get(getattr(facade, "model_alias", None))
    if budget is not None and not isinstance(facade, ModelFacade):
        raise TypeError("A configured deployment needs a DataDesigner model facade.")
    return budget


def request_fits(facade: Any, /, **kwargs: Any) -> bool | None:
    """Size the initial rendered agenerate call. None means this alias has no deployment contract."""
    budget = _budget_for(facade)
    if budget is None:
        return None
    # DataDesigner 1.2 collects only the **kwargs of agenerate as model parameters.
    args = signature(ModelFacade.agenerate).bind(facade, **kwargs).arguments
    if args.get("tool_alias") is not None:
        raise ValueError("Detection sizing does not support dynamically fetched tools.")
    messages = prompt_to_messages(
        user_prompt=args["prompt"],
        system_prompt=args.get("system_prompt"),
        multi_modal_context=args.get("multi_modal_context"),
    )
    params = args.get("kwargs", {})
    params.pop("allow_multiple_choices", None)
    if facade._model_config.api == "responses":
        params["api"] = "responses"
    fields = facade._drop_multi_choice_request_fields(facade.consolidate_kwargs(**params))
    request = facade._build_chat_completion_request(
        [message.to_dict() for message in messages],
        fields,
        message_replay_data=[message.replay_data for message in messages],
    )
    return budget.fits(request, provider=facade.model_provider)


def _overflow() -> ProviderError:
    return ProviderError(
        ProviderErrorKind.CONTEXT_WINDOW_EXCEEDED, "The rendered request exceeds its deployment window."
    )


def reject_oversize(facade: Any) -> NoReturn:
    """Report a known initial refusal through the same row failure path as a provider refusal."""
    handle_llm_exceptions(_overflow(), facade.model_name, facade.model_provider_name)
    raise AssertionError("DataDesigner did not translate the context width failure.")


@dataclass
class _CheckedClient:
    client: Any
    budget: DeploymentBudget
    provider: ModelProvider
    dispatched: bool = False

    async def acompletion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        # Both APIs pass the consolidated request here, including parser corrections and restarts.
        self.dispatched = False
        if not self.budget.fits(request, provider=self.provider):
            raise _overflow()
        self.dispatched = True
        return await self.client.acompletion(request)


async def guarded_agenerate(facade: Any, /, **kwargs: Any) -> tuple[Any, Any]:
    """Keep the shared facade and client untouched while checking every attempt of this call."""
    budget = _budget_for(facade)
    if budget is None:
        return await facade.agenerate(**kwargs)
    checked = _CheckedClient(facade._client, budget, facade.model_provider)
    scoped = copy(facade)
    scoped._client = checked

    def track_usage(*args: Any, **params: Any) -> None:
        # The facade accounts in a finally block, even for a request refused locally.
        if checked.dispatched:
            facade._track_usage(*args, **params)

    scoped._track_usage = track_usage
    return await scoped.agenerate(**kwargs)
