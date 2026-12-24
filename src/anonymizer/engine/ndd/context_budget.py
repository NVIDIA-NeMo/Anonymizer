# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare and admit DataDesigner completions against scoped deployment contracts."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, NoReturn

from data_designer.config.models import ModelProvider
from data_designer.engine.models.clients.errors import ProviderError, ProviderErrorKind
from data_designer.engine.models.clients.types import ChatCompletionRequest, ChatCompletionResponse
from data_designer.engine.models.errors import ModelContextWindowExceededError, handle_llm_exceptions
from data_designer.engine.models.facade import _COMPLETION_REQUEST_FIELDS, ModelFacade
from data_designer.engine.models.utils import ChatMessage

from anonymizer.engine.ndd.request_size import DeploymentBudget, RequestSize

ContextBudgetExceeded = ModelContextWindowExceededError
logger = logging.getLogger("anonymizer.ndd")


@dataclass(frozen=True, eq=False)
class _Deployment:
    budget: DeploymentBudget
    scope: object = field(default_factory=object)
    _warning: Lock = field(default_factory=Lock)

    def observe(self, size: RequestSize) -> None:
        if self.budget.observe is None:
            return
        try:
            self.budget.observe(copy(size))
        except Exception:
            if self._warning.acquire(blocking=False):
                logger.warning("A deployment size observer failed.")


_BUDGETS: ContextVar[Mapping[str, _Deployment] | None] = ContextVar("deployment_budgets", default=None)


@contextmanager
def deployment_budgets(by_alias: Mapping[str, DeploymentBudget]) -> Generator[None, None, None]:
    """Scope deployed limits to this workflow and its DataDesigner workers."""
    contracts = dict(by_alias)
    if any(not isinstance(alias, str) or not alias.strip() for alias in contracts):
        raise ValueError("Each deployment alias must be a nonblank string.")
    if any(not isinstance(limit, DeploymentBudget) for limit in contracts.values()):
        raise TypeError("Each configured alias needs a deployment budget.")
    token = _BUDGETS.set({alias: _Deployment(limit) for alias, limit in contracts.items()})
    try:
        yield
    finally:
        _BUDGETS.reset(token)


def has_deployments() -> bool:
    """Only explicit deployments require a run-local client guard."""
    return bool(_BUDGETS.get())


def can_measure(alias: str) -> bool:
    """Can a speculative read for this alias yield a known fit? The actual attempt still needs sizing."""
    deployment = (_BUDGETS.get() or {}).get(alias)
    if deployment is None:
        return False
    budget = deployment.budget
    return budget.window is not None and (budget.count_prompt is not None or budget.count_payload is not None)


def _deployment_for(facade: Any) -> _Deployment | None:
    client = getattr(facade, "_client", None)
    if isinstance(client, _CheckedClient):
        return client.deployment
    budgets = _BUDGETS.get()
    if not budgets:
        return None
    deployment = budgets.get(getattr(facade, "model_alias", None))
    if deployment is not None and not isinstance(facade, ModelFacade):
        raise TypeError("A configured deployment needs a DataDesigner model facade.")
    return deployment


def _plain_json(value: Any) -> bool:
    # JSON would otherwise coerce tuples to lists, numeric keys to strings and subclasses to primitives.
    if type(value) is dict:
        return all(type(k) is str and _plain_json(v) for k, v in value.items())
    if type(value) is list:
        return all(_plain_json(v) for v in value)
    return value is None or type(value) in (str, bool, int, float)


def _fingerprint(request: ChatCompletionRequest, provider: ModelProvider, size: RequestSize) -> bytes | None:
    # Include all adapter inputs, ordering, model and replay data. Keep no prompt, URL or headers.
    fields = {k: v for k, v in vars(request).items() if k != "extra_headers"}
    try:
        if not _plain_json(fields):
            return None
        data = json.dumps(
            (provider.name, provider.provider_type, provider.endpoint, fields, vars(size)),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError, RecursionError):
        # Opaque provider data is never grounds for skipping a fresh check.
        return None
    return hashlib.sha256(data.encode(errors="surrogatepass")).digest()


@dataclass(frozen=True, eq=False, repr=False)
class PreparedAttempt:
    """An invocation-owned initial size check. The caller explicitly selects its branch."""

    size: RequestSize | None = None
    _scope: object | None = None
    _proof: bytes | None = None

    @property
    def fits(self) -> bool | None:
        return self.size.fits if self.size is not None else None

    def matches(self, deployment: _Deployment, request: ChatCompletionRequest, provider: ModelProvider) -> bool:
        return (
            self._scope is deployment.scope
            and self._proof is not None
            and self.size is not None
            and self._proof == _fingerprint(request, provider, self.size)
        )


class _Recorded(BaseException):
    """Stop the isolated DD generation before parsing or error translation."""

    def __init__(self, request: ChatCompletionRequest) -> None:
        self.request = request


class _Recorder(ModelFacade):
    def completion(
        self,
        messages: list[ChatMessage],
        skip_usage_tracking: bool = False,
        *,
        allow_multiple_choices: bool = True,
        **kwargs: Any,
    ) -> NoReturn:
        # Stop before DD logs prompt data, accounts usage or acquires a client lease.
        params = self.consolidate_kwargs(**kwargs)
        if not allow_multiple_choices:
            params = self._drop_multi_choice_request_fields(params)
        # DD drops unknown keys with a warning. Only the real attempt should emit it.
        request = self._build_chat_completion_request(
            [message.to_dict() for message in messages],
            {k: v for k, v in params.items() if k in _COMPLETION_REQUEST_FIELDS},
            message_replay_data=[message.replay_data for message in messages],
        )
        raise _Recorded(request)


def prepare_attempt(facade: Any, /, **kwargs: Any) -> PreparedAttempt:
    """Run DD's synchronous twin to its first request with no real client, tools or usage."""
    deployment = _deployment_for(facade)
    if deployment is None:
        return PreparedAttempt()
    if kwargs.get("tool_alias") is not None:
        raise ValueError("Detection sizing does not support dynamically fetched tools.")
    inference = facade._model_config.inference_parameters
    if any(hasattr(getattr(inference, key, None), "sample") for key in ("temperature", "top_p")):
        # DD samples these on every consolidation. Planning must not advance the generator.
        return PreparedAttempt()
    no_client: Any = None
    isolated = _Recorder(facade._model_config, facade._model_provider_registry.model_copy(), client=no_client)
    try:
        isolated.generate(**kwargs)
    except _Recorded as captured:
        # DD consolidates provider extras shallowly. A counter can still own the original options.
        request = deepcopy(captured.request)
    else:
        raise AssertionError("DataDesigner did not prepare a completion.")
    provider = isolated.model_provider.model_copy()
    resolved = deployment.budget.resolve(request, provider=provider, alias=isolated.model_alias)
    return PreparedAttempt(resolved.size, deployment.scope, _fingerprint(request, provider, resolved.size))


def request_fits(facade: Any, /, **kwargs: Any) -> bool | None:
    """Compatibility preflight for callers that only need a verdict."""
    return prepare_attempt(facade, **kwargs).fits


def _overflow() -> ProviderError:
    return ProviderError(
        ProviderErrorKind.CONTEXT_WINDOW_EXCEEDED, "The rendered request exceeds its deployment window."
    )


def reject_oversize(facade: Any) -> NoReturn:
    """Report a known initial refusal through the same row failure path as a provider refusal."""
    handle_llm_exceptions(_overflow(), facade.model_name, facade.model_provider_name)
    raise AssertionError("DataDesigner did not translate the context width failure.")


_INITIAL: ContextVar[PreparedAttempt | None] = ContextVar("initial_attempt", default=None)
_REFUSED: ContextVar[object | None] = ContextVar("refused_client", default=None)
_NATIVE: ContextVar[bool] = ContextVar("native_trace", default=False)


@dataclass(eq=False, repr=False)
class _CheckedClient:
    client: Any
    deployment: _Deployment
    facade: ModelFacade
    marker: object = field(default_factory=object)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.client, name)

    def _admit(self, request: ChatCompletionRequest) -> ChatCompletionRequest:
        # Isolate nested template fields from callback-owned inputs until handed to the client.
        dispatched = False
        try:
            selected = deepcopy(request)
            self._check(selected)
            dispatched = True
            return selected
        finally:
            _REFUSED.set(None if dispatched else self.marker)

    def _check(self, request: ChatCompletionRequest) -> None:
        initial = _INITIAL.get()
        if initial is not None:
            # A correction, restart or tool follow-up is a new attempt, even on an identical prompt.
            _INITIAL.set(None)
        provider = self.facade.model_provider
        if (
            initial is not None
            and initial.size is not None
            and initial.size.alias == self.facade.model_alias
            and initial.matches(self.deployment, request, provider)
        ):
            size = initial.size
        else:
            size = self.deployment.budget.resolve(request, provider=provider, alias=self.facade.model_alias).size
        self.deployment.observe(size)
        if size.fits is False:
            raise _overflow()

    def completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        return self.client.completion(self._admit(request))

    async def acompletion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        return await self.client.acompletion(self._admit(request))


def was_dispatched(facade: Any) -> bool:
    client = getattr(facade, "_client", None)
    return not isinstance(client, _CheckedClient) or _REFUSED.get() is not client.marker


def should_trace(facade: Any) -> bool:
    """Native columns supply their own traces. Locally refused attempts have no messages to report."""
    return not _NATIVE.get() and was_dispatched(facade)


def install_guard(facade: Any) -> Callable[[], None]:
    """Guard an invocation-owned model before installing DD private trace hooks."""
    deployment = _deployment_for(facade)
    if deployment is None or isinstance(facade._client, _CheckedClient):
        return lambda: None
    checked = _CheckedClient(facade._client, deployment, facade)
    previous = vars(facade).get("_track_usage")
    track = facade._track_usage

    def track_usage(*args: Any, **params: Any) -> None:
        # The facade accounts in a finally block, even for a request refused locally.
        if was_dispatched(facade):
            track(*args, **params)

    def restore() -> None:
        object.__setattr__(facade, "_client", checked.client)
        if previous is None:
            vars(facade).pop("_track_usage", None)
        else:
            object.__setattr__(facade, "_track_usage", previous)

    try:
        facade._client = checked
        facade._track_usage = track_usage
        return restore
    except BaseException:
        # The caller has no cleanup callback until both assignments have succeeded.
        restore()
        raise


_TraceBinder = Callable[[ModelFacade, ModelFacade, Callable[[], bool]], None]
_TRACE_BINDER: ContextVar[_TraceBinder | None] = ContextVar("checked_facade_trace", default=None)


@contextmanager
def trace_checked_calls(bind: _TraceBinder) -> Generator[None]:
    """Let the run's private trace probe bind its wrappers to each checked copy."""
    token = _TRACE_BINDER.set(bind)
    try:
        yield
    finally:
        _TRACE_BINDER.reset(token)


async def guarded_agenerate(
    facade: Any, /, *, native_trace: bool = False, prepared: PreparedAttempt | None = None, **kwargs: Any
) -> tuple[Any, Any]:
    """Supply the selected initial check to the real client, including standalone facade calls."""
    scoped = facade
    cleanup = None
    if not isinstance(getattr(facade, "_client", None), _CheckedClient) and _deployment_for(facade) is not None:
        # Standalone users can share facades. Rebind closure-based trace wrappers to the isolated copy.
        scoped = copy(facade)
        for name in ("agenerate", "acompletion"):
            vars(scoped).pop(name, None)
        cleanup = install_guard(scoped)
        bind = _TRACE_BINDER.get()
        if bind is not None and not native_trace:
            bind(facade, scoped, lambda: was_dispatched(scoped))
    initial = _INITIAL.set(prepared)
    native = _NATIVE.set(native_trace)
    try:
        return await scoped.agenerate(**kwargs)
    finally:
        _NATIVE.reset(native)
        _INITIAL.reset(initial)
        if cleanup is not None:
            cleanup()
            for name in ("agenerate", "acompletion"):
                vars(scoped).pop(name, None)
