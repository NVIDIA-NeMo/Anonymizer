# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An interrupted DataDesigner probe must restore both method ownership and trace scope."""

from __future__ import annotations

import asyncio
from contextvars import copy_context
from types import SimpleNamespace
from typing import Any

import pytest
from data_designer.engine.models.facade import ModelFacade

from anonymizer.engine.ndd._source_frame import designer_hook
from anonymizer.engine.ndd.adapter import _DataDesignerUsageProbe, _PrivateFacadeTraceColumn
from anonymizer.engine.ndd.context_budget import _TRACE_BINDER, DeploymentBudget, deployment_budgets, install_guard
from tests.engine.test_context_budget import _model


def _probe(designer: Any) -> _DataDesignerUsageProbe:
    return _DataDesignerUsageProbe(
        designer,
        enabled=True,
        collector=SimpleNamespace(dd_trace_enabled=True),
        workflow_name="synthetic",
        private_trace_columns=[_PrivateFacadeTraceColumn("answer")],
    )


def test_interrupted_designer_hook_restores_enclosing_trace() -> None:
    class Interrupted:
        count = 0

        @property
        def _create_resource_provider(self) -> Any:
            self.count += 1
            if self.count == 2:
                raise KeyboardInterrupt
            return lambda: None

    def check() -> None:
        designer = SimpleNamespace(_create_resource_provider=lambda: None)
        with _probe(designer):
            before = _TRACE_BINDER.get()
            assert before is not None
            with pytest.raises(KeyboardInterrupt), _probe(Interrupted()):
                pytest.fail("the designer hook was interrupted during entry")
            assert _TRACE_BINDER.get() is before

    copy_context().run(check)


@pytest.mark.parametrize("owned", [True, False])
@pytest.mark.parametrize("failure", [KeyboardInterrupt, asyncio.CancelledError, RuntimeError])
def test_partial_trace_setup_restores_methods(owned: bool, failure: type[BaseException]) -> None:
    class Client:
        def completion(self) -> str:
            return "original"

        @property
        def acompletion(self) -> Any:
            raise failure

    client = Client()
    if owned:
        vars(client)["completion"] = lambda: "instance"
    registry = SimpleNamespace(get_model=lambda _alias: client)
    provider = SimpleNamespace(model_registry=registry)
    designer = SimpleNamespace(_create_resource_provider=lambda: provider)
    before = [vars(obj).copy() for obj in (designer, registry, client)]
    with pytest.raises(failure), _probe(designer):
        designer._create_resource_provider().model_registry.get_model("test")

    assert [vars(obj) for obj in (designer, registry, client)] == before
    assert client.completion() == ("instance" if owned else "original")


def test_dispatcher_install_interruption_allows_retry() -> None:
    class Designer:
        interrupted = False

        @property
        def method(self) -> Any:
            return vars(self).get("method", lambda: "ordinary")

        @method.setter
        def method(self, value: Any) -> None:
            if not self.interrupted:
                self.interrupted = True
                raise KeyboardInterrupt
            vars(self)["method"] = value

    designer = Designer()

    def wrapper(original: Any) -> str:
        return f"patched {original()}"

    with pytest.raises(KeyboardInterrupt), designer_hook(designer, "method", wrapper):
        pytest.fail("first install interrupted")
    with designer_hook(designer, "method", wrapper):
        assert designer.method() == "patched ordinary"
    assert designer.method() == "ordinary"


def test_guard_install_interruption_restores_client(monkeypatch: pytest.MonkeyPatch) -> None:
    facade, requests = _model()
    before = vars(facade).copy()

    def interrupt(target: ModelFacade, name: str, value: Any) -> None:
        object.__setattr__(target, name, value)
        if name == "_track_usage":
            raise KeyboardInterrupt

    with deployment_budgets({facade.model_alias: DeploymentBudget(100, lambda _: 1)}):
        with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
            patch.setattr(ModelFacade, "__setattr__", interrupt)
            install_guard(facade)
        assert vars(facade) == before
        restore = install_guard(facade)
        restore()
    assert vars(facade) == before
    assert not requests
