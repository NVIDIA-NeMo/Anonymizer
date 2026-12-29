# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An unfinished protect call must leave the caller's Session reusable, including on a late interruption."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

import pytest

from anonymizer import graph as g
from anonymizer.engine.graph_core.execution import run_prepared
from anonymizer.engine.graph_core.kernel import run_in_frame
from anonymizer.measurement import MeasurementCollector, measurement_session
from tests.graph.test_session import check, fold, prepared


class _Sink:
    """A caller-owned streaming destination. No stage data is persisted."""

    def __init__(self, stage: str, on_write: Callable[[], None]) -> None:
        self.stage = stage
        self.on_write = on_write
        self.closed = False

    def write_record(self, record: dict[str, Any]) -> None:
        if record.get("stage") == self.stage:
            self.on_write()

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize("stage", ["graph_reconcile", "graph_protect"])
@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt, asyncio.CancelledError, SystemExit, None])
def test_interruption_before_return_preserves_session(stage: str, failure: type[BaseException] | None) -> None:
    session = g.Session(stable_replacements=True)
    token = g.CancelToken()
    plan = prepared(fold(), check(), session=session)
    original = session.snapshot().to_bytes()

    def stop() -> None:
        if failure is None:
            token.cancel()
        else:
            raise failure

    sink = _Sink(stage, stop)
    collector = MeasurementCollector(record_sink=sink, fail_on_write_error=True)
    with measurement_session(collector):
        if failure is None:
            result = g.protect(plan, session=session, cancel=token)
            assert token.cancelled
            assert result.state.cancelled and result.session_changes.accepted == 0
        else:
            with pytest.raises(failure):
                g.protect(plan, session=session, cancel=token)

    assert not sink.closed
    assert session.snapshot().to_bytes() == original
    retry = g.protect(plan, session=session)
    assert retry.session_changes.accepted == 1
    restored = g.Session.restore(g.SessionSnapshot.from_bytes(session.snapshot().to_bytes()))
    replay = g.protect(plan, session=restored)
    assert replay.protected == retry.protected
    assert replay.session_changes.reused == 1 and restored.snapshot() == session.snapshot()


def test_interrupted_reservation_setup_cannot_leave_session_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    session = g.Session(stable_replacements=True)
    plan = prepared(fold(), session=session)
    hold = session._hold

    @contextmanager
    def interrupted() -> Generator[None]:
        with hold():
            yield
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(session, "_hold", interrupted)
        with pytest.raises(KeyboardInterrupt), session._deferred():
            pytest.fail("setup was interrupted before entering the body")

    with session._deferred():
        assert g.protect(plan, session=session).session_changes.accepted == 1
    assert session.revision == session.size == 1


def test_last_empty_phase_propagates_inherited_cancellation() -> None:
    token = g.CancelToken()

    def finish(text: tuple[str, ...]) -> list[str]:
        assert not text
        token.cancel()
        return []

    phase = g.Operation.phase_scoped("finish", finish)
    plan = prepared(phase, texts=())
    result = run_in_frame(run_prepared, plan, on_empty=(phase,), token=token)
    assert result.state.cancelled
