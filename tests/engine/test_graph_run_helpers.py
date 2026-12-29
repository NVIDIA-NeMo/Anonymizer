# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The shared invocation runner and the dict output kinds: plain-copied, except the dict-copied metric kinds evaluate()
reads."""

from __future__ import annotations

import datetime as dt
import decimal
import enum
import json
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

from anonymizer.engine.graph_core.authoring import (
    Datum,
    Limits,
    Operation,
    Workflow,
)
from anonymizer.engine.graph_core.kernel import run_in_frame
from anonymizer.engine.graph_core.ports import TARGET, TEXT, OperationIO
from anonymizer.engine.graph_core.public_kernel import CancelToken
from anonymizer.engine.ndd import backend
from anonymizer.engine.ndd.backend import register_plain_kind, rows_as_graph, run_invocation
from anonymizer.interface.errors import AnonymizerWorkflowError

PLAIN_KINDS = ("replacement-map", "replacement-application")
# evaluate()'s metric kinds keep copy=dict, so an unreadable judge value reaches its verifier as could_not_assess.
DICT_KINDS = ("replace-metrics", "rewrite-metrics", "coverage-metrics")
MODULES = (
    "anonymizer.interface.anonymizer",
    "anonymizer.engine.rewrite.rewrite_workflow",
    "anonymizer.engine.replace.route",
)
METRICS = OperationIO("metrics", register_plain_kind("test-plain-metrics"))
LIMITS = Limits(max_operations=4, max_targets=4, max_mentions=0, max_context_items=0)


class _Tolerated(Exception):
    pass


@pytest.mark.parametrize("first", MODULES)
def test_dict_kinds_copy_to_plain_except_evaluate_metrics_whatever_the_import_order(first: str) -> None:
    rest = [m for m in MODULES if m != first]
    script = "\n".join(
        [
            *(f"import {m}" for m in (first, *rest)),
            "from anonymizer.engine.ndd.backend import _plain",
            "from anonymizer.engine.graph_core.public_kernel import kind",
            f"print(all(kind(n).copy is _plain for n in {PLAIN_KINDS!r}) and all(kind(n).copy is dict for n in {DICT_KINDS!r}))",
        ]
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True"


def _metrics_workflow(value: Any) -> Workflow:
    def produce(text: str) -> dict[str, Any]:
        return {"text": text, "metrics": value}

    return Workflow("w", (Operation("produce", produce, (TEXT,), (TEXT, METRICS)),))


@pytest.mark.parametrize(
    "bad",
    [
        pd.NA,
        pd.NaT,
        np.datetime64("2026-01-01"),
        np.datetime64("2026-01-01T00:00:00.000000000"),
        np.timedelta64(5, "ns"),
        np.timedelta64(5, "D"),
        pd.Series([1, 2]),
        b"\xff",
        object(),
    ],
)
def test_a_value_with_no_plain_form_fails_its_target(bad: object) -> None:
    graph = rows_as_graph(["a"])
    workflow = _metrics_workflow({"score": bad})
    result = backend.protect(backend.prepare(graph, workflow, limits=LIMITS))
    assert [entry.reason for entry in result.state.entries if entry.error is not None] == ["invalid_output"]
    with pytest.raises(TypeError):
        run_invocation(graph, workflow, LIMITS)


def test_numpy_values_tuples_and_keys_are_converted_to_plain_python() -> None:
    value = {
        "array": np.array([1, 2]),
        "pair": ("a", np.float64(0.5)),
        "count": np.int64(3),
        "nan": np.float64("nan"),
        1: {"nested": [True, None]},
    }
    graph = rows_as_graph(["a"])
    metrics = run_invocation(graph, _metrics_workflow(value), LIMITS).value(graph.targets[0], METRICS)
    assert metrics is not None
    assert metrics["array"] == [1, 2] and [type(v) for v in metrics["array"]] == [int, int]
    assert metrics["pair"] == ["a", 0.5] and type(metrics["pair"][1]) is float
    assert type(metrics["count"]) is int and metrics["count"] == 3
    assert metrics["nan"] is None
    assert metrics["1"] == {"nested": [True, None]}


@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf"), np.float64("nan")])
def test_nan_and_infinity_become_none_so_the_value_is_strict_json(number: float) -> None:
    graph = rows_as_graph(["a"])
    metrics = run_invocation(graph, _metrics_workflow({"score": number, "items": [number]}), LIMITS).value(
        graph.targets[0], METRICS
    )
    assert metrics == {"score": None, "items": [None]}
    json.dumps(metrics, allow_nan=False)


def test_a_plain_value_is_copied_deeply() -> None:
    value = {"score": 0.5, "nested": {"items": [1, "x", None, True]}}
    graph = rows_as_graph(["a"])
    result = run_invocation(graph, _metrics_workflow(value), LIMITS)
    metrics = result.value(graph.targets[0], METRICS)
    assert metrics == value
    assert metrics is not value and metrics["nested"] is not value["nested"]


@pytest.mark.parametrize(
    ("value", "plain"),
    [
        (pd.Timestamp("2026-01-01"), "2026-01-01T00:00:00"),
        (dt.date(2026, 1, 1), "2026-01-01"),
        (dt.timedelta(days=1), "P1D"),
        (decimal.Decimal("1.5"), "1.5"),
        (b"ab", "ab"),
        ({2, 1}, [1, 2]),
        (enum.IntEnum("Level", "LOW HIGH").HIGH, 2),
        (complex(0, 1), "1j"),
        ({1: "a", "1": "b"}, {"1": "b"}),
        ({True: 1, None: 2, (1, 2): 3}, {"true": 1, "None": 2, "1,2": 3}),
    ],
)
def test_values_pydantic_core_converts(value: object, plain: object) -> None:
    graph = rows_as_graph(["a"])
    metrics = run_invocation(graph, _metrics_workflow({"v": value}), LIMITS).value(graph.targets[0], METRICS)
    assert metrics == {"v": plain}


def _failing(error: Exception, *, verifier: bool) -> Workflow:
    def fail(*_: Any, **__: Any) -> Any:
        raise error

    if verifier:
        step = Operation.verifier("check", fail)
    else:
        step = Operation("step", fail)
    return Workflow("w", (step,))


def test_a_verifier_error_is_not_raised() -> None:
    run_invocation(rows_as_graph(["a"]), _failing(ValueError("no"), verifier=True), LIMITS)


def test_a_tolerated_error_is_not_raised_and_another_is() -> None:
    graph = rows_as_graph(["a"])
    run_invocation(graph, _failing(_Tolerated(), verifier=False), LIMITS, tolerate=(_Tolerated,))
    with pytest.raises(ValueError):
        run_invocation(graph, _failing(ValueError("no"), verifier=False), LIMITS, tolerate=(_Tolerated,))


def test_cancellation_raises() -> None:
    token = CancelToken()
    token.cancel()
    workflow = Workflow("w", (Operation("step", lambda text: text),))
    with pytest.raises(AnonymizerWorkflowError, match="cancelled"):
        run_in_frame(run_invocation, rows_as_graph(["a"]), workflow, LIMITS, token=token)


def test_on_empty_operations_see_the_empty_input() -> None:
    seen: list[tuple] = []
    body = Operation.phase_scoped("body", lambda target: seen.append(target) or [], (TARGET,))
    run_invocation(rows_as_graph([]), Workflow("w", (body,)), LIMITS, on_empty=(body,))
    assert seen == [()]


def test_rows_as_graph_writes_none_as_empty_only_when_asked() -> None:
    assert [d.text for d in rows_as_graph([None, 1]).targets] == ["None", "1"]
    assert [d.text for d in rows_as_graph([None, 1], none_as_empty=True).targets] == ["", "1"]
    assert all(isinstance(d, Datum) for d in rows_as_graph(["x"]).targets)


def _judge(run: Any) -> Any:
    from anonymizer.interface.anonymizer import REPLACE_METRICS, _Judge

    return _Judge("judge", OperationIO("metrics", REPLACE_METRICS), (), run)


def test_evaluate_calls_its_bodies_on_empty_input() -> None:
    from anonymizer.interface.anonymizer import _evaluate_on_graph

    seen: list[int] = []
    _evaluate_on_graph(pd.DataFrame({"c": []}), "c", [_judge(lambda df: (seen.append(len(df)) or df, []))])
    assert seen == [0]


def test_evaluate_writes_a_missing_candidate_as_empty_text() -> None:
    from anonymizer.interface.anonymizer import _evaluate_on_graph

    _, _, result = _evaluate_on_graph(pd.DataFrame({"c": [None]}), "c", [_judge(lambda df: (df, []))])
    assert [d.text for d in result.targets] == [""]


def test_rewrite_tolerates_an_unavailable_rewrite() -> None:
    from anonymizer.config.rewrite import EvaluationCriteria
    from anonymizer.engine.rewrite.rewrite_workflow import RewriteUnavailable, _protect_rewrite

    graph = rows_as_graph(["a"])
    _protect_rewrite(graph, lambda target: [RewriteUnavailable("no text")], EvaluationCriteria())


def test_run_invocation_uses_admitted_nodes_to_classify_callback_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = rows_as_graph(["a"])
    workflow = _failing(ValueError("callback"), verifier=False)

    def no_second_walk(self: Workflow, prefix: str = "") -> None:
        raise AssertionError("A second traversal would classify the wrong operation")

    monkeypatch.setattr(Workflow, "flatten", no_second_walk)
    with pytest.raises(ValueError, match="callback"):
        run_invocation(graph, workflow, LIMITS)


def test_empty_phase_must_be_the_admitted_callback() -> None:
    from anonymizer.graph import GraphRejection

    calls: list[str] = []
    admitted = Operation.phase_scoped("body", lambda target: calls.append("accepted") or [], (TARGET,))
    other = Operation.phase_scoped("body", lambda target: calls.append("other") or [], (TARGET,))
    with pytest.raises(GraphRejection, match="capability_not_admitted: empty phase"):
        run_invocation(rows_as_graph([]), Workflow("w", (admitted,)), LIMITS, on_empty=(admitted, other))
    assert not calls


def test_frame_limits_count_nested_declarations_without_running_them() -> None:
    from anonymizer.engine.graph_core.execution import frame_limits

    graph = rows_as_graph(["a", "bc"])
    nested = Workflow("inner", (Operation("trim", lambda text: text.strip()),))
    workflow = Workflow("outer", (nested, Operation("normalize", lambda text: text.lower())))
    limits = frame_limits(graph, workflow)
    assert limits == Limits(max_operations=2, max_targets=2, max_mentions=3, max_context_items=0)
    assert frame_limits(graph, workflow, max_mentions=0).max_mentions == 0
    assert run_invocation(graph, workflow, limits).prepared.names == ("inner/trim", "normalize")


def test_empty_phase_uses_the_compiled_keyword_inputs() -> None:
    seen: list[tuple[tuple, tuple]] = []

    def body(*, target: tuple, text: tuple) -> list:
        seen.append((target, text))
        return []

    phase = Operation.phase_scoped("body", body, (TARGET, TEXT))
    run_invocation(rows_as_graph([]), Workflow("w", (phase,)), LIMITS, on_empty=(phase,))
    assert seen == [((), ())]


@pytest.mark.parametrize("before", [True, False])
def test_empty_phases_stop_at_parent_cancellation(before: bool) -> None:
    token = CancelToken()
    calls: list[str] = []

    def first(target: tuple) -> list:
        calls.append("first")
        token.cancel()
        return []

    if before:
        token.cancel()
    phases = (
        Operation.phase_scoped("first", first, (TARGET,)),
        Operation.phase_scoped("second", lambda target: calls.append("second") or [], (TARGET,)),
    )
    with pytest.raises(AnonymizerWorkflowError, match="cancelled"):
        run_in_frame(run_invocation, rows_as_graph([]), Workflow("w", phases), LIMITS, on_empty=phases, token=token)
    assert calls == ([] if before else ["first"])
