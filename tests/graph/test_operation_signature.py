# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An operation's callback must accept the data that its inputs supply."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, Literal

import pytest

import anonymizer.graph as g


@pytest.mark.parametrize(
    ("fn", "rule"),
    [
        (lambda txt: txt, "input_not_a_parameter"),
        (lambda text, application: text, "parameter_not_an_input"),
        (lambda text, /, **kwargs: text, "parameter_not_an_input"),
        (str.strip, "input_not_a_parameter"),
        (lambda text, *, required: text, "parameter_not_an_input"),
    ],
)
def test_rejects_invalid_keyword_binding(fn: Callable[..., Any], rule: str) -> None:
    with pytest.raises(g.GraphRejection, match=rule) as error:
        g.Operation("step", fn)
    assert error.value.code == "signature_mismatch"


def test_partial_keeps_effective_parameters_and_underlying_hints() -> None:
    def probe(optional: bool, text: bytes | None) -> str:
        pytest.fail("operation must not run")

    with pytest.raises(g.GraphRejection, match="input_type_mismatch"):
        g.Operation("read", partial(probe, True))


@pytest.mark.parametrize(
    ("annotation", "rule"),
    [
        (list[str], "phase_param_not_tuple"),
        (tuple[()], "phase_param_not_tuple"),
        (str, "phase_param_not_tuple"),
        (tuple[int, ...], "input_type_mismatch"),
        (Sequence[bytes], "input_type_mismatch"),
    ],
)
def test_phase_arguments_are_tuples_of_the_declared_kind(annotation: Any, rule: str) -> None:
    def run(text: Any) -> None:
        pytest.fail("operation must not run")

    run.__annotations__ = {"text": annotation}
    with pytest.raises(g.GraphRejection, match=rule):
        g.Operation.phase_scoped("batch", run)


@pytest.mark.parametrize("annotation", [tuple, Sequence, tuple[str, ...], Sequence[str], Any, object, "Unresolved"])
def test_valid_phase_supertypes_and_unresolved_hints(annotation: Any) -> None:
    def run(text: Any) -> Any:
        return text

    run.__annotations__ = {"text": annotation}
    g.Operation.phase_scoped("batch", run)


@pytest.mark.parametrize("annotation", [str | int, Literal["s"], object, Any, "Unresolved"])
def test_valid_target_annotations(annotation: Any) -> None:
    def run(text: Any, *, unused: bool = False) -> str:
        return text

    run.__annotations__ = {"text": annotation}
    g.Operation("step", run)


class _WrongText:
    def __call__(self, text: bytes) -> str:
        pytest.fail("signature checks must not run the callback")


class _WrongBatch:
    def __call__(self, text: list[str]) -> list[str]:
        pytest.fail("signature checks must not run the callback")


def test_non_callable_is_rejected_before_preparation() -> None:
    invalid: Any = 17
    with pytest.raises(g.GraphRejection, match="not_callable") as error:
        g.Operation("invalid", invalid)
    assert error.value.code == "signature_mismatch"


@pytest.mark.parametrize("fn", [_WrongText(), partial(_WrongText())])
def test_callable_object_checks_the_call_method(fn: Callable[..., Any]) -> None:
    with pytest.raises(g.GraphRejection, match="input_type_mismatch"):
        g.Operation("bad-input", fn)


def test_grouped_callable_checks_the_call_method() -> None:
    with pytest.raises(g.GraphRejection, match="phase_param_not_tuple"):
        g.Operation.phase_scoped("bad-batch", _WrongBatch())


@pytest.mark.parametrize("other", ["return", "unused"])
def test_unresolved_hint_does_not_hide_a_bad_input(other: str) -> None:
    def wrong(text: bytes, unused: Any = None) -> str:
        pytest.fail("signature checks must not run the callback")

    wrong.__annotations__[other] = "MissingAnnotation"
    with pytest.raises(g.GraphRejection, match="input_type_mismatch"):
        g.Operation("bad-text", wrong)


def test_grouped_tuple_checks_every_declared_item() -> None:
    def mixed(text: tuple[str, bytes]) -> str:
        pytest.fail("signature checks must not run the callback")

    with pytest.raises(g.GraphRejection, match="input_type_mismatch"):
        g.Operation.phase_scoped("mixed", mixed)
