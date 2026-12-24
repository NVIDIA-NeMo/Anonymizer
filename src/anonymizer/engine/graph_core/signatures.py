# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check operation callbacks against their declared keyword interface before execution."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from functools import partial
from types import SimpleNamespace, UnionType
from typing import Any, Literal, TypeVar, Union, get_args, get_origin, get_type_hints

from anonymizer.engine.graph_core.ports import Ports
from anonymizer.engine.graph_core.public_kernel import GraphRejection


def _mismatch(annotation: Any, expected: type, phase: bool) -> str | None:
    """Compare runtime classes. Check grouped parameters against a tuple of the input kind."""
    if annotation is Any or annotation is object or isinstance(annotation, TypeVar):
        return None
    origin = get_origin(annotation)
    if origin is Union or origin is UnionType:
        rules = [_mismatch(member, expected, phase) for member in get_args(annotation)]
        if None in rules:
            return None
        return "input_type_mismatch" if "input_type_mismatch" in rules else "phase_param_not_tuple"
    cls = origin or annotation
    if origin is Literal or not isinstance(cls, type):
        return None
    try:
        if phase:
            if not issubclass(tuple, cls):
                return "phase_param_not_tuple"
            args = get_args(annotation)
            if origin is tuple:
                if getattr(annotation, "__args__", None) == ():
                    return "phase_param_not_tuple"
                for item in args:
                    if item is not Ellipsis and _mismatch(item, expected, False):
                        return "input_type_mismatch"
                return None
            return _mismatch(args[0], expected, False) if args else None
        return None if issubclass(expected, cls) else "input_type_mismatch"
    except TypeError:
        # Some typing classes cannot serve as the second argument of issubclass.
        return None


def _input_hint(fn: Callable[..., Any], parameter: inspect.Parameter) -> Any:
    """Resolve this input alone. A return hint or unrelated parameter can refer to a missing name."""
    if parameter.annotation is inspect.Parameter.empty:
        return Any
    try:
        target = fn.func if isinstance(fn, partial) else fn
        if inspect.isclass(target):
            target = target.__init__
        elif not inspect.isroutine(target):
            target = target.__call__
        namespace = getattr(inspect.unwrap(target), "__globals__", {})
        hint = SimpleNamespace(__annotations__={"value": parameter.annotation})
        return get_type_hints(hint, globalns=namespace)["value"]
    except Exception:
        return Any


def check_signature(name: str, fn: Callable[..., Any], inputs: Ports, *, phase: bool) -> None:
    """An opaque signature skips binding checks. Unresolved hints skip only the class comparison."""
    if not callable(fn):
        raise GraphRejection("signature_mismatch", f"{name}: not_callable")
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return

    def reject(rule: str, parameter: str) -> None:
        raise GraphRejection("signature_mismatch", f"{name}: {rule} {parameter}")

    keywords = {n for n, p in params.items() if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD)}
    if not any(p.kind is p.VAR_KEYWORD for p in params.values()):
        for port in inputs:
            if port.name not in keywords:
                reject("input_not_a_parameter", port.name)
    names = {port.name for port in inputs}
    for n, p in params.items():
        if p.default is p.empty and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL):
            if n not in names or n not in keywords:
                reject("parameter_not_an_input", n)
    for port in inputs:
        if port.name in keywords:
            annotation = _input_hint(fn, params[port.name])
            if rule := _mismatch(annotation, port.kind.type_, phase):
                reject(rule, port.name)
