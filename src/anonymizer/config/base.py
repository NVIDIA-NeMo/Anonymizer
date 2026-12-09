# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING, Any, LiteralString, Self, cast

from pydantic import BaseModel, ConfigDict, GetCoreSchemaHandler, ValidationError
from pydantic_core import CoreSchema, PydanticCustomError, core_schema

# Context entries of pydantic's own errors that hold the input rather than the schema.
_INPUT_CONTEXT = {"union_tag_invalid": ("tag",)}


def _bare(error: BaseException) -> BaseException:
    """A copy of a validator's exception with its message only: no cause, context or traceback, whose frames and
    chained exceptions can hold the value it was checking."""
    try:
        bare = type(error)(str(error))
    except Exception:  # a type that cannot be built from its message alone
        bare = ValueError(str(error))
    bare.__suppress_context__ = True
    return bare


def without_inputs(exc: ValidationError) -> ValidationError:
    """``exc`` rebuilt with no input: each error keeps its type, location and message, its input is None, a context
    entry that repeats the input is replaced, a validator's exception keeps only its message, and a union member
    keeps its class name in the location."""
    lines: list[Any] = []
    for item in exc.errors(include_url=False):
        ctx = dict(item.get("ctx") or {})
        for key in _INPUT_CONTEXT.get(item["type"], ()):
            ctx[key] = "…"
        if isinstance(ctx.get("error"), BaseException):
            ctx["error"] = _bare(ctx["error"])
        loc = tuple(_MEMBER_LABELS.get(part, part) if isinstance(part, str) else part for part in item["loc"])
        line: Any = {"type": item["type"], "loc": loc, "input": None}
        if ctx:
            line["ctx"] = ctx
        try:
            ValidationError.from_exception_data(exc.title, [line])
        except (KeyError, TypeError, ValueError):  # an error type pydantic cannot rebuild by name
            # Without a context, pydantic prints the template as it is, so the message needs no escaping.
            line["type"] = PydanticCustomError(cast("LiteralString", item["type"]), cast("LiteralString", item["msg"]))
            line.pop("ctx", None)
        lines.append(line)
    return ValidationError.from_exception_data(exc.title, lines, hide_input=True)


def _hide_inputs(data: Any, handler: Any) -> Any:
    problem = None
    try:
        return handler(data)
    except ValidationError as exc:
        problem = without_inputs(exc)
    raise problem  # outside the except, so it has no __context__


# A union names each member by its outermost validator. The wrapper's label, mapped to the label the member had
# without it: its class name, or the name of its outermost model validator.
_MEMBER_LABELS: dict[str, str] = {}


def _member_label(cls: type, schema: Any) -> str:
    if schema.get("type") == "function-after":
        return f"function-after[{schema['function']['function'].__name__}()]"
    return cls.__name__


class HiddenInputModel(BaseModel):
    """Base for the models whose validation errors carry no input.

    A ValidationError raised by one of these classes holds no value it was given: on construction, model_validate,
    model_validate_json (including JSON that does not parse), model_validate_strings, assignment to a field of a frozen
    subclass, validation through TypeAdapter(cls).validate_python or validate_json of well-formed JSON, and validation
    as a field of another model. Its input is None in errors() and json(); str(), repr(), args, __notes__ and a pickled
    copy hold no value; it has no __cause__ or __context__; and a context entry that repeats the input (a discriminator
    tag) is replaced. The location still names fields, list positions and mapping keys, an unknown field's name among
    them: they are names the caller typed. A message from this package's validators may name an entity label, a
    template placeholder, or the input path or URL scheme, and no other value. Not covered: JSON that does not parse
    given to a TypeAdapter or to another model, an error another model raises about its own fields, and
    model_copy(update=...) and model_construct, which do not validate. tests/config/test_input_hiding.py checks each
    sentence.
    """

    model_config = ConfigDict(hide_input_in_errors=True)

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        # Wraps the whole schema, the class's own model validators included, wherever the class is validated.
        schema = handler(source)
        # The model's ref moves to the wrapper, so other schemas still refer to it by name ($defs in JSON schema).
        ref = cast("dict[str, Any]", schema).pop("ref", None)

        def hide_inputs(data: Any, handler: Any) -> Any:
            return _hide_inputs(data, handler)

        # A name of its own, so the wrapper's union label maps back to the one the class had without it.
        hide_inputs.__name__ = f"hide_inputs_{cls.__module__}.{cls.__qualname__}"
        _MEMBER_LABELS[f"function-wrap[{hide_inputs.__name__}()]"] = _member_label(cls, schema)
        return core_schema.no_info_wrap_validator_function(hide_inputs, schema, ref=ref)

    @classmethod
    def model_validate_json(cls, json_data: Any, **kwargs: Any) -> Self:
        # JSON that does not parse fails before any validator runs, with the whole text as its input.
        problem = None
        try:
            return super().model_validate_json(json_data, **kwargs)
        except ValidationError as exc:
            problem = without_inputs(exc)
        raise problem

    if not TYPE_CHECKING:  # hidden from type checkers, so they still report assignment to a frozen field

        def __setattr__(self, name: str, value: Any) -> None:
            if not self.model_config.get("frozen"):
                super().__setattr__(name, value)
                return
            # pydantic's own frozen error ignores hide_input_in_errors and would echo the value, which may be PII.
            raise ValidationError.from_exception_data(
                type(self).__name__, [{"type": "frozen_instance", "loc": (name,), "input": None}], hide_input=True
            )


class FrozenConfig(HiddenInputModel):
    """Base for the frozen config models: unknown keys rejected, and the validation errors of HiddenInputModel."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
