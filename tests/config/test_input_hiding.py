# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Each sentence of ``HiddenInputModel``'s promise: its validation errors hold no input, on every entry point."""

from __future__ import annotations

import importlib
import json
import pickle
import pkgutil
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError, create_model

import anonymizer
from anonymizer.config.anonymizer_config import (
    AnonymizerConfig,
    AnonymizerInput,
    Detect,
    DetectionScope,
    EvaluateConfig,
    Rewrite,
    TextRecord,
    TextRecordsInput,
)
from anonymizer.config.base import HiddenInputModel
from anonymizer.config.regex import BuiltinRegex, RegexLimits, RegexRule
from anonymizer.config.replace_strategies import Annotate, Hash, Redact, Substitute
from anonymizer.config.rewrite import PrivacyGoal
from anonymizer.config.validator import EntityDecision, EntityValidator, LLMValidator, ValidationCandidate
from anonymizer.engine.schemas.detection import LatentEntitySchema
from anonymizer.interface.cli.params import _DetectFlags
from anonymizer.interface.factory import GlinerEndpoint, NativeGliner

S = "zqxSENT"


class _ProbeValidator(EntityValidator):
    """EntityValidator refuses construction of the base class, so it is probed through a subclass."""

    threshold: float = 0.5

    def validate_candidates(self, text: str, candidates: tuple[ValidationCandidate, ...]) -> list[EntityDecision]:
        return []


# A valid input for each class, to which one field at a time is set to a marker value.
BASES: dict[type[BaseModel], dict[str, Any]] = {
    AnonymizerConfig: {"replace": {"kind": "redact"}},
    Detect: {},
    LLMValidator: {},
    _ProbeValidator: {},
    ValidationCandidate: {"id": "c1", "value": "v", "label": "l", "start": 0, "end": 1, "source": "gliner"},
    EntityDecision: {"id": "c1", "decision": "keep"},
    _DetectFlags: {},
    DetectionScope: {"effective_labels": [], "allowed_labels": None, "excluded_labels": [], "gliner_threshold": 0.3},
    Rewrite: {},
    PrivacyGoal: {},
    Substitute: {},
    Redact: {},
    Annotate: {},
    Hash: {"key": "k" * 20},
    RegexLimits: {},
    BuiltinRegex: {"label": "email"},
    RegexRule: {"label": "lbl", "pattern": "a+"},
    AnonymizerInput: {"source": "x.csv"},
    TextRecord: {"id": "1", "text": "t"},
    TextRecordsInput: {"records": [{"id": "1", "text": "t"}]},
    EvaluateConfig: {},
    LatentEntitySchema: {
        "category": "latent_identifier",
        "label": "l",
        "value": "v",
        "confidence": "high",
        "evidence": ["e"],
        "rationale": "r" * 25,
    },
    NativeGliner: {},
    GlinerEndpoint: {"url": "http://localhost:1", "model": "m", "api_key_env": None},
}
VALUES: list[Any] = [S, [S], {"k": S}, 3.5, {"k": [S]}, f"{{{S}}}", f"{{label:{S}}}"]

# The only messages that may name a value the caller gave (an entity label, a template placeholder, the input path).
# The exemption covers the message text, never the error's input.
NAMED = {
    (Detect, "entity_labels"),
    (Detect, "excluded_entity_labels"),
    (Detect, "entity_label_examples"),
    (_DetectFlags, "entity_labels"),
    (_DetectFlags, "excluded_entity_labels"),
    (_DetectFlags, "entity_label_examples"),
    (BuiltinRegex, "label"),
    (RegexRule, "label"),
    (Redact, "format_template"),
    (Annotate, "format_template"),
    (Hash, "format_template"),
    (AnonymizerInput, "source"),
}


def _anonymizer_models() -> set[type[BaseModel]]:
    for module in pkgutil.walk_packages(anonymizer.__path__, "anonymizer."):
        if not module.name.endswith("__main__"):
            importlib.import_module(module.name)
    found: set[type[BaseModel]] = set()
    stack = list(BaseModel.__subclasses__())
    while stack:
        cls = stack.pop()
        stack.extend(cls.__subclasses__())
        if cls.__module__.startswith("anonymizer."):
            found.add(cls)
    return found


def _registry_violations(classes: set[type[BaseModel]]) -> set[str]:
    """A model that hides input without the base, or derives from the base and turns hiding off."""
    return {
        cls.__qualname__
        for cls in classes
        if bool(cls.model_config.get("hide_input_in_errors")) != issubclass(cls, HiddenInputModel)
    }


def test_registry_every_hiding_model_derives_from_the_base() -> None:
    assert not _registry_violations(_anonymizer_models())


def test_registry_check_catches_both_ways_to_break_it() -> None:
    class HidesWithoutBase(BaseModel):
        model_config = ConfigDict(hide_input_in_errors=True)

    class TurnsHidingOff(HiddenInputModel):
        model_config = ConfigDict(hide_input_in_errors=False)

    assert _registry_violations({HidesWithoutBase, TurnsHidingOff}) == {
        HidesWithoutBase.__qualname__,
        TurnsHidingOff.__qualname__,
    }


def test_every_registered_class_is_probed() -> None:
    concrete = {cls for cls in _anonymizer_models() if issubclass(cls, HiddenInputModel) and cls.model_fields}
    # EntityValidator cannot be constructed itself; _ProbeValidator probes it.
    assert concrete - {EntityValidator} <= set(BASES)


def _chain(exc: BaseException) -> list[BaseException]:
    out: list[BaseException] = []
    current: BaseException | None = exc
    while current is not None and current not in out:
        out.append(current)
        current = current.__cause__ or current.__context__
    return out


def _ctx_error_texts(exc: ValidationError, named: bool = False) -> list[str]:
    """The text an error's ``ctx`` exceptions still hold: their attributes, cause, context and traceback locals. For
    a NAMED field the exception's own message is left out, as in the error's message."""
    texts: list[str] = []
    for item in exc.errors():
        error = (item.get("ctx") or {}).get("error")
        seen: list[BaseException] = []
        while isinstance(error, BaseException) and error not in seen:
            seen.append(error)
            if not (named and len(seen) == 1):
                texts += [repr(error), repr(vars(error)) if hasattr(error, "__dict__") else ""]
                texts += [repr(getattr(error, name, None)) for name in ("doc", "pattern", "msg")]
            tb = error.__traceback__
            while tb is not None:
                texts.append(repr(tb.tb_frame.f_locals))
                tb = tb.tb_next
            error = error.__cause__ or error.__context__
        if len(seen) > 1 or (seen and seen[0].__traceback__ is not None):
            texts.append(S)  # a chain or a traceback is itself a leak path
    return texts


def _leaks(exc: BaseException, named: bool) -> list[str]:
    """The surfaces of ``exc`` that hold the marker; for a NAMED field, its messages are left out first."""
    hits = ["chain"] if len(_chain(exc)) > 1 else []
    texts = {"str": str(exc), "repr": repr(exc), "args": repr(exc.args), "notes": repr(getattr(exc, "__notes__", []))}
    if isinstance(exc, ValidationError):
        if any(item["input"] is not None for item in exc.errors()):
            hits.append("input")
        if any(S.casefold() in text.casefold() for text in _ctx_error_texts(exc, named)):
            hits.append("ctx error")
        keep = (lambda item: {k: v for k, v in item.items() if k not in ("msg", "ctx")}) if named else dict
        texts["errors"] = repr([keep(item) for item in exc.errors()])
        texts["json"] = json.dumps([keep(item) for item in json.loads(exc.json())])
        texts["pickle"] = repr([keep(item) for item in pickle.loads(pickle.dumps(exc)).errors()])
        if named:
            for item in exc.errors():
                for key in ("str", "repr", "args"):
                    texts[key] = texts[key].replace(item["msg"], "")
    return hits + [key for key, text in texts.items() if S.casefold() in text.casefold()]


def _entry_points(
    cls: type[BaseModel], data: dict[str, Any], field: str | None, value: Any
) -> Iterator[tuple[str, Callable[[], object]]]:
    outer = create_model(f"Outer{cls.__name__}", inner=(cls, ...))
    yield "init", lambda: cls(**data)
    yield "model_validate", lambda: cls.model_validate(data)
    yield "model_validate_json", lambda: cls.model_validate_json(json.dumps(data))
    yield "model_validate_strings", lambda: cls.model_validate_strings(data)
    yield "TypeAdapter.validate_python", lambda: TypeAdapter(cls).validate_python(data)
    yield "TypeAdapter.validate_json", lambda: TypeAdapter(cls).validate_json(json.dumps(data))
    yield "nested", lambda: outer.model_validate({"inner": data})
    if field is not None and cls.model_config.get("frozen"):
        instance = cls(**BASES[cls])
        yield "assignment", lambda: setattr(instance, field, value)


@pytest.mark.parametrize("cls", list(BASES), ids=lambda cls: cls.__qualname__)
def test_errors_hold_no_input(cls: type[BaseModel]) -> None:
    cases: list[tuple[str | None, Any]] = [(name, value) for name in cls.model_fields for value in VALUES]
    cases.append((None, S))  # an unknown field
    leaking = []
    errors = 1
    for field, value in cases:
        data = {**BASES[cls], (field or "nope"): value}
        for entry, call in _entry_points(cls, data, field, value):
            try:
                call()
            except ValidationError as exc:
                errors += 1
                if hits := _leaks(exc, (cls, field) in NAMED):
                    leaking.append(f"{field}={value!r} via {entry}: {hits}")
    try:
        cls.model_validate_json('{"x": "' + S)
    except ValidationError as exc:
        if hits := _leaks(exc, named=False):
            leaking.append(f"JSON that does not parse: {hits}")
    assert not leaking, f"{len(leaking)} leaking of {errors} errors, first: {leaking[:3]}"


def test_location_keeps_names_the_caller_typed() -> None:
    with pytest.raises(ValidationError) as unknown:
        Detect.model_validate({"zqx_unknown_field": 1})
    assert unknown.value.errors()[0]["loc"] == ("zqx_unknown_field",)
    with pytest.raises(ValidationError) as keyed:
        Detect(entity_label_examples={"zqx_label": 3})
    assert "zqx_label" in keyed.value.errors()[0]["msg"]  # a mapping key is a label: named, its value never
    assert keyed.value.errors()[0]["input"] is None


def test_discriminator_tag_is_replaced() -> None:
    with pytest.raises(ValidationError) as raised:
        AnonymizerConfig(replace={"kind": S})
    assert S not in str(raised.value)
    assert S not in raised.value.json()
    with pytest.raises(ValidationError) as raised:
        Detect(validator={"kind": S})
    assert S not in str(raised.value)
    assert S not in raised.value.json()


def test_documented_limits() -> None:
    # JSON that does not parse, given to a TypeAdapter, still carries its input. If pydantic changes this, update the
    # promise in HiddenInputModel's docstring and the CHANGELOG.
    with pytest.raises(ValidationError) as raised:
        TypeAdapter(Detect).validate_json('{"x": "' + S)
    assert S in raised.value.json()
    # model_copy(update=...) does not validate, so it raises nothing.
    assert Redact().model_copy(update={"format_template": S}).format_template == S


def test_union_members_keep_their_class_names_in_the_location() -> None:
    with pytest.raises(ValidationError) as raised:
        Detect(regex_rules=[{"label": "l", "pattern": "("}])
    assert [item["loc"] for item in raised.value.errors()] == [
        ("regex_rules", 0, "BuiltinRegex", "label"),
        ("regex_rules", 0, "BuiltinRegex", "pattern"),
        ("regex_rules", 0, "RegexRule", "pattern"),
    ]


def test_union_labels_map_to_class_names_whatever_the_build_order() -> None:
    from anonymizer.config.base import _MEMBER_LABELS

    def label(cls: type) -> str:
        return _MEMBER_LABELS[f"function-wrap[hide_inputs_{cls.__module__}.{cls.__qualname__}()]"]

    hidden = sorted(
        (cls for cls in _anonymizer_models() if issubclass(cls, HiddenInputModel)), key=lambda c: c.__qualname__
    )
    for cls in hidden:
        TypeAdapter(cls)
        assert label(cls) == cls.__name__
        member: Any = cls  # a runtime type, built into containers below
        TypeAdapter(list[member] | None)
        create_model(f"Holder{cls.__name__}", inner=(member | None, None), many=(dict[str, member], {}))
        assert label(cls) == cls.__name__


def test_location_keeps_list_positions() -> None:
    with pytest.raises(ValidationError) as raised:
        TextRecordsInput(records=[{"id": "1", "text": "t"}, {"id": "2", "text": [S]}])
    assert [item["loc"] for item in raised.value.errors()] == [("records", 1, "text")]


@pytest.mark.parametrize(
    ("cls", "field", "value"),
    [
        (Detect, "regex_rules", '[{"label": "' + S),
        (Detect, "entity_label_examples", '{"a": "' + S),
        (RegexRule, "pattern", "(" + S),
        (Redact, "format_template", "{label:" + S + "}"),
    ],
)
def test_message_exceptions_hold_no_value(cls: type[BaseModel], field: str, value: str) -> None:
    data = {**BASES[cls], field: value}
    with pytest.raises(ValidationError) as raised:
        cls(**data)
    assert not any(S in text for text in _ctx_error_texts(raised.value))


def test_redact_template_message_names_no_template_text() -> None:
    with pytest.raises(ValidationError) as raised:
        Redact(format_template="{label:" + S + "}")
    assert S not in raised.value.errors()[0]["msg"]


def test_error_type_pydantic_cannot_rebuild_keeps_its_message() -> None:
    from pydantic_core import PydanticCustomError

    from anonymizer.config.base import without_inputs

    original = ValidationError.from_exception_data(
        "M", [{"type": PydanticCustomError("zqx_custom", "use {braces} here"), "loc": ("f",), "input": S}]
    )
    rebuilt = without_inputs(original).errors()[0]
    assert (rebuilt["type"], rebuilt["msg"], rebuilt["input"]) == ("zqx_custom", "use {braces} here", None)


def test_model_construct_does_not_validate() -> None:
    # The documented limit: model_construct skips validation, so it raises nothing.
    assert Redact.model_construct(format_template=S).format_template == S


def test_endpoint_repr_hides_the_url() -> None:
    endpoint = GlinerEndpoint(url="https://user:" + S + "@host/v1", model="m", api_key_env=None)
    assert S not in repr(endpoint)
    assert S not in str(endpoint)
