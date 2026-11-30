# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, TypeAlias

import regex
from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator

from anonymizer.config.entity_labels import normalize_entity_label

MAX_REGEX_PATTERN_LENGTH = 4096
# The per-rule CPU-time floor. Garbage collection is not charged against it (see regex_detection._rule_cpu_time);
# the alternative to that exclusion is a floor of about 0.2 s, above the longest full collections measured (150 ms).
DEFAULT_REGEX_TIMEOUT_SECONDS = 0.05
DEFAULT_REGEX_TIMEOUT_SECONDS_PER_MILLION_CHARACTERS = 1.0
# A record whose regex scan has not finished after this many times its CPU budget in wall-clock time fails as starved.
REGEX_WALL_CEILING_FACTOR = 20
DEFAULT_MAX_MATCHES_PER_RULE = 10_000
BUILTIN_REGEX_LABELS: tuple[str, ...] = (
    "credit_debit_card",
    "email",
    "ipv4",
    "ipv6",
    "mac_address",
    "url",
)


@dataclass(frozen=True)
class RegexCandidate:
    """A regex match supplied to a user-defined local validator."""

    value: str
    start: int
    end: int
    groups: Mapping[str, str]
    context: str
    rule_id: str


@dataclass(frozen=True)
class RegexValidationResult:
    """Result returned by a user-defined local regex validator."""

    valid: bool
    reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.valid, bool):
            raise TypeError("RegexValidationResult.valid must be a bool.")
        if self.reason is not None and not isinstance(self.reason, str):
            raise TypeError("RegexValidationResult.reason must be a string or None.")


RegexValidatorReturn: TypeAlias = bool | RegexValidationResult
RegexValidatorCallable: TypeAlias = Callable[[RegexCandidate], RegexValidatorReturn]


class RegexLimits(BaseModel):
    """Per-record, per-rule bounds shared by built-in and custom regex rules.

    The timeout is a budget of CPU seconds used by the scanning thread; waiting for other threads and garbage
    collection are not charged.
    A wall-clock ceiling of ``REGEX_WALL_CEILING_FACTOR`` times that budget also fails a record whose scan the
    process was too busy to run.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    max_matches_per_rule: int = Field(
        default=DEFAULT_MAX_MATCHES_PER_RULE,
        gt=0,
        strict=True,
        description="Most validated matches one rule may produce in one record; more fails the record.",
    )
    min_timeout_seconds: float = Field(
        default=DEFAULT_REGEX_TIMEOUT_SECONDS,
        gt=0,
        allow_inf_nan=False,
        description="Smallest per-rule, per-record budget, in CPU seconds of the scanning thread.",
    )
    timeout_seconds_per_million_characters: float = Field(
        default=DEFAULT_REGEX_TIMEOUT_SECONDS_PER_MILLION_CHARACTERS,
        gt=0,
        allow_inf_nan=False,
        description="Per-rule budget in CPU seconds per million Unicode code points of the record.",
    )

    @field_validator("max_matches_per_rule", mode="before")
    @classmethod
    def parse_digit_string(cls, value: Any) -> Any:
        """Accept a string of digits, as the CLI passes; floats and bools stay refused by the strict field."""
        if isinstance(value, str) and value.strip().isascii() and value.strip().isdigit():
            return int(value.strip())
        return value


class BuiltinRegex(BaseModel):
    """Configuration for one recognizer from the built-in regex registry."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    label: str
    enabled: bool = True
    validate_matches_with_llm: bool = Field(
        default=True,
        description="Whether regex-produced matches receive contextual LLM validation.",
    )
    detect_additional_matches: bool = Field(
        default=True,
        description="Whether GLiNER and LLM augmentation may find additional matches for this label.",
    )

    @field_validator("label")
    @classmethod
    def validate_label(cls, value: str) -> str:
        cleaned = normalize_entity_label(value)
        if cleaned not in BUILTIN_REGEX_LABELS:
            raise ValueError(f"Unsupported built-in regex label. Supported labels are {list(BUILTIN_REGEX_LABELS)!r}.")
        return cleaned


class RegexRule(BaseModel):
    """A user-defined regex rule for producing entity candidates."""

    # Errors never show the pattern, which can hold the very text the rule is meant to find.
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", hide_input_in_errors=True)

    label: str
    pattern: str
    validator: RegexValidatorCallable | str | None = None
    enabled: bool = True
    validate_matches_with_llm: bool = Field(
        default=True,
        description="Whether regex-produced matches receive contextual LLM validation.",
    )
    detect_additional_matches: bool = Field(
        default=True,
        description="Whether GLiNER and LLM augmentation may find additional matches for this label.",
    )

    @field_validator("label")
    @classmethod
    def validate_label(cls, value: str) -> str:
        cleaned = normalize_entity_label(value)
        if not cleaned:
            raise ValueError("Regex rule label must not be empty.")
        return cleaned

    @field_validator("pattern")
    @classmethod
    def validate_pattern(cls, value: str) -> str:
        if not value:
            raise ValueError("Regex rule pattern must not be empty.")
        if len(value) > MAX_REGEX_PATTERN_LENGTH:
            raise ValueError(
                f"Regex rule pattern length {len(value)} exceeds the maximum of {MAX_REGEX_PATTERN_LENGTH}."
            )
        try:
            regex.compile(value)
        except regex.error as exc:
            raise ValueError(f"Invalid regex pattern: {_syntax_problem(exc)}.") from exc
        if _minimum_match_width(value) == 0:
            raise ValueError("Regex pattern must not produce zero-width matches.")
        return value

    @field_validator("validator")
    @classmethod
    def validate_validator(cls, value: Any) -> RegexValidatorCallable | str | None:
        if value is None:
            return value
        if callable(value):
            call_method = getattr(value, "__call__", None)
            if inspect.iscoroutinefunction(value) or inspect.iscoroutinefunction(call_method):
                raise ValueError("Regex rule validators must be synchronous; async callables are not supported.")
            return value
        if isinstance(value, str) and value.strip():
            return value.strip()
        raise ValueError("Regex rule validator must be a callable or non-empty registered name.")

    @field_serializer("validator")
    def serialize_validator(
        self,
        value: RegexValidatorCallable | str | None,
        info: Any,
    ) -> RegexValidatorCallable | str | None:
        if value is None or isinstance(value, str):
            return value
        if info.mode == "json":
            raise ValueError(
                "Direct callable regex validators are in-process only and cannot be serialized to JSON. "
                "Install the validator through the 'nemo_anonymizer.regex_validators' entry-point group "
                "and pass its registered name instead."
            )
        return value


def _syntax_problem(error: regex.error) -> str:
    """The problem ``regex`` found and its position, without the pattern's text. ``regex`` quotes pattern text only
    after the problem's name, as an escape (``bad escape \\q``) or a list name (``missing named list: 'x'``), so
    that part is dropped."""
    problem = regex.split(r" \\|: ", str(error.msg), maxsplit=1)[0]
    return problem if error.pos is None else f"{problem} at position {error.pos}"


def _minimum_match_width(pattern: str) -> int:
    """Return a conservative structural minimum consumed width.

    ``regex`` does not expose width metadata on its public compiled-pattern
    object. Its compiler uses ``_regex_core`` for the same parse immediately
    before bytecode generation, so inspect that representation to reject any
    branch that can succeed without consuming text. Unknown constructs are
    conservatively assigned zero width. Keep this helper isolated and
    regression-tested because the module is an implementation API of our
    required regex dependency.
    """
    from regex import _regex_core

    global_flags = 0
    while True:
        source = _regex_core.Source(pattern)
        info = _regex_core.Info(global_flags, _regex_core.UNICODE, {})
        setattr(info, "guess_encoding", _regex_core.UNICODE)
        source.ignore_space = bool(info.flags & _regex_core.VERBOSE)
        try:
            parsed = _regex_core._parse_pattern(source, info)
            _reject_unsupported_constructs(parsed, _regex_core)
            return _minimum_node_width(parsed, _regex_core)
        except _regex_core._UnscopedFlagSet:
            global_flags = info.global_flags


def _reject_unsupported_constructs(node: Any, core: Any) -> None:
    """Reject match resets and fuzzy matching anywhere in the parsed tree.

    Width analysis intentionally treats assertions as zero-width and does not
    otherwise need to descend into them. Keep this validation separate so a
    match reset hidden inside a lookaround or conditional assertion cannot
    bypass configuration validation.
    """
    if isinstance(node, core.Keep):
        raise ValueError("Regex patterns must not use unsupported match reset \\K.")
    if isinstance(node, core.Fuzzy):
        raise ValueError("Regex patterns must not use unsupported fuzzy matching.")

    for attribute in ("items", "branches", "subpattern", "yes_item", "no_item"):
        child = getattr(node, attribute, None)
        if isinstance(child, (list, tuple)):
            for item in child:
                _reject_unsupported_constructs(item, core)
        elif isinstance(child, core.RegexBase):
            _reject_unsupported_constructs(child, core)


def _minimum_node_width(node: Any, core: Any) -> int:
    """Return the minimum characters consumed by a parsed regex node."""
    if isinstance(node, core.Keep):
        raise ValueError("Regex patterns must not use unsupported match reset \\K.")
    if isinstance(node, (core.ZeroWidthBase, core.LookAround)):
        return 0
    if isinstance(node, core.Sequence):
        return sum(_minimum_node_width(item, core) for item in node.items)
    if isinstance(node, core.Branch):
        return min((_minimum_node_width(branch, core) for branch in node.branches), default=0)
    if isinstance(node, core.GreedyRepeat):
        return node.min_count * _minimum_node_width(node.subpattern, core)
    if isinstance(node, (core.Group, core.Atomic)):
        return _minimum_node_width(node.subpattern, core)
    if isinstance(node, (core.Conditional, core.LookAroundConditional)):
        return min(_minimum_node_width(node.yes_item, core), _minimum_node_width(node.no_item, core))
    if isinstance(node, core.String):
        return len(node.characters)
    if isinstance(node, core.Grapheme):
        return 1
    if isinstance(node, (core.Any, core.Character, core.Property, core.Range, core.SetBase)):
        return 0 if getattr(node, "zerowidth", False) else 1
    return 0
