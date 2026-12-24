# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gc
import inspect
import ipaddress
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache, partial
from hashlib import sha256
from importlib.metadata import entry_points
from itertools import islice
from time import monotonic, thread_time
from typing import Any, TypeVar
from unicodedata import normalize
from urllib.parse import urlsplit
from weakref import WeakValueDictionary

import regex
from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import SkipJsonSchema

from anonymizer.config.entity_labels import normalize_entity_label
from anonymizer.config.regex import (
    DEFAULT_MAX_MATCHES_PER_RULE,
    DEFAULT_REGEX_TIMEOUT_SECONDS,
    DEFAULT_REGEX_TIMEOUT_SECONDS_PER_MILLION_CHARACTERS,
    REGEX_WALL_CEILING_FACTOR,
    BuiltinRegex,
    RegexCandidate,
    RegexRule,
    RegexValidationResult,
    RegexValidatorCallable,
)
from anonymizer.engine.detection.postprocess import EntitySpan
from anonymizer.engine.schemas import AdmissionRoute, DetectionResult, Observation, SourceTextRef, SourceView

REGEX_VALIDATOR_ENTRYPOINT_GROUP = "nemo_anonymizer.regex_validators"
_REGEX_SCORE = 1.0
_CONTEXT_WINDOW = 64
_EMAIL_LOCAL_PART = regex.compile(r"[\p{L}\p{N}.!#$%&'*+/=?^_`{|}~-]+", regex.REVERSE)
_URL_SCHEMES = ("http", "https", "ftp", "ftps", "sftp", "ws", "wss")
_URL_TRAILING_PUNCTUATION = ".,;:!?>'\"。，、；：！？"
# A rule's budget is CPU time of the scanning thread, so waits for the GIL or for other threads are not charged,
# and neither are garbage collections the thread runs: a full one can take longer than the 50 ms default.
# The wall-clock ceiling only fails a record whose scan the process was too busy to run; like the budget, it is not
# charged for those collections or for validators and other work done while the scan is suspended between batches.
# regex 2026.1.15 (the locked version) measures `timeout=` as CPU time of the whole process (C `clock()`),
# checked every 256 engine iterations. So it stops a runaway call within this thread's budget plus that overshoot,
# but it can fire early while other threads use CPU outside the GIL; such a call is rerun with the budget still
# left, at most this many times per rule. A version with another timeout clock gets the same handling.
_MAX_EARLY_TIMEOUT_RERUNS = 8
_T = TypeVar("_T")
_URL_DELIMITER_PAIRS = {
    ")": "(",
    "]": "[",
    "}": "{",
    "）": "（",
    "】": "【",
    "》": "《",
    "」": "「",
    "』": "『",
}


class ResolvedRegexRule(BaseModel):
    """Serializable rule consumed by the DataDesigner regex column."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    rule_id: str
    label: str
    pattern: str
    validator_id: str | None = None
    local_validator: SkipJsonSchema[RegexValidatorCallable | None] = Field(default=None, exclude=True, repr=False)
    validate_matches_with_llm: bool = True
    detect_additional_matches: bool = True
    source: str


@dataclass(frozen=True)
class RegexDetectionResult:
    """Regex candidates partitioned by contextual validation route."""

    llm_entities: list[EntitySpan]
    accepted_entities: list[EntitySpan]
    validation_trace: list[RegexValidationTrace]


@dataclass(frozen=True)
class RegexValidationTrace:
    """PII-minimized trace metadata for one local-validator decision."""

    rule_id: str
    validator_id: str
    label: str
    start: int
    end: int
    valid: bool
    reason: str | None = None

    def as_dict(self) -> dict[str, str | int | bool | None]:
        return {
            "rule_id": self.rule_id,
            "validator_id": self.validator_id,
            "label": self.label,
            "start": self.start,
            "end": self.end,
            "valid": self.valid,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class _LocalValidationOutcome:
    valid: bool
    reason: str | None = None


_LOCAL_VALIDATORS: WeakValueDictionary[str, RegexValidatorCallable] = WeakValueDictionary()
_ENTRY_POINT_VALIDATORS: dict[str, RegexValidatorCallable] = {}


def resolve_regex_rules(
    *,
    labels: Iterable[str],
    builtin_regexes: bool,
    rules: list[BuiltinRegex | RegexRule],
) -> list[ResolvedRegexRule]:
    """Resolve active built-in and custom rules into a serializable form."""
    active_labels = {normalize_entity_label(label) for label in labels}
    regex_constrained_labels = resolve_regex_constrained_labels(
        labels=active_labels,
        builtin_regexes=builtin_regexes,
        rules=rules,
    )
    resolved: list[ResolvedRegexRule] = []
    custom_rules = [rule for rule in rules if isinstance(rule, RegexRule)]
    builtin_settings = {rule.label: rule for rule in rules if isinstance(rule, BuiltinRegex)}
    for rule in custom_rules:
        if not rule.enabled or rule.label not in active_labels:
            continue
        validator_id = _register_or_resolve_validator(rule.validator)
        resolved.append(
            ResolvedRegexRule(
                rule_id=_build_user_rule_id(rule),
                label=rule.label,
                pattern=rule.pattern,
                validator_id=validator_id,
                local_validator=rule.validator if callable(rule.validator) else None,
                validate_matches_with_llm=rule.validate_matches_with_llm,
                detect_additional_matches=rule.label not in regex_constrained_labels,
                source="regex_user",
            )
        )

    if builtin_regexes:
        for rule in _BUILTIN_RULES:
            if rule.label not in active_labels:
                continue
            override = builtin_settings.get(rule.label)
            if override is not None and not override.enabled:
                continue
            resolved.append(
                rule.model_copy(
                    update={
                        "validate_matches_with_llm": (
                            override.validate_matches_with_llm if override is not None else True
                        ),
                        "detect_additional_matches": rule.label not in regex_constrained_labels,
                    }
                )
            )
    return resolved


def resolve_regex_constrained_labels(
    *,
    labels: Iterable[str],
    builtin_regexes: bool,
    rules: list[BuiltinRegex | RegexRule],
) -> set[str]:
    """Return active labels for which regex supplies every candidate span."""
    active_labels = {normalize_entity_label(label) for label in labels}
    return {
        rule.label
        for rule in rules
        if rule.enabled
        and not rule.detect_additional_matches
        and rule.label in active_labels
        and (builtin_regexes or isinstance(rule, RegexRule))
    }


def _build_user_rule_id(rule: RegexRule) -> str:
    digest = sha256(rule.pattern.encode("utf-8")).hexdigest()[:12]
    return f"user:{rule.label}:v1:{digest}"


def detect_regex_entities(
    text: str,
    *,
    rules: list[ResolvedRegexRule],
    timeout_seconds: float | None = None,
    max_matches_per_rule: int = DEFAULT_MAX_MATCHES_PER_RULE,
) -> RegexDetectionResult:
    """Match, locally validate, and route regex entity candidates."""
    llm_entities: list[EntitySpan] = []
    accepted_entities: list[EntitySpan] = []
    validation_trace: list[RegexValidationTrace] = []
    if timeout_seconds is None:
        timeout_seconds = calculate_regex_timeout(len(text))

    for rule in rules:
        pattern = _compile_pattern(rule.pattern)
        match_count = 0
        try:
            matches = _iter_rule_matches(pattern, text, rule, timeout_seconds, min(256, max_matches_per_rule + 1))
            for match in matches:
                start, end = match.span()
                if end <= start:
                    raise RuntimeError(
                        f"Regex rule {rule.rule_id!r} produced a zero-width match at offset {start}. "
                        "Regex rules must consume at least one character."
                    )
                if rule.source == "regex_builtin" and rule.label == "url":
                    trimmed = _trim_url_trailing_punctuation(text[start:end])
                    end = start + len(trimmed)
                    if end <= start:
                        continue
                value = text[start:end]
                validation = _run_local_validator(
                    text=text,
                    rule=rule,
                    value=value,
                    start=start,
                    end=end,
                    groups={key: val or "" for key, val in match.groupdict().items()},
                )
                if rule.validator_id is not None:
                    validation_trace.append(
                        RegexValidationTrace(
                            rule_id=rule.rule_id,
                            validator_id=rule.validator_id,
                            label=rule.label,
                            start=start,
                            end=end,
                            valid=validation.valid,
                            reason=validation.reason,
                        )
                    )
                if not validation.valid:
                    continue
                match_count += 1
                if match_count > max_matches_per_rule:
                    raise RuntimeError(
                        f"Regex rule {rule.rule_id!r} exceeded the maximum of {max_matches_per_rule} "
                        "locally validated matches for one record. If this volume is expected, increase "
                        "detect.regex_limits.max_matches_per_rule. The record failed; "
                        "no partial regex result was returned."
                    )
                entity = EntitySpan(
                    entity_id=f"{rule.label}_{start}_{end}",
                    value=value,
                    label=rule.label,
                    start_position=start,
                    end_position=end,
                    score=_REGEX_SCORE,
                    source=f"{rule.source}:{rule.rule_id}",
                )
                if rule.validate_matches_with_llm:
                    llm_entities.append(entity)
                else:
                    accepted_entities.append(entity)
        except _RegexRuleStarved as exc:
            raise RuntimeError(
                f"Regex rule {rule.rule_id!r} was starved: it {exc.cause} after using "
                f"{exc.cpu_used:.3g} of its {_seconds(timeout_seconds, 'CPU ')} for a {len(text)}-character record "
                "(Unicode code points). The process was too busy to run the scan; reduce concurrent load. "
                "The record failed; no partial regex result was returned."
            ) from exc
        except TimeoutError as exc:
            raise RuntimeError(
                f"Regex rule {rule.rule_id!r} timed out after {_seconds(timeout_seconds, 'CPU ')} "
                f"for a {len(text)}-character record (Unicode code points). Review custom pattern "
                "efficiency; if more time is expected, adjust detect.regex_limits.min_timeout_seconds or "
                "detect.regex_limits.timeout_seconds_per_million_characters. The record failed; "
                "no partial regex result was returned."
            ) from exc

    return RegexDetectionResult(
        llm_entities=sorted(
            llm_entities, key=lambda entity: (entity.start_position, entity.end_position, entity.label, entity.source)
        ),
        accepted_entities=sorted(
            accepted_entities,
            key=lambda entity: (entity.start_position, entity.end_position, entity.label, entity.source),
        ),
        validation_trace=validation_trace,
    )


@lru_cache(maxsize=256)
def _compile_pattern(pattern: str) -> Any:
    return regex.compile(pattern)


def calculate_regex_timeout(
    character_count: int,
    *,
    min_timeout_seconds: float = DEFAULT_REGEX_TIMEOUT_SECONDS,
    timeout_seconds_per_million_characters: float = DEFAULT_REGEX_TIMEOUT_SECONDS_PER_MILLION_CHARACTERS,
) -> float:
    """Calculate a per-rule budget from Unicode code points, not encoded bytes."""
    return max(min_timeout_seconds, character_count / 1_000_000 * timeout_seconds_per_million_characters)


class _RegexRuleStarved(TimeoutError):
    """The rule had CPU budget left but did not get to use it."""

    def __init__(self, cause: str, cpu_used: float) -> None:
        super().__init__(cause)
        self.cause = cause
        self.cpu_used = cpu_used


class _RuleBudget:
    """One rule's CPU-time budget on one record, with a wall-clock ceiling of ``REGEX_WALL_CEILING_FACTOR`` times it."""

    def __init__(self, cpu_seconds: float) -> None:
        self.cpu_seconds = cpu_seconds
        self.cpu_left = cpu_seconds
        self.wall_ceiling = REGEX_WALL_CEILING_FACTOR * cpu_seconds
        self.wall_deadline = monotonic() + self.wall_ceiling
        self.reruns = 0
        self._gc_seen = _THREAD_GC_TIME.total

    def charge(self, cpu_started: float) -> None:
        """Charge the CPU time used since ``cpu_started``; raise once the budget or the ceiling is spent."""
        self.cpu_left -= _rule_cpu_time() - cpu_started
        if self.cpu_left <= 0:
            raise TimeoutError
        self.check_wall()

    def check_wall(self) -> None:
        """Raise once the wall-clock ceiling has passed."""
        # The thread's own collections hold the GIL and run, so they are not starvation either.
        gc_total = _THREAD_GC_TIME.total
        self.wall_deadline += gc_total - self._gc_seen
        self._gc_seen = gc_total
        if monotonic() >= self.wall_deadline:
            raise _RegexRuleStarved(
                f"did not finish within its wall-clock ceiling of {_seconds(self.wall_ceiling)}", self.cpu_used
            )

    def call(self, scan: Callable[..., _T]) -> _T:
        """Run one regex call with ``timeout=`` set to the CPU time left, rerunning it after an early timeout."""
        while True:
            started = _rule_cpu_time()
            try:
                result = scan(timeout=self.cpu_left)
            except TimeoutError:
                self.charge(started)
                self.reruns += 1
                if self.reruns > _MAX_EARLY_TIMEOUT_RERUNS:
                    raise _RegexRuleStarved(
                        f"was interrupted {self.reruns} times by CPU use elsewhere in the process", self.cpu_used
                    ) from None
                continue
            self.charge(started)
            return result

    @property
    def cpu_used(self) -> float:
        return self.cpu_seconds - self.cpu_left

    def suspended(self, batch: list[Any]) -> Iterator[Any]:
        """Yield ``batch`` to the caller without charging its validators' time to the wall-clock ceiling."""
        started, gc_started = monotonic(), _THREAD_GC_TIME.total
        yield from batch
        self.wall_deadline += monotonic() - started
        # Collections run while suspended are inside that span already; do not extend the deadline for them twice.
        self._gc_seen += _THREAD_GC_TIME.total - gc_started


def _seconds(value: float, kind: str = "") -> str:
    return f"{value:g} {kind}second{'' if value == 1 else 's'}"


def _first_possible_start(text: str, label: str) -> int:
    """Earliest possible start from necessary literals, or len(text) if absent."""

    def before(literal: str, width: int) -> int:
        at = text.find(literal)
        return len(text) if at < 0 else max(0, at - width)

    if label == "ipv6":
        return before(":", 4)
    if label == "url":
        # Every URL needs a scheme delimiter or the end of a case-insensitive www.
        return min(before("://", max(map(len, _URL_SCHEMES))), before("w.", 2), before("W.", 2))

    # A MAC has two hex digits before a colon/hyphen or four before the
    # first of two dots five positions apart. Bound the Python work on
    # punctuation-heavy inputs and give the untouched suffix to the matcher.
    start = min(before(":", 2), before("-", 2))
    dot = -1
    for _ in range(1024):
        dot = text.find(".", dot + 1, start + 4)
        if dot < 0:
            return start
        if text.startswith(".", dot + 5):
            break
    return max(0, dot - 4)


def _iter_rule_matches(
    pattern: Any, text: str, rule: ResolvedRegexRule, timeout: float, batch_size: int
) -> Iterator[Any]:
    # Bound temporary candidate storage without counting rejected matches toward
    # the accepted-match cap. Do not release the GIL during regex scans.
    budget = _RuleBudget(timeout)
    position = 0
    stock = (
        type(text) is str
        and rule.source == "regex_builtin"
        and (rule.rule_id, rule.label, rule.pattern) in _STOCK_PATTERNS
    )
    if stock and rule.label in {"ipv6", "mac_address", "url"}:
        started = _rule_cpu_time()
        position = _first_possible_start(text, rule.label)
        budget.charge(started)
        if position == len(text):
            return
    overlapped = rule.source == "regex_builtin" and rule.label == "credit_debit_card"
    email = rule.source == "regex_builtin" and rule.label == "email"
    while position <= len(text):
        if email:
            batch = list(islice(_iter_email_matches(pattern, text, budget, position, stock=stock), batch_size))
        else:
            batch = budget.call(partial(_scan_batch, budget, pattern, text, position, overlapped, batch_size))
        if not batch:
            return
        yield from budget.suspended(batch)
        # A short batch exhausted the forward scanner, including the tail
        # after its last match. Custom patterns can choose other directions.
        if stock and len(batch) < batch_size:
            return
        position = batch[-1].start() + 1 if overlapped else batch[-1].end()


def _scan_batch(
    budget: _RuleBudget, pattern: Any, text: str, position: int, overlapped: bool, batch_size: int, *, timeout: float
) -> list[Any]:
    # regex restarts the timeout at each match a scanner yields, so check the batch's total after every match.
    # The thread can also lose the GIL between matches, so check the wall-clock ceiling there too.
    started = _rule_cpu_time()
    batch: list[Any] = []
    for match in pattern.finditer(text, pos=position, timeout=timeout, concurrent=False, overlapped=overlapped):
        batch.append(match)
        if len(batch) >= batch_size:
            break
        if _rule_cpu_time() - started > timeout:
            raise TimeoutError
        budget.check_wall()
    return batch


class _ThreadGcTime(threading.local):
    started: float | None = None
    total = 0.0


_THREAD_GC_TIME = _ThreadGcTime()


def _time_gc(phase: str, info: dict[str, Any]) -> None:
    # A collection runs in the thread whose allocation triggered it; record its CPU time there.
    now = thread_time()
    if phase == "start":
        _THREAD_GC_TIME.started = now
    elif _THREAD_GC_TIME.started is not None:
        _THREAD_GC_TIME.total += now - _THREAD_GC_TIME.started
        _THREAD_GC_TIME.started = None


gc.callbacks.append(_time_gc)


def _rule_cpu_time() -> float:
    """CPU time of the calling thread, less the garbage collections it ran, which are not the rule's work."""
    return thread_time() - _THREAD_GC_TIME.total


def _iter_email_matches(
    pattern: Any, text: str, budget: _RuleBudget, position: int = 0, *, stock: bool
) -> Iterator[Any]:
    mark = _rule_cpu_time()
    while (at := text.find("@", position)) >= 0:
        if stock:
            # A domain must contain a dot and cannot cross another @. Only
            # the last @ before that dot can start a domain.
            dot = text.find(".", at + 1)
            if dot < 0:
                break
            at = text.rfind("@", at, dot)
            if at == position or dot == at + 1 or text[at - 1] in ".@":
                position = at + 1
                budget.charge(mark)
                mark = _rule_cpu_time()
                continue
        budget.charge(mark)
        # Anchor to the complete local token rather than retrying every start.
        local = budget.call(partial(_EMAIL_LOCAL_PART.match, text, position, at, concurrent=False))
        position = at + 1
        if local is not None:
            match = budget.call(partial(pattern.match, text, local.start(), concurrent=False))
            if match is not None and match.start() <= at < match.end():
                position = match.end()
                yield match
        mark = _rule_cpu_time()
    budget.charge(mark)


def build_regex_detection_results(
    *, text: str, source_text_ref: SourceTextRef, matches: RegexDetectionResult
) -> tuple[DetectionResult, ...]:
    """Preserve each rule and admission route as independent observations."""
    grouped: dict[str, list[tuple[EntitySpan, AdmissionRoute]]] = {}
    for entities, route in (
        (matches.llm_entities, AdmissionRoute.llm_validation),
        (matches.accepted_entities, AdmissionRoute.direct_acceptance),
    ):
        for entity in entities:
            grouped.setdefault(entity.source, []).append((entity, route))
    view = SourceView(source_text_ref=source_text_ref, start_position=0, end_position=len(text))
    results: list[DetectionResult] = []
    for source, entities in sorted(grouped.items()):
        source_kind, _, source_instance = source.partition(":")
        result_id = f"regex:{source}"
        ordered = sorted(entities, key=lambda item: (item[0].start_position, item[0].end_position, item[0].label))
        observations = tuple(
            Observation(
                detection_result_id=result_id,
                observation_id=f"o{index}",
                source_text_ref=source_text_ref,
                value=entity.value,
                label=entity.label,
                start_position=entity.start_position,
                end_position=entity.end_position,
                source_kind=source_kind,
                source_instance=source_instance,
                admission_route=route,
                native_score=entity.score,
            )
            for index, (entity, route) in enumerate(ordered, start=1)
        )
        results.append(
            DetectionResult(
                detection_result_id=result_id,
                source_view=view,
                source_kind=source_kind,
                source_instance=source_instance,
                observations=observations,
            )
        )
    return tuple(results)


def _trim_url_trailing_punctuation(value: str) -> str:
    """Remove prose punctuation while preserving balanced URL delimiters."""
    counts = Counter(value)
    end = len(value)
    while end:
        closing = value[end - 1]
        if closing in _URL_TRAILING_PUNCTUATION:
            end -= 1
            continue
        opening = _URL_DELIMITER_PAIRS.get(closing)
        if opening is None or counts[closing] <= counts[opening]:
            break
        counts[closing] -= 1
        end -= 1
    return value[:end]


def _run_local_validator(
    *,
    text: str,
    rule: ResolvedRegexRule,
    value: str,
    start: int,
    end: int,
    groups: dict[str, str],
) -> _LocalValidationOutcome:
    if rule.validator_id is None:
        return _LocalValidationOutcome(valid=True)
    validator = rule.local_validator
    if validator is None:
        validator = _resolve_validator(rule.validator_id)
    before = max(0, start - _CONTEXT_WINDOW)
    after = min(len(text), end + _CONTEXT_WINDOW)
    candidate = RegexCandidate(
        value=value,
        start=start,
        end=end,
        groups=groups,
        context=text[before:after],
        rule_id=rule.rule_id,
    )
    try:
        result = validator(candidate)
    except Exception as exc:
        raise RuntimeError(
            f"Regex validator {rule.validator_id!r} failed for rule {rule.rule_id!r} with {type(exc).__name__}."
        ) from exc
    if inspect.isawaitable(result):
        close = getattr(result, "close", None)
        if callable(close):
            close()
        raise TypeError(
            f"Regex validator {rule.validator_id!r} returned an awaitable. Regex validators must be synchronous."
        )
    if isinstance(result, bool):
        return _LocalValidationOutcome(valid=result)
    if isinstance(result, RegexValidationResult):
        return _LocalValidationOutcome(valid=result.valid, reason=result.reason)
    raise TypeError(f"Regex validator {rule.validator_id!r} returned unsupported type {type(result)!r}.")


def _register_or_resolve_validator(
    validator: RegexValidatorCallable | str | None,
) -> str | None:
    if validator is None:
        return None
    if isinstance(validator, str):
        return validator
    module = getattr(validator, "__module__", "")
    qualified_name = getattr(validator, "__qualname__", "")
    validator_id = f"local:{module}:{qualified_name}:{id(validator):x}"
    try:
        _LOCAL_VALIDATORS[validator_id] = validator
    except TypeError:
        # Some callable instances do not support weak references. The resolved
        # in-process rule still owns those validators for its full lifetime.
        pass
    return validator_id


def _resolve_validator(validator_id: str) -> RegexValidatorCallable:
    validator = (
        _VALIDATORS.get(validator_id)
        or _LOCAL_VALIDATORS.get(validator_id)
        or _ENTRY_POINT_VALIDATORS.get(validator_id)
    )
    if validator is not None:
        return validator
    matches = [
        entry_point
        for entry_point in entry_points(group=REGEX_VALIDATOR_ENTRYPOINT_GROUP)
        if entry_point.name == validator_id
    ]
    if len(matches) > 1:
        providers = sorted({_entry_point_provider(entry_point) for entry_point in matches})
        raise ValueError(
            f"Regex validator {validator_id!r} is registered by multiple packages: {', '.join(providers)}. "
            "Validator entry-point names must be unique."
        )
    if matches:
        loaded = matches[0].load()
        if not callable(loaded):
            raise TypeError(f"Regex validator entry point {validator_id!r} is not callable.")
        call_method = getattr(loaded, "__call__", None)
        if inspect.iscoroutinefunction(loaded) or inspect.iscoroutinefunction(call_method):
            raise TypeError(
                f"Regex validator entry point {validator_id!r} is asynchronous. Regex validators must be synchronous."
            )
        _ENTRY_POINT_VALIDATORS[validator_id] = loaded
        return loaded
    raise ValueError(f"Unknown regex validator {validator_id!r}.")


def _entry_point_provider(entry_point: Any) -> str:
    """Return a useful distribution name for an entry-point conflict."""
    distribution = getattr(entry_point, "dist", None)
    name = getattr(distribution, "name", None)
    if isinstance(name, str) and name:
        return name
    metadata = getattr(distribution, "metadata", None)
    if metadata is not None:
        metadata_name = metadata.get("Name")
        if isinstance(metadata_name, str) and metadata_name:
            return metadata_name
    return str(getattr(entry_point, "value", "unknown package"))


def validate_exportable_regex_rules(
    rules: list[BuiltinRegex | RegexRule] | None,
    *,
    active_labels: Iterable[str] | None = None,
) -> None:
    """Require named validators for enabled, in-scope exported rules."""
    active = None if active_labels is None else {normalize_entity_label(label) for label in active_labels}
    callable_labels = sorted(
        {
            rule.label
            for rule in rules or []
            if isinstance(rule, RegexRule)
            and rule.enabled
            and callable(rule.validator)
            and (active is None or rule.label in active)
        }
    )
    if callable_labels:
        raise ValueError(
            "Exported detection workflows require registered validator names for regex rules "
            f"{callable_labels!r}; install validators through the "
            f"{REGEX_VALIDATOR_ENTRYPOINT_GROUP!r} entry-point group and pass their names."
        )


def _validate_credit_card(candidate: RegexCandidate) -> bool:
    return _passes_card_checksum(candidate.value)


def _passes_card_checksum(value: str) -> bool:
    digits = "".join(char for char in value if char in "0123456789")
    if not 13 <= len(digits) <= 19 or len(set(digits)) == 1:
        return False
    total = 0
    parity = len(digits) % 2
    for index, character in enumerate(digits):
        digit = int(character)
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _validate_email(candidate: RegexCandidate) -> bool:
    value = candidate.value
    if len(value) > 254 or value.count("@") != 1:
        return False
    local, domain = value.rsplit("@", 1)
    domain = normalize("NFC", domain)
    if not local or len(local.encode("utf-8")) > 64:
        return False
    if local.startswith(".") or local.endswith(".") or ".." in local:
        return False
    try:
        encoded_domain = domain.encode("idna").decode("ascii")
    except UnicodeError:
        return False
    if len(encoded_domain) > 253 or "." not in encoded_domain:
        return False
    labels = encoded_domain.split(".")
    return all(label and len(label) <= 63 and not label.startswith("-") and not label.endswith("-") for label in labels)


def _validate_ipv4(candidate: RegexCandidate) -> bool:
    try:
        ipaddress.IPv4Address(candidate.value)
    except ValueError:
        return False
    return True


def _validate_ipv6(candidate: RegexCandidate) -> bool:
    try:
        ipaddress.IPv6Address(candidate.value.strip("[]"))
    except ValueError:
        return False
    return True


_MAC_VALIDATION_RE = regex.compile(
    r"^(?:[0-9A-Fa-f]{2}([:-]))(?:[0-9A-Fa-f]{2}\1){4}[0-9A-Fa-f]{2}$"
    r"|^(?:[0-9A-Fa-f]{4}\.){2}[0-9A-Fa-f]{4}$"
)
_DNS_LABEL_RE = regex.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
_IPV4_SHAPED_HOST_RE = regex.compile(r"^(?:[0-9]{1,3}\.){3}[0-9]{1,3}$")


def _validate_mac(candidate: RegexCandidate) -> bool:
    return _MAC_VALIDATION_RE.fullmatch(candidate.value) is not None


def _validate_url(candidate: RegexCandidate) -> bool:
    target = candidate.value if not candidate.value.lower().startswith("www.") else f"https://{candidate.value}"
    try:
        parsed = urlsplit(target)
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme.lower() not in _URL_SCHEMES or not parsed.hostname:
        return False
    if port is not None and not 1 <= port <= 65535:
        return False
    try:
        host = normalize("NFC", parsed.hostname).encode("idna").decode("ascii")
    except UnicodeError:
        return False
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        return True

    dns_host = host[:-1] if host.endswith(".") else host
    if ":" in dns_host or _IPV4_SHAPED_HOST_RE.fullmatch(dns_host) is not None:
        return False
    if len(dns_host) > 253 or dns_host.isdigit():
        return False
    return all(_DNS_LABEL_RE.fullmatch(label) is not None for label in dns_host.split("."))


_VALIDATORS: dict[str, RegexValidatorCallable] = {
    "nemo-anonymizer.credit-card-luhn.v1": _validate_credit_card,
    "nemo-anonymizer.email.v1": _validate_email,
    "nemo-anonymizer.ipv4.v1": _validate_ipv4,
    "nemo-anonymizer.ipv6.v1": _validate_ipv6,
    "nemo-anonymizer.mac-address.v1": _validate_mac,
    "nemo-anonymizer.url.v1": _validate_url,
}

_BUILTIN_RULES: tuple[ResolvedRegexRule, ...] = (
    ResolvedRegexRule(
        rule_id="nemo-anonymizer.credit-debit-card.v1",
        label="credit_debit_card",
        # Expose the common digit prefix to the scanner so it can skip long runs
        # of prose without trying the lookbehind and alternatives at each offset.
        pattern=(
            r"(?<![0-9])[0-9]{4}(?:"
            r"[0-9]{9,15}"
            r"|(?P<sep>[ -])[0-9]{4}(?P=sep)[0-9]{4}(?P=sep)[0-9]{1,7}"
            r"|(?P<amex_sep>[ -])[0-9]{6}(?P=amex_sep)[0-9]{4,5}"
            r")(?![0-9])"
        ),
        validator_id="nemo-anonymizer.credit-card-luhn.v1",
        source="regex_builtin",
    ),
    ResolvedRegexRule(
        rule_id="nemo-anonymizer.email.v1",
        label="email",
        pattern=(
            r"(?<![\p{L}\p{N}.!#$%&'*+/=?^_`{|}~-])"
            r"[\p{L}\p{N}!#$%&'*+/=?^_`{|}~-]+(?:\.[\p{L}\p{N}!#$%&'*+/=?^_`{|}~-]+)*@"
            r"[\p{L}\p{N}](?:[\p{L}\p{N}\p{M}-]{0,61}[\p{L}\p{N}\p{M}])?"
            r"(?:\.[\p{L}\p{N}](?:[\p{L}\p{N}\p{M}-]{0,61}[\p{L}\p{N}\p{M}])?)+"
            r"(?![A-Za-z0-9_-])"
        ),
        validator_id="nemo-anonymizer.email.v1",
        source="regex_builtin",
    ),
    ResolvedRegexRule(
        rule_id="nemo-anonymizer.ipv4.v1",
        label="ipv4",
        pattern=r"(?<![0-9.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![0-9]|\.[0-9])",
        validator_id="nemo-anonymizer.ipv4.v1",
        source="regex_builtin",
    ),
    ResolvedRegexRule(
        rule_id="nemo-anonymizer.ipv6.v1",
        label="ipv6",
        pattern=(
            r"(?:(?<![\w:])|(?<=^:)|(?<=[^0-9A-Fa-f:]:))"
            r"(?!:(?!:))(?!:::)(?:"
            r"(?:[0-9A-Fa-f]{0,4}:){2,6}(?:[0-9]{1,3}\.){3}[0-9]{1,3}"
            r"|(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}"
            r")(?![\w:]|\.[0-9])"
        ),
        validator_id="nemo-anonymizer.ipv6.v1",
        source="regex_builtin",
    ),
    ResolvedRegexRule(
        rule_id="nemo-anonymizer.mac-address.v1",
        label="mac_address",
        pattern=(
            r"(?<![0-9A-Fa-f])(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}(?![0-9A-Fa-f])"
            r"|(?<![0-9A-Fa-f])(?:[0-9A-Fa-f]{4}\.){2}[0-9A-Fa-f]{4}(?![0-9A-Fa-f])"
        ),
        validator_id="nemo-anonymizer.mac-address.v1",
        source="regex_builtin",
    ),
    ResolvedRegexRule(
        rule_id="nemo-anonymizer.url.v1",
        label="url",
        # Permit the standalone field prefix without consuming it: offsets must
        # cover only the URL. Other colon prefixes retain the conservative guard.
        pattern=(
            r"(?i)(?:(?<![A-Za-z0-9_+./:@-])|(?<=(?<![\w+./:@-])url:))"
            rf"(?:(?:{'|'.join(_URL_SCHEMES)})://|www\.)[^\s<>\"'`\\]+"
        ),
        validator_id="nemo-anonymizer.url.v1",
        source="regex_builtin",
    ),
)

# Resolved rules can be deserialized. Apply the literal assumptions only to
# the current built-in patterns, never to a caller's rule with the same label.
_STOCK_PATTERNS = frozenset((r.rule_id, r.label, r.pattern) for r in _BUILTIN_RULES)
