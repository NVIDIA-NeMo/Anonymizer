# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare complete, already released Rewrite exports without running or reopening a workflow."""

from __future__ import annotations

import re
import unicodedata
import weakref
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from types import MethodType
from typing import Literal

from anonymizer.config.anonymizer_config import Rewrite
from anonymizer.config.options import DetectionOptions
from anonymizer.config.regex import RegexRule
from anonymizer.config.validator import EntityValidator, LLMValidator
from anonymizer.engine.graph_core.authoring import Operation
from anonymizer.engine.rewrite.name_evidence import source_names
from anonymizer.interface.binding import BoundInput, validate_bound
from anonymizer.interface.bound_run import BoundResult, FieldResult
from anonymizer.interface.errors import InvalidInputError


@dataclass(frozen=True, slots=True)
class RewriteScore:
    """One export in caller order. Withheld exports have no measurements.

    Revisions are the final reviewed revisions in field order. A field with no
    evaluation history, such as a passthrough, contributes None.
    """

    status: Literal["eligible", "below_floor", "withheld"]
    characters: int | None = None
    missing_words: int | None = None
    added_words: int | None = None
    revisions: tuple[int | None, ...] | None = None
    needs_human_review: bool | None = None


@dataclass(frozen=True, slots=True)
class RewriteComparison:
    """The zero-based index of a whole result, or None when none is eligible."""

    index: int | None
    minimum_characters: int
    candidates: tuple[RewriteScore, ...]


def _words(value: str) -> list[str]:
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", value).casefold())


def _excluded(field: FieldResult) -> set[str]:
    observed = field.observation
    values = {m.datum.text[m.span.slice] for m in field.mentions}
    values.update(span.value for span in observed.detected)
    values.update(span.value for span in observed.declared)
    values.update(value for value, _ in observed.reported)
    return {word for value in values for word in _words(value)}


class _Origin:
    """Process-local provenance. Reuse immutable references, never retain callback closures."""

    def __init__(
        self,
        result: BoundResult,
        data: BoundInput,
        config: Rewrite,
        options: DetectionOptions,
        detector: object,
        verifiers: tuple[Operation, ...],
        review: bool | None,
    ) -> None:
        self.owner = weakref.ref(result)
        self.targets = data.graph.targets
        self.fields = result.fields
        self.release = tuple(result.released.get(f.source.row_id, {}).get(f.source.name) for f in self.fields)
        self.review = review
        # Detach executable objects from the comparable declaration. A user-defined
        # __eq__ cannot establish identity. Bound methods recreate their wrapper on access.
        validators = {
            i: r.validator
            for i, r in enumerate(options.regex_rules)
            if isinstance(r, RegexRule) and callable(r.validator)
        }
        if validators:
            options = replace(
                options,
                regex_rules=tuple(
                    rule.model_copy(update={"validator": None}) if i in validators else rule
                    for i, rule in enumerate(options.regex_rules)
                ),
            )
        caller = options.validator if isinstance(options.validator, EntityValidator) else None
        if caller is not None:
            # Keep the typed options free of executable state. The separate flag
            # distinguishes this placeholder from an actual default LLM policy.
            options = replace(options, validator=LLMValidator())
        self.policy = (
            options,
            caller is not None,
            tuple(validators),
            config.privacy_goal,
            config.risk_tolerance,
            config.strict_entity_protection,
            config.preserve,
            config.evaluator is not None,
            tuple((op.name, op.inputs, op.checks) for op in verifiers),
            data.graph.dependencies,
        )
        callbacks = [detector, *validators.values(), *(op.fn for op in verifiers)]
        if caller is not None:
            callbacks.append(caller)
        if config.evaluator is not None:
            callbacks.append(config.evaluator)
        try:
            self.callbacks = tuple(
                tuple(
                    weakref.ref(part) for part in ((fn.__self__, fn.__func__) if isinstance(fn, MethodType) else (fn,))
                )
                for fn in callbacks
            )
        except TypeError:
            self.callbacks = ()  # unsupported weak references cannot establish provenance

    def __reduce__(self) -> tuple[type, tuple[()]]:
        # Keep ordinary result diagnostics pickleable without exporting comparison rights.
        return type(None), ()

    def compatible(self, other: _Origin) -> bool:
        return (
            bool(self.callbacks)
            and self.policy == other.policy
            and len(self.callbacks) == len(other.callbacks)
            and all(
                len(left) == len(right) and all((fn := a()) is not None and fn is b() for a, b in zip(left, right))
                for left, right in zip(self.callbacks, other.callbacks)
            )
        )


def _length(data: BoundInput, result: BoundResult, origin: _Origin) -> int | None:
    """Check the mutable release against the original projection and its final candidates."""
    error = "Expected original bound Rewrite results with unchanged releases from this input."
    targets = data.graph.targets
    if origin.owner() is not result or origin.targets is not targets or origin.fields is not result.fields:
        raise InvalidInputError(error)
    count = sum(text is not None for text in origin.release)
    published = result.released
    # Python mappings equate True, 1 and 1.0. Validate types before looking up any key.
    if type(published) is not dict or any(
        type(key) not in (int, str)
        or type(row) is not dict
        or not row
        or any(type(name) is not str or type(text) is not str for name, text in row.items())
        for key, row in published.items()
    ):
        raise InvalidInputError(error)
    if sum(map(len, published.values())) != count:
        raise InvalidInputError(error)
    length = 0
    for target, field, original in zip(targets, result.fields, origin.release, strict=True):
        source = data.sources[target]
        if (
            field.source != source
            or result._index.get(source) is not field
            or field.record != data.graph.record_of(target).ref
        ):
            raise InvalidInputError(error)
        text = published.get(source.row_id, {}).get(source.name)
        if text != original:
            raise InvalidInputError(error)
        if text is None:
            continue
        if (
            not field.outcome.protected
            or not field.outcome.available
            or field.candidate != text
            or (field.rounds and field.rounds[-1].candidate != text)
        ):
            raise InvalidInputError(error)
        length += len(text)
    return length if count == len(targets) else None


def compare_rewrites(data: BoundInput, results: Sequence[BoundResult], *, minimum_characters: int) -> RewriteComparison:
    """Compare at least two caller-vetted alternatives on the same bound input.

    Supply the minimum acceptable total field length in Unicode code points.
    Only a complete release meeting that floor can win. Prefer fewer missing
    source words, then fewer added words, then the earlier result. Count repeated
    Unicode alphanumeric runs by field after NFC normalization and case folding.
    Exclude observed terms and independent source name cues from both sides.

    Use matching detection and review policies. Keep the detector, evaluators,
    verifiers and inputs alive and unchanged. Apply any human review requirements
    before using the index. Word counts cannot establish privacy or meaning.
    No candidate text is returned, combined or newly authorized.
    """
    if not isinstance(data, BoundInput) or not isinstance(results, Sequence) or len(results) < 2:
        raise InvalidInputError("Expected a bound input and at least two Rewrite results.")
    if type(minimum_characters) is not int or minimum_characters < 1:
        raise InvalidInputError("minimum_characters must be a positive integer.")
    validate_bound(data)
    choices = tuple(results[i] for i in range(len(results)))
    origins: list[_Origin] = []
    lengths = []
    for result in choices:
        if type(result) is not BoundResult or type(origin := result._rewrite_origin) is not _Origin:
            raise InvalidInputError("Expected original bound Rewrite results.")
        if not origin.compatible(origins[0] if origins else origin):
            raise InvalidInputError("Expected matching detection and review policies with live callbacks.")
        origins.append(origin)
        lengths.append(_length(data, result, origin))
    eligible = [i for i, size in enumerate(lengths) if size is not None and size >= minimum_characters]
    missing = [0] * len(choices)
    added = [0] * len(choices)
    for position, target in enumerate(data.graph.targets):
        source = Counter(_words(target.text))
        excluded = {word for name in source_names(target.text, include_email=False).values for word in _words(name)}
        for i in eligible:
            excluded.update(_excluded(choices[i].fields[position]))
        for i, size in enumerate(lengths):
            if size is None:
                continue
            field = choices[i].fields[position]
            ignore = excluded if size >= minimum_characters else excluded | _excluded(field)
            assert field.candidate is not None
            candidate = Counter(_words(field.candidate))
            missing[i] += sum(n for word, n in (source - candidate).items() if word not in ignore)
            added[i] += sum(n for word, n in (candidate - source).items() if word not in ignore)

    scores = tuple(
        RewriteScore("withheld")
        if size is None
        else RewriteScore(
            "eligible" if size >= minimum_characters else "below_floor",
            size,
            missing[i],
            added[i],
            tuple(f.rounds[-1].revision if f.rounds else None for f in choices[i].fields),
            origins[i].review,
        )
        for i, size in enumerate(lengths)
    )
    index = min(eligible, key=lambda i: (missing[i], added[i]), default=None)
    return RewriteComparison(index, minimum_characters, scores)
