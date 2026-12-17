# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where Replace wrote an entity's label into the output: the part of a token such as ``[REDACTED_COURT_NAME]``,
``<HASH_COURT_NAME_...>`` or ``[SUBSTITUTE_COURT_NAME_1]`` that names the label. The added-value counts skip a detected
value found there ("Court" inside ``COURT_NAME``): it is the label, not the value."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from string import Formatter

from anonymizer.config.replace_strategies import Hash, Redact, Substitute, _format_label_for_redaction
from anonymizer.engine.edits import Edit, Edits
from anonymizer.engine.replace.llm_replace_workflow import _label_token, is_placeholder
from anonymizer.engine.replace.strategies import _parse_replacements
from anonymizer.engine.spans import Span, Spans
from anonymizer.engine.value_matching import occurrences

LabelRule = Callable[[str, str], list[tuple[int, int]]]
"""The ``(start, end)`` offsets inside a patch (``label``, ``patch``) where the token spells its label; those are
skipped. Empty when the patch is not such a token."""


def label_rule(strategy: object) -> LabelRule | None:
    """Where the patches of ``strategy`` spell their label: under Substitute the label forms inside a placeholder
    (``is_placeholder``), never a value the model wrote; under Redact and Hash the text each ``{label}`` field of the
    template renders, when the patch is the template's rendering for its label. A template without the field, and any
    other strategy, skips nothing."""
    if isinstance(strategy, Substitute):
        return _placeholder_spans
    if isinstance(strategy, (Redact, Hash)):
        template = strategy.format_template
        try:
            parts = list(Formatter().parse(template))
        except ValueError:
            return None
        if not any(field == "label" for _, field, _, _ in parts) or any(
            spec and "{" in spec for _, _, spec, _ in parts
        ):
            return None
        if isinstance(strategy, Hash):
            digest = f"[0-9a-f]{{{strategy.digest_length}}}"
            return lambda label, patch: _field_spans(parts, label.upper(), patch, digest)
        normalize = strategy.normalize_label
        return lambda label, patch: _field_spans(
            parts, _format_label_for_redaction(label) if normalize else label, patch, None
        )
    return None


def _placeholder_spans(label: str, patch: str) -> list[tuple[int, int]]:
    if not is_placeholder(label, patch):
        return []
    return [(at, at + len(form)) for form in _label_forms(label) for at in occurrences(patch, form)]


def _field_spans(
    parts: list[tuple[str, str | None, str | None, str | None]], label: str, patch: str, digest: str | None
) -> list[tuple[int, int]]:
    """The offsets of each rendered ``{label}`` field in ``patch``, found by rebuilding the patch from the template's
    literal and field parts in order; ``{digest}`` without a conversion or spec matches ``digest`` (Hash's
    hex digits), and any other field any nonempty text. Empty when the rebuild does not match."""
    pattern: list[str] = []
    groups: list[str] = []
    formatter = Formatter()
    for literal, field, spec, conversion in parts:
        pattern.append(re.escape(literal))
        if field is None:
            continue
        if field != "label":
            pattern.append(digest if field == "digest" and digest and not spec and not conversion else ".+?")
            continue
        try:
            rendered = formatter.format_field(formatter.convert_field(label, conversion), spec or "")
        except (ValueError, TypeError):
            return []
        name = f"f{len(groups)}"
        groups.append(name)
        pattern.append(f"(?P<{name}>{re.escape(rendered)})")
    match = re.fullmatch("".join(pattern), patch, flags=re.DOTALL)
    if match is None:
        return []
    return [match.span(name) for name in groups if match.start(name) != match.end(name)]


def _label_forms(label: str) -> set[str]:
    """How a placeholder can spell ``label``: as given, upper-cased, as Redact normalizes it, and as Substitute's
    placeholder does."""
    return {form for form in (label, label.upper(), _format_label_for_redaction(label), _label_token(label)) if form}


def label_spans(
    source: str,
    entities: Sequence[tuple[Span | None, str]],
    replacement_map: object,
    output: str,
    rule: LabelRule | None,
) -> Spans:
    """The output spans where a patch spells its entity's label, at the offsets ``rule`` gives; empty without a rule. Each entity with a span is patched by the map entry
    with its exact text and label (``_verify_patches``'s rule); when those edits do not rebuild ``output``, the label
    cannot be placed and nothing is skipped."""
    if rule is None:
        return Spans()
    try:
        patches = {(r.original, r.label): r.synthetic for r in _parse_replacements(replacement_map)}
        edits = Edits(
            source,
            (
                Edit(span, patch, label)
                for span, label in entities
                if span is not None and (patch := patches.get((source[span.slice], label))) is not None
            ),
        )
    except (ValueError, TypeError):
        return Spans()
    if edits.apply() != output:
        return Spans()
    found = [
        Span(edit.span.start + start, edit.span.start + end)
        for edit in edits.applied()
        for start, end in rule(edit.label, edit.replacement)
    ]
    return Spans(found)
