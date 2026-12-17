# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where Replace wrote an entity's label into the output: the part of a token such as ``[REDACTED_COURT_NAME]``,
``<HASH_COURT_NAME_...>`` or ``[SUBSTITUTE_COURT_NAME_1]`` that names the label. The added-value counts skip a detected
value found there ("Court" inside ``COURT_NAME``): it is the label, not the value."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from string import Formatter

from anonymizer.config.replace_strategies import Hash, Redact, Substitute, _format_label_for_redaction
from anonymizer.engine.edits import Edit, Edits
from anonymizer.engine.replace.llm_replace_workflow import _label_token, is_placeholder
from anonymizer.engine.replace.strategies import _parse_replacements
from anonymizer.engine.spans import Span, Spans
from anonymizer.engine.value_matching import occurrences

LabelRule = Callable[[str, str], bool]
"""Whether a patch (``label``, ``patch``) is a token that spells its label, so the label is skipped there."""


def label_rule(strategy: object) -> LabelRule | None:
    """The patches of ``strategy`` whose label spelling is skipped: under Substitute only a placeholder
    (``is_placeholder``), never a value the model wrote; under Redact and Hash every token, when the template renders
    the ``{label}`` field. A template without it, and any other strategy, skips nothing."""
    if isinstance(strategy, Substitute):
        return is_placeholder
    if isinstance(strategy, (Redact, Hash)) and any(
        field == "label" for _, field, _, _ in Formatter().parse(strategy.format_template)
    ):
        return lambda label, patch: True
    return None


def _label_forms(label: str) -> set[str]:
    """How a token can spell ``label``: as given, upper-cased (Hash), as Redact normalizes it, and as Substitute's
    placeholder does."""
    return {form for form in (label, label.upper(), _format_label_for_redaction(label), _label_token(label)) if form}


def label_spans(
    source: str,
    entities: Sequence[tuple[Span | None, str]],
    replacement_map: object,
    output: str,
    rule: LabelRule | None,
) -> Spans:
    """The output spans where a patch ``rule`` accepts spells its entity's label; empty without a rule. Each entity with a span is patched by the map entry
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
    found: list[Span] = []
    for edit in edits.applied():
        if not rule(edit.label, edit.replacement):
            continue
        for form in _label_forms(edit.label):
            found.extend(
                Span(edit.span.start + at, edit.span.start + at + len(form))
                for at in occurrences(edit.replacement, form)
            )
    return Spans(found)
