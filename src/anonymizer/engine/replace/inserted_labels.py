# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where Replace wrote an entity's label into the output: the part of a token such as ``[REDACTED_COURT_NAME]``,
``<HASH_COURT_NAME_...>`` or ``[SUBSTITUTE_COURT_NAME_1]`` that names the label. The added-value counts skip a detected
value found there ("Court" inside ``COURT_NAME``): it is the label, not the value."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import lru_cache
from string import Formatter

from anonymizer.config.replace_strategies import Hash, Redact, Substitute, _format_label_for_redaction
from anonymizer.engine.edits import Edit, Edits
from anonymizer.engine.replace.llm_replace_workflow import _label_token, is_placeholder
from anonymizer.engine.replace.strategies import _parse_replacements, exact_edits
from anonymizer.engine.spans import Span, Spans
from anonymizer.engine.value_matching import occurrences

_MAX_CANDIDATES = 2048
"""The most digest candidates tried for one Hash patch."""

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
        # A nested spec takes a width or precision from a value (``{label:>{digest}}``); rendering it per candidate
        # digest can allocate without bound, so such a template skips nothing. The config refuses it; this guards an
        # unvalidated copy.
        if not any(field == "label" for _, field, _, _ in parts) or any(
            spec and "{" in spec for _, _, spec, _ in parts
        ):
            return None
        if isinstance(strategy, Hash):
            length = strategy.digest_length
            # Shorter runs can render the patch only when a ``{digest}`` field has a precision (``{digest:.4}``).
            prefix = any(field == "digest" and spec and "." in spec for _, field, spec, _ in parts)
            return lambda label, patch: _hash_label_spans(template, label.upper(), patch, length, prefix)
        normalize = strategy.normalize_label
        return lambda label, patch: _rendered_label_spans(
            template, _format_label_for_redaction(label) if normalize else label, patch, [[None]]
        )
    return None


def _placeholder_spans(label: str, patch: str) -> list[tuple[int, int]]:
    if not is_placeholder(label, patch):
        return []
    return [(at, at + len(form)) for form in _label_forms(label) for at in occurrences(patch, form)]


@lru_cache(maxsize=4096)
def _hash_label_spans(template: str, label: str, patch: str, length: int, prefix: bool) -> list[tuple[int, int]]:
    return _rendered_label_spans(template, label, patch, _digests(patch, length, prefix))


def _digests(patch: str, length: int, prefix: bool) -> Iterator[list[str | None]]:
    """The Hash digests that could have rendered ``patch``, longest shown run first: each run of ``length`` hex digits
    in it, then, for a template that shows only a prefix of the digest (``{digest:.4}``, ``{digest:.0}``), each shorter
    run padded to ``length``; the padding never renders under such a spec."""
    for size in range(length, -1 if prefix else length - 1, -1):
        runs = {patch[at : at + size] for at in range(len(patch) - size + 1)}
        yield [run.ljust(length, "0") for run in sorted(runs) if re.fullmatch("[0-9a-f]*", run)]


class _Recorder(Formatter):
    """Renders a template as ``str.format`` does, noting the offsets of each ``{label}`` field's output."""

    def render(self, template: str, values: dict[str, str]) -> tuple[str, list[tuple[int, int]]]:
        out: list[str] = []
        at = 0
        spans: list[tuple[int, int]] = []
        for literal, field, spec, conversion in self.parse(template):
            out.append(literal)
            at += len(literal)
            if field is None:
                continue
            if field not in values:
                raise KeyError(field)
            text = self.format_field(self.convert_field(values[field], conversion), spec or "")
            out.append(text)
            if field == "label" and text:
                spans.append((at, at + len(text)))
            at += len(text)
        return "".join(out), spans


def _rendered_label_spans(
    template: str, label: str, patch: str, tiers: Iterable[Sequence[str | None]]
) -> list[tuple[int, int]]:
    """The offsets of each rendered ``{label}`` field in ``patch``, found by rendering the template with ``label`` and
    each candidate digest and comparing the result to ``patch`` exactly. The first tier with a candidate that renders
    ``patch`` decides; empty when none does, when more than ``_MAX_CANDIDATES`` would be tried, or when two candidates of that tier place the label differently."""
    recorder = _Recorder()
    tried = 0
    for digests in tiers:
        tried += len(digests)
        if tried > _MAX_CANDIDATES:
            return []
        found: set[tuple[tuple[int, int], ...]] = set()
        for digest in digests:
            values = {"label": label} if digest is None else {"label": label, "digest": digest}
            try:
                rendered, spans = recorder.render(template, values)
            except (ValueError, TypeError, KeyError, IndexError, AttributeError, MemoryError, OverflowError):
                continue
            if rendered == patch:
                found.add(tuple(spans))
        if found:
            # Unreachable while specs are literal (every render has the same field widths); kept as a guard.
            return list(next(iter(found))) if len(found) == 1 else []
    return []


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
    *,
    shaping_labels: Sequence[str] = (),
) -> Spans:
    """The output spans where a patch spells its entity's label, at the offsets ``rule`` gives; empty without a rule. Each entity with a span is patched by the map entry
    with its exact text and label (``_verify_patches``'s rule); when those edits do not rebuild ``output``, the label
    cannot be placed and nothing is skipped."""
    if rule is None:
        return Spans()
    try:
        edits = exact_edits(source, entities, _parse_replacements(replacement_map))
    except (ValueError, TypeError):
        return Spans()
    return label_spans_for_edits(edits, output, rule, shaping_labels=shaping_labels)


def label_spans_for_edits(edits: Edits, output: str, rule: LabelRule, *, shaping_labels: Sequence[str] = ()) -> Spans:
    """Locate inserted labels only if the exact occurrence edits reproduce the output."""
    applied = edits.applied()
    if applied.source != output:
        return Spans()

    # Stable shaping labels follow the map projection, which collapses repeated
    # identical triples in source order. Keep the exact output offset of every copy.
    def key(edit: Edit) -> tuple[str, str, str]:
        return edits.source[edit.span.slice], edit.label, edit.replacement

    shaped = dict(zip(dict.fromkeys(map(key, edits)), shaping_labels)) if shaping_labels else {}
    found = []
    for original, placed in zip(edits, applied):
        spans = rule(placed.label, placed.replacement)
        if not spans and shaped and (label := shaped.get(key(original))):
            spans = rule(label, placed.replacement)
        found.extend(Span(placed.span.start + start, placed.span.start + end) for start, end in spans)
    return Spans(found)
