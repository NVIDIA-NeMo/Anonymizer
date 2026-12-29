# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable Replace edits and the two advisory readings of a single candidate."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from anonymizer.engine.edits import Edit, Edits
from anonymizer.engine.replace.inserted_labels import LabelRule, label_spans_for_edits
from anonymizer.engine.replace.strategies import (
    ReplacementApplication,
    _parse_replacements,
    exact_edits,
    replacement_edits,
)
from anonymizer.engine.spans import Span
from anonymizer.engine.value_matching import Leftover, MatchMode, count_values, format_cause


@dataclass(frozen=True, slots=True, repr=False)
class OccurrenceEdit:
    """One admitted mention, even if no patch was available.

    The label is the selected label. A producer identifies the winning request, attempt and alias.
    These fields remain in the host. Only the span, patch and selected label are needed to render.
    """

    span: Span
    label: str
    patch: str | None
    basis: str
    observed_labels: tuple[str, ...] = ()
    producer: tuple[str, int, str] | None = None

    def __post_init__(self) -> None:
        labels = tuple(dict.fromkeys((*self.observed_labels, self.label)))
        object.__setattr__(self, "observed_labels", labels)
        if self.producer is not None:
            request, attempt, alias = self.producer
            object.__setattr__(self, "producer", (request, attempt, alias))


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class EditEvidence:
    """One source and its admitted occurrences in source order.

    Application permits the legacy unique-value fallback. Verification and label exclusions require
    the exact original and selected label. Both use the same immutable edits when those rules agree.
    """

    occurrences: tuple[OccurrenceEdit, ...]
    edits: Edits
    exact: Edits
    shaping_labels: tuple[str, ...] = ()

    @classmethod
    def from_map(
        cls,
        source: str,
        entities: Iterable[tuple[Span, str]],
        raw: object,
        *,
        basis: str = "map",
        observed_labels: Mapping[Span, Sequence[str]] | None = None,
        claimed_values: Mapping[Span, str] | None = None,
    ) -> EditEvidence:
        """Decode a map once against the accepted source spans, keeping both admission rules.

        A provider's claimed value must agree with the source for application. Exact verification
        always reads the original source slice, even for a missing value.
        """
        sites = tuple(sorted(entities, key=lambda item: item[0]))
        spans = tuple(
            (s.start, s.end, source[s.slice] if claimed_values is None else claimed_values[s], label)
            for s, label in sites
        )
        parsed = _parse_replacements(raw)
        edits, skipped = replacement_edits(source, spans, parsed, allow_value_fallback=True)
        applied = {edit.span: edit.replacement for edit in edits}
        labels = observed_labels or {}
        occurrences = tuple(
            OccurrenceEdit(span, label, applied.get(span), basis, tuple(labels.get(span, ()))) for span, label in sites
        )
        # Every admitted exact pair has one unambiguous answer. Only fallback or skipped
        # occurrences can differ under the verifier's last-entry rule.
        pairs = {(entry.original, entry.label) for entry in parsed}
        strict = not skipped and all((value, label) in pairs for _, _, value, label in spans)
        return cls(occurrences, edits, edits if strict else exact_edits(source, sites, parsed))

    @classmethod
    def from_occurrences(
        cls,
        source: str,
        occurrences: Iterable[OccurrenceEdit],
        *,
        shaping_labels: Sequence[str] = (),
    ) -> EditEvidence:
        """Use the ordered Substitute occurrences directly, including distinct answers for homonyms."""
        ordered = tuple(sorted(occurrences, key=lambda item: item.span))
        edits = Edits(source, (Edit(o.span, o.patch, o.label) for o in ordered if o.patch is not None))
        return cls(ordered, edits, edits, tuple(shaping_labels))

    def __post_init__(self) -> None:
        object.__setattr__(self, "occurrences", tuple(self.occurrences))
        object.__setattr__(self, "shaping_labels", tuple(self.shaping_labels))
        if self.edits.source != self.exact.source:
            raise ValueError("Verification edits must refer to the same source")
        applied = iter(self.edits)
        end = 0
        for site in self.occurrences:
            span = site.span
            if not end <= span.start < span.end <= len(self.edits.source):
                raise ValueError(f"Expected disjoint, nonempty source spans, got {span!r} after offset {end}")
            if site.patch is not None:
                edit = next(applied, None)
                if edit is None or (edit.span, edit.label, edit.replacement) != (span, site.label, site.patch):
                    raise ValueError("Recorded occurrence differs from its applied edit")
            end = span.end
        if next(applied, None) is not None:
            raise ValueError("Applied edit has no recorded occurrence")

    @property
    def entities(self) -> tuple[tuple[Span, str], ...]:
        return tuple((o.span, o.label) for o in self.occurrences)

    @property
    def application(self) -> ReplacementApplication:
        """Project the public counts without sharing mutable dictionaries with the plan."""
        skipped = Counter(o.label or "unknown" for o in self.occurrences if o.patch is None)
        return ReplacementApplication(
            len(self.occurrences), len(self.edits), sum(skipped.values()), dict(sorted(skipped.items()))
        )


@dataclass(frozen=True, slots=True, repr=False)
class LeftoverChecks:
    """A candidate's counts and independent advisory predicates. An unassessable count has no data."""

    evidence: EditEvidence
    candidate: str
    rule: LabelRule | None
    guard_revision: object
    candidate_revision: object
    counts: tuple[Leftover, ...] | None

    @property
    def added(self) -> tuple[bool | None, str]:
        if self.counts is None:
            return None, "check_error"
        excess = [item for item in self.counts if item.over_bound]
        return not excess, format_cause(excess)

    @property
    def kept(self) -> tuple[bool | None, str]:
        if self.counts is None:
            return None, "check_error"
        retained = [item for item in self.counts if item.undetected_kept]
        return not retained, format_cause(retained)


def assess_leftovers(
    evidence: EditEvidence,
    candidate: str,
    rule: LabelRule | None,
    *,
    guard_revision: object,
    candidate_revision: object,
    previous: LeftoverChecks | None = None,
) -> LeftoverChecks:
    """Share a folded scan only within the same invocation and candidate.

    The caller supplies fresh identity tokens for new candidates and guard projections. The admitted
    source, observed labels, placement and shaping labels belong to one immutable evidence object.
    """
    if (
        previous is not None
        and previous.evidence is evidence
        and previous.candidate == candidate
        and previous.rule is rule
        and previous.guard_revision is guard_revision
        and previous.candidate_revision is candidate_revision
    ):
        return previous
    try:
        excluded = (
            label_spans_for_edits(evidence.exact, candidate, rule, shaping_labels=evidence.shaping_labels)
            if rule is not None
            else None
        )
        counts = count_values(
            evidence.edits.source, evidence.entities, candidate, mode=MatchMode.FOLDED, skip_output=excluded
        )
    except Exception:
        # Both advisory checks must stay non-blocking, even on a matcher failure. Do not retain error text.
        counts = None
    return LeftoverChecks(evidence, candidate, rule, guard_revision, candidate_revision, counts)
