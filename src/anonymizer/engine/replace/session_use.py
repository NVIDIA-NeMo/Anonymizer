# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plan stable Substitute once over the ordered targets and publish the dependencies of each edit."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING

from anonymizer.engine.edits import Gap
from anonymizer.engine.graph_core.authoring import Datum, Mention
from anonymizer.engine.graph_core.session import (
    BY_VALUE,
    FALLBACK,
    CompositionDecision,
    Decision,
    HeldAssignment,
    Slot,
    SubstituteDecision,
    normalize,
)
from anonymizer.engine.replace.llm_replace_workflow import (
    _AssignedElsewhere,
    _collision_safe_synthetic,
    _count_refusal,
    is_placeholder,
)
from anonymizer.engine.replace.occurrence_plan import (
    Basis,
    Binding,
    OccurrencePlan,
    SessionReads,
    TextRule,
    Use,
    WinningAnswer,
    _name_pairs,
    _refusal,
    _render_value,
    _Taken,
    adjacent_refusals,
    mention_text,
)
from anonymizer.engine.value_matching import FoldedValues, _term_ranges

if TYPE_CHECKING:
    from anonymizer.engine.edits import Edit, Edits
    from anonymizer.engine.spans import Span


@dataclass(frozen=True, repr=False)
class Receipt:
    """The exact producer of a slot use. The rendered form can differ from the stored spelling."""

    slot: Slot
    label: str
    value: str
    shown: str
    basis: Basis
    answer: WinningAnswer | None = None
    local: bool = False
    composed: bool = False

    @property
    def pool(self) -> bool:
        return self.basis in ("pool", "pool_fallback")

    def render(self, m: Mention, plan: SessionPlan) -> Use:
        value = _render_value(
            self.value, m, self.shown, plan.reads, plan.bindings[m], plan.identifiers, plan.texts[m.datum]
        )
        return self.slot, value, self.basis


@dataclass(repr=False)
class _Alternatives:
    """Slots with the same label order can discard a permanently reserved prefix together.
    Keep the full eligible set for verification even after other slots have consumed the queue.
    """

    eligible: frozenset[str]
    remaining: deque[str]


@dataclass(frozen=True, repr=False)
class _PoolChoice:
    """The fresh proposal refused at the first use and the alternative selected there."""

    target: Datum
    refused: Receipt
    selected: Receipt


@dataclass(repr=False)
class SessionPlan:
    """One immutable view, one logical answer per unresolved slot, and per-target applicability.

    All lookups and pointwise held checks precede request construction. An inapplicable held
    answer can require a local fallback even when another target safely uses that same answer.
    Neither that request nor a mask it causes can change the held assignment.
    """

    reads: SessionReads
    bindings: Mapping[Mention, Binding]
    identifiers: FoldedValues
    texts: Mapping[Datum, TextRule]
    occurrences: OccurrencePlan
    fallback_pool: Mapping[str, tuple[str, ...]] = field(default_factory=dict, kw_only=True)
    sources: tuple[str, ...] = field(default=(), kw_only=True)
    choices: dict[Slot, _PoolChoice] = field(default_factory=dict, init=False)
    originals: dict[Datum, set[str]] = field(default_factory=dict)
    labels: dict[Slot, str] = field(default_factory=dict)
    assigned: dict[Slot, Receipt] = field(default_factory=dict)
    receipts: dict[Mention, Receipt] = field(default_factory=dict)
    hidden: dict[Mention, Receipt] = field(default_factory=dict)
    taken: _Taken = field(default_factory=_Taken)
    reserved: set[str] = field(default_factory=set)
    local_owners: dict[str, Slot] = field(default_factory=dict)
    numbers: Counter[str] = field(default_factory=Counter)
    metrics: Counter[tuple[str, ...]] = field(default_factory=Counter)
    fallbacks: Counter[tuple[str, str]] = field(default_factory=Counter)

    @property
    def groups(self) -> dict[Datum, dict[Slot, list[Mention]]]:
        return self.occurrences.groups

    @property
    def required(self) -> dict[Datum, set[Slot]]:
        return self.occurrences.required

    @property
    def answers(self) -> Mapping[Slot, WinningAnswer]:
        return self.occurrences.answers.get(None, {})

    def prepare(self, owners: Sequence[Datum], listed: Mapping[Datum, set[str]]) -> None:
        """Remove covered uses from the common plan before choosing proposal owners."""
        for target in owners:
            groups = self.groups[target]
            self.originals[target] = {slot[2] for slot in groups} | {normalize(v) for v in listed[target]}
            for slot, ms in groups.items():
                if slot not in self.reads.assignments:
                    held = self.reads.view.assignment(slot)
                    self.reads.assignments[slot] = held
                    self.labels[slot] = held.shaping_label if held and held.shaping_label else ms[0].label
                    if held:
                        self.reserved.add(normalize(held.value))
                        basis: Basis = "by_value" if slot[0] == BY_VALUE else "held"
                        self.assigned[slot] = Receipt(slot, self.labels[slot], held.value, mention_text(ms[0]), basis)
                held_use = self.assigned.get(slot)
                if held_use is not None and not self.refusal(held_use, ms):
                    self.required[target].discard(slot)

    def refusal(self, receipt: Receipt, mentions: Sequence[Mention]) -> str:
        for m in mentions:
            use = receipt.render(m, self)
            reason = _refusal(
                self.bindings[m],
                use,
                self.originals[m.datum],
                self.reads,
                self.taken,
                None,
                self.identifiers,
                self.texts[m.datum],
            )
            if reason:
                return reason
            if receipt.local and self.reads.view.assigned_elsewhere(use[1], receipt.slot):
                return "held_elsewhere"
            # Primary slots of the same subject/value can share across labels. A fallback
            # is reserved against every other slot, including another label of that value.
            folded = normalize(use[1])
            if folded in self.local_owners:
                if not receipt.local or self.local_owners[folded] != receipt.slot:
                    return "substitute_taken"
            elif receipt.local and folded in self.reserved:
                return "substitute_taken"
        return ""

    def _history_allows(self, value: str) -> bool:
        """Probe only whole terms using the immutable Session's own identity rule.
        Decline an alternative after 256 ranges instead of truncating its check or
        enumerating the Session. A single long word needs just one query.
        """
        for index, (start, end) in enumerate(_term_ranges(value)):
            if index >= 256 or self.reads.is_original(value[start:end]):
                return False
        return True

    @cached_property
    def _eligible(self) -> dict[Slot, _Alternatives]:
        """Compute once, after transport and only on refusal. A later proposal keeps priority.
        Check the entire source, including targets with no surviving detector or proposal row.
        An alternative must be judged by the folded matcher and authorized under every label.
        """
        alternatives = dict.fromkeys(value for options in self.fallback_pool.values() for value in options)
        candidates = FoldedValues(value for value in alternatives if self._history_allows(value))
        available = set(candidates.values)
        for source in self.sources:
            available.difference_update(candidates.held(source))
        # Also reject the converse, e.g. a multi-word alternative spelling a known first name.
        originals = {value for values in self.originals.values() for value in values}
        detected = FoldedValues(originals)
        available = {v for v in available if not detected.holds(v)}
        excluded = originals | {normalize(w.value) for w in self.answers.values()}
        by_label = {
            label: tuple(v for v in options if v in available and normalize(v) not in excluded)
            for label, options in self.fallback_pool.items()
        }
        allowed = {label: set(options) for label, options in by_label.items()}
        labels: dict[Slot, dict[str, None]] = {}
        for groups in self.groups.values():
            for slot, mentions in groups.items():
                labels.setdefault(slot, {}).update(dict.fromkeys(m.label for m in mentions))
        shared: dict[tuple[str, ...], _Alternatives] = {}
        result = {}
        for slot, names in labels.items():
            key = tuple(names)
            if key not in shared:
                options = deque(v for v in by_label.get(key[0], ()) if all(v in allowed.get(n, ()) for n in key[1:]))
                shared[key] = _Alternatives(frozenset(options), options)
            result[slot] = shared[key]
        return result

    def _alternative(self, refused: Receipt, mentions: Sequence[Mention]) -> Receipt | None:
        """Only a refused model answer can use the pool. A repeated local conflict can reuse its own choice."""
        slot = refused.slot
        if existing := self.choices.get(slot):
            return existing.selected if not self.refusal(existing.selected, mentions) else None
        remaining = self._eligible[slot].remaining
        # Held assignments outside this call also stay reserved for every candidate.
        # A held assignment of this very slot is already in self.reserved.
        while remaining and (
            normalize(remaining[0]) in self.reserved or self.reads.view.assigned_elsewhere(remaining[0], slot)
        ):
            remaining.popleft()
        for value in remaining:
            if normalize(value) in self.reserved or self.reads.view.assigned_elsewhere(value, slot):
                continue
            candidate = replace(refused, value=value, answer=None, basis="pool_fallback" if refused.local else "pool")
            if not self.refusal(candidate, mentions):
                self.choices[slot] = _PoolChoice(mentions[0].datum, refused, candidate)
                return candidate
        return None

    def valid_pool(self, receipt: Receipt, m: Mention) -> bool:
        """Check authorization and the original refusal alongside the ordinary final checks on rendered uses."""
        slot = receipt.slot
        choice = self.choices.get(slot)
        return (
            choice is not None
            and choice.selected == receipt
            and receipt.answer is None
            and receipt.value in self._eligible[slot].eligible
            and receipt.value in self.fallback_pool.get(m.label, ())
            and not self.reads.view.assigned_elsewhere(receipt.value, slot)
            and choice.refused.answer is not None
            and choice.refused.answer == self.answers.get(slot)
            and bool(self.refusal(choice.refused, self.groups[choice.target][slot]))
        )

    def settle_all(self, targets: Sequence[Datum], counts: Counter[str]) -> Iterator[tuple[Datum, dict[Mention, Use]]]:
        """Index complete uses once. A missing answer cannot justify keeping a proposal."""
        sites: dict[Slot, list[list[Mention]]] = {}
        for target in targets:
            for slot, mentions in self.groups[target].items():
                if slot not in self.assigned:
                    sites.setdefault(slot, []).append(mentions)
        for target in targets:
            yield target, self.settle(target, counts, sites)

    def settle(
        self, target: Datum, counts: Counter[str], sites: Mapping[Slot, Sequence[list[Mention]]] | None = None
    ) -> dict[Mention, Use]:
        """Settle in source order. Only the first assignment can mint a durable placeholder.
        Later pointwise conflicts are marked locally. Composed masks never reserve a Session slot."""
        groups = self.groups[target]
        output: dict[Mention, Use] = {}
        protected = self.originals[target].copy()

        def mask(receipt: Receipt, *, composed: bool = False) -> Receipt:
            label = receipt.label
            if composed:
                index = 1 + len({v for _, v, _ in output.values() if is_placeholder(label, v)})
            else:
                self.numbers[label] += 1
                index = self.numbers[label]
            value = _collision_safe_synthetic(
                label,
                index=index,
                protected_original_values=(protected, self.reserved, _AssignedElsewhere(self.reads.view, receipt.slot)),
            )
            protected.add(normalize(value))
            return replace(receipt, value=value, basis="placeholder", composed=composed)

        for slot, ms in groups.items():
            previous = self.assigned.get(slot)
            fresh = previous is None or slot in self.required[target] and self.reads.assignments[slot] is not None
            if fresh:
                winner = self.answers[slot]
                local = previous is not None
                receipt = Receipt(
                    slot,
                    self.labels[slot],
                    winner.value,
                    winner.shown,
                    "fallback" if local else "proposal",
                    winner,
                    local,
                )
            else:
                assert previous is not None
                receipt = previous
            if reason := self.refusal(receipt, ms):
                # Retained text is a Record-local restriction. If a different use can
                # take the proposal, keep it provisional and mask this use locally.
                # Only a delivered primary can later establish the Session assignment.
                if (
                    previous is None
                    and reason == "own_text"
                    and sites
                    and any(other is not ms and not self.refusal(receipt, other) for other in sites[slot])
                ):
                    previous = self.assigned[slot] = receipt
                    folded = normalize(receipt.value)
                    self.reserved.add(folded)
                    self.taken.add(folded, slot, None)
                    fresh = False
                alternative = self._alternative(receipt, ms) if fresh and self.fallback_pool else None
                if alternative is not None:
                    receipt = alternative
                    self.fallbacks[ms[0].label, receipt.basis] += 1
                else:
                    rule = self.texts[target]
                    _count_refusal(self.metrics, receipt.value, self.identifiers.holds, rule.own, rule.missing)
                    if reason == "original_value" and normalize(receipt.value) not in self.originals[target]:
                        reason = "held_elsewhere"
                    elif reason == "held_elsewhere" and self.taken.blocks(normalize(receipt.value), slot, None):
                        reason = "substitute_taken"
                    counts[reason] += 1
                    self.fallbacks[receipt.label, reason] += 1
                    receipt = mask(replace(receipt, local=previous is not None))
            elif receipt.local:
                self.fallbacks[receipt.label, "own"] += 1
            if previous is None:
                self.assigned[slot] = receipt
            folded = normalize(receipt.value)
            if receipt.local:
                self.local_owners[folded] = slot
            self.reserved.add(folded)
            self.taken.add(folded, slot, None)
            for m in ms:
                output[m] = receipt.render(m, self)
                self.receipts[m] = receipt

        def compose(slot: Slot) -> str:
            ms = groups[slot]
            receipt = mask(self.receipts[ms[0]], composed=True)
            counts["adjacent_identifier"] += 1
            for m in ms:
                self.hidden[m] = self.receipts[m]
                self.receipts[m] = receipt
                output[m] = receipt.render(m, self)
            return receipt.value

        fixed = {s for s, ms in groups.items() if is_placeholder(self.labels[s], output[ms[0]][1])}
        adjacent_refusals(
            target.text,
            list(output),
            {m: u[1] for m, u in output.items()},
            {m: u[0] for m, u in output.items()},
            self.identifiers,
            compose,
            fixed,
            view=self.reads,
        )
        return output


@dataclass(frozen=True, slots=True, repr=False)
class FrozenUse:
    """The decision evidence of one applied occurrence, with an index local to its candidate."""

    index: int
    span: Span
    label: str
    rendered: str
    slot: Slot
    value: str
    shaping_label: str
    basis: Basis
    local: bool
    composed: bool
    held: HeldAssignment | None
    producer: tuple[str, int, str] | None


@dataclass(frozen=True, slots=True, repr=False)
class _NamePair:
    first: int
    last: int
    original: str


@dataclass(frozen=True, slots=True, repr=False)
class FrozenUses:
    """Candidate-local occurrence evidence without its mutable plan or unrelated source text."""

    occurrences: tuple[FrozenUse, ...] = ()
    _pairs: tuple[_NamePair, ...] = ()
    _pool_authorized: bool = True

    def select(self, indices: Iterable[int]) -> FrozenUses:
        """Keep whole occurrences in source order, retaining their original candidate indices."""
        selected = set(indices)
        occurrences = tuple(use for use in self.occurrences if use.index in selected)
        if len(occurrences) != len(selected):
            raise ValueError("Selection refers to an unavailable occurrence")
        return FrozenUses(
            occurrences,
            tuple(pair for pair in self._pairs if pair.first in selected and pair.last in selected),
            self._pool_authorized,
        )

    def pieces(self, edits: Edits) -> Iterator[tuple[Gap | Edit, FrozenUse | None]]:
        """Walk the candidate's corresponding edits and source gaps without materializing the pieces.

        The caller supplies the already admitted edits for this candidate. This checks alignment
        of the occurrences with those edits, while candidate and target identity stay with the caller.
        """
        occurrences = iter(self.occurrences)
        for piece in edits.pieces():
            if isinstance(piece, Gap):
                yield piece, None
                continue
            use = next(occurrences, None)
            if use is None or (piece.span, piece.label, piece.replacement) != (use.span, use.label, use.rendered):
                raise ValueError("Edit differs from its frozen occurrence")
            yield piece, use
        if next(occurrences, None) is not None:
            raise ValueError("Frozen occurrence has no corresponding edit")

    def decisions(self) -> tuple[Decision, ...]:
        """Reduce eligible occurrences after selection, including uses of another target's answer."""
        if not self._pool_authorized:
            return ()
        delivered = {use.index: use for use in self.occurrences if not use.composed}
        labels: dict[Slot, list[str]] = {}
        originals: dict[Slot, list[str]] = {}
        made: dict[Slot, FrozenUse] = {}
        decisions: list[Decision] = []
        for use in delivered.values():
            slot = use.slot
            if slot in made:
                labels[slot].append(use.label)
                continue
            made[slot] = use
            labels[slot] = [use.label]
            originals[slot] = []
        for pair in self._pairs:
            for index in (pair.first, pair.last):
                if (support := delivered.get(index)) and not support.local:
                    originals[support.slot].append(pair.original)
                    break
        for slot, use in made.items():
            if use.local:
                folded = normalize(use.value)
                decisions.append(Decision((FALLBACK, use.shaping_label, folded), folded))
                continue
            held = use.held
            composed = tuple(originals[slot])
            if held:
                # One equal re-emission is the distinct reuse count, independent of metadata changes.
                decisions.append(Decision(slot, held.value))
                if held.kind == "generic":
                    if composed:
                        decisions.append(CompositionDecision(slot, held.value, composed_originals=composed))
                    continue
            decisions.append(
                SubstituteDecision(
                    slot,
                    use.value,
                    shaping_label=use.shaping_label,
                    labels=tuple(labels[slot]),
                    observe_only=held is not None,
                    composed_originals=composed,
                )
            )
        return tuple(decisions)


def freeze_uses(plan: SessionPlan, uses: Mapping[Mention, Use]) -> FrozenUses:
    """Freeze a target's admitted render and scope at the existing pool authorization boundary."""
    if not uses:
        return FrozenUses()
    ordered = sorted(uses, key=lambda m: m.span.start)
    occurrences = []
    pool_authorized = True
    for index, m in enumerate(ordered):
        receipt = plan.receipts[m]
        # An unauthorized candidate cannot seed future calls, including after partial selection.
        if pool_authorized and not receipt.composed and receipt.pool:
            pool_authorized = plan.valid_pool(receipt, m)
        answer = receipt.answer
        occurrences.append(
            FrozenUse(
                index=index,
                span=m.span,
                label=m.label,
                rendered=uses[m][1],
                slot=receipt.slot,
                value=receipt.value,
                shaping_label=receipt.label,
                basis=receipt.basis,
                local=receipt.local,
                composed=receipt.composed,
                held=None if receipt.local or receipt.composed else plan.reads.assignments[receipt.slot],
                producer=(answer.request_id, answer.attempt, answer.alias) if answer else None,
            )
        )
    source = ordered[0].datum.text
    indices = {m: i for i, m in enumerate(ordered)}
    pairs = tuple(
        _NamePair(indices[first], indices[last], source[first.span.start : last.span.end])
        for first, last in _name_pairs(source, ordered)
    )
    return FrozenUses(tuple(occurrences), pairs, pool_authorized)
