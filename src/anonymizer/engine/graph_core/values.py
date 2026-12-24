# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable graph values, relationships and references."""

from __future__ import annotations

import hashlib
import secrets
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from graphlib import CycleError, TopologicalSorter
from typing import Any, ClassVar, Generic, TypeVar

from anonymizer.engine.graph_core.components import components
from anonymizer.engine.graph_core.public_kernel import GraphRejection, Kind, kind, register_kind
from anonymizer.engine.graph_core.session import SubjectKey
from anonymizer.engine.graph_core.span import Span

T = TypeVar("T")
TEXT_KIND = register_kind("text", str, measure=lambda v: len(v.encode("utf-8")))


def utf8_size(text: str) -> int:
    return len(text.encode("utf-8"))


@dataclass(frozen=True)
class Refusal:
    """An entry in place of a datum's mentions that fails the record with ``reason``."""

    reason: str


def mention_problem(mentions: Iterable[object], target: Datum | None = None) -> str:
    """The first rule ``mentions`` break, or "": each is a ``Mention`` (on ``target`` when given) whose offsets are a
    valid half-open interval of its datum, whose claimed text matches that slice, that has a label, and that overlaps
    no other."""
    by_datum: dict[Datum, list[Mention]] = {}
    for m in mentions:
        if isinstance(m, Refusal):
            return m.reason
        if not isinstance(m, Mention):
            return "invalid_output"
        if target is not None and m.datum != target:
            return "mention_not_on_target"
        # Checked on the target's own text: a copy of the datum is equal to it but may carry other text.
        text = target.text if target is not None else m.datum.text
        if not _fits(m.span, len(text)):
            return "mention_out_of_range"
        if problem := _claim_problem(text[m.span.slice], m.label, m.text):
            return problem
        by_datum.setdefault(m.datum, []).append(m)
    for ms in by_datum.values():
        ms.sort(key=lambda m: m.span.start)
        if any(b.span.start < a.span.end for a, b in zip(ms, ms[1:])):
            return "overlapping_output_ownership"
    return ""


def rebound(mentions: tuple[Mention, ...], target: Datum) -> tuple[Mention, ...]:
    """``mentions`` with each one on an equal copy of ``target`` moved onto ``target`` itself, whose text is the
    graph's."""
    return tuple(m if m.datum is target else replace(m, datum=target) for m in mentions)


def span_problem(text: str, start: int, end: int, label: str, claimed: str | None = None) -> str:
    """The first rule one span of ``text`` breaks, or "": its offsets are a valid half-open interval of ``text``, the
    ``claimed`` text (when given) matches that slice, and it has a label."""
    if type(start) is not int or type(end) is not int or (span := Span.in_text(start, end, text)) is None:
        return "mention_out_of_range"
    return _claim_problem(text[span.slice], label, claimed)


def _fits(span: Span, length: int) -> bool:
    return isinstance(span, Span) and span.start < span.end <= length


def _claim_problem(value: str, label: str, claimed: str | None) -> str:
    if claimed is not None and value != claimed:
        return "mention_slice_mismatch"
    if not label:  # a mention claims its region for a label: an unlabelled one owns nothing it can name
        return "mention_unlabelled"
    return ""


# ---------------------------------------------------------------- data relationship graph


class GraphScope:
    """Identity namespace of one data graph; datums are declared from it."""

    def __init__(self) -> None:
        self._token = secrets.token_hex(8)
        self._issuance_key = secrets.token_bytes(32)

    def _datum_id(self, nonce: str, text: str) -> str:
        """Bind one random identity to its original text without retaining the text in the scope."""
        proof = hashlib.blake2b(key=self._issuance_key, digest_size=16)
        proof.update(nonce.encode("utf-8", "surrogatepass"))
        proof.update(text.encode("utf-8", "surrogatepass"))
        return nonce + proof.hexdigest()

    def _check_issued(self, datum: Datum) -> None:
        if (
            not isinstance(datum.text, str)
            or not isinstance(datum._id, str)
            or datum._id != self._datum_id(datum._id[:16], datum.text)
        ):
            raise GraphRejection("datum_text_conflict")

    def datum(self, text: str) -> Datum:
        if not isinstance(text, str):
            raise GraphRejection("datum_not_text", type(text).__name__)
        return Datum(text=text, _scope=self._token, _id=self._datum_id(secrets.token_hex(8), text))

    def record(self, members: tuple[Datum, ...]) -> Record:
        """A Record grouping ``members``, kept in the caller's order; the graph checks they are its targets."""
        if not isinstance(members, tuple) or not all(isinstance(m, Datum) for m in members):
            raise GraphRejection("invalid_record")
        if not members:
            raise GraphRejection("empty_record")
        return Record(members=members, _scope=self._token, _id=secrets.token_hex(8))


@dataclass(frozen=True, eq=False)
class Datum:
    """Immutable text value with opaque, graph-scoped identity. Equality and hashing use identity only, never text."""

    text: str = field(repr=False)
    _scope: str = field(repr=False)
    _id: str = field(repr=False)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Datum) and (self._scope, self._id) == (other._scope, other._id)

    def __hash__(self) -> int:
        return hash((self._scope, self._id))

    def __repr__(self) -> str:
        return "Datum(<opaque>)"


@dataclass(frozen=True)
class Mention:
    """An output-producing region: an exact half-open character interval of one target datum."""

    datum: Datum
    span: Span
    label: str
    text: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class Identity:
    """A caller declaration: a mention inside ``[start, end)`` of ``target`` is ``subject``'s.

    Each declaration is tested alone: a mention spanning two overlapping declarations of one subject resolves to none.
    Declare one span covering both instead.
    """

    target: Datum
    span: Span
    subject: SubjectKey

    def covers(self, mention: Mention) -> bool:
        return mention.datum == self.target and mention.span in self.span


def subject_of(mention: Mention, identities: Iterable[Identity]) -> SubjectKey | None:
    """The subject declared for the span holding ``mention``, or None; a mention straddling a span edge has none."""
    return next((i.subject for i in identities if i.covers(mention)), None)


@dataclass(frozen=True)
class ContextView:
    """A read-only view ``[start, end)`` over a datum, delivered as context to ``target``."""

    target: Datum
    over: Datum
    span: Span


@dataclass(frozen=True)
class ContextItem(Generic[T]):
    """One bound context artifact, attributed to its source."""

    source: str
    index: int
    text: T = field(repr=False)
    kind: Kind[T]


@dataclass(frozen=True)
class ContextSource:
    """A caller-owned provider retrieved once per invocation at binding.

    ``provider()`` returns an iterable of items of the registered artifact kind ``kind`` (default text), delivered to
    consumers with their type. ``max_items`` is the declared cardinality bound; ``max_bytes`` is an optional
    caller-supplied UTF-8 ceiling over the returned items (absent means none).
    """

    name: str
    provider: Callable[[], Iterable[Any]] = field(repr=False, compare=False)
    max_items: int
    max_bytes: int | None = None
    kind: Kind[Any] = TEXT_KIND

    def __post_init__(self) -> None:
        if not isinstance(self.kind, Kind):
            raise GraphRejection("invalid_kind")
        if kind(self.kind.name).handle != self.kind:
            raise GraphRejection("kind_conflict", self.kind.name)


@dataclass(frozen=True)
class ContextScope:
    """The ordered context a target may read: context datums, views and sources."""

    target: Datum
    items: tuple[Datum | ContextView | ContextSource, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "items", tuple(self.items))


@dataclass(frozen=True)
class Dependency:
    """Release dependency: ``dependent`` is withheld when ``on`` is withheld."""

    dependent: Datum
    on: Datum


@dataclass(frozen=True)
class OutputGroup:
    """All-or-none release group; groups form a flat partition."""

    members: tuple[Datum, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "members", tuple(self.members))


@dataclass(frozen=True, slots=True)
class RecordRef:
    """Opaque identity shared by the targets of one record. Contains no member data."""

    _scope: str = field(repr=False)
    _id: str = field(repr=False)

    def __repr__(self) -> str:
        return "RecordRef(<opaque>)"


@dataclass(frozen=True, eq=False)
class Record:
    """A caller-declared group of targets with opaque, graph-scoped identity, made by ``GraphScope.record``.

    Each target belongs to exactly one Record: a target in no declared Record is its own singleton Record, and a
    declared Record of one member is allowed. Equality and hashing use identity only, never the members' text.
    """

    members: tuple[Datum, ...] = field(repr=False)
    _scope: str = field(repr=False)
    _id: str = field(repr=False)

    @property
    def ref(self) -> RecordRef:
        """The text-free grouping key supplied to operations."""
        return RecordRef(self._scope, self._id)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Record) and (self._scope, self._id) == (other._scope, other._id)

    def __hash__(self) -> int:
        return hash((self._scope, self._id))

    def __repr__(self) -> str:
        n = len(self.members)
        return f"Record(<opaque>, {n} member{'' if n == 1 else 's'})"


@dataclass(frozen=True)
class ProtectionGraph:
    """Immutable bound semantic input: target datums plus separately typed relations."""

    scope: GraphScope = field(repr=False)
    targets: tuple[Datum, ...]
    mentions: tuple[Mention, ...] = ()
    context: tuple[ContextScope, ...] = ()
    dependencies: tuple[Dependency, ...] = ()
    groups: tuple[OutputGroup, ...] = ()
    identities: tuple[Identity, ...] = field(default=(), kw_only=True)
    records: tuple[Record, ...] = field(default=(), kw_only=True)
    # Set per instance by ``_check_records``; ClassVar keeps it out of the dataclass fields.
    _record_of: ClassVar[dict[Datum, Record]]

    def __post_init__(self) -> None:
        # Copied before validation, so the caller's lists cannot change the graph once it is checked and prepared.
        for name in ("targets", "mentions", "context", "dependencies", "groups"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        targets = {t: t for t in self.targets}
        if len(targets) != len(self.targets):
            raise GraphRejection("duplicate_target")
        # Validate each distinct datum once. Later references compare to that canonical declaration.
        for d in self.targets:
            self._own(d, None, "target")
            self.scope._check_issued(d)
        declared = targets.copy()

        def context_datum(datum: Datum, role: str) -> None:
            self._own(datum, None, role)
            if datum not in declared:
                self.scope._check_issued(datum)
                declared[datum] = datum
            elif declared[datum].text != datum.text:
                raise GraphRejection("datum_text_conflict", role)

        for cs in self.context:
            self._own(cs.target, targets, "context_scope_target")
            for item in cs.items:
                if isinstance(item, Datum):
                    context_datum(item, "context_datum")
                elif isinstance(item, ContextView):
                    self._own(item.target, {cs.target: cs.target}, "view_target")
                    context_datum(item.over, "view_datum")
                    if not _fits(item.span, len(item.over.text)):
                        raise GraphRejection("view_out_of_range")
        sources: dict[str, ContextSource] = {}
        for cs in self.context:
            for item in cs.items:
                if isinstance(item, ContextSource):
                    first = sources.setdefault(item.name, item)
                    if first is not item and (first != item or first.provider is not item.provider):
                        # One name is one source: bindings are keyed by name, so a second source under it would
                        # hand one target another target's context.
                        raise GraphRejection("duplicate_context_source", item.name)
        self._check_mentions(targets, declared)
        for dep in self.dependencies:
            self._own(dep.dependent, targets, "dependency")
            self._own(dep.on, targets, "dependency")
        self._check_acyclic()
        seen: set[Datum] = set()
        for group in self.groups:
            for m in group.members:
                if self._own(m, targets, "group_member") in seen:
                    raise GraphRejection("group_overlap")
                seen.add(m)
        self._check_identities(targets)
        self._check_records(targets)

    def _own(self, d: Datum, allowed: dict[Datum, Datum] | None, what: str) -> Datum:
        if not isinstance(d, Datum) or d._scope != self.scope._token:
            raise GraphRejection("foreign_datum", what)
        if allowed is not None:
            if d not in allowed:
                raise GraphRejection("unknown_reference", what)
            if allowed[d].text != d.text:
                raise GraphRejection("datum_text_conflict", what)
        return d

    def _check_mentions(self, targets: dict[Datum, Datum], declared: dict[Datum, Datum]) -> None:
        for m in self.mentions:
            self._own(m.datum, None, "mention")
            if m.datum not in targets:
                # Context must not supply a mention endpoint or replacement span.
                raise GraphRejection("mention_not_on_target" if m.datum in declared else "unknown_reference")
        # Validate spans against the graph's own text before checking a copy's remaining text.
        canonical = tuple(rebound((m,), targets[m.datum])[0] for m in self.mentions)
        if problem := mention_problem(canonical):
            raise GraphRejection(problem)
        if any(m.datum.text != targets[m.datum].text for m in self.mentions):
            raise GraphRejection("datum_text_conflict", "mention")
        object.__setattr__(self, "mentions", canonical)

    def _check_identities(self, targets: dict[Datum, Datum]) -> None:
        if not isinstance(self.identities, tuple):
            raise GraphRejection("invalid_identity")
        if not self.identities:
            return
        by_target: dict[Datum, list[Identity]] = {}
        for i in self.identities:
            if not isinstance(i, Identity) or not isinstance(i.subject, SubjectKey):
                raise GraphRejection("invalid_identity")
            self._own(i.target, None, "identity")
            if i.target not in targets:
                raise GraphRejection("unknown_reference", "identity")
            if not _fits(i.span, len(targets[i.target].text)):
                raise GraphRejection("identity_out_of_range")
            if targets[i.target].text != i.target.text:
                raise GraphRejection("datum_text_conflict", "identity")
            by_target.setdefault(i.target, []).append(i)
        for ids in by_target.values():
            ids.sort(key=lambda i: i.span.start)
            # The furthest-reaching earlier span, and the furthest one of another subject: a span conflicts when an
            # earlier span of another subject reaches past its start.
            first: tuple[int, SubjectKey | None] = (0, None)
            second = first
            for i in ids:
                if (first if first[1] != i.subject else second)[0] > i.span.start:
                    raise GraphRejection("identity_conflict")
                if i.subject == first[1]:
                    first = (max(first[0], i.span.end), i.subject)
                elif i.span.end > first[0]:
                    first, second = (i.span.end, i.subject), first
                elif i.span.end > second[0]:
                    second = (i.span.end, i.subject)

    def _check_acyclic(self) -> None:
        sorter: TopologicalSorter[Datum] = TopologicalSorter()
        for dep in self.dependencies:
            sorter.add(dep.dependent, dep.on)
        try:
            sorter.prepare()
        except CycleError:
            raise GraphRejection("dependency_cycle") from None

    def _check_records(self, targets: dict[Datum, Datum]) -> None:
        if not isinstance(self.records, tuple):
            raise GraphRejection("invalid_record")
        record_of: dict[Datum, Record] = {}
        for r in self.records:
            if not isinstance(r, Record) or not isinstance(r.members, tuple):
                raise GraphRejection("invalid_record")
            if not all(isinstance(m, Datum) for m in r.members):
                raise GraphRejection("invalid_record")
            if not r.members:
                raise GraphRejection("empty_record")
            if r._scope != self.scope._token:
                raise GraphRejection("foreign_record")
            for m in r.members:
                if self._own(m, targets, "record_member") in record_of:
                    raise GraphRejection("record_overlap")
                record_of[m] = r
        for d in self.targets:
            # A singleton's id cannot equal a declared one, and is the same in every copy of the graph.
            record_of.setdefault(d, Record((d,), d._scope, "t" + d._id))
        # Derived from the fields, so not a field: equality, repr and the prepared seal are unchanged.
        object.__setattr__(self, "_record_of", record_of)

    def record_of(self, target: Datum) -> Record:
        """The declared Record holding ``target``, else its own singleton Record."""
        self._own(target, None, "target")
        record = self._record_of.get(target)
        if record is None:
            raise GraphRejection("unknown_reference", "target")
        return record

    @property
    def all_records(self) -> tuple[Record, ...]:
        """Every target's Record once, ordered by each Record's earliest target."""
        return tuple(dict.fromkeys(self._record_of[d] for d in self.targets))

    def release_units(self, partial: bool) -> tuple[tuple[Datum, ...], ...]:
        """The all-or-none release units: the output groups, merged with every declared Record of two or more members.

        Under partial release the output groups alone. Otherwise groups and Records that share a target merge into
        one unit (a flat partition). A group that touches no multi-member Record keeps its members and its position;
        a merged unit lists its members in target order. The graph's own declarations are not changed.
        """
        groups = [grp.members for grp in self.groups]
        records = [r.members for r in self.records if len(r.members) > 1]
        if partial or not records:
            return tuple(groups)
        # Groups are disjoint among themselves and so are Records, so a unit is a connected component of the two.
        sets = groups + records
        order = {d: n for n, d in enumerate(self.targets)}
        units: list[tuple[Datum, ...]] = []
        for component in components(sets):
            if len(component) == 1 and component[0] < len(groups):
                units.append(groups[component[0]])  # an untouched group keeps its declared member order
            else:
                units.append(tuple(sorted({m for i in component for m in sets[i]}, key=order.__getitem__)))
        return tuple(units)


def _reject_bare_string(field_name: str, value: object, what: str) -> None:
    # tuple("text") would silently split a single name into characters.
    if isinstance(value, str):
        raise GraphRejection(
            "names_not_tuple",
            f"{field_name} must be a tuple of {what}, such as {field_name}=({value!r},); got the string {value!r}",
        )
