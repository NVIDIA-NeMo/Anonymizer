# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct authoring values: datums, relations, operations, workflows and limits.

Every value here is immutable and constructing it has no effect: no retrieval, no callback.
"""

from __future__ import annotations

import copy
import secrets
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from graphlib import CycleError, TopologicalSorter
from types import MappingProxyType
from typing import Any, ClassVar, Literal, NamedTuple, cast

from anonymizer.engine.graph_core.kernel import components
from anonymizer.engine.graph_core.public_kernel import GraphRejection, register_kind
from anonymizer.engine.graph_core.session import SESSION_VIEW, SubjectKey

TEXT = register_kind("text", lambda v: isinstance(v, str), lambda v: len(v.encode("utf-8")))
MENTIONS = register_kind("mentions", lambda v: isinstance(v, tuple))
CONTEXT = register_kind("context", lambda v: isinstance(v, tuple))
DATUM = register_kind("datum", lambda v: isinstance(v, Datum))
ASSESSMENT = register_kind("assessment", lambda v: isinstance(v, Assessment))
ASSESSOR = register_kind("assessor", lambda v: isinstance(v, Assessor))
ARM = register_kind("arm", lambda v: isinstance(v, str))
COUNT = register_kind("count", lambda v: type(v) is int)
IDENTITIES = register_kind("identities", lambda v: isinstance(v, tuple) and all(isinstance(i, Identity) for i in v))
RECORD = register_kind("record", lambda v: isinstance(v, Record))


class _Seed(NamedTuple):
    """A value every target starts with, readable by name: its kind; whether evidence about it is about the source
    text (a candidate version), or about no candidate; whether an operation may not shadow it with an output."""

    name: str
    kind: str
    about_source: bool
    reserved: bool


_SEED_TABLE = (
    _Seed("text", TEXT, True, False),
    _Seed("source", TEXT, True, False),
    _Seed("mentions", MENTIONS, True, False),
    _Seed("context", CONTEXT, False, False),
    _Seed("target", DATUM, True, False),
    _Seed("session", SESSION_VIEW, False, True),
    _Seed("identities", IDENTITIES, False, True),
    _Seed("record", RECORD, False, True),
    _Seed("assess", ASSESSOR, False, True),
)
# Seeds an operation may not shadow with an output.
_RESERVED_SEED_OUTPUTS = tuple(s.name for s in _SEED_TABLE if s.reserved)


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
        if problem := span_problem(text, m.start, m.end, m.label, m.text):
            return problem
        by_datum.setdefault(m.datum, []).append(m)
    for ms in by_datum.values():
        ms.sort(key=lambda m: m.start)
        if any(b.start < a.end for a, b in zip(ms, ms[1:])):
            return "overlapping_output_ownership"
    return ""


def rebound(mentions: tuple[Mention, ...], target: Datum) -> tuple[Mention, ...]:
    """``mentions`` with each one on an equal copy of ``target`` moved onto ``target`` itself, whose text is the
    graph's."""
    return tuple(m if m.datum is target else replace(m, datum=target) for m in mentions)


def span_problem(text: str, start: int, end: int, label: str, claimed: str | None = None) -> str:
    """The first rule one span of ``text`` breaks, or "": its offsets are a valid half-open interval of ``text``, the
    ``claimed`` text (when given) matches that slice, and it has a label."""
    if not (type(start) is int and type(end) is int and 0 <= start < end <= len(text)):
        return "mention_out_of_range"
    if claimed is not None and text[start:end] != claimed:
        return "mention_slice_mismatch"
    if not label:  # a mention claims its region for a label: an unlabelled one owns nothing it can name
        return "mention_unlabelled"
    return ""


# ---------------------------------------------------------------- data relationship graph


class GraphScope:
    """Identity namespace of one data graph; datums are declared from it."""

    def __init__(self) -> None:
        self._token = secrets.token_hex(8)

    def datum(self, text: str) -> Datum:
        if not isinstance(text, str):
            raise GraphRejection("datum_not_text", type(text).__name__)
        return Datum(text=text, _scope=self._token, _id=secrets.token_hex(8))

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
    start: int
    end: int
    label: str
    text: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class Identity:
    """A caller declaration: a mention inside ``[start, end)`` of ``target`` is ``subject``'s.

    Each declaration is tested alone: a mention spanning two overlapping declarations of one subject resolves to none.
    Declare one span covering both instead.
    """

    target: Datum
    start: int
    end: int
    subject: SubjectKey

    def covers(self, mention: Mention) -> bool:
        return mention.datum == self.target and self.start <= mention.start and mention.end <= self.end


def subject_of(mention: Mention, identities: Iterable[Identity]) -> SubjectKey | None:
    """The subject declared for the span holding ``mention``, or None; a mention straddling a span edge has none."""
    return next((i.subject for i in identities if i.covers(mention)), None)


@dataclass(frozen=True)
class ContextView:
    """A read-only view ``[start, end)`` over a datum, delivered as context to ``target``."""

    target: Datum
    over: Datum
    start: int
    end: int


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
    kind: str = TEXT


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


@dataclass(frozen=True, eq=False)
class Record:
    """A caller-declared group of targets with opaque, graph-scoped identity, made by ``GraphScope.record``.

    Each target belongs to exactly one Record: a target in no declared Record is its own singleton Record, and a
    declared Record of one member is allowed. Equality and hashing use identity only, never the members' text.
    """

    members: tuple[Datum, ...] = field(repr=False)
    _scope: str = field(repr=False)
    _id: str = field(repr=False)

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
        targets = set(self.targets)
        if len(targets) != len(self.targets):
            raise GraphRejection("duplicate_target")
        declared = set(targets)
        for cs in self.context:
            self._own(cs.target, targets, "context_scope_target")
            for item in cs.items:
                if isinstance(item, Datum):
                    declared.add(self._own(item, None, "context_datum"))
                elif isinstance(item, ContextView):
                    self._own(item.target, {cs.target}, "view_target")
                    declared.add(self._own(item.over, None, "view_datum"))
                    if not 0 <= item.start < item.end <= len(item.over.text):
                        raise GraphRejection("view_out_of_range")
        for d in self.targets:
            self._own(d, None, "target")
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

    def _own(self, d: Datum, allowed: set[Datum] | None, what: str) -> Datum:
        if not isinstance(d, Datum) or d._scope != self.scope._token:
            raise GraphRejection("foreign_datum", what)
        if allowed is not None and d not in allowed:
            raise GraphRejection("unknown_reference", what)
        return d

    def _check_mentions(self, targets: set[Datum], declared: set[Datum]) -> None:
        for m in self.mentions:
            self._own(m.datum, None, "mention")
            if m.datum not in targets:
                # Context must not supply a mention endpoint or replacement span.
                raise GraphRejection("mention_not_on_target" if m.datum in declared else "unknown_reference")
        # Each target keyed by itself: an equal copy of a target looks up the graph's own datum, whose text counts.
        own = {t: t for t in targets}
        object.__setattr__(self, "mentions", tuple(rebound((m,), own[m.datum])[0] for m in self.mentions))
        if problem := mention_problem(self.mentions):
            raise GraphRejection(problem)

    def _check_identities(self, targets: set[Datum]) -> None:
        if not isinstance(self.identities, tuple):
            raise GraphRejection("invalid_identity")
        by_target: dict[Datum, list[Identity]] = {}
        for i in self.identities:
            if not isinstance(i, Identity) or not isinstance(i.subject, SubjectKey):
                raise GraphRejection("invalid_identity")
            self._own(i.target, targets, "identity")
            if not (type(i.start) is int and type(i.end) is int and 0 <= i.start < i.end <= len(i.target.text)):
                raise GraphRejection("identity_out_of_range")
            by_target.setdefault(i.target, []).append(i)
        for ids in by_target.values():
            ids.sort(key=lambda i: i.start)
            # The furthest-reaching earlier span, and the furthest one of another subject: a span conflicts when an
            # earlier span of another subject reaches past its start.
            first: tuple[int, SubjectKey | None] = (0, None)
            second = first
            for i in ids:
                if (first if first[1] != i.subject else second)[0] > i.start:
                    raise GraphRejection("identity_conflict")
                if i.subject == first[1]:
                    first = (max(first[0], i.end), i.subject)
                elif i.end > first[0]:
                    first, second = (i.end, i.subject), first
                elif i.end > second[0]:
                    second = (i.end, i.subject)

    def _check_acyclic(self) -> None:
        sorter: TopologicalSorter[Datum] = TopologicalSorter()
        for dep in self.dependencies:
            sorter.add(dep.dependent, dep.on)
        try:
            sorter.prepare()
        except CycleError:
            raise GraphRejection("dependency_cycle") from None

    def _check_records(self, targets: set[Datum]) -> None:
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


# ---------------------------------------------------------------- operations and workflows

RequestBound = Literal["none", "exact", "upper", "unknown", "opaque"]


@dataclass(frozen=True)
class Requests:
    """Declared external requests per activation: exact, known upper bound, unknown, or opaque.

    ``opaque`` declares requests the implementation can neither make visible nor control before dispatch.
    """

    bound: RequestBound = "none"
    count: int | None = 0

    def __post_init__(self) -> None:
        if self.count is not None and (type(self.count) is not int or self.count < 0):
            raise GraphRejection("invalid_request_count")

    @classmethod
    def none(cls) -> Requests:
        return cls("none", 0)

    @classmethod
    def exact(cls, n: int) -> Requests:
        return cls("exact", n) if n else cls.none()

    @classmethod
    def at_most(cls, n: int) -> Requests:
        return cls("upper", n) if n else cls.none()

    @classmethod
    def unknown(cls) -> Requests:
        return cls("unknown", None)

    @classmethod
    def opaque(cls, n: int | None = None) -> Requests:
        return cls("opaque", n)


@dataclass(frozen=True)
class Assessment:
    """Evidence returned by a verifier: ``satisfied`` True/False, or None when it could not assess.

    Build it with the ``assess`` a verifier call receives. ``target`` attributes the finding; evidence attributed to
    another target destroys attribution and makes the whole invocation inconsistent. A verdict counts only if it was
    made by the ``assess`` the call received; one built directly never counts.
    """

    satisfied: bool | None
    target: Datum | None = None
    reason: str = ""
    _assessor: Assessor | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, init=False)
class Assessor:
    """The ``assess`` input of one verifier call: ``assess(satisfied, reason="")`` returns that call's Assessment.

    It holds a reference to its target and a receipt for the run and verifier, never the target's text, so it can be
    pickled to a worker process. A verdict it makes counts only in the call it was issued for. Outside a run,
    ``Assessor(target)`` builds one for testing a verifier function; its verdicts have no ``target`` until a run
    attributes them, and never count in a run. ``satisfied`` must be exactly ``True``, ``False`` or ``None``; any
    other value, ``numpy.bool_`` and ``1`` included, raises ``TypeError``.
    """

    _target: tuple[str, str] = field(repr=False)
    _receipt: tuple[str, int, int] | None = field(repr=False)

    def __init__(self, target: Datum) -> None:
        object.__setattr__(self, "_target", (target._scope, target._id))
        object.__setattr__(self, "_receipt", None)

    def __call__(self, satisfied: bool | None, reason: str = "") -> Assessment:
        # Reconciliation passes only ``satisfied is True``, so a truthy non-bool (np.bool_, 1, "yes") would fail
        # silently; raising makes the verifier call fail with this message instead.
        if not (satisfied is None or type(satisfied) is bool):
            kind = type(satisfied)
            name = kind.__qualname__ if kind.__module__ == "builtins" else f"{kind.__module__}.{kind.__qualname__}"
            raise TypeError(f"assess: satisfied must be True, False or None; got {name} {satisfied!r}")
        return Assessment(satisfied, None, reason, self)

    def _issued(self, run: str, node: int, iteration: int = 0) -> Assessor:
        issued = copy.copy(self)
        object.__setattr__(issued, "_receipt", (run, node, iteration))
        return issued


def _reject_bare_string(field_name: str, value: object, what: str) -> None:
    # tuple("text") would silently split a single name into characters.
    if isinstance(value, str):
        raise GraphRejection(
            "names_not_tuple",
            f"{field_name} must be a tuple of {what}, such as {field_name}=({value!r},); got the string {value!r}",
        )


@dataclass(frozen=True)
class Operation:
    """A caller-supplied local operation with typed inputs and outputs and declared requests.

    Inputs bind by name to the latest earlier output, else to the per-target seeds ``text`` (current candidate),
    ``source`` (original text), ``mentions``, ``context``, ``target``, ``session`` (a read-only Session view),
    ``identities`` (the target's declarations, by start and end), ``record`` (the target's Record) and ``assess`` (a
    verifier's :class:`Assessor`). An operation whose output kind is ``assessment`` is a verifier; ``checks`` names
    the workflow requirements its assessment answers and ``subject`` names the inputs the assessment is about
    (required with ``checks``; there is no default). A verifier's outputs are exactly
    ``{"assessment": "assessment"}`` and its inputs include ``{"assess": "assessor"}``; any other layout with an
    ``assessment`` kind or output name, or an ``assess`` input on any other operation, is rejected with
    ``GraphRejection("verifier_io")``.
    """

    name: str
    fn: Callable[..., Any] = field(repr=False, compare=False)
    inputs: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({"text": TEXT}))
    outputs: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({"text": TEXT}))
    requests: Requests = Requests()
    scope: Literal["target", "phase_scoped"] = "target"
    checks: tuple[str, ...] = ()
    subject: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _reject_bare_string("checks", self.checks, "check names")
        _reject_bare_string("subject", self.subject, "input names")
        object.__setattr__(self, "subject", tuple(self.subject))
        object.__setattr__(self, "checks", tuple(self.checks))
        if self.scope == "invocation":  # older spelling of "phase_scoped"
            object.__setattr__(self, "scope", "phase_scoped")
        # The caller keeps its own mappings; the admitted inputs and outputs cannot change after preparation.
        object.__setattr__(self, "inputs", MappingProxyType(dict(self.inputs)))
        object.__setattr__(self, "outputs", MappingProxyType(dict(self.outputs)))
        # Reconciliation reads the output named "assessment" as an Assessment, so a verifier declares only that output.
        standard = {"assessment": ASSESSMENT}
        if (ASSESSMENT in self.outputs.values() or "assessment" in self.outputs) and self.outputs != standard:
            raise GraphRejection("verifier_io", f"{self.name}: outputs must be {standard}; got {dict(self.outputs)}")
        # These seeds carry caller declarations, Session state and the verifier's ``assess``; an output of the same
        # name would replace them.
        if reserved := [p for p in _RESERVED_SEED_OUTPUTS if p in self.outputs]:
            raise GraphRejection("seed_output_reserved", f"{self.name}: {', '.join(reserved)}")
        # A verdict counts only if the verifier's own ``assess`` made it, so every verifier reads that seed, and
        # nothing else does.
        if self.is_verifier and self.inputs.get("assess") != ASSESSOR:
            raise GraphRejection("verifier_io", f"{self.name}: inputs must include 'assess': {ASSESSOR!r}")
        if not self.is_verifier and "assess" in self.inputs:
            raise GraphRejection("verifier_io", f"{self.name}: only a verifier reads 'assess'")

    @classmethod
    def verifier(
        cls,
        name: str,
        fn: Callable[..., Any],
        inputs: Mapping[str, str] | None = None,
        requests: Requests = Requests(),
        checks: tuple[str, ...] = (),
        subject: tuple[str, ...] = (),
    ) -> Operation:
        inputs = MappingProxyType(dict(inputs or {"text": TEXT, "assess": ASSESSOR}))
        _reject_bare_string("checks", checks, "check names")
        return cls(name, fn, inputs, {"assessment": ASSESSMENT}, requests, checks=tuple(checks), subject=subject)

    @classmethod
    def phase_scoped(
        cls,
        name: str,
        fn: Callable[..., Any],
        inputs: Mapping[str, str] | None = None,
        outputs: Mapping[str, str] | None = None,
        requests: Requests = Requests(),
    ) -> Operation:
        """An operation called once over every ready target; each input is a tuple of per-target values.

        ``fn`` returns one entry per target in that order: an output value, ``None`` (no output) or an
        ``Exception`` instance (that target failed). Its declared requests count once per invocation.
        """
        return cls(
            name,
            fn,
            MappingProxyType(dict(inputs or {"text": TEXT})),
            MappingProxyType(dict(outputs or {"text": TEXT})),
            requests,
            "phase_scoped",
        )

    per_invocation = phase_scoped  # older name

    @property
    def is_verifier(self) -> bool:
        return ASSESSMENT in self.outputs.values()


@dataclass(frozen=True)
class Workflow:
    """Sequence composition; a nested ``Workflow`` is a declared, inspectable subgraph.

    ``release`` selects the result contract: ``protected`` output, or ``annotation`` output that retains source
    text and is never Protected. ``requires`` names the checks a target must pass to qualify; with none, no
    target is assessed.
    """

    name: str
    steps: tuple[Operation | Workflow | Branch | Repair, ...]
    release: Literal["protected", "annotation"] = "protected"
    requires: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _reject_bare_string("requires", self.requires, "check names")
        object.__setattr__(self, "steps", tuple(self.steps))
        object.__setattr__(self, "requires", tuple(self.requires))

    def flatten(self, prefix: str = "") -> tuple[tuple[str, Operation], ...]:
        out: list[tuple[str, Operation]] = []
        for step in self.steps:
            if isinstance(step, Workflow):
                out.extend(step.flatten(f"{prefix}{step.name}/"))
            elif isinstance(step, (Branch, Repair)):
                out.extend(step.flatten(prefix))
            else:
                out.append((f"{prefix}{step.name}", step))
        return tuple(out)


@dataclass(frozen=True)
class Branch:
    """A choice between arms, made per target by ``select``.

    ``select`` is an operation with one output of kind ``arm`` (``{"arm": "arm"}``); it returns the key of the arm
    the target takes, and any other value fails the target as ``no_eligible_path``. The other arms do not run for
    that target; their operations are ``skipped``. Each arm reads what was bound before the branch. What an arm
    produces stays inside it, except the outputs named in ``outputs``: after the branch they read the selected arm's
    latest value, or the value from before the branch when that arm does not produce one (an empty arm keeps it).
    Operation names are ``<branch>/<select>`` and ``<branch>/<arm key>/<operation>``. ``arms`` is a mapping, or a
    tuple of ``(key, workflow)`` pairs; keys are non-empty, distinct and contain no ``/`` (``invalid_branch``).
    """

    name: str
    select: Operation
    arms: Mapping[str, Workflow] | tuple[tuple[str, Workflow], ...]
    outputs: tuple[str, ...] = ("text",)

    def __post_init__(self) -> None:
        _reject_bare_string("outputs", self.outputs, "output names")
        arms = tuple(self.arms.items()) if isinstance(self.arms, Mapping) else tuple(self.arms)
        if not arms or not all(isinstance(k, str) and k and "/" not in k and isinstance(w, Workflow) for k, w in arms):
            raise GraphRejection(
                "invalid_branch", f"{self.name}: arms must map non-empty keys without '/' to workflows"
            )
        if len({k for k, _ in arms}) != len(arms):
            raise GraphRejection("invalid_branch", f"{self.name}: duplicate arm key")
        if dict(self.select.outputs) != {"arm": ARM}:
            raise GraphRejection("invalid_branch", f"{self.name}: select outputs must be {{'arm': {ARM!r}}}")
        object.__setattr__(self, "arms", arms)
        object.__setattr__(self, "outputs", tuple(self.outputs))

    def flatten(self, prefix: str = "") -> tuple[tuple[str, Operation], ...]:
        out: list[tuple[str, Operation]] = [(f"{prefix}{self.name}/{self.select.name}", self.select)]
        for key, arm in cast(tuple[tuple[str, Workflow], ...], self.arms):
            out.extend(arm.flatten(f"{prefix}{self.name}/{key}/"))
        return tuple(out)


@dataclass(frozen=True)
class Repair:
    """A bounded evaluate, decide and repair loop, run per target.

    ``evaluate`` (an operation, or a workflow) reads the current candidate and produces the output ``findings``.
    ``decide`` is an operation with outputs ``{"arm": "arm"}`` that returns ``"pass"`` or ``"repair"``; any other
    value fails the target as ``no_eligible_path``. On ``"repair"``, ``body`` runs on the prior candidate
    (``text``), the ``findings`` about it and ``remaining`` (the repairs left after this one, kind ``count``), and
    its new candidate is evaluated again. ``evaluate`` runs at most ``max_iterations + 1`` times (once at a limit of
    0), ``body`` and ``decide`` at most ``max_iterations`` times: after the last evaluation no decision is asked.

    After the loop, ``text`` and ``findings`` are the last evaluated candidate's; what else an iteration produces
    stays inside it. A verifier counts only for the candidate it read, so the last candidate qualifies on its own
    iteration's evidence only. Reaching the bound is not a reason to withhold anything.

    The loop is expanded once per iteration before anything runs, so admission counts the worst case: operation
    names are ``<repair>/<iteration>/<operation>``, with ``<repair>/<i>/bound`` the node that supplies ``remaining``.
    """

    name: str
    body: Workflow
    evaluate: Operation | Workflow
    decide: Operation
    max_iterations: int
    findings: str = "findings"

    def __post_init__(self) -> None:
        if type(self.max_iterations) is not int or self.max_iterations < 0:
            raise GraphRejection("invalid_repair", f"{self.name}: max_iterations must be an int >= 0")
        if not isinstance(self.body, Workflow) or not isinstance(self.evaluate, (Operation, Workflow)):
            raise GraphRejection(
                "invalid_repair", f"{self.name}: body must be a Workflow, evaluate an Operation or Workflow"
            )
        if dict(self.decide.outputs) != {"arm": ARM}:
            raise GraphRejection("invalid_repair", f"{self.name}: decide outputs must be {{'arm': {ARM!r}}}")
        if not isinstance(self.findings, str) or not self.findings:
            raise GraphRejection("invalid_repair", f"{self.name}: findings must name an output")
        # Without a new candidate every round would evaluate the same one, and earlier verdicts would count for it.
        if not any("text" in op.outputs for _, op in self.body.flatten()):
            raise GraphRejection("invalid_repair", f"{self.name}: body must output 'text'")

    def bound(self, iteration: int) -> Operation:
        """The node of ``iteration`` that supplies ``remaining``."""
        left = self.max_iterations - iteration
        return Operation("bound", lambda: left, inputs={}, outputs={"remaining": COUNT})

    def flatten(self, prefix: str = "") -> tuple[tuple[str, Operation], ...]:
        out: list[tuple[str, Operation]] = []
        for i in range(self.max_iterations + 1):
            at = f"{prefix}{self.name}/{i}/"
            if i:
                out.append((f"{at}bound", self.bound(i)))
                out.extend(self.body.flatten(at))
            if isinstance(self.evaluate, Workflow):
                out.extend(self.evaluate.flatten(at))
            else:
                out.append((f"{at}{self.evaluate.name}", self.evaluate))
            if i < self.max_iterations:
                out.append((f"{at}{self.decide.name}", self.decide))
        return tuple(out)


@dataclass(frozen=True)
class Limits:
    """One limits record. Count limits have defaults (provisional values); byte ceilings default to none and are
    enforced only when supplied."""

    max_operations: int = 32
    max_targets: int = 1_000
    max_mentions: int = 10_000
    max_context_items: int = 256
    max_text_bytes: int | None = None
    max_context_bytes: int | None = None
