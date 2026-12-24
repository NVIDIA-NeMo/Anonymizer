# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable field declarations and plans. No detection or assignment occurs during authoring."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Generic, Literal, TypeVar

import pandas as pd

from anonymizer.config.anonymizer_config import AnonymizerConfig, AnonymizerInput, Detect, Rewrite, TextRecordsInput
from anonymizer.config.replace_strategies import ReplaceMethod
from anonymizer.engine.detection.origins import Origin
from anonymizer.engine.detection.result import DetectedSpan
from anonymizer.engine.graph_core.authoring import Datum, GraphScope, Identity, Mention, ProtectionGraph, RecordRef
from anonymizer.engine.graph_core.session import SubjectKey
from anonymizer.engine.ndd.failed_record import FailedRecord
from anonymizer.engine.spans import Span
from anonymizer.interface.errors import InvalidConfigError, InvalidInputError
from anonymizer.interface.trace_records import Key as TraceKey
from anonymizer.interface.trace_records import TraceInput

Key = str | int
Directory = Mapping[Key, Mapping[str, str]]


@dataclass(frozen=True, repr=False)
class FieldSource:
    row_id: Key
    name: str


_Location = FieldSource | TraceKey
_Status = Literal["answered", "answered_empty", "incomplete", "omitted", "failed", "blank"]


@dataclass(frozen=True, slots=True, repr=False)
class ObservedField:
    """One selected source, including any detection failure. These values can contain sensitive text."""

    source: _Location
    status: _Status
    mentions: tuple[Mention, ...] = ()
    reason: str = ""
    failure: FailedRecord | None = None
    unlocated_count: int = 0
    reported: tuple[tuple[str, tuple[str, ...]], ...] = ()
    # Bound fields and explicitly declared leaves keep detector spans before the fold.
    declared: tuple[DetectedSpan, ...] = ()
    detected: tuple[DetectedSpan, ...] = ()
    _origins: Mapping[Mention, tuple[Origin, ...]] = field(default_factory=lambda: MappingProxyType({}), hash=False)

    @property
    def coverage(self) -> Literal["complete", "missing", "incomplete", "blank"]:
        """Coverage of the detector's answer, independent of any subsequent release checks."""
        if self.status in ("omitted", "failed"):
            return "missing"
        if self.status in ("incomplete", "blank"):
            return self.status
        return "complete"

    def origins(self, mention: Mention) -> tuple[Origin, ...]:
        """Return only reads supporting this occurrence. Custom spans have no read metadata."""
        return self._origins[mention]


@dataclass(frozen=True, repr=False)
class DetectorInput:
    source: FieldSource
    text: str


@dataclass(frozen=True, repr=False)
class ProposalEntry:
    alias: str
    value: str
    labels: tuple[str, ...]
    # Only offsets for this entry in the requested field, never text or identities of siblings.
    spans: tuple[Span, ...] = ()


@dataclass(frozen=True, repr=False)
class Proposal:
    """Only fresh requests. Echo each alias with its proposed value."""

    source: FieldSource
    entries: tuple[ProposalEntry, ...]
    attempt: int


@dataclass(frozen=True, repr=False)
class AssessmentInput:
    source: FieldSource
    mentions: tuple[Mention, ...]
    coverage: str
    text: str = ""
    _observation: ObservedField | None = field(default=None, kw_only=True)

    @property
    def observation(self) -> ObservedField:
        """The field evidence supplied by the assessment, including answered-empty fields."""
        if self._observation is None:
            raise AttributeError("Only SDK assessment inputs have a detector observation.")
        return self._observation


Detector = Callable[[DetectorInput], Sequence[DetectedSpan]]
Proposer = Callable[[Proposal], Mapping[str, str]]
Check = Callable[[AssessmentInput], object]


def _key(value: object) -> Key:
    if type(value) is str and value.strip():
        return value
    if type(value) is int:
        return value
    raise InvalidInputError("Expected nonempty string or integer keys.")


@dataclass(frozen=True, repr=False)
class BoundInput:
    """One immutable text datum per selected field, with separately authorized metadata."""

    graph: ProtectionGraph
    sources: Mapping[Datum, FieldSource]
    _targets: Mapping[FieldSource, Datum]
    _about: Mapping[Key, SubjectKey]
    _directory: Mapping[tuple[str, str], frozenset[SubjectKey]] | None = None
    _accepted: tuple[Identity, ...] = ()
    _require_bound: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if type(self._require_bound) is not bool:
            raise InvalidConfigError("require_bound must be a boolean.")
        # A caller may also supply mappings through dataclasses.replace. Snapshot
        # their backing dictionaries before any callback can mutate them.
        for name in ("sources", "_targets", "_about", "_directory"):
            values = getattr(self, name)
            if name == "_directory" and values is None:
                continue
            if not isinstance(values, Mapping):
                raise InvalidConfigError("Expected bound field mappings.")
            object.__setattr__(self, name, MappingProxyType(dict(values)))

    def datum(self, row_id: Key, name: str) -> Datum:
        return self._targets[FieldSource(_key(row_id), name)]

    def record(self, row_id: Key, name: str) -> RecordRef:
        return self.graph.record_of(self.datum(row_id, name)).ref

    def detect(self, config: Detect, *, detector: Detector | None = None) -> DetectionPlan[BoundInput]:
        return DetectionPlan(self, config._snapshot(), detector)

    def resolve(
        self,
        *,
        declarations: Sequence[Identity] = (),
        accepted: Sequence[Identity] = (),
        directory: Directory | None = None,
        require_bound: bool = False,
        infer_cross_record_identity: bool = False,
    ) -> BoundInput:
        """Declare identities or use exact authorized directory matches. Ambiguity withholds the Record.

        With require_bound, every Substitute mention must have a subject. A gap withholds
        the Record before proposals. Later resolve calls retain this requirement.

        Directory and about keys share the SubjectKey text domain. An integer key is its decimal
        spelling, so 42, "42" and SubjectKey("42") identify the same subject across calls. Row IDs
        keep their original type. Two entries with the same canonical subject key are invalid.
        """
        if infer_cross_record_identity is not False:
            raise InvalidConfigError("Automatic cross-record identity inference is unavailable.")
        if type(require_bound) is not bool:
            raise InvalidConfigError("require_bound must be a boolean.")
        require_bound = require_bound or self._require_bound
        identities = (*self.graph.identities, *declarations, *accepted)
        if require_bound and self._directory is not None and directory is None and not identities:
            return replace(self, _require_bound=True)
        if self._directory is not None or (directory is not None and (identities or not self._about)):
            raise InvalidConfigError("A directory requires about metadata and cannot be mixed with declarations.")
        if directory is None:
            graph = replace(self.graph, identities=identities)
            return replace(self, graph=graph, _accepted=(*self._accepted, *accepted), _require_bound=require_bound)
        if not isinstance(directory, Mapping):
            raise InvalidInputError("Expected labeled directory entries by subject key.")
        index: dict[tuple[str, str], set[SubjectKey]] = {}
        subjects: set[str] = set()
        for who, attributes in directory.items():
            subject = SubjectKey(str(_key(who)))
            if subject.value in subjects or not isinstance(attributes, Mapping):
                raise InvalidInputError("Expected distinct subjects and a mapping of labeled values.")
            subjects.add(subject.value)
            for label, value in attributes.items():
                if not isinstance(label, str) or not label.strip() or not isinstance(value, str) or not value.strip():
                    raise InvalidInputError("Directory labels and values must be nonempty strings.")
                index.setdefault((label, value), set()).add(subject)
        return replace(self, _directory={k: frozenset(v) for k, v in index.items()}, _require_bound=require_bound)

    def _preview(self, limit: int) -> BoundInput:
        if type(limit) is not int or limit < 1:
            raise InvalidInputError("Preview requires a positive Record count.")
        records = self.graph.records[:limit]
        targets = tuple(d for r in records for d in r.members)
        selected = set(targets)
        graph = replace(
            self.graph,
            records=records,
            targets=targets,
            identities=tuple(i for i in self.graph.identities if i.target in selected),
        )
        sources = {d: self.sources[d] for d in targets}
        return replace(
            self,
            graph=graph,
            sources=sources,
            _targets={s: d for d, s in sources.items()},
            _about={s.row_id: self._about[s.row_id] for s in sources.values() if self._about},
            _accepted=tuple(i for i in self._accepted if i.target in selected),
        )


def _coordinate(source: FieldSource) -> tuple[Key, str]:
    if (
        not isinstance(source, FieldSource)
        or type(source.row_id) not in (int, str)
        or not isinstance(source.name, str)
        or not source.name.strip()
    ):
        raise InvalidConfigError("Invalid bound field.")
    return _key(source.row_id), source.name


def validate_bound(data: BoundInput, *, snapshot: bool = False) -> object:
    """Check both indexes against canonical targets, including on fresh calls without replay."""
    graph = data.graph
    problem = "Inconsistent bound field indexes."
    if not isinstance(graph, ProtectionGraph) or not graph.targets:
        raise InvalidConfigError(problem)
    targets = {d: d.text for d in graph.targets}
    if len(data.sources) != len(targets) or len(data._targets) != len(targets):
        raise InvalidConfigError(problem)
    # Datum equality omits text, and Python treats True and 1.0 as equal to 1.
    for source, target in data._targets.items():
        if not isinstance(target, Datum) or targets.get(target) != target.text:
            raise InvalidConfigError(problem)
        # Shared descriptors are checked in the forward traversal. An independently
        # supplied key must be checked even when Python considers it equal.
        if source is not data.sources.get(target):
            _coordinate(source)
    owners: dict[Key, RecordRef] = {}
    fields = {}
    for target, source in data.sources.items():
        key, name = _coordinate(source)
        if not isinstance(target, Datum) or targets.get(target) != target.text or data._targets.get(source) != target:
            raise InvalidConfigError(problem)
        record = graph.record_of(target).ref
        if snapshot:
            fields[target] = (target.text, (key, name), record)
        if owners.setdefault(key, record) != record:
            raise InvalidConfigError(problem)
    if data._about and (
        set(data._about) != owners.keys()
        or any(type(k) not in (int, str) or not isinstance(v, SubjectKey) for k, v in data._about.items())
    ):
        raise InvalidConfigError(problem)
    if not snapshot:
        return None
    # Mapping order has no authority. Bind graph traversal order, explicit text,
    # typed coordinates and membership even for datums and records that compare equal.
    return (
        graph.targets,
        fields,
        tuple((r.ref, r.members) for r in graph.records),
        frozenset((type(k), k, subject.value) for k, subject in data._about.items()),
    )


def bind(
    rows: pd.DataFrame | Sequence[Mapping[str, object]],
    *,
    fields: Sequence[str],
    id_column: str = "id",
    group_by: str | None = None,
    order_by: str | None = None,
    about: str | None = None,
) -> BoundInput:
    """Snapshot only selected fields and explicitly named keys. Each row or ordered group is a Record."""
    if isinstance(fields, str) or not fields or (group_by is None) != (order_by is None):
        raise InvalidConfigError("Select one or more fields. For chunks supply both group_by and order_by.")
    fields = tuple(fields)
    columns = (id_column, *fields, *(name for name in (group_by, order_by, about) if name is not None))
    if any(not isinstance(c, str) or not c.strip() for c in columns) or len(set(columns)) != len(columns):
        raise InvalidConfigError("Field and key names must be distinct nonempty strings.")
    if isinstance(rows, pd.DataFrame):
        if any((rows.columns == c).sum() != 1 for c in columns):
            raise InvalidInputError("Each selected column must be present exactly once.")
        rows = rows.loc[:, list(columns)].to_dict("records")
    groups: dict[Key, dict[Key, list[tuple[FieldSource, str]]]] = {}
    identifiers: set[Key] = set()
    subjects: dict[Key, SubjectKey] = {}
    for row in rows:
        if not isinstance(row, Mapping) or any(name not in row for name in columns):
            raise InvalidInputError("Missing selected field or key.")
        key = _key(row[id_column])
        group = _key(row[group_by]) if group_by else key
        order = _key(row[order_by]) if order_by else 0
        members = groups.setdefault(group, {})
        if key in identifiers or order in members:
            raise InvalidInputError("Duplicate row ID or tied order within a Record.")
        identifiers.add(key)
        if about:
            subjects[key] = SubjectKey(str(_key(row[about])))
        members[order] = []
        for name in fields:
            text = row[name]
            if not isinstance(text, str):
                raise InvalidInputError("Selected fields must contain strings.")
            members[order].append((FieldSource(key, name), text))
    if not groups:
        raise InvalidInputError("At least one Record is required.")
    scope = GraphScope()
    sources: dict[Datum, FieldSource] = {}
    records = []
    for members in groups.values():
        if len({type(order) for order in members}) != 1:
            raise InvalidInputError("Order keys must have a common type within each Record.")
        block = {scope.datum(text): source for order in sorted(members) for source, text in members[order]}
        records.append(scope.record(tuple(block)))
        sources.update(block)
    graph = ProtectionGraph(scope, tuple(sources), records=tuple(records))
    return BoundInput(
        graph,
        sources,
        {s: d for d, s in sources.items()},
        subjects,
    )


PlanSource = BoundInput | TraceInput | AnonymizerInput | TextRecordsInput
_Source = TypeVar("_Source", bound=PlanSource, covariant=True)
_D = TypeVar("_D", BoundInput, TraceInput)


@dataclass(frozen=True, repr=False)
class Plan(Generic[_Source]):
    """A frozen declaration. Each submission binds the supplied inputs to fresh execution state."""

    data: _Source
    detect: Detect
    detector: Detector | None
    config: AnonymizerConfig | None = None
    proposer: Proposer | None = None
    check: Check | None = None


@dataclass(frozen=True, repr=False)
class DetectionPlan(Generic[_D]):
    data: _D
    config: Detect
    detector: Detector | None = None

    def resolve(
        self: DetectionPlan[BoundInput],
        *,
        declarations: Sequence[Identity] = (),
        accepted: Sequence[Identity] = (),
        directory: Directory | None = None,
        require_bound: bool = False,
        infer_cross_record_identity: bool = False,
    ) -> DetectionPlan[BoundInput]:
        data = self.data.resolve(
            declarations=declarations,
            accepted=accepted,
            directory=directory,
            require_bound=require_bound,
            infer_cross_record_identity=infer_cross_record_identity,
        )
        return DetectionPlan(data, self.config, self.detector)

    def replace(self, strategy: ReplaceMethod, *, proposer: Proposer | None = None) -> Plan[_D]:
        config = AnonymizerConfig(detect=self.config, replace=strategy)
        return Plan(self.data, self.config, self.detector, config, proposer)

    def rewrite(self: DetectionPlan[BoundInput], strategy: Rewrite) -> Plan[BoundInput]:
        return Plan(self.data, self.config, self.detector, AnonymizerConfig(detect=self.config, rewrite=strategy))

    def assess(self: DetectionPlan[BoundInput], check: Check) -> Plan[BoundInput]:
        return Plan(self.data, self.config, self.detector, check=check)
