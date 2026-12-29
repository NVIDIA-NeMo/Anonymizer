# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Session: caller-held state that lets assignments outlive one :func:`protect` call.

A Session stores assignments under a slot of three strings, ``(subject, label, normalized source value)``, and keeps
stock Substitute metadata separate from the generic slot identity. Operations read it through a :class:`SessionView` seed and change it only by emitting
:class:`Decision` values on an output of kind ``decisions``; ``protect`` accepts them once per invocation.
"""

from __future__ import annotations

import contextlib
import json
import threading
from collections import Counter
from collections.abc import Generator, Iterable, Mapping
from dataclasses import dataclass, field, fields, replace
from types import MappingProxyType
from typing import Any, cast

from anonymizer.engine.graph_core.public_kernel import GraphRejection, register_kind
from anonymizer.folds import label_key
from anonymizer.folds import value_key as normalize  # the ``casefold-dotless-i-whitespace-v2`` normalization

NORMALIZATIONS = frozenset({"casefold-dotless-i-whitespace-v2"})
_FORMAT, _VERSION = "anonymizer.session", 2
# One grouping for unbound values. Bound slots use the exact normalized label (no label families).
_KEY_POLICY, _TABLE_VERSION = "unbound-value-bound-label", "identity-labels-v1"


def _record_state(record: Any) -> dict[str, object]:
    # Slotted frozen dataclasses otherwise pickle a list. Keep the earlier field
    # names so that a dictionary from an older instance cannot be read as values.
    # Include inherited fields and attributes of caller-defined subclasses.
    state = object.__getstate__(record)
    if not isinstance(state, tuple):
        raise GraphRejection("snapshot_incompatible", "layout")
    attributes, slots = state
    return {**(attributes or {}), **slots}


def _load_record(record: Any, state: dict[str, object]) -> None:
    if any(hasattr(record, f.name) or f.name not in state for f in fields(record)):
        raise GraphRejection("snapshot_incompatible", "layout")
    for name, value in state.items():
        object.__setattr__(record, name, value)


@dataclass(frozen=True, slots=True, weakref_slot=True)
class SubjectKey:
    """A subject declared by the caller and scoped to a Session; the SDK never derives one from text."""

    value: str = field(repr=False)

    __getstate__ = _record_state
    __setstate__ = _load_record

    def __post_init__(self) -> None:
        if isinstance(self.value, str) and type(self.value) is not str:
            object.__setattr__(self, "value", str.__str__(self.value))
        if not isinstance(self.value, str) or not self.value:
            raise GraphRejection("invalid_subject_key")
        if self.value in _RESERVED_SUBJECTS:
            raise GraphRejection("reserved_subject_key")

    @classmethod
    def _reserved(cls, value: str) -> SubjectKey:
        key = object.__new__(cls)
        object.__setattr__(key, "value", value)
        return key


def _subject(value: str) -> SubjectKey:
    """The subject a snapshot names: a reserved one, or one a caller may construct."""
    return _RESERVED_SUBJECTS.get(value) or SubjectKey(value)


Slot = tuple[SubjectKey, str, str]  # (subject, label, normalized source value)
# Subjects only the SDK constructs; ``SubjectKey(...)`` rejects their values. A by-value slot holds an assignment
# for a folded value. A fallback slot is bookkeeping, not an assignment: it is keyed by a substitute used once in
# place of an assignment, so no lookup for a value returns it, and it only marks that substitute as taken.
BY_VALUE = SubjectKey._reserved("by-value")
FALLBACK = SubjectKey._reserved("substitute-fallback")
_RESERVED_SUBJECTS = {key.value: key for key in (BY_VALUE, FALLBACK)}


def _check_value(value: object) -> str:
    if not isinstance(value, str):
        raise GraphRejection("invalid_value")
    return str.__str__(value)


def _check_slot(slot: object) -> Slot:
    if isinstance(slot, tuple) and type(slot) is not tuple:
        slot = tuple.__getitem__(slot, slice(None))
    if not (
        isinstance(slot, tuple)
        and len(slot) == 3
        and isinstance(slot[0], SubjectKey)
        and isinstance(slot[1], str)
        and isinstance(slot[2], str)
    ):
        raise GraphRejection("invalid_slot")
    # A snapshot stores plain strings. Use their exact identity even if an
    # extension supplies a subclass with different equality or hashing.
    slot = cast(Slot, slot)
    subject, label, value = slot
    if type(subject) is SubjectKey and type(label) is str and type(value) is str:
        return slot
    key = subject if type(subject) is SubjectKey else SubjectKey(subject.value)
    return key, str.__str__(label), str.__str__(value)


@dataclass(frozen=True, slots=True, weakref_slot=True)
class SessionMode:
    """What a Session retains: ``stable_replacements`` keeps assignments across calls; ``identity_matching`` is not
    supported yet. ``normalization`` names the fold's policy and is part of snapshot compatibility."""

    stable_replacements: bool = False
    identity_matching: bool = False
    normalization: str = "casefold-dotless-i-whitespace-v2"

    __getstate__ = _record_state
    __setstate__ = _load_record


def _mode_valid(stable: object, matching: object) -> bool:
    return type(stable) is bool and type(matching) is bool and (stable or not matching)


@dataclass(frozen=True)
class Decision:
    """An operation's assignment for one slot; ``supersedes`` replaces a retained assignment as a recorded revision.
    Its repr shows the label only."""

    slot: Slot
    value: str = field(repr=False)
    supersedes: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "slot", _check_slot(self.slot))
        if not isinstance(self.value, str) or type(self.supersedes) is not bool:
            raise GraphRejection("invalid_decision")
        if type(self.value) is not str:
            object.__setattr__(self, "value", str.__str__(self.value))

    def __repr__(self) -> str:
        return f"Decision(label={self.slot[1]!r}, supersedes={self.supersedes})"


def _canonical(values: tuple[str, ...], *, labels: bool) -> tuple[str, ...]:
    fold = label_key if labels else normalize
    if not isinstance(values, tuple) or not all(isinstance(v, str) and fold(v) for v in values):
        raise GraphRejection("invalid_decision")
    return tuple(sorted({fold(v) for v in values}))


@dataclass(frozen=True, kw_only=True, repr=False)
class SubstituteDecision(Decision):
    """The stored answer and the labels and composed originals supported by this returned use.

    The answer may have been shaped for a different target. The planner supplies its shaping label separately
    from the labels of this target. A held use can enrich metadata but cannot make an assignment.
    """

    shaping_label: str
    labels: tuple[str, ...]
    observe_only: bool = False
    composed_originals: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        subject, label, source = self.slot
        if (
            self.supersedes
            or type(self.observe_only) is not bool
            or subject == FALLBACK
            or not isinstance(self.shaping_label, str)
            or not label_key(self.shaping_label)
            or not self.labels
            or not source
            or normalize(source) != source
            or not normalize(self.value)
        ):
            raise GraphRejection("invalid_decision")
        object.__setattr__(self, "shaping_label", label_key(self.shaping_label))
        object.__setattr__(self, "labels", _canonical(self.labels, labels=True))
        object.__setattr__(self, "composed_originals", _canonical(self.composed_originals, labels=False))
        if subject == BY_VALUE:
            if label:
                raise GraphRejection("invalid_decision")
        elif label != self.shaping_label or self.labels != (label,):
            raise GraphRejection("invalid_decision")


@dataclass(frozen=True, kw_only=True, repr=False)
class CompositionDecision(Decision):
    """A verified composition supported by a returned use of a generic held assignment."""

    composed_originals: tuple[str, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.supersedes or self.slot[0] == FALLBACK or not self.composed_originals:
            raise GraphRejection("invalid_decision")
        object.__setattr__(self, "composed_originals", _canonical(self.composed_originals, labels=False))


@dataclass(frozen=True, repr=False)
class HeldAssignment:
    """A single lookup supplies both the answer and its immutable shaping label."""

    value: str
    shaping_label: str
    labels: tuple[str, ...]
    kind: str


@dataclass(frozen=True)
class SessionChanges:
    """Content-free counts of one invocation's acceptance: new slots, equal re-emissions, revisions, and decisions
    that differ from a retained assignment without superseding it (kept, not applied); ``fallbacks`` of ``accepted``."""

    accepted: int = 0
    reused: int = 0
    revised: int = 0
    ignored: int = 0
    fallbacks: int = 0
    observed: int = 0  # previously retained slots that gained labels or supported compositions


@dataclass(frozen=True, repr=False, slots=True)
class _Entry:
    assignment: str
    revision: int
    by: str
    superseded: tuple[tuple[str, int, str], ...] = ()
    kind: str = "generic"
    shaping_label: str = ""
    labels: tuple[str, ...] = ()
    composed_originals: tuple[str, ...] = ()

    __getstate__ = _record_state
    __setstate__ = _load_record

    @classmethod
    def substitute(cls, decision: SubstituteDecision, revision: int, by: str) -> _Entry:
        kind = "by_value" if decision.slot[0] == BY_VALUE else "bound"
        return cls(
            decision.value, revision, by, (), kind, decision.shaping_label, decision.labels, decision.composed_originals
        )

    def observe(self, decision: SubstituteDecision | CompositionDecision, revision: int) -> _Entry:
        labels = self.labels
        if isinstance(decision, SubstituteDecision):
            if self.kind not in ("bound", "by_value") or decision.shaping_label != self.shaping_label:
                raise GraphRejection("invalid_decision")
            labels = tuple(sorted(set(self.labels).union(decision.labels)))
        elif self.kind != "generic":
            raise GraphRejection("invalid_decision")
        originals = tuple(sorted(set(self.composed_originals).union(decision.composed_originals)))
        if (labels, originals) == (self.labels, self.composed_originals):
            return self
        return replace(self, revision=revision, labels=labels, composed_originals=originals)


@dataclass(frozen=True, repr=False)
class _Assignments:
    """One validated revision. A published dictionary is never mutated."""

    revision: int
    slots: dict[Slot, _Entry]


@dataclass(repr=False)
class _Pending:
    assignments: _Assignments
    owner: int  # only the thread that opened the block may stage into it


class SessionView:
    """What an operation reads: the assignments at the revision captured when the invocation started. It answers
    lookups and membership questions only, offers no iteration or listing, and cannot be pickled."""

    __slots__ = ("_assigned", "_assignments", "_mode", "_originals", "_owners", "_revision")

    def __init__(self, mode: SessionMode, revision: int, assignments: Mapping[Slot, str | _Entry]) -> None:
        self._mode = mode
        self._revision = revision
        held: dict[Slot, HeldAssignment] = {}
        self._assigned: dict[str, set[Slot]] = {}
        self._owners: dict[str, set[tuple[SubjectKey, str]]] = {}
        originals: set[str] = set()
        for slot, entry in assignments.items():
            if isinstance(entry, str):
                slot, value = _check_slot(slot), _check_value(entry)
            else:
                value = entry.assignment
            folded = normalize(value)
            self._assigned.setdefault(folded, set()).add(slot)
            self._owners.setdefault(folded, set()).add((slot[0], normalize(slot[2])))
            if slot[0] == FALLBACK:
                continue
            originals.add(normalize(slot[2]))
            if isinstance(entry, str):
                if slot in held:
                    raise GraphRejection("invalid_slot")
                held[slot] = HeldAssignment(value, "", (), "generic")
            else:
                held[slot] = HeldAssignment(value, entry.shaping_label, entry.labels, entry.kind)
                originals.update(entry.composed_originals)
        self._assignments = MappingProxyType(held)
        self._originals = frozenset(originals)

    @property
    def mode(self) -> SessionMode:
        return self._mode

    def assignment(self, slot: Slot) -> HeldAssignment | None:
        return self._assignments.get(_check_slot(slot))

    def lookup(self, slot: Slot) -> str | None:
        entry = self.assignment(slot)
        return entry.value if entry else None

    def shaping_label(self, slot: Slot) -> str | None:
        entry = self.assignment(slot)
        return entry.shaping_label if entry else None

    def assigned_elsewhere(self, value: str, slot: Slot) -> bool:
        """Whether ``value``, normalized, is the assignment of a slot other than ``slot``."""
        slot = _check_slot(slot)
        value = _check_value(value)
        return any(other != slot for other in self._assigned.get(normalize(value), ()))

    def assigned_to_other_value(self, value: str, slot: Slot) -> bool:
        """Whether ``value``, normalized, is the assignment of a slot for another subject or normalized source value
        than ``slot``'s; the same source value under another label does not count. A fallback slot always counts: it
        records a substitute used in place of some value's assignment, not whose."""
        slot = _check_slot(slot)
        value = _check_value(value)
        owners = self._owners.get(normalize(value))
        if not owners:
            return False
        return slot[0] == FALLBACK or len(owners) > 1 or (slot[0], normalize(slot[2])) not in owners

    def is_original(self, value: str) -> bool:
        """Whether ``value``, normalized, is the source value of some slot; fallback slots hold none."""
        value = _check_value(value)
        return normalize(value) in self._originals

    def __repr__(self) -> str:
        return f"SessionView(mode={self._mode!r}, revision={self._revision})"

    def __reduce__(self) -> Any:
        raise TypeError("SessionView is process-local and not serializable")


@dataclass(frozen=True)
class SessionSnapshot:
    """An immutable copy of a Session. ``to_bytes`` holds original values and subject keys in plain text."""

    mode: SessionMode
    revision: int
    _slots: tuple[tuple[Slot, _Entry], ...] = field(default=(), repr=False)
    version: int = _VERSION
    key_policy: str = _KEY_POLICY
    table_version: str = _TABLE_VERSION

    def __repr__(self) -> str:
        return f"SessionSnapshot(mode={self.mode!r}, revision={self.revision}, slots={len(self._slots)})"

    def _check_layout(self) -> None:
        # An older Python instance can otherwise inherit today's defaults and silently upgrade on re-encoding.
        if not {"version", "key_policy", "table_version", "_slots", "mode", "revision"} <= vars(self).keys():
            raise GraphRejection("snapshot_incompatible", "version")

    def to_bytes(self) -> bytes:
        self._check_layout()
        for _, entry in self._slots:
            _check_entry_layout(entry)
        slots = [
            {
                "subject": slot[0].value,
                "label": slot[1],
                "value": slot[2],
                "assignment": e.assignment,
                "revision": e.revision,
                "by": e.by,
                "kind": e.kind,
                "shaping_label": e.shaping_label,
                "labels": e.labels,
                "composed_originals": e.composed_originals,
                "superseded": [{"assignment": a, "revision": r, "by": b} for a, r, b in e.superseded],
            }
            for slot, e in self._slots
        ]
        mode = {
            "stable_replacements": self.mode.stable_replacements,
            "identity_matching": self.mode.identity_matching,
            "normalization": self.mode.normalization,
        }
        doc = {
            "format": _FORMAT,
            "version": self.version,
            "mode": mode,
            "revision": self.revision,
            "slots": slots,
            "key_policy": self.key_policy,
            "table_version": self.table_version,
        }
        return json.dumps(doc, ensure_ascii=False, sort_keys=True).encode("utf-8")

    @classmethod
    def from_bytes(cls, data: bytes) -> SessionSnapshot:
        """Parse ``to_bytes`` output; anything else is ``GraphRejection("snapshot_incompatible")``."""
        if not isinstance(data, (bytes, bytearray)):
            raise GraphRejection("snapshot_incompatible", "not bytes")
        try:
            doc = json.loads(bytes(data).decode("utf-8"), object_pairs_hook=_unique_fields)
            if not isinstance(doc, dict) or doc.get("format") != _FORMAT:
                raise ValueError
            if type(doc.get("version")) is not int or doc["version"] != _VERSION:
                raise GraphRejection("snapshot_incompatible", "version")
            if set(doc) != {"format", "version", "mode", "revision", "slots", "key_policy", "table_version"}:
                raise ValueError
            mode = doc["mode"]
            if not isinstance(mode, dict) or set(mode) != {"stable_replacements", "identity_matching", "normalization"}:
                raise ValueError
            if not isinstance(doc["slots"], list):
                raise ValueError
            slots = tuple(_parse_slot(raw) for raw in doc["slots"])
            snapshot = cls(
                SessionMode(**mode), doc["revision"], slots, doc["version"], doc["key_policy"], doc["table_version"]
            )
        except GraphRejection:
            raise
        except (KeyError, TypeError, ValueError, RecursionError):
            raise GraphRejection("snapshot_incompatible", "format") from None
        snapshot._validate()
        return snapshot

    def _validate(self) -> None:
        """Validate both direct and byte restores before building any live slot dictionary."""
        self._check_layout()
        if type(self.version) is not int or self.version != _VERSION:
            raise GraphRejection("snapshot_incompatible", "version")
        if (
            type(self.key_policy) is not str
            or type(self.table_version) is not str
            or self.key_policy != _KEY_POLICY
            or self.table_version != _TABLE_VERSION
        ):
            raise GraphRejection("snapshot_incompatible", "policy")
        if (
            type(self.mode) is not SessionMode
            or any(not hasattr(self.mode, f.name) for f in fields(SessionMode))
            or not _mode_valid(self.mode.stable_replacements, self.mode.identity_matching)
        ):
            raise GraphRejection("snapshot_incompatible", "mode")
        if type(self.mode.normalization) is not str or self.mode.normalization not in NORMALIZATIONS:
            raise GraphRejection("snapshot_incompatible", "normalization")
        if type(self.revision) is not int or self.revision < 0 or type(self._slots) is not tuple:
            raise GraphRejection("snapshot_incompatible", "revision")
        if not self.mode.stable_replacements and (self._slots or self.revision):
            raise GraphRejection("snapshot_incompatible", "mode")
        try:
            latest = 0
            seen: set[Slot] = set()
            for pair in self._slots:
                if type(pair) is not tuple:
                    raise ValueError
                slot, entry = pair
                _validate_entry(slot, entry, self.revision)
                if slot in seen:
                    raise ValueError
                seen.add(slot)
                latest = max(latest, entry.revision)
            # Every publishing invocation leaves at least one current slot at
            # its high-water mark, including metadata-only changes.
            if latest != self.revision:
                raise ValueError
            _check_reservations(self._slots)
        except (ValueError, TypeError, AttributeError):
            raise GraphRejection("snapshot_incompatible", "slot") from None


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError
    return fields


def _parse_slot(raw: dict[str, Any]) -> tuple[Slot, _Entry]:
    if not isinstance(raw, dict) or set(raw) != {
        "subject",
        "label",
        "value",
        "assignment",
        "revision",
        "by",
        "superseded",
        "kind",
        "shaping_label",
        "labels",
        "composed_originals",
    }:
        raise ValueError
    if not all(isinstance(raw[key], list) for key in ("superseded", "labels", "composed_originals")):
        raise ValueError
    if any(not isinstance(p, dict) or set(p) != {"assignment", "revision", "by"} for p in raw["superseded"]):
        raise ValueError
    history = tuple((p["assignment"], p["revision"], p["by"]) for p in raw["superseded"])
    try:
        slot = (_subject(raw["subject"]), raw["label"], raw["value"])
    except GraphRejection:
        raise ValueError from None
    return slot, _Entry(
        raw["assignment"],
        raw["revision"],
        raw["by"],
        history,
        raw["kind"],
        raw["shaping_label"],
        tuple(raw["labels"]),
        tuple(raw["composed_originals"]),
    )


def _check_entry_layout(entry: _Entry) -> None:
    if type(entry) is not _Entry or any(not hasattr(entry, name) for name in _Entry.__slots__):
        raise GraphRejection("snapshot_incompatible", "slot")


def _validate_entry(slot: Slot, entry: _Entry, revision: int) -> None:
    _check_entry_layout(entry)
    if (
        type(entry.superseded) is not tuple
        or type(entry.labels) is not tuple
        or type(entry.composed_originals) is not tuple
        or type(entry.kind) is not str
    ):
        raise ValueError
    if _check_slot(slot) is not slot or not slot[0].value:
        raise ValueError
    # json.loads accepts unpaired surrogates. Reject them before they can make a restored snapshot unwritable.
    for text in (slot[0].value, slot[1], slot[2], entry.shaping_label, *entry.labels, *entry.composed_originals):
        if type(text) is not str:
            raise ValueError
        text.encode("utf-8")
    previous = 0
    previous_value = None
    for item in (*entry.superseded, (entry.assignment, entry.revision, entry.by)):
        if type(item) is not tuple:
            raise ValueError
        value, at, by = item
        if (
            type(value) is not str
            or value == previous_value
            or type(by) is not str
            or type(at) is not int
            or not previous < at <= revision
        ):
            raise ValueError
        value.encode("utf-8")
        by.encode("utf-8")
        previous, previous_value = at, value
    if entry.kind in ("generic", "fallback"):
        if entry.labels != () or entry.shaping_label != "":
            raise ValueError
        if entry.composed_originals != _canonical(entry.composed_originals, labels=False):
            raise ValueError
        if (entry.kind == "fallback") != (slot[0] == FALLBACK):
            raise ValueError
        if entry.kind == "fallback" and (
            entry.composed_originals or not slot[2] or slot[2] != normalize(entry.assignment)
        ):
            raise ValueError
        return
    # Require canonical stock metadata as written. Never infer missing labels from a slot or merge old keys.
    decision = SubstituteDecision(
        slot,
        entry.assignment,
        shaping_label=entry.shaping_label,
        labels=entry.labels,
        composed_originals=entry.composed_originals,
    )
    current = replace(entry, superseded=()) if entry.superseded else entry
    if _Entry.substitute(decision, entry.revision, entry.by) != current:
        raise ValueError


def _check_reservations(slots: Iterable[tuple[Slot, _Entry]]) -> None:
    """A held stock answer must remain usable by its owner after restore.

    Generic operations may assign equal strings freely. Stable Substitute also permits sharing across labels of
    the same subject and value. A fallback is always taken.
    """
    owners: dict[str, set[tuple[SubjectKey, str]]] = {}
    reserved: set[str] = set()
    for slot, entry in slots:
        folded = normalize(entry.assignment)
        owner = (slot[0], normalize(slot[2]))
        previous = owners.setdefault(folded, set())
        if entry.kind != "generic":
            reserved.add(folded)
        if folded in reserved and previous and (slot[0] == FALLBACK or previous != {owner}):
            raise ValueError
        previous.add(owner)


class Session:
    """Caller-held state passed to :func:`prepare` and :func:`protect`; the SDK persists nothing.

    Matching without stability is rejected here (``session_mode_invalid``); matching with stability constructs but
    is rejected at ``prepare`` (``session_mode_unsupported``). One execution uses a Session at a time: ``protect``
    and ``snapshot`` raise ``session_busy`` instead of waiting. A Session cannot be pickled or copied with
    :mod:`copy`; use :meth:`snapshot` and :meth:`restore`.
    """

    def __init__(self, *, stable_replacements: bool = False, identity_matching: bool = False) -> None:
        if not _mode_valid(stable_replacements, identity_matching):
            raise GraphRejection("session_mode_invalid")
        self._mode = SessionMode(stable_replacements, identity_matching)
        self._committed = _Assignments(0, {})
        self._lock = threading.Lock()
        self._pending: _Pending | None = None  # set while a caller defers this Session's changes (``_deferred``)

    @property
    def mode(self) -> SessionMode:
        return self._mode

    @property
    def _slots(self) -> Mapping[Slot, _Entry]:
        return self._committed.slots

    @property
    def size(self) -> int:
        """Assignments held; fallback slots are left out."""
        return sum(slot[0] != FALLBACK for slot in self._slots)

    def label_counts(self) -> dict[str, int]:
        """Assignments held per label, sorted by label; fallback slots are left out."""
        with self._hold():
            counts = Counter(
                label
                for slot, entry in self._slots.items()
                if slot[0] != FALLBACK
                for label in entry.labels or (slot[1],)
            )
        return dict(sorted(counts.items()))

    @property
    def revision(self) -> int:
        """A high-water mark, not one step per call: a call that supersedes a slot it fixed advances it by more than
        one, and entries accepted in one call can carry different revisions."""
        return self._committed.revision

    def snapshot(self) -> SessionSnapshot:
        with self._hold():
            return SessionSnapshot(self._mode, self.revision, tuple(self._slots.items()))

    @classmethod
    def restore(cls, snapshot: SessionSnapshot) -> Session:
        """An independent live Session holding the snapshot's state."""
        if type(snapshot) is not SessionSnapshot:
            raise GraphRejection("snapshot_incompatible", "not a snapshot")
        snapshot._validate()
        session = cls()
        session._mode = snapshot.mode
        session._committed = _Assignments(snapshot.revision, dict(snapshot._slots))
        return session

    def __repr__(self) -> str:
        return f"Session(mode={self._mode!r}, revision={self.revision}, slots={len(self._slots)})"

    def __reduce__(self) -> Any:
        raise TypeError("Session is process-local and not serializable; use snapshot()")

    @contextlib.contextmanager
    def _hold(self) -> Generator[None]:
        if not self._lock.acquire(blocking=False):
            raise GraphRejection("session_busy")
        try:
            yield
        finally:
            self._lock.release()

    @contextlib.contextmanager
    def _deferred(self) -> Generator[None]:
        """One caller's call around ``protect``: what ``protect`` accepts inside the block is staged, and published
        only when the block ends without raising, so a call that raises after ``protect`` returned leaves the
        Session, its revision and its snapshot as they were. Until then ``snapshot``, ``size``, ``label_counts`` and
        ``revision`` show the Session before the call. The block belongs to the thread that opened it: a second
        block on the same Session, or a ``protect`` from another thread while it is open, is ``session_busy``."""
        pending = None
        try:
            with self._hold():
                if self._pending is not None:
                    raise GraphRejection("session_busy")
                pending = _Pending(self._committed, threading.get_ident())
                self._pending = pending
            yield
            if pending.assignments is not self._committed:
                with self._lock:  # let a concurrent snapshot finish
                    self._committed = pending.assignments
        finally:
            # An interruption during setup or while waiting must not strand a reservation.
            if pending is not None and self._pending is pending:
                self._pending = None

    def _admit_execution(self) -> None:
        """Called by ``protect`` once it holds the Session, before any effect: an execution on another thread than the
        one whose ``_deferred`` block is open is ``session_busy``, so it neither reads nor adds to that block's
        staged changes."""
        if self._pending is not None and self._pending.owner != threading.get_ident():
            raise GraphRejection("session_busy")

    def _view(self) -> SessionView:
        assignments = self._committed if self._pending is None else self._pending.assignments
        return SessionView(self._mode, assignments.revision, assignments.slots)

    def _accept(self, decisions: list[tuple[Decision, str]]) -> SessionChanges:
        """Apply one invocation's decisions in order; the first fixes a new slot and an explicit supersede revises it,
        in this invocation or a later one, at a later revision than the one it replaces. Off/off retains nothing.
        Inside a ``_deferred`` block the changes are staged for the block's end instead of applied."""
        if not self._mode.stable_replacements:
            return SessionChanges()
        accepted = reused = revised = ignored = fallbacks = 0
        pending = self._pending
        earlier = self._committed if pending is None else pending.assignments
        revision = earlier.revision + 1
        staged: dict[Slot, _Entry] = {}  # published only once every decision is read, so a failure changes nothing
        observed: set[Slot] = set()
        for d, by in decisions:
            if isinstance(by, str) and type(by) is not str:
                by = str.__str__(by)
            retained = earlier.slots.get(d.slot)
            current = staged.get(d.slot) or retained
            if isinstance(d, CompositionDecision) and (
                retained is None or retained.assignment != d.value or current is None or current.assignment != d.value
            ):
                raise GraphRejection("invalid_decision")
            if (
                isinstance(d, SubstituteDecision)
                and d.observe_only
                and (current is None or current.assignment != d.value)
            ):
                ignored += 1
            elif current is None:
                if isinstance(d, SubstituteDecision):
                    staged[d.slot] = _Entry.substitute(d, revision, by)
                elif d.slot[0] == FALLBACK:
                    staged[d.slot] = _Entry(d.value, revision, by, (), "fallback")
                    fallbacks += 1
                else:
                    staged[d.slot] = _Entry(d.value, revision, by)
                accepted += 1
            elif current.assignment == d.value:
                if isinstance(d, (SubstituteDecision, CompositionDecision)):
                    updated = current.observe(d, revision)
                    if updated is not current:
                        staged[d.slot] = updated
                        if retained is not None:
                            observed.add(d.slot)
                else:
                    reused += 1
            elif d.supersedes:
                revision = max(revision, current.revision + 1)
                old = (current.assignment, current.revision, current.by)
                staged[d.slot] = replace(
                    current, assignment=d.value, revision=revision, by=by, superseded=(*current.superseded, old)
                )
                revised += 1
            else:
                ignored += 1
        changes = SessionChanges(accepted, reused, revised, ignored, fallbacks, len(observed))
        if staged:
            # Commit and restore agree on which states are valid. A failure here publishes no decisions.
            try:
                for slot, entry in staged.items():
                    _validate_entry(slot, entry, revision)
                slots = {**earlier.slots, **staged}
                _check_reservations(slots.items())
            except (ValueError, TypeError, AttributeError):
                raise GraphRejection("invalid_decision") from None
            # Publish the validated dictionary together with its revision in a single step.
            updated = _Assignments(revision, slots)
            if pending is None:
                self._committed = updated
            else:
                pending.assignments = updated
        return changes


SESSION_VIEW = register_kind("session-view", SessionView)
DECISIONS = register_kind("decisions", tuple, lambda v: all(isinstance(d, Decision) for d in v), copy=tuple)
