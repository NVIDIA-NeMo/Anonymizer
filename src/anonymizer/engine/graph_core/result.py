# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Literal, SupportsIndex, cast, overload

from anonymizer.engine.graph_core.admission import Count, InspectionSummary, PreparedProtection
from anonymizer.engine.graph_core.evidence import _NOT_ENTERED, SourceText, _final_candidate, _reached
from anonymizer.engine.graph_core.kernel import (
    KState,
    KStatus,
    resolve,
)
from anonymizer.engine.graph_core.public_kernel import GraphRejection
from anonymizer.engine.graph_core.session import SessionChanges
from anonymizer.engine.graph_core.values import TEXT, Datum

Terminal = Literal["success", "failed", "cancelled", "blocked"]

Qualification = Literal["met", "not_met", "not_assessed"]

AttemptStatus = Literal["running", "succeeded", "failed", "blocked", "cancelled"]

AdvisoryStatus = Literal["passed", "failed", "could_not_assess", "scored", "not_applicable"]


@dataclass(frozen=True)
class ContextItem:
    """One bound context artifact, attributable to its source; ``text`` holds a value of kind ``kind``."""

    source: str
    index: int
    text: Any = field(repr=False)
    kind: str = TEXT


@dataclass(frozen=True)
class Retrieval:
    """Binding accounting for one source, separate from execution attempts."""

    source: str
    status: Literal["ok", "failed", "overflow", "over_byte_ceiling", "invalid_item", "not_started"]
    declared_max_items: int
    observed_items: int | None
    observed_bytes: int | None


@dataclass(frozen=True)
class Attempt:
    """The public view of a kernel :class:`~anonymizer.engine.graph_core.kernel.KEntry`: one per actual dispatch, by
    target and operation name rather than unit and node index."""

    target: Datum
    operation: str
    status: AttemptStatus
    reason: str = ""
    ref: str = ""
    iteration: int = 0  # the Repair iteration the operation ran in; 0 outside a Repair


@dataclass(frozen=True)
class Reason:
    """Why a target did not qualify or release: a code, the check and verifier it concerns, and the verifier's
    stated cause when it could not assess. Fields hold codes and declared names, never exception text."""

    code: str
    check: str = ""
    verifier: str = ""
    cause: str = ""


@dataclass(frozen=True)
class Advisory:
    """A check the workflow does not require, as a final-text verifier assessed it: ``passed``, ``failed`` or
    ``could_not_assess``; ``cause`` is the verifier's stated cause for ``failed`` and ``could_not_assess``. It never
    changes qualification or release. Fields hold codes and declared names, never record text.

    The kernel emits only those three. The ``Anonymizer`` facade also reports ``evaluate()`` judges as advisories
    and adds ``scored`` (an ungraded judge returned scores) and ``not_applicable`` (the judge skips such rows by
    design)."""

    check: str
    verifier: str
    status: AdvisoryStatus
    cause: str = ""


@dataclass(frozen=True)
class TargetOutcome:
    """Execution terminal, criteria satisfaction and output availability, kept separate.

    ``reason`` is the code of the last of ``reasons``. ``error`` is the exception that failed the target, for
    re-raising; it is never rendered. ``withheld_by`` names the targets whose withholding withheld this one.
    """

    terminal: Terminal
    qualification: Qualification
    available: bool
    protected: bool
    reasons: tuple[Reason, ...] = ()
    error: BaseException | None = field(default=None, repr=False, compare=False)
    withheld_by: tuple[Datum, ...] = ()
    advisories: tuple[Advisory, ...] = ()

    @property
    def reason(self) -> str:
        return self.reasons[-1].code if self.reasons else ""


# The count shapes on InspectionSummary: plain tuples of (key, value) pairs, sorted by key except ObservedCounts,
# which keeps its fixed line order; the aliases name the key.


@dataclass(frozen=True)
class ProtectionResult:
    """Reconciled result of one invocation: per-target outcomes and the run state the accessors below read."""

    prepared: PreparedProtection = field(repr=False)
    state: KState = field(repr=False)
    retrievals: tuple[Retrieval, ...]
    outcomes: tuple[TargetOutcome, ...]
    consistent: bool
    session_changes: SessionChanges = SessionChanges()

    @property
    def targets(self) -> tuple[Datum, ...]:
        return self.prepared.graph.targets

    def outcome(self, target: Datum) -> TargetOutcome:
        return self.outcomes[self._index(target)]

    def value(self, target: Datum, io: str = "text", producer: str | None = None) -> Any:
        """Explicit read of an operation output: the latest value of ``io`` for ``target`` from any operation,
        or from the operation named ``producer`` only; None if never produced."""
        outputs = self.state.rows[self._index(target)].outputs
        if producer is not None:
            names = self.prepared.names
            return outputs.get(names.index(producer), {}).get(io) if producer in names else None
        found = [out[io] for _, out in sorted(outputs.items()) if io in out]
        return found[-1] if found else None

    def content(self) -> tuple[tuple[Datum, str | None], ...]:
        """Content projection: each target with the last text operation's output (not a Protected claim)."""
        return tuple((d, self._final(d) if o.available else None) for d, o in zip(self.targets, self.outcomes))

    def compose(self, parts: Sequence[Datum]) -> str:
        """Caller-authored composition: the candidate texts of ``parts`` in the caller's order, any subset.

        A listed part that did not succeed with an available candidate is rejected as ``unavailable_input``, never
        dropped.
        """
        return "".join(self._available(d) for d in parts)

    def reconstruct(self, parts: Sequence[Datum], source: Mapping[Datum, int]) -> str:
        """Source reconstruction: the candidate texts of ``parts`` in the order of their ``source`` positions.

        Every part must be in ``source`` (``not_in_source``), at most one part may take a position
        (``conflicting_position``) and every position in ``source`` must be taken (``missing_source_part``).
        """
        taken: dict[int, Datum] = {}
        for d in parts:
            if d not in source:
                raise GraphRejection("not_in_source")
            if taken.setdefault(source[d], d) != d:  # equal datums are one part, whatever the object
                raise GraphRejection("conflicting_position", str(source[d]))
        if missing := set(source.values()) - set(taken):
            raise GraphRejection("missing_source_part", str(min(missing)))
        return self.compose([taken[i] for i in sorted(taken)])

    def assemble_regions(self, source: str, regions: Sequence[tuple[int, int, Datum]]) -> str:
        """Region assembly: ``source`` with each ``(start, end, target)`` range replaced by that target's candidate.

        Ranges index the original ``source`` whatever the replacement lengths; text outside them is kept. A range
        outside ``source`` or with a bound that is not an integer (``region_out_of_bounds``, checked for every range
        first), or one that the range before it does not precede (``overlapping_region``), is rejected, and a target
        without an available candidate is ``unavailable_input``, never filled with source text. An empty range may
        touch another or share its point with one; ranges sorted equal keep the order given. This is the rule of
        ``anonymizer.engine.edits``, written here because the graph package imports nothing outside itself.
        """
        regions = tuple(regions)  # read once: an iterator would be spent by the bounds check
        for start, end, _ in regions:
            if any(isinstance(b, bool) or not isinstance(b, SupportsIndex) for b in (start, end)):
                raise GraphRejection("region_out_of_bounds", f"{start}:{end}")
        out, at = [], 0
        for start, end, d in sorted(regions, key=lambda r: (r[0], r[1])):
            if not 0 <= start <= end <= len(source):
                raise GraphRejection("region_out_of_bounds", f"{start}:{end}")
            if start < at:
                raise GraphRejection("overlapping_region", f"{start}:{end}")
            out += [source[at:start], d]
            at = end
        return "".join(x if isinstance(x, str) else self._available(x) for x in [*out, source[at:]])

    def _available(self, target: Datum) -> str:
        o = self.outcome(target)
        if o.terminal != "success" or not o.available:
            raise GraphRejection("unavailable_input", o.reason or o.terminal)
        return self._final(target)

    @property
    def protected(self) -> dict[Datum, str]:
        """Only qualified, releasable output."""
        return {d: self._final(d) for d, o in zip(self.targets, self.outcomes) if o.protected}

    def producer(self, target: Datum, io: str = "text") -> str | None:
        """The operation whose ``io`` output a later reader of ``io`` gets for ``target`` after the last
        operation, following the arms its branches selected; None for a seed value or an unselected path."""
        bound = self.prepared.plan.exits.get(io)
        source = None if bound is None else resolve(self.state.rows[self._index(target)], bound)
        return None if source is None or source.node is None else self.prepared.names[source.node]

    def selections(self, target: Datum) -> dict[str, str]:
        """The arm each branch selector chose for ``target``, by the selector's operation name."""
        row = self.state.rows[self._index(target)]
        return {self.prepared.names[i]: key for i, key in sorted(row.selected.items())}

    @property
    def attempts(self) -> tuple[Attempt, ...]:
        names = self.prepared.names
        return tuple(
            Attempt(
                self.targets[e.unit],
                names[e.node],
                cast(AttemptStatus, e.status.value),
                e.reason,
                e.ref,
                self.prepared._nodes[e.node].iteration,
            )
            for e in self.state.entries
        )

    @overload
    def ledger(self, iterations: Literal[False] = False) -> tuple[tuple[Datum, str, str], ...]: ...

    @overload
    def ledger(self, iterations: Literal[True]) -> tuple[tuple[Datum, str, str, int], ...]: ...

    def ledger(self, iterations: bool = False) -> tuple[tuple[Any, ...], ...]:
        """One terminal per target and operation, dispatched or not; with ``iterations=True`` each entry also
        carries the operation's Repair iteration (0 outside a Repair).

        A node that never ran is ``blocked`` when its target had already failed or closed, else ``cancelled`` if
        the invocation was cancelled; a later cancellation does not relabel an earlier failure's blocked nodes.
        """
        ledger = []
        for d, row in zip(self.targets, self.state.rows):
            failed = bool(row.closed) or KStatus.FAILED in row.status
            stopped = KStatus.CANCELLED if self.state.cancelled and not failed else KStatus.BLOCKED
            ledger += [
                (d, n.name, (stopped if s == KStatus.PENDING else s).value, n.iteration)
                for n, s in zip(self.prepared._nodes, row.status)
            ]
        return tuple(ledger) if iterations else tuple(e[:3] for e in ledger)

    def iterations(self, target: Datum) -> dict[str, int]:
        """Per Repair ``target`` entered, the last iteration it reached (0: only the first evaluation); a Repair on
        an arm the target did not take, or one it never reached, is left out."""
        row = self.state.rows[self._index(target)]
        return {
            r.name: _reached(row, r.bounds) for r in self.prepared._repairs if row.status[r.start] not in _NOT_ENTERED
        }

    def exhausted(self, target: Datum) -> tuple[str, ...]:
        """The Repairs whose every allowed repair ``target`` used (a path fact, never a reason to withhold)."""
        row = self.state.rows[self._index(target)]
        return tuple(
            r.name for r in self.prepared._repairs if r.max_iterations and _reached(row, r.bounds) == r.max_iterations
        )

    def summary(self) -> InspectionSummary:
        p = self.prepared
        dispatched = {e.node for e in self.state.entries}
        silent = all(p._nodes[i].op.requests.bound == "none" for i in dispatched)
        zero_or_unknown = Count(0 if silent else None, "exact" if silent else "unknown")
        retrieved = sum(r.status != "not_started" for r in self.retrievals)
        binding = Count(retrieved)
        requests, seen = self._observed_requests()
        # Context retrievals plus the requests steps reported; only as exact as the reports are complete.
        total = requests if requests.value is None else Count(retrieved + seen, requests.bound)
        plan = p.planned_requests.value
        budget = (
            "unknown"
            if plan is None
            else "exceeded"
            if seen > plan
            else "within"
            if requests.bound == "exact"
            else "unknown"
        )
        return InspectionSummary(
            p.names,
            len(self.targets),
            p.planned_requests,
            tuple(sorted(Counter(o.terminal for o in self.outcomes).items())),
            tuple(sorted(Counter(o.qualification for o in self.outcomes).items())),
            tuple(sorted(Counter(o.reason for o in self.outcomes if o.reason).items())),
            (
                ("binding", binding),
                ("correction", zero_or_unknown),
                ("retry", zero_or_unknown),
                ("total", total),
                ("requests", requests),
            ),
            sum(o.protected for o in self.outcomes),
            self.consistent,
            budget,
            tuple(sorted(Counter(f"{n}={i}" for d in self.targets for n, i in self.iterations(d).items()).items())),
            tuple(sorted(Counter(n for d in self.targets for n in self.exhausted(d)).items())),
        )

    def _observed_requests(self) -> tuple[Count, int]:
        """The reported sum: exact when every dispatched step declared ``none`` or reported (an invocation step
        once), a lower bound when only some reported, unknown when none did; and the sum itself."""
        nodes = self.prepared._nodes
        total, covered, reported = 0, True, False
        for node in {e.node for e in self.state.entries}:
            entries = [e for e in self.state.entries if e.node == node]
            reports = [e.observed_requests for e in entries if e.observed_requests is not None]
            total += sum(reports)
            reported = reported or bool(reports)
            op = nodes[node].op
            needed = 1 if op.scope == "phase_scoped" else len(entries)
            covered = covered and (op.requests.bound == "none" or len(reports) >= needed)
        if covered:
            return Count(total), total
        return (Count(total, "lower") if reported else Count(None, "unknown")), total

    def _final(self, target: Datum) -> Any:
        """The final candidate: the own output of the last text operation on the target's path, or the source text
        when no text operation is on that path; earlier text is never substituted. Callers read it only for an
        available target (see ``_reconcile``)."""
        i = self._index(target)
        row = self.state.rows[i]
        final = _final_candidate(self.prepared, row)
        if isinstance(final, SourceText):
            # The graph's own datum: an equal copy (same identity) may carry other text that nothing checked.
            return self.targets[i].text
        return None if final is None else row.outputs.get(final.node, {}).get("text")

    @cached_property
    def _positions(self) -> dict[Datum, int]:
        return {d: i for i, d in enumerate(self.targets)}

    def _index(self, target: Datum) -> int:
        if target not in self._positions:
            raise GraphRejection("unknown_reference", "target")
        return self._positions[target]


# ---------------------------------------------------------------- execution
