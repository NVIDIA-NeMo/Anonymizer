# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private replacement binding of parsed JSON documents to all-or-none Records.

Each nonblank processed string is a detection input. Paths always use source
positions and may contain sensitive object keys. Invalid selections reject the
call before detection. Missing field answers withhold only the affected trace.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Generator, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from anonymizer.config.anonymizer_config import TextRecord
from anonymizer.config.replace_strategies import Redact, Substitute
from anonymizer.engine.constants import RECORD_ID_COLUMN
from anonymizer.engine.detection.result import DetectedSpan
from anonymizer.engine.edits import Edit, Edits, check
from anonymizer.engine.graph_core.authoring import Datum, GraphScope, ProtectionGraph, Record
from anonymizer.engine.graph_core.execution import TargetOutcome, _Projection
from anonymizer.engine.graph_core.values import span_problem
from anonymizer.engine.replace.replace_runner import ReplacementWorkflow
from anonymizer.interface.errors import InvalidConfigError
from anonymizer.interface.trace_json import Decoded

if TYPE_CHECKING:
    from anonymizer.config.anonymizer_config import AnonymizerConfig, Detect
    from anonymizer.engine.graph_core.session import Session
    from anonymizer.interface.binding import DetectionPlan
    from anonymizer.interface.bound_run import BoundCall
    from anonymizer.interface.results import AnonymizerResult

Path = tuple[str | int, ...]
Key = tuple[int, Path]
Disposition = Literal["process", "preserve", "drop"]


@dataclass
class TraceInput:
    traces: list[object] = field(repr=False)
    dispositions: dict[Key, Disposition] = field(default_factory=dict, repr=False)

    _json_paths: tuple[Key, ...] = field(default=(), repr=False, kw_only=True)
    _spans: dict[Key, tuple[DetectedSpan, ...]] = field(default_factory=dict, repr=False, kw_only=True)
    # Appending another occurrence can leave every stored offset valid. Pin the
    # decoded source for declarations that promise to cover every occurrence.
    _value_sources: dict[Key, str] = field(default_factory=dict, repr=False, kw_only=True)

    def structured(
        self,
        position: int = 0,
        *,
        json_paths: Sequence[Path] = (),
        labels: Mapping[Path, str] | None = None,
        spans: Mapping[Path, Sequence[DetectedSpan]] | None = None,
        values: Mapping[Path, Mapping[str, str]] | None = None,
    ) -> TraceInput:
        """Copy the declaration and add structured evidence for one trace.

        Paths start at the original trace root. Name each serialized JSON object or
        array in ``json_paths`` to address its decoded strings by key or index. A label
        covers a whole nonblank string. Span offsets are half-open character ranges
        in the decoded string. Alternatively, map exact literals to labels in
        ``values[path]``. Each literal must occur in that string. All occurrences
        are included, even inside words. Matching is case-sensitive. Use plain strings
        and disjoint occurrences. Keys are never edited. Detection still runs on selected strings.
        """
        if type(position) is not int or not 0 <= position < len(self.traces):
            raise InvalidConfigError("Invalid structured trace position.")
        if not isinstance(self.traces[position], (list, dict)):
            raise InvalidConfigError("Expected a trace object or list.")
        if not _sequence(json_paths):
            raise InvalidConfigError("Expected a sequence of structured JSON paths.")
        if any(part is not None and not isinstance(part, Mapping) for part in (labels, spans, values)):
            raise InvalidConfigError("Expected structured claims by trace path.")
        data = deepcopy(self)
        data._json_paths += tuple((position, p) for p in json_paths)
        decoded = _validate_selection(data)
        for path, label in (labels if labels is not None else {}).items():
            key = (position, path)
            text = _selected_string(data, decoded, key)
            if not isinstance(label, str) or not label.strip() or key in data._spans:
                raise InvalidConfigError("Expected one nonempty label per structured field.")
            # Even a skipped blank is a declaration. A later nonblank value must not lose its label.
            data._spans[key] = (DetectedSpan(0, len(text), label, text, source="structured"),) if text.strip() else ()
        for path, claims in (spans if spans is not None else {}).items():
            key = (position, path)
            text = _selected_string(data, decoded, key)
            if not _sequence(claims) or key in data._spans:
                raise InvalidConfigError("Expected one sequence of explicit spans per structured field.")
            items = deepcopy(tuple(claims))
            _validate_spans(text, items)
            data._spans[key] = items
        for path, literals in (values if values is not None else {}).items():
            key = (position, path)
            text = _selected_string(data, decoded, key)
            if type(text) is not str or key in data._spans or not isinstance(literals, Mapping):
                raise InvalidConfigError("Expected a single map of literal values to labels per structured field.")
            data._spans[key] = _value_spans(text, literals)
            data._value_sources[key] = text
        return data

    def detect(self, config: Detect) -> DetectionPlan[TraceInput]:
        from anonymizer.interface.binding import DetectionPlan

        return DetectionPlan(deepcopy(self), config._snapshot())


def bind_traces(traces: Sequence[object], *, select: Sequence[Path], drop: Sequence[Path] = ()) -> TraceInput:
    """Select subtrees at source coordinates. Copy unselected values and remove dropped subtrees."""
    data = TraceInput(deepcopy(list(traces)))
    paths = (*select, *drop)
    if not select or any(type(p) is not tuple or any(type(i) not in (int, str) for i in p) for p in paths):
        raise InvalidConfigError("Select trace paths as tuples of keys and indices.")
    if len(set(paths)) != len(paths):
        raise InvalidConfigError("Each trace path must have one disposition.")
    for position in range(len(data.traces)):
        data.dispositions.update({(position, path): "process" for path in select})
        data.dispositions.update({(position, path): "drop" for path in drop})
    _validate_selection(data)
    # Preserve the siblings of each selected or dropped subtree. Only traverse their shared ancestors.
    ancestors = {path[:i] for path in paths for i in range(len(path))}

    def preserve(position: int, path: Path, node: object) -> None:
        if (position, path) in data.dispositions:
            return
        if path not in ancestors:
            data.dispositions[position, path] = "preserve"
        elif isinstance(node, list):
            for index, item in enumerate(node):
                preserve(position, (*path, index), item)
        elif isinstance(node, dict):
            for key, value in node.items():
                preserve(position, (*path, key), value)

    for position, root in enumerate(data.traces):
        preserve(position, (), root)
    return data


@dataclass(frozen=True)
class Leaf:
    position: int
    path: Path = field(repr=False)
    disposition: Disposition
    outcome: str


@dataclass
class TraceResult:
    traces: list[object] = field(repr=False)
    withheld: dict[int, dict[Path, str]] = field(repr=False)
    inventory: list[Leaf]


@dataclass(repr=False)
class Binding:
    data: TraceInput
    groups: dict[int, Record]
    targets: dict[Datum, Key]
    leaves: dict[Key, Disposition]
    scope: GraphScope
    projection: _Projection | None = None
    decoded: Decoded = field(default_factory=Decoded)

    def evidence(self) -> dict[str, tuple[DetectedSpan, ...]]:
        """Use the same pre-filter numbering as records and result placement."""
        return {
            str(i): self.data._spans[key]
            for i, (d, key) in enumerate(self.targets.items())
            if d.text.strip() and key in self.data._spans
        }

    @property
    def records(self) -> list[TextRecord]:
        """Number all members before filtering. Blank templates cannot be sent to the detector."""
        return [TextRecord(id=str(i), text=d.text) for i, d in enumerate(self.targets) if d.text.strip()]

    def detection_graph(self) -> ProtectionGraph:
        # Keep the original source order and identity even when a member is blank or later dropped.
        scope = self.scope
        targets = tuple(d for d in self.targets if d.text.strip())
        records = tuple(
            group if len(members) == len(group.members) else scope.record(members)
            for group in self.groups.values()
            if (members := tuple(d for d in group.members if d.text.strip()))
        )
        return ProtectionGraph(scope, targets, records=records)

    def release_result(self, result: AnonymizerResult) -> TraceResult:
        """Pair protected outcomes with their issued IDs. Public ID columns are user data."""
        replaced = f"{result.resolved_text_column}_replaced"
        frame = result.trace_dataframe
        ids, outcomes = result._outcome_ids, result._outcomes
        if (
            ids is None
            or outcomes is None
            or len(ids) != len(frame)
            or len(outcomes) != len(frame)
            or not frame.columns.is_unique
            or RECORD_ID_COLUMN not in frame
            or replaced not in frame
        ):
            return self.release(())
        issued = {str(i): d for i, d in enumerate(self.targets)}
        rows: list[tuple[str, str | None]] = []
        receipts: dict[Key, tuple[Edit, ...] | None] = {}
        for index, (expected, actual, text, outcome) in enumerate(
            zip(ids, frame[RECORD_ID_COLUMN], frame[replaced], outcomes, strict=True)
        ):
            if not isinstance(expected, str) or expected not in issued:
                continue
            valid = (
                isinstance(actual, str)
                and actual == expected
                and isinstance(text, str)
                and isinstance(outcome, TargetOutcome)
                and self.projection is not None
                and self.projection.resolved(issued[expected], text, outcome)
            )
            if valid and self.decoded.documents and index < len(result._occurrence_edits):
                receipts[self.targets[issued[expected]]] = result._occurrence_edits[index]
            rows.append((expected, text if valid else None))
        return self.release(rows, receipts=receipts)

    def finish(self, result: AnonymizerResult) -> TraceResult:
        """Stage dependencies only after checking the complete returned projection."""
        output = self.release_result(result)
        if self.projection is not None:
            released = {d for d in self.projection.graph.targets if output.traces[self.targets[d][0]] is not None}
            changes = self.projection.accept(released)
            if result.session_changes is not None:
                result.session_changes = result.session_changes._projected(changes)
        return output

    def release(
        self, rows: Iterable[tuple[str, str | None]], *, receipts: dict[Key, tuple[Edit, ...] | None] | None = None
    ) -> TraceResult:
        """Resolve by the issued ID only. Duplicate results cannot establish a unique answer."""
        values: dict[str, str | None] = {}
        for identifier, text in rows:
            values[identifier] = None if identifier in values else text
        projected: dict[Key, list[Edit]] = {}
        answers: dict[Key, str] = {}
        withheld: dict[int, dict[Path, str]] = {}
        identifiers = {d: str(i) for i, d in enumerate(self.targets)}
        for position, record in self.groups.items():
            for member in record.members:
                key = self.targets[member]
                identifier = identifiers[member]
                # A blank is in scope but has no detectable content. Keep its exact whitespace.
                text = values.get(identifier) if member.text.strip() else member.text
                edits = receipts.get(key) if receipts else None
                if isinstance(text, str) and self.decoded.project(key, text, edits, projected):
                    answers[key] = text
                else:
                    reason = "unresolved" if identifier in values else "missing"
                    withheld.setdefault(position, {})[key[1]] = reason

        def rebuild(position: int, path: Path, value: object) -> object:
            def keep(part: str | int) -> bool:
                return self.data.dispositions.get((position, (*path, part))) != "drop"

            if isinstance(value, dict):
                return {k: rebuild(position, (*path, k), v) for k, v in value.items() if keep(k)}
            if isinstance(value, list):
                return [rebuild(position, (*path, i), v) for i, v in enumerate(value) if keep(i)]
            if isinstance(value, str) and (position, path) in self.decoded.documents:
                edits = projected.get((position, path))
                return Edits(str.__str__(value), edits).apply() if edits else value
            if isinstance(value, str) and self.leaves[position, path] == "process":
                return answers[position, path]
            return value

        traces = [None if i in withheld else rebuild(i, (), root) for i, root in enumerate(self.data.traces)]
        outcomes = {"preserve": "preserved", "drop": "dropped"}
        inventory = [
            Leaf(i, path, action, outcomes.get(action, "resolved" if (i, path) in answers else "unresolved"))
            for (i, path), action in self.leaves.items()
        ]
        return TraceResult(traces, withheld, inventory)


def _sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _selected_string(data: TraceInput, decoded: Decoded, key: Key) -> str:
    if type(key) is not tuple or len(key) != 2:
        raise InvalidConfigError("Expected a structured trace position and path.")
    position, path = key
    if type(position) is not int or not 0 <= position < len(data.traces) or type(path) is not tuple:
        raise InvalidConfigError("Invalid structured trace position or path.")
    node = data.traces[position]
    for i, part in enumerate(path):
        if type(part) is int and isinstance(node, list) and 0 <= part < len(node):
            node = node[part]
        elif type(part) is str and isinstance(node, dict) and part in node:
            node = node[part]
        else:
            raise InvalidConfigError("Unknown structured trace path.")
        here = (position, path[: i + 1])
        if data.dispositions.get(here, "process") != "process":
            raise InvalidConfigError("A structured trace path must be selected for processing.")
        node = decoded.documents.get(here, node)
    if data.dispositions.get((position, ()), "process") != "process" or not isinstance(node, str):
        raise InvalidConfigError("Expected a selected string at the structured trace path.")
    return node


def _value_spans(text: str, literals: Mapping[str, str]) -> tuple[DetectedSpan, ...]:
    """Expand exact strings at decoded coordinates, without resolving competing claims."""
    spans: list[DetectedSpan] = []
    claimed = 0
    for value, label in literals.items():
        if type(value) is not str or not value.strip() or type(label) is not str or not label.strip():
            raise InvalidConfigError("Expected nonblank structured values and labels.")
        start = text.find(value)
        if start < 0:
            raise InvalidConfigError("A declared value was absent from the selected string.")
        while start >= 0:
            claimed += len(value)
            if claimed > len(text):
                raise InvalidConfigError("Expected disjoint structured spans inside the selected string.")
            spans.append(DetectedSpan(start, start + len(value), label, value, source="structured"))
            # Advancing by one exposes overlapping occurrences of the same literal.
            start = text.find(value, start + 1)
    items = tuple(sorted(spans, key=lambda span: span.start))
    _validate_spans(text, items)
    return items


def _validate_spans(text: str, items: tuple[DetectedSpan, ...]) -> None:
    if type(items) is not tuple or not items:
        raise InvalidConfigError("Expected nonempty structured trace spans.")
    if any(
        not isinstance(s, DetectedSpan)
        or s._mistyped_field()
        or not s.label.strip()
        or not s.value.strip()
        or (isinstance(s.score, float) and not math.isfinite(s.score))
        or span_problem(text, s.start, s.end, s.label, s.value)
        for s in items
    ):
        raise InvalidConfigError("Expected labelled spans matching the selected string.")
    try:
        check(len(text), ((s.start, s.end) for s in items))
    except ValueError:
        raise InvalidConfigError("Expected disjoint structured spans inside the selected string.") from None


def _validate_selection(data: TraceInput) -> Decoded:
    """Check source coordinates before filtering or hashing. False and 0.0 compare equal to index 0."""
    if not isinstance(data.traces, list):
        raise InvalidConfigError("Expected a list of traces.")
    if type(data.dispositions) is not dict:
        raise InvalidConfigError("Expected trace dispositions by source path.")
    for key, action in data.dispositions.items():
        if type(key) is not tuple or len(key) != 2:
            raise InvalidConfigError("Expected a trace position and path.")
        position, path = key
        if type(position) is not int or not 0 <= position < len(data.traces) or type(path) is not tuple:
            raise InvalidConfigError("Invalid trace position or path.")
        if type(action) is not str or action not in ("process", "preserve", "drop") or (not path and action == "drop"):
            raise InvalidConfigError("Invalid trace disposition.")
        node = data.traces[position]
        for part in path:
            if type(part) is int and isinstance(node, list) and 0 <= part < len(node):
                node = node[part]
            elif type(part) is str and isinstance(node, dict) and part in node:
                node = node[part]
            else:
                raise InvalidConfigError("Unknown trace selection path.")

    # Look up ancestors only after validating every key, including those outside a preview.
    for position, path in data.dispositions:
        for depth in range(len(path)):
            if data.dispositions.get((position, path[:depth])) in ("preserve", "drop"):
                raise InvalidConfigError("Conflicting trace dispositions.")
    if type(data._json_paths) is not tuple or type(data._spans) is not dict or type(data._value_sources) is not dict:
        raise InvalidConfigError("Invalid structured trace declaration.")
    decoded = Decoded()
    for key in data._json_paths:
        if type(key) is not tuple or len(key) != 2 or type(key[1]) is not tuple:
            raise InvalidConfigError("Invalid structured trace path.")
    for key in sorted(data._json_paths, key=lambda k: len(k[1])):
        # Parse and project the same underlying string. Overrides of index or
        # slicing on str subclasses must not move a claim or rewrite a gap.
        decoded.open(key, str.__str__(_selected_string(data, decoded, key)))
    for key, expected in data._value_sources.items():
        current = _selected_string(data, decoded, key)
        if type(current) is not str or type(expected) is not str or current != expected or key not in data._spans:
            raise InvalidConfigError("The selected string changed after declaring structured values.")
    for key, spans in data._spans.items():
        text = _selected_string(data, decoded, key)
        if type(spans) is tuple and not spans and not text.strip():
            continue
        _validate_spans(text, spans)
    return decoded


def bind(data: TraceInput, limit: int | None = None) -> Binding:
    """Snapshot the source paths before dispatch. A selection applies to its entire subtree."""
    decoded = _validate_selection(data)
    if limit is not None:
        limit = max(limit, 0)
        decoded = Decoded(
            {key: value for key, value in decoded.documents.items() if key[0] < limit},
            {key: token for key, token in decoded.strings.items() if key[0] < limit},
        )
        data = TraceInput(
            data.traces[:limit],
            {key: v for key, v in data.dispositions.items() if key[0] < limit},
            _json_paths=tuple(key for key in data._json_paths if key[0] < limit),
            _spans={key: v for key, v in data._spans.items() if key[0] < limit},
            _value_sources={key: v for key, v in data._value_sources.items() if key[0] < limit},
        )
    data = deepcopy(data)
    scope = GraphScope()
    targets: dict[Datum, Key] = {}
    groups: dict[int, Record] = {}
    leaves: dict[Key, Disposition] = {}

    def visit(path: Path, value: object, action: Disposition) -> None:
        key = (position, path)
        action = data.dispositions.get(key, action)
        value = decoded.documents.get(key, value)
        if isinstance(value, dict):
            for name, item in value.items():
                if not isinstance(name, str):
                    raise InvalidConfigError("Trace object keys must be strings.")
                visit((*path, name), item, action)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit((*path, index), item, action)
        elif isinstance(value, str):
            leaves[key] = action
            if action == "process":
                datum = scope.datum(value)
                members.append(datum)
                targets[datum] = key
        elif isinstance(value, float) and not math.isfinite(value):
            raise InvalidConfigError("Expected a finite JSON number.")
        elif value is not None and not isinstance(value, (int, float)):
            raise InvalidConfigError("Expected a JSON value.")

    for position, root in enumerate(data.traces):
        if not isinstance(root, (list, dict)):
            raise InvalidConfigError("Expected a trace object or list.")
        members: list[Datum] = []
        visit((), root, "process")
        if members:
            groups[position] = scope.record(tuple(members))
    return Binding(data, groups, targets, leaves, scope, decoded=decoded)


def bind_replacement(
    config: AnonymizerConfig,
    data: TraceInput,
    runner: ReplacementWorkflow,
    session: Session | None,
    limit: int | None = None,
) -> Binding:
    """Preflight the built-in routes that supply per-field outcomes."""
    if not isinstance(config.replace, Substitute) and (not isinstance(config.replace, Redact) or session is not None):
        raise InvalidConfigError("Trace input requires Substitute or Redact without a Session.")
    for name in ("run", "run_with_detection"):
        method = getattr(runner, name, None)
        if getattr(method, "__self__", None) is not runner or getattr(method, "__func__", None) is not getattr(
            ReplacementWorkflow, name
        ):
            raise InvalidConfigError("Trace input requires the built-in replacement runner.")
    binding = bind(data, limit)
    graph = binding.detection_graph()
    stable = session if session is not None and session.mode.stable_replacements else None
    binding.projection = _Projection(graph, stable)
    binding.projection.needs_edits = bool(binding.decoded.documents)
    return binding


@contextlib.contextmanager
def trace_graph(binding: Binding | BoundCall | None) -> Generator[ProtectionGraph | None]:
    if binding is None or binding.projection is None:
        yield None
    else:
        with binding.projection.collecting() as graph:
            yield graph
