# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute selected fields on the stock graph and publish only verified Record outputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from inspect import iscoroutinefunction, signature

import pandas as pd

from anonymizer.config.anonymizer_config import TextRecord
from anonymizer.engine.constants import RECORD_ID_COLUMN
from anonymizer.engine.detection.detect_step import (
    DETECTION_EVIDENCE,
    DetectionEvidence,
    EvidenceStatus,
    with_unlocated_advisory,
)
from anonymizer.engine.detection.origins import Origin
from anonymizer.engine.detection.result import DetectorResult, DetectorRow
from anonymizer.engine.edits import Edit
from anonymizer.engine.graph_core.authoring import Datum, Mention, RecordRef
from anonymizer.engine.graph_core.execution import ProtectionResult, TargetOutcome, _Projection
from anonymizer.engine.graph_core.ports import MENTIONS
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.replace.route import REPLACEMENT_MAP
from anonymizer.engine.replace.strategies import _parse_replacements, exact_edits
from anonymizer.interface.binding import (
    BoundInput,
    Detector,
    DetectorInput,
    FieldSource,
    Key,
    _key,
    validate_bound,
)
from anonymizer.interface.errors import InvalidConfigError, InvalidInputError
from anonymizer.interface.results import AnonymizerResult, SessionCallChanges


@dataclass(frozen=True)
class CheckResult:
    check: str
    status: str
    cause: str = ""


@dataclass(frozen=True, repr=False)
class FieldResult:
    source: FieldSource
    record: RecordRef
    mentions: tuple[Mention, ...]
    coverage: str
    candidate: str | None
    reason: str
    checks: tuple[CheckResult, ...]
    outcome: TargetOutcome
    edits: tuple[Edit, ...] = ()
    _origins: Mapping[Mention, tuple[Origin, ...]] = field(default_factory=dict)

    def origins(self, mention: Mention) -> tuple[Origin, ...]:
        """Return the observations actually retained for this source occurrence."""
        return self._origins[mention]


@dataclass(frozen=True, repr=False)
class BoundResult:
    """Only released is for export. Per-field diagnostics can contain original or withheld content."""

    released: dict[Key, dict[str, str]]
    fields: tuple[FieldResult, ...]
    session_changes: SessionCallChanges | None = None
    _index: dict[FieldSource, FieldResult] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_index", {f.source: f for f in self.fields})

    def field(self, row_id: Key, name: str) -> FieldResult:
        return self._index[FieldSource(_key(row_id), name)]


def _coverage(evidence: DetectionEvidence | None) -> str:
    if evidence is None:
        return "missing"
    return "incomplete" if evidence.status == EvidenceStatus.INCOMPLETE else "complete"


def _checks(result: ProtectionResult, outcome: TargetOutcome) -> tuple[CheckResult, ...]:
    failed = {reason.check: reason for reason in outcome.reasons if reason.check}
    default = "passed" if outcome.terminal == "success" and result.consistent else "unavailable"
    return (
        *(
            CheckResult(name, failed[name].code, failed[name].cause) if name in failed else CheckResult(name, default)
            for name in result.prepared.workflow.requires
        ),
        *(CheckResult(a.check, a.status, a.cause) for a in outcome.advisories),
    )


def _require_unary(callback: object) -> None:
    if (
        not callable(callback)
        or iscoroutinefunction(callback)
        or iscoroutinefunction(getattr(callback, "__call__", None))
    ):
        raise InvalidConfigError("Expected a synchronous callback.")
    try:
        signature(callback).bind(None)
    except (TypeError, ValueError):
        raise InvalidConfigError("A field callback must accept one positional argument.") from None


class BoundCall(_Projection):
    """Collect evidence by Datum before the legacy row projection drops unavailable outputs."""

    def __init__(
        self,
        data: BoundInput,
        detector: Detector | None,
    ) -> None:
        super().__init__(data.graph, None)
        validate_bound(data)
        if detector is not None:
            _require_unary(detector)
        if self.graph.identities or data._directory is not None or data._require_bound:
            raise InvalidConfigError("Identity resolution requires Substitute.")
        self.data = data
        self.detector = detector

        self.fields: dict[Datum, FieldResult] = {}

    @property
    def records(self) -> list[TextRecord]:
        return [TextRecord(id=str(i), text=d.text) for i, d in enumerate(self.graph.targets)]

    def detect(self, frame: pd.DataFrame) -> DetectorResult:
        assert self.detector is not None
        rows = []
        for identifier, d in zip(frame[RECORD_ID_COLUMN], self.graph.targets, strict=True):
            spans = self.detector(DetectorInput(replace(self.data.sources[d]), d.text))
            rows.append(DetectorRow(identifier, tuple(spans)))
        return DetectorResult(tuple(rows))

    def capture(self, result: ProtectionResult, session: Session) -> None:
        super().capture(result, session)
        for datum, outcome in zip(result.targets, result.outcomes, strict=True):
            mentions = result.value(datum, MENTIONS) or ()
            evidence = result.value(datum, DETECTION_EVIDENCE)
            if evidence is not None:
                outcome = with_unlocated_advisory(outcome, evidence)
            refs = {(start, end, label): origins for start, end, label, origins in evidence.origins} if evidence else {}
            origins = {m: refs.get((m.span.start, m.span.end, m.label), ()) for m in mentions}
            candidate = self.candidates.get(datum)
            entries = _parse_replacements(result.value(datum, REPLACEMENT_MAP))
            edits = exact_edits(datum.text, [(m.span, m.label) for m in mentions], entries)
            self.fields[datum] = FieldResult(
                edits=tuple(edits),
                source=self.data.sources[datum],
                record=self.data.graph.record_of(datum).ref,
                mentions=mentions,
                coverage=_coverage(evidence),
                candidate=candidate[0] if candidate is not None else None,
                reason=outcome.reason,
                checks=_checks(result, outcome),
                outcome=outcome,
                _origins=origins,
            )

    def finish(self, result: AnonymizerResult) -> BoundResult:
        """Publish the graph's checked final text, never a value joined back from a frame."""
        released: dict[Key, dict[str, str]] = {}
        visible = {d for d, field in self.fields.items() if field.outcome.protected}
        protected = self.projected_text(visible)
        for d, text in protected.items():
            field = self.fields[d]
            if field.candidate != text or not field.outcome.available:
                raise InvalidInputError("Inconsistent protected candidate.")
            released.setdefault(field.source.row_id, {})[field.source.name] = text
        self.accept(set(protected))
        return BoundResult(released, tuple(self.fields.values()), result.session_changes)
