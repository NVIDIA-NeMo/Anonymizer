# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit, process-local detection evidence for bound fields and trace leaves."""

from __future__ import annotations

from copy import deepcopy
from types import MappingProxyType
from typing import cast

from anonymizer.engine.detection.detect_step import (
    DetectionEvidence,
)
from anonymizer.engine.detection.origins import Origin
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.graph_core.authoring import Mention
from anonymizer.engine.ndd.failed_record import FailedRecord
from anonymizer.engine.schemas.detection import ObservationRef
from anonymizer.interface.binding import ObservedField as ObservedField
from anonymizer.interface.binding import (
    _Location,
    _Status,
)


class _DetectionRows:
    """Locate a returned contribution by its input position, including failed and omitted rows."""

    def __init__(self, ids: tuple[str, ...], raw: DetectionFrame | None) -> None:
        self.ids = ids
        self.failures = {failure.record_id: failure for failure in raw.failed_records} if raw else {}
        self.omitted = raw.omitted_ids if raw else frozenset()
        self.contributions = raw.contributions if raw else {}

    def field(
        self,
        position: int,
        source: _Location,
        mentions: tuple[Mention, ...],
        evidence: DetectionEvidence | None,
        reason: str = "",
        *,
        result: bool = False,
    ) -> ObservedField:
        identifier = self.ids[position]
        contribution = self.contributions.get(position)
        declared = deepcopy(contribution.declared) if contribution else ()
        failure = self.failures.get(identifier)
        if failure or evidence is None:
            failure = deepcopy(failure) if failure else FailedRecord(identifier, "detect", reason)
            state: _Status = "omitted" if identifier in self.omitted else "failed"
            evidence, mentions = None, ()
        else:
            state = cast(_Status, evidence.status.value)

        # Copy only the supporting reads, preserving the graph's target handles.
        refs = {(i, j, label): reads for i, j, label, reads in evidence.origins} if evidence else {}
        origins = {m: deepcopy(refs.get((m.span.start, m.span.end, m.label), ())) for m in mentions}
        if declared and mentions:
            by_site = {(m.span.start, m.span.end, m.label, m.text): m for m in mentions}
            for index, span in enumerate(declared):
                mention = by_site.get((span.start, span.end, span.label, span.value))
                if mention is not None:
                    ref = ObservationRef(detection_result_id=f"structured-{identifier}", observation_id=str(index))
                    origins[mention] = (*origins[mention], Origin(ref, stage="structured"))
        return ObservedField(
            deepcopy(source),
            state,
            mentions,
            reason=failure.reason if failure else "",
            failure=failure,
            unlocated_count=evidence.unlocated.pairs if evidence and evidence.unlocated else 0,
            reported=evidence.reported if evidence else (),
            declared=declared,
            detected=deepcopy(contribution.detected) if contribution else (),
            # Ordinary result diagnostics stay pickleable.
            _origins=origins if result else MappingProxyType(origins),
        )
