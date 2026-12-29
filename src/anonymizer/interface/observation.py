# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit, process-local detection evidence for bound fields and trace leaves."""

from __future__ import annotations

import hashlib
import json
import weakref
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import InitVar, dataclass, field, replace
from types import MappingProxyType
from typing import Literal, NoReturn, cast, final

import pandas as pd

from anonymizer.config.anonymizer_config import Detect
from anonymizer.config.options import DetectionOptions, RunContext
from anonymizer.config.regex import RegexRule
from anonymizer.config.validator import EntityValidator
from anonymizer.engine.constants import COL_TEXT, RECORD_ID_COLUMN
from anonymizer.engine.detection.detect_step import (
    DETECTION_EVIDENCE,
    DetectionEvidence,
    DetectionStage,
)
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.detection.origins import Origin
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.graph_core.authoring import Datum, Mention, Workflow
from anonymizer.engine.graph_core.execution import frame_limits
from anonymizer.engine.graph_core.ports import MENTIONS
from anonymizer.engine.ndd.backend import check_cancelled, run_invocation
from anonymizer.engine.ndd.failed_record import FailedRecord
from anonymizer.engine.protection_policy import RepeatHandling
from anonymizer.engine.schemas.detection import ObservationRef
from anonymizer.interface.binding import (
    BoundInput,
    Detector,
    FieldSource,
    Key,
    Plan,
    _key,
    _Location,
    _Status,
    validate_bound,
)
from anonymizer.interface.binding import ObservedField as ObservedField
from anonymizer.interface.errors import InvalidConfigError
from anonymizer.interface.trace_records import Binding, Path, TraceInput, _validate_selection

_Source = BoundInput | TraceInput
_ISSUER = object()
_INSPECT = object()


@final
@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Observation:
    """One detector response, reusable only with the same source, policy and detector.

    Inspect fields in source order, or select a bound field or processed trace leaf by its original
    coordinates. The inspection values may contain source text. They confer no permission to release it.
    """

    _issuer: InitVar[object]
    fields: tuple[ObservedField, ...]
    producer: Literal["workflow", "callback"]
    _read: Callable[
        [_Source, Detect, Detector | None, object, RunContext | None, pd.DataFrame | None], DetectionFrame | None
    ]

    _index: Mapping[_Location, ObservedField] = field(init=False)

    def __post_init__(self, _issuer: object) -> None:
        if _issuer is not _ISSUER:
            raise TypeError("Create observations with Anonymizer.observe().")
        object.__setattr__(self, "_index", MappingProxyType({item.source: item for item in self.fields}))

    def __reduce__(self) -> NoReturn:
        raise TypeError("Observations are process-local.")

    def field(self, row_id: Key, name: str) -> ObservedField:
        """Look up one selected field by row ID and column name."""
        return self._at(FieldSource(_key(row_id), name))

    def leaf(self, position: int, path: Path) -> ObservedField:
        """Look up a processed string by trace position and original JSON path."""
        if type(position) is not int or type(path) is not tuple or any(type(i) not in (int, str) for i in path):
            raise KeyError("Invalid trace coordinates.")
        return self._at((position, path))

    def _at(self, source: _Location) -> ObservedField:
        if (item := self._index.get(source)) is None:
            raise KeyError("Unknown observation source.")
        return item


def _source_key(source: _Source) -> object:
    if isinstance(source, BoundInput):
        return validate_bound(source, snapshot=True)
    # Explicit trace plans copy the JSON tree. Bind its exact traversal order and scalar types
    # without retaining another copy of unrelated, preserved or discarded data.
    _validate_selection(source)
    try:
        payload = json.dumps(source.traces, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError, RecursionError):
        raise InvalidConfigError("Expected JSON trace data.") from None
    return (
        hashlib.sha256(payload.encode("utf-8", "surrogatepass")).digest(),
        frozenset(source.dispositions.items()),
        source._json_paths,
        source._spans,
    )


def _model_settings(context: RunContext | None, workflow: object) -> object:
    if context is None:
        return None
    # A custom detector can use every selector in RunContext to decide what to mark.
    stock = (
        type(workflow) is EntityDetectionWorkflow
        and getattr(workflow.run, "__func__", None) is EntityDetectionWorkflow.run
    )
    selectors = context.models.detection if stock else context.models
    # Compare the settings visible to the detector without retaining model parameters.
    try:
        blobs = (m.model_dump_json(round_trip=True).encode() for m in context.model_configs)
        return selectors.model_dump_json(), tuple(hashlib.sha256(blob).digest() for blob in blobs)
    except ValueError:
        raise InvalidConfigError("Cannot identify the detection model settings.") from None


def _producer_ref(producer: object) -> Callable[[], object | None]:
    # A live observation need not keep the entire model runtime alive.
    try:
        return weakref.ref(producer)
    except TypeError:
        return lambda: producer


def _validators(detect: Detect) -> tuple[object, ...]:
    return (detect.validator if isinstance(detect.validator, EntityValidator) else None,) + tuple(
        r.validator if isinstance(r, RegexRule) and callable(r.validator) else None for r in detect.regex_rules
    )


def same_policy(policy: Detect, config: Detect, options: DetectionOptions | None = None) -> bool:
    """Callables are identity-bound. Compare resolved defaults at the point of use."""
    if not isinstance(policy, Detect) or not isinstance(config, Detect):
        return False
    original, supplied = _validators(policy), _validators(config)
    return (
        len(original) == len(supplied)
        and all(a is b for a, b in zip(original, supplied))
        and config == policy
        and config.resolve() == (policy.resolve() if options is None else options)
    )


def _frame_copy(result: DetectionFrame) -> DetectionFrame:
    """Pandas deep copies the column buffers but shares mutable Python cells."""
    frame = result.dataframe.copy(deep=True)
    frame.index = frame.index.copy(deep=True)
    frame.columns = frame.columns.copy(deep=True)
    for name in frame.select_dtypes(include="object"):
        frame[name] = deepcopy(frame[name].to_numpy())
    return replace(
        result,
        dataframe=frame,
        failed_records=deepcopy(result.failed_records),
        contributions=deepcopy(result.contributions),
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


def create_observation(
    source: _Source,
    detect: Detect,
    detector: Detector | None,
    workflow: object,
    frame: pd.DataFrame | None,
    detection: Callable[[pd.DataFrame], DetectionFrame] | None,
    *,
    binding: Binding | None = None,
    context: RunContext | None = None,
) -> Observation:
    """Admit the detector alone. Save the answer before the consumer-specific span fold."""
    check_cancelled()
    locations: Mapping[Datum, _Location]
    if isinstance(source, BoundInput):
        graph, locations = source.graph, source.sources
    elif binding is not None:
        graph, locations = binding.detection_graph(), binding.targets
    else:
        raise InvalidConfigError("Expected a trace binding.")
    key = deepcopy(_source_key(source))
    policy = detect._snapshot()
    options = policy.resolve()
    using_workflow = detector is None
    producer = _producer_ref(workflow if detector is None else detector)
    settings = _model_settings(context, workflow) if using_workflow else None
    reply: DetectionFrame | None = None
    ids: tuple[str, ...] = ()
    texts = tuple(d.text for d in graph.targets)
    fields: tuple[ObservedField, ...] = ()
    if graph.targets:
        if frame is None or detection is None:
            raise InvalidConfigError("Expected a detection input.")
        ids = tuple(frame[RECORD_ID_COLUMN])

        def capture(rows: pd.DataFrame) -> DetectionFrame:
            nonlocal reply
            answer = detection(rows)
            reply = _frame_copy(answer)
            return replace(answer, include_origins=True)

        stage = DetectionStage.bind(frame, capture, graph, repeats=RepeatHandling.RELEASE)
        program = Workflow("observe", (stage.operation,), release="annotation")
        result = run_invocation(graph, program, frame_limits(graph, program))
        rows = _DetectionRows(ids, stage.state.detection.frame)
        fields = tuple(
            rows.field(
                pos, locations[d], result.value(d, MENTIONS) or (), result.value(d, DETECTION_EVIDENCE), outcome.reason
            )
            for pos, (d, outcome) in enumerate(zip(graph.targets, result.outcomes, strict=True))
        )

    def read(
        data: _Source,
        config: Detect,
        callback: Detector | None,
        runner: object,
        current: RunContext | None,
        rows: pd.DataFrame | None,
    ) -> DetectionFrame | None:
        check_cancelled()
        # A declaration has no configured runtime. Only execution can authorize a replay.
        declared_only = using_workflow and runner is _INSPECT and rows is None
        supplied = runner if callback is None else callback
        if (callback is None) != using_workflow or (not declared_only and producer() is not supplied):
            raise InvalidConfigError("The observation requires the same detector.")
        if using_workflow and not declared_only and _model_settings(current, runner) != settings:
            raise InvalidConfigError("The observation requires the original detection model settings.")
        if not same_policy(policy, config, options):
            raise InvalidConfigError("The observation requires the same detection policy.")
        if _source_key(data) != key:
            raise InvalidConfigError("The observation requires the original ordered sources.")
        if rows is None:
            return None
        if reply is None or tuple(rows[RECORD_ID_COLUMN]) != ids or tuple(rows[COL_TEXT]) != texts:
            raise InvalidConfigError("The observation does not match the issued input rows.")
        return _frame_copy(reply)

    # Only traces omit blanks from detection. Their remaining targets retain traversal order.
    if len(fields) != len(locations):
        heard = iter(fields)
        fields = tuple(next(heard) if d.text.strip() else ObservedField(loc, "blank") for d, loc in locations.items())
    check_cancelled()
    return Observation(_ISSUER, fields, "workflow" if detector is None else "callback", read)


def inspect_observation(observation: Observation, plan: Plan[BoundInput]) -> None:
    """Check the issuer, ordered sources and declared detector without loading or invoking a client."""
    validate_observation(observation, plan.data, plan.detect, plan.detector, _INSPECT)


def validate_observation(
    observation: Observation,
    source: _Source,
    detect: Detect,
    detector: Detector | None,
    workflow: object,
    *,
    context: RunContext | None = None,
) -> None:
    """Check compatibility before submission, including calls with no detectable trace leaves."""
    if type(observation) is not Observation:
        raise InvalidConfigError("Expected an Observation.")
    observation._read(source, detect, detector, workflow, context, None)


def reuse_observation(
    observation: Observation,
    source: _Source,
    detect: Detect,
    detector: Detector | None,
    workflow: object,
    frame: pd.DataFrame,
    *,
    context: RunContext | None = None,
) -> DetectionFrame:
    """Recheck the physical placement and give each consumer isolated raw claims and diagnostics."""
    replay = observation._read(source, detect, detector, workflow, context, frame)
    if replay is None:
        raise InvalidConfigError("Expected a detection input.")
    return replay
