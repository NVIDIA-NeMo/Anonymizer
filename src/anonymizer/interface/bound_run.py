# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute selected fields on the stock graph and publish only verified Record outputs."""

from __future__ import annotations

from array import array
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import cached_property
from inspect import iscoroutinefunction, signature
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeVar

import pandas as pd

from anonymizer.config.anonymizer_config import AnonymizerConfig, TextRecord
from anonymizer.config.options import DetectionOptions
from anonymizer.config.replace_strategies import Annotate, Substitute
from anonymizer.engine.constants import COL_NEEDS_HUMAN_REVIEW, COL_REPLACEMENT_MAP, RECORD_ID_COLUMN
from anonymizer.engine.detection.detect_step import (
    DETECTION_EVIDENCE,
    DetectionEvidence,
    DetectionStage,
    with_unlocated_advisory,
)
from anonymizer.engine.detection.origins import Origin
from anonymizer.engine.detection.result import (
    DetectedSpan,
    DetectionFrame,
    DetectorResult,
    DetectorRow,
)
from anonymizer.engine.edits import Edit
from anonymizer.engine.graph_core.authoring import Datum, Identity, Mention, Operation, RecordRef, Workflow
from anonymizer.engine.graph_core.execution import ProtectionResult, TargetOutcome, _Projection, frame_limits
from anonymizer.engine.graph_core.ports import MENTIONS, TARGET, OperationIO
from anonymizer.engine.graph_core.public_kernel import register_kind
from anonymizer.engine.graph_core.result import Attempt, Reason
from anonymizer.engine.graph_core.session import Session, SubjectKey
from anonymizer.engine.ndd.backend import BackendRun, check_cancelled, run_invocation
from anonymizer.engine.protection_policy import RepeatHandling
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow
from anonymizer.engine.replace.occurrence_plan import Basis, Binding, mention_text
from anonymizer.engine.replace.route import SLOT_USES
from anonymizer.engine.replace.slot_batch import SlotBatch
from anonymizer.engine.rewrite.review import RewriteReceipt, RewriteRound
from anonymizer.interface.binding import (
    AssessmentInput,
    BoundInput,
    Check,
    Detector,
    DetectorInput,
    FieldSource,
    Key,
    Proposal,
    ProposalEntry,
    Proposer,
    _key,
    validate_bound,
)
from anonymizer.interface.errors import InvalidConfigError, InvalidDetectorResultError, InvalidInputError
from anonymizer.interface.observation import ObservedField, _DetectionRows
from anonymizer.interface.results import AnonymizerResult, SessionCallChanges


@dataclass(frozen=True)
class CheckResult:
    """A verifier can deny a check (failed) or raise before answering (raised).
    A raised check reports the exception type without the message. A check without
    usable evidence is unavailable.
    """

    check: str
    status: str
    cause: str = ""


@dataclass(frozen=True, repr=False)
class Association:
    mention: Mention
    status: str
    subject: SubjectKey | None
    basis: str
    reason: str


@dataclass(frozen=True, repr=False)
class Substitution:
    """Origin of one checked use. Primary uses can be committed only when the output releases."""

    mention: Mention
    basis: Basis
    scope: Literal["primary", "local", "composed", "record"]


def _substitutions(
    payload: dict[str, Any] | None, mentions: tuple[Mention, ...], stable: bool
) -> tuple[Substitution, ...]:
    if not payload:
        return ()
    by_span = {(u["start"], u["end"], u["label"]): u["basis"] for u in payload["uses"]}
    local = set(payload.get("local_starts", ()))
    composed = set(payload.get("composed_starts", ()))
    receipts: list[Substitution] = []
    for mention in mentions:
        start = mention.span.start
        basis = by_span[start, mention.span.end, mention.label]
        scope: Literal["primary", "local", "composed", "record"] = "record"
        if stable:
            scope = "composed" if start in composed else "local" if start in local else "primary"
        receipts.append(Substitution(mention, basis, scope))
    return tuple(receipts)


@dataclass(frozen=True, slots=True, repr=False)
class FieldOccurrence:
    """One retained mention and its matching evidence. Only BoundResult.released is for export."""

    mention: Mention
    origins: tuple[Origin, ...]
    detected: tuple[DetectedSpan, ...]
    association: Association | None
    substitution: Substitution | None
    edit: Edit | None


@dataclass(frozen=True, repr=False)
class FieldResult:
    source: FieldSource
    record: RecordRef
    observation: ObservedField
    candidate: str | None
    reason: str
    checks: tuple[CheckResult, ...]
    outcome: TargetOutcome
    assessment: object = None
    rounds: tuple[RewriteRound, ...] = ()
    associations: tuple[Association, ...] = ()
    edits: tuple[Edit, ...] = ()
    substitutions: tuple[Substitution, ...] = ()

    @property
    def mentions(self) -> tuple[Mention, ...]:
        return self.observation.mentions

    @property
    def coverage(self) -> str:
        return self.observation.coverage

    def origins(self, mention: Mention) -> tuple[Origin, ...]:
        """Return the observations actually retained for this source occurrence."""
        return self.observation.origins(mention)

    @cached_property
    def occurrences(self) -> tuple[FieldOccurrence, ...]:
        """Join by the exact field-local interval and label, never by the spelling alone."""
        detected: dict[tuple[int, int, str, str], list[DetectedSpan]] = {}
        for span in self.observation.detected:
            detected.setdefault((span.start, span.end, span.label, span.value), []).append(span)
        associations = {a.mention: a for a in self.associations}
        substitutions = {s.mention: s for s in self.substitutions}
        edits = {(edit.span, edit.label): edit for edit in self.edits}
        return tuple(
            FieldOccurrence(
                m,
                self.origins(m),
                tuple(detected.get((m.span.start, m.span.end, m.label, mention_text(m)), ())),
                associations.get(m),
                substitutions.get(m),
                edits.get((m.span, m.label)),
            )
            for m in self.mentions
        )


if TYPE_CHECKING:
    from anonymizer.interface.rewrite_selection import _Origin


@dataclass(frozen=True, repr=False)
class BoundResult:
    """Only released is for export. Diagnostics can contain original or withheld content.

    Match each graph attempt's target to ``data.datum(row_id, name)``. A succeeded
    verifier operation may still deny a check. Consult that field's checks for its verdict.
    """

    released: dict[Key, dict[str, str]]
    fields: tuple[FieldResult, ...]
    session_changes: SessionCallChanges | None = None
    attempts: tuple[Attempt, ...] = ()
    _index: dict[FieldSource, FieldResult] = field(init=False)
    # Comparison accepts only original SDK results. Keep a reference to the issued
    # target tuple without copying source text or changing the public data fields.
    _rewrite_origin: ClassVar[_Origin | None] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "_index", {f.source: f for f in self.fields})

    def field(self, row_id: Key, name: str) -> FieldResult:
        return self._index[FieldSource(_key(row_id), name)]


_Input = TypeVar("_Input")
_Output = TypeVar("_Output")


def _invoke(callback: Callable[[_Input], _Output], value: _Input) -> _Output:
    """A stage can dispatch several callbacks. Stop even when its last callback cancels."""
    check_cancelled()
    reply = callback(value)
    check_cancelled()
    return reply


class _LocalProposals(LlmReplaceWorkflow):
    """Replace only proposal transport. Packing, retry, guard and verification are unchanged."""

    def __init__(self, data: BoundInput, proposer: Proposer) -> None:
        self.data = data
        self.proposer = proposer

    def _send_slots(self, batch: SlotBatch, *args: Any, **kwargs: Any) -> BackendRun:
        cells = []
        for part in batch.packed.parts:
            request = part.request
            entries = tuple(
                ProposalEntry(
                    alias,
                    shown,
                    tuple(dict.fromkeys(m.label for m in mentions)),
                    tuple(
                        m.span
                        for m in mentions
                        if part.view.read_start <= m.span.start and m.span.end <= part.view.read_end
                    ),
                )
                for alias, (_, mentions, shown) in request.entries.items()
            )
            reply = _invoke(
                self.proposer, Proposal(replace(self.data.sources[request.target]), entries, request.attempt)
            )
            if not isinstance(reply, Mapping):
                raise InvalidInputError("A proposer must return a mapping from aliases to strings.")
            items = []
            for key, value in reply.items():
                if type(key) is not str or key not in request.entries or type(value) is not str:
                    raise InvalidInputError("A proposal must use a requested alias and a string value.")
                items.append({"id": key, "synthetic": value})
            cells.append({"replacements": items})
        frame = batch.frame.copy()
        frame[COL_REPLACEMENT_MAP] = cells
        return BackendRun(frame, [], tuple(range(len(frame))), 0)


def _checks(result: ProtectionResult, outcome: TargetOutcome) -> tuple[CheckResult, ...]:
    evidence = {r.check: r for r in outcome.reasons if r.check}
    for r in outcome._interrupted:
        if r.code != "passed" or (result.consistent and r.check not in evidence):
            evidence[r.check] = r
    default = "passed" if outcome.terminal == "success" and result.consistent else "unavailable"
    return (
        *(
            CheckResult(name, evidence[name].code, evidence[name].cause)
            if name in evidence
            else CheckResult(name, default)
            for name in result.prepared.workflow.requires
        ),
        *(CheckResult(a.check, a.status, a.cause) for a in outcome.advisories),
    )


@dataclass(frozen=True)
class _Report:
    value: object
    observation: ObservedField
    evidence: DetectionEvidence


_REPORT = OperationIO("report", register_kind("field-assessment", _Report))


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
        config: AnonymizerConfig | None,
        session: Session | None,
        detector: Detector | None,
        proposer: Proposer | None,
        *,
        observing: bool = False,
    ) -> None:
        stable = session if session is not None and session.mode.stable_replacements else None
        super().__init__(data.graph, stable)
        self.validate(data, config, detector, proposer, observing=observing)
        self.data = data
        self._assessing = config is None and not observing
        self._detection: _DetectionRows | None = None
        self.detector = detector
        self.workflow = _LocalProposals(data, proposer) if proposer is not None else None
        self._accepted_by_target: dict[Datum, list[Identity]] = {}
        for identity in data._accepted:
            self._accepted_by_target.setdefault(identity.target, []).append(identity)
        self.associations: dict[Mention, Association] = {}
        self.fields: dict[Datum, FieldResult] = {}
        self.receipts: tuple[RewriteReceipt, ...] = ()
        self.substitute = config.replace if config and isinstance(config.replace, Substitute) else None
        self.rewrite = config.rewrite if config else None
        self.rewrite_detection: tuple[DetectionOptions, object] | None = None

    @staticmethod
    def validate(
        data: BoundInput,
        config: AnonymizerConfig | None,
        detector: Detector | None,
        proposer: Proposer | None,
        *,
        observing: bool = False,
    ) -> None:
        validate_bound(data)
        for callback in (detector, proposer):
            if callback is not None:
                _require_unary(callback)
        if config is not None and isinstance(config.replace, Annotate):
            raise InvalidConfigError("Bound protection requires Redact, Hash, Substitute or Rewrite.")
        if not (config and isinstance(config.replace, Substitute)) and (
            proposer is not None
            or (not observing and (data.graph.identities or data._directory is not None or data._require_bound))
        ):
            raise InvalidConfigError("Identity resolution and a custom proposer require Substitute.")

    @property
    def projection(self) -> _Projection:
        return self

    @property
    def records(self) -> list[TextRecord]:
        return [TextRecord(id=str(i), text=d.text) for i, d in enumerate(self.graph.targets)]

    def detect(self, frame: pd.DataFrame) -> DetectorResult:
        assert self.detector is not None
        rows = []
        for identifier, d in zip(frame[RECORD_ID_COLUMN], self.graph.targets, strict=True):
            spans = _invoke(self.detector, DetectorInput(replace(self.data.sources[d]), d.text))
            # Validate before conversion so an empty string or mapping cannot become a successful empty answer.
            if not isinstance(spans, Sequence) or isinstance(
                spans, (str, bytes, bytearray, memoryview, array, Mapping, Set, Iterator)
            ):
                raise InvalidDetectorResultError("A field detector must return a sequence of spans.")
            rows.append(DetectorRow(identifier, tuple(spans)))
        return DetectorResult(tuple(rows))

    def record_detection(self, source: pd.DataFrame, result: DetectionFrame) -> None:
        self._detection = _DetectionRows(tuple(source[RECORD_ID_COLUMN]), result)

    def resolve(self, mention: Mention, binding: Binding) -> Binding:
        """An about key authorizes matching. It never disambiguates two owners of the same name."""
        basis = "unbound"
        if binding.status != "unbound":
            accepted = self._accepted_by_target.get(mention.datum, ())
            basis = "accepted" if any(i.covers(mention) for i in accepted) else "declared"
        elif self.data._directory is not None:
            value = mention_text(mention)
            owners = self.data._directory.get((mention.label, value), frozenset())
            if mention.label in ("first_name", "last_name", "full_name"):
                owners = owners | self.data._directory.get(("name", value), frozenset())
            if owners:
                basis = "directory"
                about = self.data._about[self.data.sources[mention.datum].row_id]
                if len(owners) > 1:
                    binding = Binding("unresolved", reason="ambiguous")
                elif about not in owners:
                    binding = Binding("unresolved", reason="unauthorized")
                else:
                    binding = Binding("bound", subject=about)
        if self.data._require_bound and binding.status != "bound":
            binding = Binding(
                "unresolved", reason=binding.reason or "identity_required", record=self.graph.record_of(mention.datum)
            )
        self.associations[mention] = Association(mention, binding.status, binding.subject, basis, binding.reason)
        return binding

    def _identity_holds(self) -> dict[Datum, tuple[Datum, ...]]:
        """Share one ordered tuple of actual blockers among the siblings they held."""
        if not self.data._require_bound:
            return {}
        blockers = {m.datum for m, link in self.associations.items() if link.status == "unresolved"}
        holds = {}
        for record in {self.graph.record_of(d) for d in blockers}:
            causes = tuple(d for d in record.members if d in blockers)
            holds.update((d, causes) for d in record.members if d not in blockers)
        return holds

    def capture(self, result: ProtectionResult, session: Session) -> None:
        super().capture(result, session)
        self.attempts = result.attempts
        holds = self._identity_holds()
        # On cancellation or a raising detector the graph still finalizes its failed targets.
        # No returned detector evidence exists. Preserve the original failure.
        rows = self._detection or _DetectionRows(tuple(str(i) for i in range(len(result.targets))), None)
        for position, (datum, outcome) in enumerate(zip(result.targets, result.outcomes, strict=True)):
            report = result.value(datum, _REPORT) if self._assessing else None
            mentions = report.observation.mentions if report else result.value(datum, MENTIONS) or ()
            evidence = report.evidence if report else result.value(datum, DETECTION_EVIDENCE)
            if evidence is not None:
                outcome = with_unlocated_advisory(outcome, evidence)
                # Only a detected sibling skipped at the map step inherits the Record's
                # denial. Preserve the kernel attempt and any independent detector failure.
                if datum in holds and outcome.reason == "missing_output":
                    outcome = replace(outcome, reasons=(Reason("withheld"),), withheld_by=holds[datum])
            links = tuple(self.associations[m] for m in mentions if m in self.associations)
            reason = next((link.reason for link in links if link.reason), outcome.reason)
            source = self.data.sources[datum]
            candidate = self.candidates.get(datum)
            self.fields[datum] = FieldResult(
                source=source,
                record=self.data.graph.record_of(datum).ref,
                observation=report.observation
                if report is not None
                else rows.field(position, source, mentions, evidence, outcome.reason, result=True),
                candidate=candidate[0] if candidate is not None and report is None else None,
                reason=reason,
                checks=_checks(result, outcome),
                outcome=outcome,
                associations=links,
                assessment=report.value if report else None,
                substitutions=_substitutions(result.value(datum, SLOT_USES), mentions, session.mode.stable_replacements)
                if self.substitute and outcome.protected
                else (),
            )

    def finish(self, result: AnonymizerResult) -> BoundResult:
        """Publish the graph's checked final text, never a value joined back from a frame."""
        if self.rewrite is not None:
            for target, receipt in zip(self.graph.targets, self.receipts, strict=True):
                if receipt.target is not target:
                    raise InvalidInputError("Unexpected Rewrite receipt.")
                current = self.fields[target]
                self.fields[target] = replace(
                    current,
                    outcome=receipt.outcome,
                    reason=receipt.outcome.reason,
                    candidate=current.candidate if receipt.outcome.available else None,
                    rounds=receipt.rounds,
                )
        elif result._occurrence_edits:
            for d, edits in zip(self.candidates, result._occurrence_edits, strict=True):
                self.fields[d] = replace(self.fields[d], edits=edits)
        released: dict[Key, dict[str, str]] = {}
        visible = {d for d, field in self.fields.items() if field.outcome.protected}
        protected = self.projected_text(visible)
        for d, text in protected.items():
            field = self.fields[d]
            if field.candidate != text or not field.outcome.available:
                raise InvalidInputError("Inconsistent protected candidate.")
            released.setdefault(field.source.row_id, {})[field.source.name] = text
        changes = self.accept(set(protected))
        if result.session_changes is not None:
            result.session_changes = result.session_changes._projected(changes)
        output = BoundResult(released, tuple(self.fields.values()), result.session_changes, self.attempts)
        if self.rewrite is not None and self.rewrite_detection is not None:
            from anonymizer.interface.rewrite_selection import _Origin

            options, workflow = self.rewrite_detection
            review = result.trace_dataframe.get(COL_NEEDS_HUMAN_REVIEW)
            origin = _Origin(
                output,
                self.data,
                self.rewrite,
                options,
                self.detector if self.detector is not None else workflow,
                getattr(self.stock, "verifiers", ()),
                None if review is None or review.isna().any() else bool(review.any()),
            )
            object.__setattr__(output, "_rewrite_origin", origin)
        return output

    def assess(
        self, frame: pd.DataFrame, detect: Callable[[pd.DataFrame], DetectionFrame], check: Check
    ) -> BoundResult:
        """Read only detection evidence. No generation, release or Session operation."""
        _require_unary(check)

        positions = {datum: i for i, datum in enumerate(self.graph.targets)}

        def observe(source: pd.DataFrame) -> DetectionFrame:
            result = detect(source)
            self.record_detection(source, result)
            return result

        def inspect(target: Datum, mentions: tuple[Mention, ...], evidence: DetectionEvidence) -> _Report:
            source = self.data.sources[target]
            assert self._detection is not None
            item = self._detection.field(positions[target], source, mentions, evidence, result=True)
            # The assessment and result use the same verdict. The callback may
            # retain its input, so it receives its own copy of diagnostic values.
            view = replace(
                item,
                source=replace(source),
                detected=deepcopy(item.detected),
                _origins=MappingProxyType({m: deepcopy(reads) for m, reads in item._origins.items()}),
            )
            supplied = AssessmentInput(replace(source), mentions, item.coverage, target.text, _observation=view)
            return _Report(_invoke(check, supplied), item, evidence)

        operation = Operation("assess", inspect, (TARGET, MENTIONS, DETECTION_EVIDENCE), (_REPORT,))
        stage = DetectionStage.bind(frame, observe, self.graph, repeats=RepeatHandling.RELEASE)
        workflow = Workflow("inspect", (stage.operation, operation), release="annotation")
        limits = frame_limits(self.graph, workflow)
        with self.collecting():
            run_invocation(self.graph, workflow, limits)
        return BoundResult({}, tuple(self.fields.values()), attempts=self.attempts)
