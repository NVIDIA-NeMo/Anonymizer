# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Invocation-local Rewrite history. Resolve rows through the private DataDesigner source keys."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from numbers import Integral
from typing import TYPE_CHECKING, Any, Literal

from anonymizer.config.anonymizer_config import Rewrite
from anonymizer.config.entity_labels import label_keys, normalize_entity_label
from anonymizer.config.rewrite import EvaluationCriteria
from anonymizer.config.rewrite_review import RewriteFinding, RewriteReview
from anonymizer.engine.cells import normalize_payload, to_python
from anonymizer.engine.constants import (
    COL_ANY_HIGH_LEAKED,
    COL_LEAKAGE_MASS,
    COL_PRIVACY_ITEMS_OMITTED,
    COL_PRIVACY_QA_REANSWER,
    COL_REWRITTEN_TEXT,
    COL_UTILITY_SCORE,
    COL_WEIGHTED_LEAKAGE_RATE,
)
from anonymizer.engine.detection.detect_step import RowNormalization
from anonymizer.engine.graph_core.authoring import Datum
from anonymizer.engine.graph_core.execution import TargetOutcome
from anonymizer.engine.graph_core.span import Span
from anonymizer.engine.ndd._source_frame import source_ordinal
from anonymizer.engine.ndd.backend import check_cancelled
from anonymizer.engine.ndd.model_response import no_response
from anonymizer.engine.rewrite.findings import needs_repair
from anonymizer.engine.row_partitioning import ROW_ORDER_COL

if TYPE_CHECKING:
    from anonymizer.engine.rewrite.evaluate import PrivacyAttempt


@dataclass(frozen=True, slots=True)
class ReviewScope:
    target: Datum
    selected: tuple[Span, ...] = ()
    preserved: tuple[Span, ...] = ()
    complete: bool = True

    @classmethod
    def from_detection(cls, target: Datum, row: RowNormalization, preserve: set[str]) -> ReviewScope:
        selected, preserved = [], []
        located = set()
        for entity in row.entities.entities:
            span = Span(entity.start_position, entity.end_position)
            if (label := normalize_entity_label(entity.label)) in preserve:
                preserved.append(span)
                located.add((entity.value, label))
            else:
                selected.append(span)
        complete = all(
            (value, label) in located for value, labels in row.effective for label in label_keys(labels) & preserve
        )
        if row.unlocated and label_keys(row.unlocated.labels) & preserve:
            complete = False
        return cls(target, tuple(sorted(selected)), tuple(sorted(preserved)), complete)


@dataclass(frozen=True, slots=True, repr=False)
class RewriteRound:
    revision: int
    candidate: str
    checks: tuple[tuple[str, bool | None], ...]
    privacy: tuple[PrivacyAttempt, ...]
    finding: RewriteFinding | None
    finding_status: str | None
    attempts_left: int

    @property
    def requests_repair(self) -> bool:
        return self.finding_status == "fail" and self.finding is not None and self.finding.repair


@dataclass(frozen=True, slots=True)
class RewriteReceipt:
    target: Datum
    rounds: tuple[RewriteRound, ...]
    outcome: TargetOutcome


def _scalar(value: object) -> object:
    if no_response(value):
        return None
    native = to_python(value)
    # Equality alone aliases False and numeric zero.
    return type(native), native


def _repair_inputs(row: Mapping[str, Any]) -> tuple[object, ...]:
    return tuple(_scalar(row.get(column)) for column in (COL_ANY_HIGH_LEAKED, COL_LEAKAGE_MASS, COL_UTILITY_SCORE))


@dataclass(frozen=True, slots=True, repr=False)
class _Evidence:
    """The assessed verdict and scalar inputs, allowing DD's JSON and missing-cell round trips."""

    repair_inputs: tuple[object, ...]
    privacy: object
    omitted: object
    weighted_rate: object

    @classmethod
    def read(cls, row: Mapping[str, Any]) -> _Evidence:
        value = row.get(COL_PRIVACY_QA_REANSWER)
        return cls(
            _repair_inputs(row),
            None if no_response(value) else normalize_payload(value),
            _scalar(row.get(COL_PRIVACY_ITEMS_OMITTED)),
            _scalar(row.get(COL_WEIGHTED_LEAKAGE_RATE)),
        )

    def covers(self, attempts: tuple[PrivacyAttempt, ...]) -> bool:
        """Every scored question has a verdict, or the omission marker must remain set."""
        if self.privacy is None:
            return True  # no privacy response is withheld independently
        if not isinstance(self.privacy, dict) or not isinstance(answers := self.privacy.get("answers"), list):
            return False
        latest = {a.question: a for a in attempts}
        omitted = any(a.status != "valid" for a in latest.values())
        if self.omitted != (bool, omitted):
            return False
        for answer in answers:
            if not isinstance(answer, dict) or type(question := answer.get("id")) is not int:
                return False
            turn = latest.pop(question, None)
            if turn is None or not turn.scored(answer.get("answer"), answer.get("confidence")):
                return False
        return not latest


@dataclass(slots=True, repr=False)
class _Decision:
    """Only the current candidate can authorize one repair and its subsequent evaluation."""

    evidence: _Evidence
    repair: Literal["model", "local"] | None
    claimed: bool = False
    next_candidate: str | None = None


def local_review(config: Rewrite | None) -> bool:
    """A declared evaluator adds its own required check on the final candidate."""
    return config is not None and config.evaluator is not None


class ReviewRun:
    """One history per invocation. Rows from a repair subset retain their detection ordinal.

    The privacy column precedes metrics, and the decision precedes the next repair of that row.
    Other rows can run concurrently. No user callable or source object becomes a model parameter.
    """

    def __init__(
        self,
        evaluation: EvaluationCriteria,
        checks: Callable[[Mapping[str, Any]], tuple[tuple[str, bool | None], ...]],
        config: Rewrite | None = None,
    ) -> None:
        self.config = config
        self.evaluation = evaluation
        self.checks = checks
        self.scopes: dict[int, ReviewScope] = {}
        self._pending: dict[tuple[int, int], tuple[str, tuple[PrivacyAttempt, ...]]] = {}
        self._latest: dict[int, _Decision] = {}
        self._invalid: set[int] = set()
        self._rounds: dict[int, list[RewriteRound]] = {}

    @property
    def local(self) -> bool:
        return local_review(self.config)

    def observed(self, order: int) -> bool:
        return order in self._latest or order in self._invalid or (order, 0) in self._pending

    @staticmethod
    def order(row: Mapping[str, Any]) -> int:
        order = source_ordinal(row)
        # Direct column callers can supply the host ordinal on their own rows.
        return int(row[ROW_ORDER_COL]) if order is None else order

    def record_privacy(self, order: int, revision: int, candidate: str, attempts: tuple[PrivacyAttempt, ...]) -> None:
        if (
            type(revision) is not int
            or (order, revision) in self._pending
            or revision != len(self._rounds.get(order, ()))
        ):
            self._invalid.add(order)
            return
        self._pending[order, revision] = candidate, attempts

    def _judge(self, order: int, candidate: str, revision: int) -> tuple[RewriteFinding | None, str | None]:
        if self.config is None or self.config.evaluator is None:
            return None, None
        scope = self.scopes[order]
        if not scope.complete:
            return None, "unavailable"
        if self.config.preserve and not scope.preserved:
            return None, None
        view = RewriteReview(scope.target, candidate, revision, scope.selected, scope.preserved)
        check_cancelled()
        try:
            finding = self.config.evaluator(view)
            if type(finding) is not RewriteFinding:
                return None, "unavailable"
            if not view.accepts(finding):
                previous = next((r.finding for r in self.history(order) if r.finding is finding), None)
                return previous, "stale"
        except Exception:
            return None, "unavailable"
        finally:
            check_cancelled()
        return finding, "unavailable" if finding.satisfied is None else "pass" if finding.satisfied else "fail"

    def observe(self, order: int, row: Mapping[str, Any], revision: int, *, generated: bool = False) -> bool:
        """Retain the stock decision and ask the local rule exactly once for this candidate."""
        candidate = row.get(COL_REWRITTEN_TEXT)
        if not isinstance(candidate, str) or type(revision) is not int:
            self._invalid.add(order)
            return False
        history = self._rounds.setdefault(order, [])
        evidence = _Evidence.read(row)
        # An unchanged passthrough or a saved initial evaluation may be supplied directly.
        # Every generated candidate, including any repair, requires its own privacy turn.
        pending = self._pending.pop((order, revision), None)
        attempts = pending[1] if pending is not None else ()
        if (
            order in self._invalid
            or (pending is None and (generated or revision != 0))
            or (pending is not None and (pending[0] != candidate or not evidence.covers(attempts)))
            or revision != len(history)
            or revision > self.evaluation.max_repair_iterations
            or (revision and self._latest[order].next_candidate != candidate)
        ):
            self._invalid.add(order)
            return False
        finding, status = self._judge(order, candidate, revision)
        item = RewriteRound(
            revision,
            candidate,
            self.checks(row),
            attempts,
            finding,
            status,
            self.evaluation.max_repair_iterations - revision,
        )
        history.append(item)
        repair: Literal["model", "local"] | None = "model" if needs_repair(row, self.evaluation) else None
        if item.requests_repair and finding is not None:
            if self.config is not None and self.config.repair is not None:
                repair = "local"
            elif not finding.name_matches:
                # The model can restore preserved content. A name check on its own only withholds.
                repair = "model"
        self._latest[order] = _Decision(evidence, repair)
        return repair is not None

    def claim(self, order: int, revision: int, row: Mapping[str, Any]) -> tuple[RewriteRound, _Decision] | None:
        """The schedule may request a repair. Only this exact evaluated candidate can spend one."""
        item = self.current(order, revision, row[COL_REWRITTEN_TEXT])
        if item is None or not item.attempts_left:
            return None
        decision = self._latest[order]
        if decision.repair is None or decision.evidence.repair_inputs != _repair_inputs(row):
            return None
        decision.claimed = True
        return item, decision

    def matches(self, order: int, revision: object, row: Mapping[str, Any]) -> bool:
        """Reconcile the final frame with the candidate that actually received the verdict."""
        current = self.current(order, revision, row[COL_REWRITTEN_TEXT])
        if current is None:
            return False
        projected = _Evidence.read(row)
        # Dict equality aliases question 1 with True or 1.0. Check the projected
        # questions and scored verdicts against the original typed turns as well.
        return self._latest[order].evidence == projected and (not current.privacy or projected.covers(current.privacy))

    def complete_checks(self, order: int, applied: Callable[[str], bool | None]) -> None:
        """Join replacement checks only when the original source and disposition are both in scope."""
        for index, item in enumerate(self._rounds.get(order, ())):
            checks = tuple(
                (name, applied(item.candidate) if name == "replacements_applied" else value)
                for name, value in item.checks
            )
            self._rounds[order][index] = replace(item, checks=checks)

    def history(self, order: int) -> tuple[RewriteRound, ...]:
        return tuple(self._rounds.get(order, ()))

    def current(self, order: int, revision: object, candidate: str) -> RewriteRound | None:
        history = self._rounds.get(order)
        if (
            not isinstance(revision, Integral)
            or isinstance(revision, bool)
            or not history
            or order in self._invalid
            or self._latest[order].claimed
            or history[-1].revision != revision
            or history[-1].candidate != candidate
        ):
            return None
        return history[-1]

    def repair(self, current: RewriteRound) -> str | None:
        """A local repair consumes only the candidate, its own finding and the remaining attempts."""
        assert self.config is not None and self.config.repair is not None
        if not current.requests_repair or current.finding is None:
            return None
        check_cancelled()
        try:
            text = self.config.repair(current.candidate, current.finding, current.attempts_left - 1)
            if type(text) is str and text.strip():
                text.encode("utf-8")
                return text
        except Exception:
            pass
        finally:
            check_cancelled()
        return None
