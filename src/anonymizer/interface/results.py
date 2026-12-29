# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum

import pandas as pd

from anonymizer.config.anonymizer_config import DetectionScope
from anonymizer.config.replace_strategies import Annotate, Hash, ReplaceMethod
from anonymizer.config.rewrite import PrivacyGoal
from anonymizer.engine.constants import (
    COL_FINAL_ENTITIES,
    COL_REPLACEMENT_MAP,
    COL_SENSITIVITY_DISPOSITION,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.edits import Edit, Edits
from anonymizer.engine.graph_core.execution import TargetOutcome
from anonymizer.engine.graph_core.session import SessionChanges, normalize
from anonymizer.engine.ndd.adapter import FailedRecord
from anonymizer.engine.protection_policy import ReviewFinding, findings_of
from anonymizer.engine.replace.inserted_labels import label_rule, label_spans, label_spans_for_edits
from anonymizer.engine.replace.llm_replace_workflow import is_placeholder
from anonymizer.engine.rewrite.rewrite_workflow import rewrite_leftovers
from anonymizer.engine.row_partitioning import cell_text, source_positions
from anonymizer.engine.schemas import EntitiesSchema
from anonymizer.engine.value_matching import Leftover, MatchMode, count_values, entity_spans
from anonymizer.interface.display import _normalize_replacement_map, render_record_html


@dataclass(frozen=True)
class SessionCallChanges:
    """What one call did to its stable Session; placeholders are those the call minted, by cause."""

    added: int = 0
    reused: int = 0
    revised: int = 0
    ignored: int = 0
    fallbacks: int = 0
    placeholders_protected: int = 0
    placeholders_taken: int = 0
    placeholders_session: int = 0
    placeholders_composed: int = 0

    def _projected(self, changes: SessionChanges) -> SessionCallChanges:
        """Keep placeholder counts and report only the decisions used by the returned projection."""
        return replace(
            self,
            added=changes.accepted - changes.fallbacks,
            reused=changes.reused,
            revised=changes.revised,
            ignored=changes.ignored,
            fallbacks=changes.fallbacks,
        )

    @classmethod
    def _of(cls, changes: SessionChanges, placeholders: dict[str, int]) -> SessionCallChanges:
        added = changes.accepted - changes.fallbacks
        counts = (placeholders.get(cause, 0) for cause in ("protected", "taken", "session", "composed"))
        return cls(added, changes.reused, changes.revised, changes.ignored, changes.fallbacks, *counts)


@dataclass(frozen=True)
class Replacement:
    """One replacement map entry. ``placeholder`` is a token-shape check tied to the labels of the entry's value: it is
    true when ``synthetic`` has the shape of a placeholder, such as ``[SUBSTITUTE_FIRST_NAME_1]`` for ``first_name``, in
    any letter case, for its stable shaping label or any label of the row's entries with the same original and substitute (case and whitespace
    ignored). A value detected under two labels gets one placeholder, named for one of them, and every entry of it
    reads true; a token shaped for a label the value was not detected under reads false. It does not say who
    produced it: Anonymizer may have minted it in this call, the Session may have held it
    from an earlier call, or the model may have proposed it. The result's ``session_changes`` counts only the
    placeholders minted in the call."""

    original: str
    label: str
    synthetic: str
    placeholder: bool


def _without_secrets(method: ReplaceMethod | None) -> ReplaceMethod | None:
    """Drop the Hash key so a saved or pickled result never holds it; ``evaluate()`` needs only the type."""
    return method.without_key() if isinstance(method, Hash) and method.key is not None else method


class _NoDelivery(Enum):
    ANNOTATE = "Annotate output keeps the original values, so it has no delivery table."
    NO_OUTCOMES = "This result carries no protection outcome for each row, so it has no delivery table."
    NO_OUTPUT = "This result has no output text column, so it has no delivery table."
    LEGACY = "This result has no saved delivery values. Run anonymization again before exporting."


@dataclass(frozen=True)
class _Delivery:
    """Approved text in outcome order. Keep empty slots for placing evaluated rows by record ID."""

    column: str
    values: tuple[str | None, ...]


class _DisplayMixin:
    """Shared ``display_record`` behavior for result types."""

    dataframe: pd.DataFrame
    trace_dataframe: pd.DataFrame
    resolved_text_column: str
    _display_cycle_index: int
    _delivery: _Delivery | _NoDelivery | None
    _outcome_ids: tuple[str, ...] | None
    replace_method: ReplaceMethod | None
    _outcomes: tuple[TargetOutcome, ...] | None
    # Kept only on bound results. Older results and unplaced judge rows have no occurrence metadata.
    _occurrence_edits: tuple[tuple[Edit, ...] | None, ...] = ()
    _shaping_labels: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        self.replace_method = _without_secrets(self.replace_method)
        if self._delivery is None:
            self._delivery = self._capture_delivery()

    def _capture_delivery(self) -> _Delivery | _NoDelivery:
        if isinstance(self.replace_method, Annotate):
            return _NoDelivery.ANNOTATE
        outcomes = self._outcomes
        frame, text = self.dataframe, self.resolved_text_column
        if outcomes is None or len(outcomes) != len(frame):
            return _NoDelivery.NO_OUTCOMES
        output = next((c for c in (f"{text}_rewritten", f"{text}_replaced") if c in frame.columns), None)
        if output is None:
            return _NoDelivery.NO_OUTPUT
        return _Delivery(
            output,
            tuple(
                value if outcome.protected and outcome.available and isinstance(value, str) else None
                for outcome, value in zip(outcomes, frame[output])
            ),
        )

    def _evaluated_delivery(self, judged: pd.DataFrame, outcomes: tuple[TargetOutcome, ...]) -> _Delivery | _NoDelivery:
        """Judges can reorder or drop rows. Their working text can never become approved text."""
        saved = self._delivery
        if not isinstance(saved, _Delivery):
            return saved or _NoDelivery.LEGACY
        if self._outcome_ids is None or len(self._outcome_ids) != len(saved.values):
            return _NoDelivery.NO_OUTCOMES
        positions = source_positions(pd.DataFrame({RECORD_ID_COLUMN: self._outcome_ids}), judged)
        return _Delivery(
            saved.column,
            tuple(
                saved.values[p] if p is not None and outcome.protected and outcome.available else None
                for p, outcome in zip(positions, outcomes)
            ),
        )

    def outcome(self, row: int) -> TargetOutcome:
        """The protection outcome of output row ``row``: its ``qualification`` and the ``reasons`` behind it.
        ``row`` is a row position, not an index label.

        ``qualification`` is ``"met"`` when every required check passed for the row, ``"not_met"`` when the
        row did not finish or a required check failed, could not decide (a ``could_not_assess`` reason) or gave
        no assessment, and ``"not_assessed"`` only when no check is required.

        On an ``evaluate()`` result each row is matched to its record only by a non-null record id that occurs once
        in the evaluated result and once among the judge's rows; ids compare as text. The outcome is the evaluated
        result's outcome for that record (``not_assessed`` and unprotected when that result carries no outcomes or no
        single outcome with that id, for example after its ids were changed), with one advisory per judge appended, named by the judge, with status ``passed``, ``failed``, ``could_not_assess``,
        ``scored`` or ``not_applicable``; ``cause`` says why: ``"judge_unavailable"`` when the judge gave no score,
        ``"raised"`` when its check raised, ``"blocked"`` when an earlier judge check of the row raised so it never ran.
        ``scored`` means the rewrite judge, which has no pass threshold, returned scores; read them in the judge
        evaluation column. ``not_applicable`` means the rewrite judge skipped a row with neither explicit nor latent
        entities, by design. A row without such an id (a custom runner dropped, nulled or repeated it) is
        ``not_assessed`` and unprotected, and each judge reads ``could_not_assess`` with cause ``"unplaced"``. A row a
        custom runner gave another record's id, including by retyping ids so that they compare equal as text, is
        reported as that record, with its run outcome and its judges' verdicts. Judges never change qualification or
        release: those still say whether the run released the row. The evaluated result is not changed.

        Raises:
            IndexError: ``row`` is not an output row, or this result carries no outcomes (a custom runner's or
                hand-built result). An ``evaluate()`` result always carries one outcome per row, even when none of
                its rows could be placed.
        """
        outcomes = getattr(self, "_outcomes", None)  # absent on results pickled before outcomes were kept
        if outcomes is None:
            raise IndexError("This result carries no protection outcomes.")
        if row < 0 or row >= len(outcomes):
            raise IndexError(f"Record index {row} is out of bounds for {len(outcomes)} records.")
        return outcomes[row]

    def delivery(self) -> pd.DataFrame:
        """Only what the run approved for release: one column, the output text of each row whose outcome is
        protected and available. Every other row is left out, and so is every other column: ids, the source text,
        tagged text, detected entities, scores and findings stay in ``dataframe`` and ``trace_dataframe``, which are
        private working data. The delivery table has a fresh index and no source metadata.
        Each call returns a fresh copy of the approved values. Editing or reordering either working table
        leaves delivery unchanged. Use ``outcome`` on the private result to inspect individual rows.

        Raises:
            ValueError: the result carries no outcomes or not one per row (a custom runner's or hand-built
                result), so nothing says which rows were approved; an Annotate result, whose output keeps the
                original values by design; a result with no output text column (detection only); or a result saved
                before approved values were recorded.
        """
        saved = self._delivery or _NoDelivery.LEGACY
        if isinstance(saved, _NoDelivery):
            raise ValueError(saved.value)
        return pd.DataFrame({saved.column: [value for value in saved.values if value is not None]}, dtype=object)

    def findings(self, row: int) -> tuple[ReviewFinding, ...]:
        """What the advisory checks of output row ``row`` found, each once, in ``ReviewFinding`` declaration order
        (``detected_value_in_output``, ``variant_kept``, ``placeholder_in_output``, ``could_not_assess``); empty when
        they found nothing. Read from ``outcome(row).advisories``: a failed ``no_detected_value_added`` is
        ``detected_value_in_output``, a failed ``undetected_value_kept`` is ``variant_kept``, a failed Substitute
        ``placeholder_in_text`` is ``placeholder_in_output``, and any one's ``could_not_assess``, or no advisory for a
        check the run performed, is ``could_not_assess``. Other advisories, such as ``evaluate()`` judges, report
        none. Findings never change qualification or release. ``row`` is a row position, not an index label; a Replace
        frame holds the same names in ``review_findings``.

        Raises:
            IndexError: as ``outcome(row)`` does: ``row`` is not an output row, or this result carries no outcomes;
                or the run performed no advisory check: Annotate, Rewrite, or an ``evaluate()`` result of a custom
                runner's.
        """
        advisories = self.outcome(row).advisories
        checks = getattr(self, "_advisory_checks", ())
        if not isinstance(checks, tuple) or not checks:  # an earlier shape of the field reads as no checks
            raise IndexError("This result's outcomes hold no advisory checks.")
        return findings_of(((a.check, a.status) for a in advisories), checks)

    def replacement_map(self, row: int) -> tuple[Replacement, ...]:
        """The replacement map of output row ``row``; empty when the trace carries no map. Each entry's
        ``placeholder`` is the token-shape check described on :class:`Replacement`. ``row`` is a row position, not an
        index label.

        Raises:
            IndexError: ``row`` is not an output row.
        """
        if row < 0 or row >= len(self.trace_dataframe):
            raise IndexError(f"Record index {row} is out of bounds for {len(self.trace_dataframe)} records.")
        if COL_REPLACEMENT_MAP not in self.trace_dataframe.columns:
            return ()
        entries = _normalize_replacement_map(self.trace_dataframe[COL_REPLACEMENT_MAP].iloc[row])
        parts = [(str(e.get("original", "")), str(e.get("label", "")), str(e.get("synthetic", ""))) for e in entries]
        labels: dict[tuple[str, str], set[str]] = {}
        shaped = self._shaping_labels[row] if row < len(self._shaping_labels) else ()
        for i, (o, lb, s) in enumerate(parts):
            known = labels.setdefault((normalize(o), normalize(s)), set())
            known.add(lb)
            if i < len(shaped):
                known.add(shaped[i])
        return tuple(
            Replacement(o, lb, s, any(is_placeholder(other, s) for other in labels[(normalize(o), normalize(s))]))
            for o, lb, s in parts
            if o and lb and s
        )

    def leftovers(self, row: int) -> tuple[Leftover, ...]:
        """Each detected value of output row ``row`` as the leftover check counts it, in ``cause`` order: Replace's
        advisory ``no_detected_value_added``, or Rewrite's ``replacements_applied`` and its review flag. Holds record
        text, for auditing your own result. ``row`` is a row position, not an index label.

        The check is the one of the saved strategy (``rewrite_config`` or ``replace_method``), and the source cell is
        read as that check reads it. A result with neither saved is read as Rewrite when it has the rewritten column.

        Raises:
            IndexError: ``row`` is not a row of ``trace_dataframe``.
            ValueError: an Annotate result, or one without the source, output or ``final_entities`` columns; or a
                Rewrite row whose rewritten text is null (withheld or never produced), which has no output to count.
                ``outcome(row)`` keeps the reasons the run assessed, including a failed check's ``cause``.
        """
        replace_method = getattr(self, "replace_method", None)
        if isinstance(replace_method, Annotate):
            raise ValueError("Annotate results have no leftover check.")
        frame, text = self.trace_dataframe, self.resolved_text_column
        rewritten = f"{text}_rewritten"
        if getattr(self, "rewrite_config", None) is not None:
            is_rewrite = True
        elif replace_method is not None:
            is_rewrite = False
        else:
            is_rewrite = rewritten in frame.columns
        output = rewritten if is_rewrite else f"{text}_replaced"
        if not {text, output, COL_FINAL_ENTITIES} <= set(frame.columns):
            raise ValueError("This result has no leftover trace (source, output and final_entities columns).")
        if row < 0 or row >= len(frame):
            raise IndexError(f"Record index {row} is out of bounds for {len(frame)} records.")
        record = frame.iloc[row].to_dict()
        if is_rewrite:
            if pd.isna(record[output]):
                raise ValueError(
                    f"Record {row} has no rewritten text (withheld or never produced), so there is no output to "
                    "count; outcome(row) keeps the assessed reasons."
                )
            disposition = record.get(COL_SENSITIVITY_DISPOSITION)
            return rewrite_leftovers(record[text], record[COL_FINAL_ENTITIES], record[output], disposition) or ()
        # The Replace verifier counts the row's mentions; the graph admits only exact, non-overlapping mentions of
        # these entities, so converting final_entities here gives the same spans.
        source = cell_text(record[text])
        entities = EntitiesSchema.from_raw(record[COL_FINAL_ENTITIES]).entities
        spans, replaced = entity_spans(source, entities), str(record[output])
        rule = label_rule(replace_method)
        shaped = self._shaping_labels[row] if row < len(self._shaping_labels) else ()
        edits = self._occurrence_edits[row] if row < len(self._occurrence_edits) else None
        if rule is not None and edits is not None and [(e.span, e.label) for e in edits] == spans:
            skip = label_spans_for_edits(Edits(source, edits), replaced, rule, shaping_labels=shaped)
        else:
            skip = label_spans(source, spans, record.get(COL_REPLACEMENT_MAP), replaced, rule, shaping_labels=shaped)
        return count_values(source, spans, replaced, mode=MatchMode.FOLDED, skip_output=skip)

    def display_record(self, index: int | None = None) -> None:
        """Render a record with entity highlights and replacement map in a notebook.

        Args:
            index: Row position to display, not an index label. If None, cycles through records on repeated calls.
        """
        i = index if index is not None else self._display_cycle_index
        if i < 0 or i >= len(self.trace_dataframe):
            raise IndexError(f"Record index {i} is out of bounds for {len(self.trace_dataframe)} records.")

        row = self.trace_dataframe.iloc[i]
        html_str = render_record_html(row, record_index=i, resolved_text_column=self.resolved_text_column)

        try:
            from IPython.display import HTML, display

            display(HTML(html_str))
        except ImportError:
            print(html_str)

        if index is None:
            self._display_cycle_index = (self._display_cycle_index + 1) % len(self.trace_dataframe)


@dataclass
class _Rows(_DisplayMixin):
    dataframe: pd.DataFrame
    trace_dataframe: pd.DataFrame
    resolved_text_column: str
    failed_records: list[FailedRecord]


@dataclass
class _PreviewRows(_Rows):
    preview_num_records: int


@dataclass
class _ResultMetadata:
    """Shared optional fields follow the required positional arguments of each result."""

    replace_method: ReplaceMethod | None = None
    rewrite_config: PrivacyGoal | None = None
    entity_labels: list[str] | None = None
    data_summary: str | None = None
    excluded_entity_labels: list[str] | None = None
    id_column: str | None = None
    effective_entity_labels: list[str] | None = None
    detection_scope: DetectionScope | None = None
    _display_cycle_index: int = field(default=0, init=False, repr=False)
    _outcomes: tuple[TargetOutcome, ...] | None = field(default=None, repr=False, compare=False)
    session_changes: SessionCallChanges | None = field(default=None, repr=False, compare=False)
    _outcome_ids: tuple[str, ...] | None = field(default=None, repr=False, compare=False)
    # The advisory checks the run performed; a row without an advisory for one reads ``could_not_assess``. Empty when
    # none ran (Annotate, a custom runner, an ``evaluate()`` of either): no ``review_findings`` column, and
    # ``findings(row)`` raises. A result pickled before this field existed reads this empty default, the safe one.
    _advisory_checks: tuple[str, ...] = field(default=(), repr=False, compare=False)

    _delivery: _Delivery | _NoDelivery | None = field(default=None, repr=False, compare=False)


@dataclass
class AnonymizerResult(_ResultMetadata, _Rows):
    """Result returned by full anonymization runs.

    Attributes:
        dataframe: User-facing columns only (text, replaced/rewritten text, scores).
        trace_dataframe: Full pipeline trace including all internal columns.
        resolved_text_column: Name of the user-facing text column. Equals the
            user's requested ``text_column`` unless the reader had to rename it
            to avoid colliding with an Anonymizer output column, in which case
            it is the post-rename identifier (e.g. ``"final_entities__input"``).
        failed_records: Records that failed during pipeline processing.
        replace_method: The replace strategy that produced this result. Set by
            ``run()`` / ``preview()``; consumed by ``evaluate()`` to dispatch the
            right judges. ``None`` on results that were constructed by hand or
            loaded from a pre-strategy-tracking format.
            A ``Hash`` is kept without its key, so a saved result holds no key material.
        rewrite_config: The privacy goal that produced this result when rewrite
            mode was used. Set by ``run()`` / ``preview()``; consumed by
            ``evaluate()`` to dispatch the rewrite judges. Mutually exclusive
            with ``replace_method``.
        entity_labels: Allowlist of entity labels that were in scope during
            detection. Preserved for ``evaluate()`` so the coverage judge scopes
            its evaluation to the same label set. ``None`` means detection was
            permissive: default labels were configured, and the augmenter may
            have emitted additional labels. Configured examples are intentionally
            not persisted for evaluation.
        data_summary: Optional dataset context supplied with the original input.
            Preserved for ``evaluate()`` so entity-coverage judging uses the
            same context as detection.
        excluded_entity_labels: Labels that were explicitly excluded from
            detection. Preserved for ``evaluate()`` so the coverage judge does
            not penalise the output for not anonymizing excluded labels.
        id_column: Record identifier column retained in ``dataframe``: ``"id"`` for
            in-memory record input, ``AnonymizerInput.id_column`` for file input
            (its values are the record ids), or ``None`` when file input sets none.
        effective_entity_labels: Resolved detection labels used as coverage-prompt
            guidance, without restricting permissive evaluation.
        detection_scope: The resolved detection scope the run used: effective
            labels, allowed labels (``None`` when ``entity_labels`` is unset),
            exclusions, and GLiNER threshold. ``None`` on ``evaluate()`` and hand-built results.
    """

    def __repr__(self) -> str:
        return (
            "AnonymizerResult("
            f"rows={len(self.dataframe)}, "
            f"columns={len(self.dataframe.columns)}, "
            f"trace_columns={len(self.trace_dataframe.columns)}, "
            f"failed_records={len(self.failed_records)}"
            ")"
        )


@dataclass
class PreviewResult(_ResultMetadata, _PreviewRows):
    """Result returned by preview runs.

    Attributes:
        dataframe: User-facing columns only (text, replaced/rewritten text, scores).
        trace_dataframe: Full pipeline trace including all internal columns.
        resolved_text_column: Name of the user-facing text column. Equals the
            user's requested ``text_column`` unless the reader had to rename it
            to avoid colliding with an Anonymizer output column, in which case
            it is the post-rename identifier (e.g. ``"final_entities__input"``).
        failed_records: Records that failed during pipeline processing.
        preview_num_records: Number of records requested for the preview.
        replace_method: The replace strategy that produced this preview. Set by
            ``preview()``; consumed by ``evaluate()`` to dispatch the right
            judges. ``None`` on results that were constructed by hand or loaded
            from a pre-strategy-tracking format.
            A ``Hash`` is kept without its key, so a saved result holds no key material.
        rewrite_config: The privacy goal that produced this preview when rewrite
            mode was used. Set by ``preview()``; consumed by ``evaluate()`` to
            dispatch the rewrite judges. Mutually exclusive with ``replace_method``.
        entity_labels: Allowlist of entity labels that were in scope during
            detection. Preserved for ``evaluate()`` so the coverage judge scopes
            its evaluation to the same label set. ``None`` means detection was
            permissive: default labels were configured, and the augmenter may
            have emitted additional labels. Configured examples are intentionally
            not persisted for evaluation.
        data_summary: Optional dataset context supplied with the original input.
            Preserved for ``evaluate()`` so entity-coverage judging uses the
            same context as detection.
        excluded_entity_labels: Labels that were explicitly excluded from
            detection. Preserved for ``evaluate()`` so the coverage judge does
            not penalise the output for not anonymizing excluded labels.
        id_column: Record identifier column retained in ``dataframe``: ``"id"`` for
            in-memory record input, ``AnonymizerInput.id_column`` for file input
            (its values are the record ids), or ``None`` when file input sets none.
        effective_entity_labels: Resolved detection labels used as coverage-prompt
            guidance, without restricting permissive evaluation.
        detection_scope: The resolved detection scope the run used: effective
            labels, allowed labels (``None`` when ``entity_labels`` is unset),
            exclusions, and GLiNER threshold. ``None`` on ``evaluate()`` and hand-built results.
    """

    def __repr__(self) -> str:
        return (
            "PreviewResult("
            f"rows={len(self.dataframe)}, "
            f"columns={len(self.dataframe.columns)}, "
            f"trace_columns={len(self.trace_dataframe.columns)}, "
            f"failed_records={len(self.failed_records)}, "
            f"preview_num_records={self.preview_num_records}"
            ")"
        )
