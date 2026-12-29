# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import repeat
from typing import Any, cast

import pandas as pd
from data_designer.config.models import ModelConfig

from anonymizer.config.models import EvaluateModelSelection, ReplaceModelSelection
from anonymizer.config.replace_strategies import (
    Annotate,
    Hash,
    Redact,
    ReplaceMethod,
    Substitute,
)
from anonymizer.engine.constants import (
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_REPLACEMENT_MAP,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.detect_step import mention_entries
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.edits import Edit
from anonymizer.engine.evaluation.detection_judge import DetectionJudgeWorkflow
from anonymizer.engine.evaluation.entity_coverage_judge import EntityCoverageWorkflow
from anonymizer.engine.evaluation.judge_base import _BaseJudgeWorkflow
from anonymizer.engine.evaluation.replace.attribute_fidelity_judge import AttributeFidelityJudgeWorkflow
from anonymizer.engine.evaluation.replace.relational_consistency_judge import RelationalConsistencyJudgeWorkflow
from anonymizer.engine.evaluation.replace.replace_judge import OccurrenceEdits, _ReplaceJudgeWorkflow
from anonymizer.engine.evaluation.replace.type_fidelity_judge import TypeFidelityJudgeWorkflow
from anonymizer.engine.graph_core.authoring import GraphScope, Mention, ProtectionGraph, mention_problem
from anonymizer.engine.graph_core.execution import TargetOutcome
from anonymizer.engine.graph_core.session import Session, SessionChanges
from anonymizer.engine.ndd.adapter import FailedRecord, NddAdapter
from anonymizer.engine.ndd.workflow_utils import run_columns
from anonymizer.engine.protection_policy import FailureStep
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow
from anonymizer.engine.replace.occurrence_plan import Binding
from anonymizer.engine.replace.strategies import apply_local_replace_strategy
from anonymizer.engine.row_partitioning import cell_text, restore_diagnostic_columns
from anonymizer.engine.schemas import EntitiesSchema
from anonymizer.measurement import stage_timer

logger = logging.getLogger("anonymizer.replace")


@dataclass(frozen=True)
class ReplacementResult:
    """Result of a replacement workflow execution."""

    dataframe: pd.DataFrame
    failed_records: list[FailedRecord]
    detection: DetectionFrame | None = None  # set when detection ran in the same invocation
    detection_elapsed: float = 0.0
    outcomes: tuple[TargetOutcome, ...] | None = None  # one per output row, when the rows ran as one invocation
    # The advisory checks the invocation's workflow declares (its verifiers' checks it does not require); None when
    # the runner does not say, and the facade then infers them from the outcomes.
    advisory_checks: tuple[str, ...] | None = None
    session_changes: SessionChanges = SessionChanges()
    placeholder_counts: dict[str, int] = field(default_factory=dict)  # Substitute placeholders minted, by cause
    # Exact patches for bound homonyms, where a (value, label) pair can have more than one substitute.
    occurrence_edits: tuple[tuple[Edit, ...], ...] = field(default=(), repr=False)
    shaping_labels: tuple[tuple[str, ...], ...] = field(default=(), repr=False)


def _drop_malformed_entities(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, list[FailedRecord]]:
    """Split off rows whose entity payload is malformed so they fail instead of passing through unreplaced."""
    if COL_FINAL_ENTITIES not in dataframe.columns:
        return dataframe, []
    keep: list[bool] = []
    failed: list[FailedRecord] = []
    for position, (index, raw) in enumerate(dataframe[COL_FINAL_ENTITIES].items()):
        try:
            EntitiesSchema.from_raw(raw, strict=True)
            keep.append(True)
        except ValueError as exc:
            keep.append(False)
            record_id = dataframe[RECORD_ID_COLUMN].iloc[position]
            failed.append(
                FailedRecord(record_id=str(record_id), step=FailureStep.REPLACE, reason=f"malformed entities: {exc}")
            )
    return (dataframe[keep] if failed else dataframe), failed


def _dropped_from(original: pd.DataFrame, kept: pd.DataFrame) -> tuple[list[int], list[Any]]:
    """``kept``'s rows' positions in ``original`` and the rows of ``original`` the two drops removed, as the replace
    route's ``DroppedRow``s: they fail, but they restrict Substitute's call. The drops are repeated by position only
    when a row was dropped, so labels need not be unique."""
    from anonymizer.engine.replace.route import dropped_rows

    if len(kept) == len(original):
        return list(range(len(original))), []
    returned = original.reset_index(drop=True)
    survivors, _ = _drop_malformed_entities(returned)
    sound, _ = _drop_unsound_spans(survivors)
    positions = [int(position) for position in sound.index]
    unsound = survivors.index.difference(sound.index)
    return positions, dropped_rows(returned, returned, tuple(range(len(returned))), positions, unsound=unsound)


def _drop_unsound_spans(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, list[FailedRecord]]:
    """Split off rows whose spans break the mention contract once nested spans are collapsed (a straddling pair, a span
    out of range): each fails its own record at ``replace`` with the reason the detect step gives, instead of failing
    the whole batch when the rows are lowered into one graph."""
    if COL_FINAL_ENTITIES not in dataframe.columns:
        return dataframe, []
    scope = GraphScope()
    texts = dataframe[COL_TEXT] if COL_TEXT in dataframe.columns else repeat("", len(dataframe))
    problems = [
        mention_problem(mention_entries(scope.datum(cell_text(text)), EntitiesSchema.from_raw(raw, strict=True)))
        for text, raw in zip(texts, dataframe[COL_FINAL_ENTITIES])
    ]
    failed = [
        FailedRecord(
            record_id=str(dataframe[RECORD_ID_COLUMN].iloc[position]), step=FailureStep.REPLACE.value, reason=problem
        )
        for position, problem in enumerate(problems)
        if problem
    ]
    return (dataframe[[not problem for problem in problems]] if failed else dataframe), failed


class ReplacementWorkflow:
    """Dispatch replace execution between local and LLM-backed strategies."""

    def __init__(
        self,
        llm_workflow: LlmReplaceWorkflow | None = None,
        detection_judge: DetectionJudgeWorkflow | None = None,
        type_fidelity_judge: TypeFidelityJudgeWorkflow | None = None,
        relational_consistency_judge: RelationalConsistencyJudgeWorkflow | None = None,
        attribute_fidelity_judge: AttributeFidelityJudgeWorkflow | None = None,
        adapter: NddAdapter | None = None,
    ) -> None:
        self._llm_workflow = llm_workflow
        self._detection_judge = detection_judge
        self._type_fidelity_judge = type_fidelity_judge
        self._relational_consistency_judge = relational_consistency_judge
        self._attribute_fidelity_judge = attribute_fidelity_judge
        self._adapter = adapter

    def run(
        self,
        dataframe: pd.DataFrame,
        *,
        replace_method: ReplaceMethod,
        model_configs: list[ModelConfig],
        selected_models: ReplaceModelSelection,
        preview_num_records: int | None = None,
        session: Session | None = None,
    ) -> ReplacementResult:
        """Apply the replacement strategy (no LLM judges).

        Evaluation is a separate concern — call ``evaluate()`` on the resulting
        dataframe when you want the Judge Agreement scores.
        """
        strategy = type(replace_method).__name__
        with stage_timer("ReplacementWorkflow.run", strategy=strategy, input_row_count=len(dataframe)) as measurement:
            logger.debug("replacement starting on %d records", len(dataframe))
            original = dataframe
            dataframe, failed_records = _drop_malformed_entities(dataframe)
            dataframe, unsound = _drop_unsound_spans(dataframe)
            failed_records.extend(unsound)
            changes, placeholders = SessionChanges(), {}
            if isinstance(replace_method, (Annotate, Redact, Hash)):
                local_df = apply_local_replace_strategy(dataframe, strategy=replace_method)
            elif isinstance(replace_method, Substitute):
                if self._llm_workflow is None:
                    raise ValueError("Substitute requires an llm_workflow, but none was provided.")
                from anonymizer.engine.replace.route import run_substitute_route

                positions, dropped = _dropped_from(original, dataframe)
                substituted = run_substitute_route(
                    dataframe,
                    llm_workflow=self._llm_workflow,
                    replace_method=replace_method,
                    map_arguments=dict(
                        model_configs=model_configs,
                        selected_models=selected_models,
                        preview_num_records=preview_num_records,
                    ),
                    session=session,
                    positions=positions,
                    dropped=dropped,
                )
                local_df, changes = substituted.dataframe, substituted.session_changes
                placeholders = substituted.placeholder_counts
                failed_records.extend(substituted.failed_records)
            else:
                raise ValueError(f"Unsupported replace method: {type(replace_method).__name__}")

            result = ReplacementResult(
                dataframe=local_df,
                failed_records=failed_records,
                session_changes=changes,
                placeholder_counts=placeholders,
                shaping_labels=substituted.shaping_labels if isinstance(replace_method, Substitute) else (),
            )
            measurement.update(
                output_row_count=len(result.dataframe),
                failed_record_count=len(result.failed_records),
            )
            return result

    def run_with_detection(
        self,
        dataframe: pd.DataFrame,
        *,
        detect: Callable[[pd.DataFrame], DetectionFrame],
        replace_method: ReplaceMethod,
        model_configs: list[ModelConfig],
        selected_models: ReplaceModelSelection,
        preview_num_records: int | None = None,
        session: Session | None = None,
        binding_graph: ProtectionGraph | None = None,
        proposal_workflow: LlmReplaceWorkflow | None = None,
        resolver: Callable[[Mention, Binding], Binding] | None = None,
    ) -> ReplacementResult:
        """Detect entities with ``detect`` and apply the replacement strategy as one graph invocation; ``session``
        goes to that invocation. A reported value that occurs outside every kept span fails its row at ``detect``."""
        from anonymizer.engine.replace.route import run_replace_pipeline

        return run_replace_pipeline(
            dataframe,
            detect=detect,
            replace_method=replace_method,
            llm_workflow=self._llm_workflow if proposal_workflow is None else proposal_workflow,
            resolver=resolver,
            map_arguments=dict(
                model_configs=model_configs, selected_models=selected_models, preview_num_records=preview_num_records
            ),
            session=session,
            binding_graph=binding_graph,
        )

    def evaluate(
        self,
        dataframe: pd.DataFrame,
        *,
        replace_method: ReplaceMethod,
        model_configs: list[ModelConfig],
        selected_models: EvaluateModelSelection,
        preview_num_records: int | None = None,
        entity_labels: list[str] | None = None,
        effective_entity_labels: list[str] | None = None,
        excluded_entity_labels: list[str] | None = None,
        compute_detection_validity: bool = False,
        data_summary: str | None = None,
        occurrence_edits: OccurrenceEdits = (),
    ) -> ReplacementResult:
        """Run the LLM evaluation judges on an already-replaced dataframe.

        Entity coverage always runs for every replace strategy. Substitute also
        runs type fidelity, relational consistency, and attribute fidelity.
        Detection validity runs only when ``compute_detection_validity=True``.
        Each active judge runs as its own DataDesigner workflow, one after another.

        ``entity_labels`` and ``excluded_entity_labels`` together define the label
        scope passed to the coverage judge — only entities whose labels were in
        scope during detection are evaluated.

        Raises ``ValueError`` if the workflow has no adapter wired up or if the
        dataframe is missing the columns the judges read.
        """
        if self._adapter is None:
            raise ValueError(
                "ReplacementWorkflow.evaluate() requires an adapter; construct "
                "ReplacementWorkflow(..., adapter=NddAdapter(...))."
            )
        is_substitute = isinstance(replace_method, Substitute)
        required = {COL_ENTITIES_BY_VALUE}
        if is_substitute:
            required.add(COL_REPLACEMENT_MAP)
        missing = required - set(dataframe.columns)
        if missing:
            raise ValueError(
                f"evaluate() requires the dataframe to contain {sorted(required)}; "
                f"missing: {sorted(missing)}. Pass the trace_dataframe from a "
                f"previous preview()/run() call."
            )
        entity_coverage_judge = EntityCoverageWorkflow(
            adapter=self._adapter,  # type: ignore[arg-type]
            effective_entity_labels=effective_entity_labels,
            entity_labels=entity_labels,
            excluded_entity_labels=excluded_entity_labels,
            data_summary=data_summary,
        )
        failed_records: list[FailedRecord] = []
        judged_df = self._run_judges(
            dataframe,
            is_substitute=is_substitute,
            entity_coverage_judge=entity_coverage_judge,
            compute_detection_validity=compute_detection_validity,
            model_configs=model_configs,
            selected_models=selected_models,
            preview_num_records=preview_num_records,
            failed_records=failed_records,
            occurrence_edits=occurrence_edits,
        )
        return ReplacementResult(dataframe=judged_df, failed_records=failed_records)

    # ---------------------------------------------------------------------------
    # Judge dispatch (one DataDesigner workflow per judge)
    # ---------------------------------------------------------------------------

    def _run_judges(
        self,
        dataframe: pd.DataFrame,
        *,
        is_substitute: bool,
        entity_coverage_judge: EntityCoverageWorkflow,
        compute_detection_validity: bool,
        model_configs: list[ModelConfig],
        selected_models: EvaluateModelSelection,
        preview_num_records: int | None,
        failed_records: list[FailedRecord],
        occurrence_edits: OccurrenceEdits = (),
    ) -> pd.DataFrame:
        """Run each active replace judge as its own DD workflow.

        Each judge owns its own ``prepare()`` (adds intermediate columns),
        ``column_config()`` (the DD column spec), and ``postprocess()`` (flatten
        + apply passthrough defaults). A row one judge cannot answer keeps the
        other judges' scores, and each failing judge adds its own failed record.
        """
        active: list[_BaseJudgeWorkflow] = [entity_coverage_judge]
        if compute_detection_validity and self._detection_judge is not None:
            active.append(self._detection_judge)
        if is_substitute:
            active.extend(
                j
                for j in [
                    self._type_fidelity_judge,
                    self._relational_consistency_judge,
                    self._attribute_fidelity_judge,
                ]
                if j is not None
            )
        if not active:
            return dataframe

        prepared = dataframe
        for judge in active:
            if occurrence_edits and isinstance(judge, _ReplaceJudgeWorkflow):
                prepared = judge.prepare(prepared, occurrence_edits=occurrence_edits)
            else:
                prepared = judge.prepare(prepared)
        # Retain the adapter's record-ID column in the public trace. Diagnostic
        # correspondence uses source positions, including when IDs repeat.
        adapter = cast(NddAdapter, self._adapter)
        prepared = adapter._attach_record_ids(prepared)
        # Each active judge owns its raw answer for this call: an earlier
        # evaluation's answer must not stand in for a miss, a dropped row or
        # a failed judge now. Unanswered rows read as unavailable.
        prepared = prepared.assign(**dict.fromkeys((judge.RAW_COL for judge in active), None))

        judged_df = prepared
        # One workflow per judge: DataDesigner drops a row when any of its
        # columns fails, so a shared workflow would discard the other judges'
        # answers for that row along with the failing one.
        for judge in active:
            try:
                run_result, _ = run_columns(
                    adapter,
                    prepared,
                    [judge.column_config(selected_models)],
                    model_configs=model_configs,
                    workflow_name="replace-judges",
                    preview_num_records=preview_num_records,
                )
                failed_records.extend(run_result.failed_records)
                outputs = [c for c in run_result.dataframe.columns if c not in judged_df.columns]
                outputs.append(judge.RAW_COL)
                judged_df = restore_diagnostic_columns(
                    judged_df,
                    run_result.dataframe,
                    dict.fromkeys(outputs),
                    source_positions=run_result.source_positions,
                ).reset_index(drop=True)
            except Exception as exc:
                logger.warning(
                    "Replace judges workflow failed (%s); judge scores are unavailable for %d row(s).",
                    type(exc).__name__,
                    len(prepared),
                )

        for judge in active:
            judged_df = judge.postprocess(judged_df)
        return judged_df
