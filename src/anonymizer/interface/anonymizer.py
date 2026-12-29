# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import contextvars
import dataclasses
import functools
import logging
import os
import re
import time
import uuid
from collections import Counter
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    ParamSpec,
    Protocol,
    TypedDict,
    TypeVar,
    cast,
    overload,
    runtime_checkable,
)

import pandas as pd
from data_designer.config.models import ModelProvider
from data_designer.config.run_config import RunConfig
from data_designer.interface.data_designer import DataDesigner

from anonymizer.config.anonymizer_config import (
    AnonymizerConfig,
    AnonymizerInput,
    Detect,
    DetectionScope,
    EvaluateConfig,
    Rewrite,
    TextRecordsInput,
    resolve_effective_detection_labels,
)
from anonymizer.config.entity_labels import label_keys
from anonymizer.config.options import DetectionOptions, RunContext
from anonymizer.config.replace_strategies import HASH_KEY_REQUIRED_MESSAGE, Hash, Redact, ReplaceMethod, Substitute
from anonymizer.config.rewrite import PrivacyGoal
from anonymizer.engine.cells import is_list_convertible as _is_list_convertible
from anonymizer.engine.cells import is_missing
from anonymizer.engine.constants import (
    COL_ANY_HIGH_LEAKED,
    COL_ATTRIBUTE_FIDELITY_INVALID_ENTITIES,
    COL_ATTRIBUTE_FIDELITY_VALID,
    COL_DETECTION_INVALID_ENTITIES,
    COL_DETECTION_VALID,
    COL_ENTITIES_BY_VALUE,
    COL_ENTITY_COVERAGE,
    COL_FINAL_ENTITIES,
    COL_JUDGE_EVALUATION,
    COL_LATENT_ENTITIES,
    COL_LEAKAGE_MASS,
    COL_MISSED_ENTITIES,
    COL_NEEDS_HUMAN_REVIEW,
    COL_PLACEHOLDER_IN_TEXT,
    COL_RELATIONAL_CONSISTENCY_INVALID_RELATIONS,
    COL_RELATIONAL_CONSISTENCY_VALID,
    COL_REPLACED_TEXT,
    COL_REVIEW_FINDINGS,
    COL_REWRITTEN_TEXT,
    COL_RUN_NEEDS_HUMAN_REVIEW,
    COL_TEXT,
    COL_TYPE_FIDELITY_INVALID_REPLACEMENTS,
    COL_TYPE_FIDELITY_VALID,
    COL_UTILITY_SCORE,
    COL_WEIGHTED_LEAKAGE_RATE,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.detection.result import (
    DetectedSpan,
    DetectionFrame,
    render_detector_result,
    validate_detector_result,
)
from anonymizer.engine.evaluation.detection_judge import DETECTION_JUDGE_COLUMNS, DetectionJudgeWorkflow
from anonymizer.engine.evaluation.entity_coverage_judge import EntityCoverageWorkflow
from anonymizer.engine.evaluation.replace.attribute_fidelity_judge import AttributeFidelityJudgeWorkflow
from anonymizer.engine.evaluation.replace.relational_consistency_judge import RelationalConsistencyJudgeWorkflow
from anonymizer.engine.evaluation.replace.replace_judge import OccurrenceEdits
from anonymizer.engine.evaluation.replace.type_fidelity_judge import TypeFidelityJudgeWorkflow
from anonymizer.engine.graph_core.authoring import (
    Assessment,
    Assessor,
    Operation,
    ProtectionGraph,
    Requests,
    Workflow,
)
from anonymizer.engine.graph_core.execution import (
    Advisory,
    ProtectionResult,
    TargetOutcome,
    _Projection,
    frame_limits,
)
from anonymizer.engine.graph_core.kernel import KStatus, current_token
from anonymizer.engine.graph_core.ports import TARGET, TEXT, OperationIO
from anonymizer.engine.graph_core.public_kernel import register_kind
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.io.output_shape import from_output_shape, to_output_shape
from anonymizer.engine.io.reader import derived_columns, read_input
from anonymizer.engine.ndd.adapter import FailedRecord, NddAdapter
from anonymizer.engine.ndd.backend import (
    WorkflowCancelled,
    check_cancelled,
    rows_as_graph,
    run_invocation,
)
from anonymizer.engine.ndd.model_loader import (
    parse_model_configs,
    parse_model_providers,
    validate_model_alias_references,
    validate_model_configs_reference_providers,
)
from anonymizer.engine.protection_policy import FailureReason, FailureStep, advisory_checks_ran, findings_of
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow
from anonymizer.engine.replace.replace_runner import ReplacementResult, ReplacementWorkflow
from anonymizer.engine.resolved_input import ResolvedInput
from anonymizer.engine.rewrite.combined_rewrite_workflow import CombinedRewriteWorkflow
from anonymizer.engine.rewrite.rewrite_workflow import (
    REWRITE_METRICS,
    RewriteWorkflow,
    flag_unlocated,
    routes_to_rewrite,
)
from anonymizer.engine.row_partitioning import record_ids, source_positions, with_record_ids
from anonymizer.graph import StockWorkflow
from anonymizer.interface.binding import (
    BoundInput,
    Check,
    DetectionPlan,
    Detector,
    Plan,
    PlanSource,
    Proposer,
    validate_bound,
)
from anonymizer.interface.bound_run import BoundCall, BoundResult
from anonymizer.interface.errors import InvalidConfigError
from anonymizer.interface.execution import execute_protection
from anonymizer.interface.observation import Observation, create_observation, reuse_observation, validate_observation
from anonymizer.interface.plan_admission import resolve_session, validate_plan
from anonymizer.interface.results import AnonymizerResult, PreviewResult, SessionCallChanges
from anonymizer.interface.trace_records import TraceInput, TraceResult, bind_replacement, trace_graph
from anonymizer.interface.trace_records import bind as bind_trace
from anonymizer.interface.workflows import DetectionWorkflow
from anonymizer.logging import LOG_INDENT, configure_logging, reapply_log_levels
from anonymizer.measurement import (
    record_record_metrics,
    record_run_metadata,
    stage_timer,
)
from anonymizer.telemetry import (
    NOT_APPLICABLE,
    AnonymizerEvent,
    TaskEnum,
    TaskStatusEnum,
    TelemetryHandler,
    _telemetry_enabled,
    avg_tokens_per_record,
    classify_model_host,
    collect_model_hosts,
    sort_join_aliases,
)

if TYPE_CHECKING:
    from data_designer.config.config_builder import DataDesignerConfigBuilder

logger = logging.getLogger("anonymizer")


REPLACE_METRICS = register_kind("replace-metrics", dict, copy=dict)
COVERAGE_METRICS = register_kind("coverage-metrics", dict, copy=dict)

# Verifiers by verdict column: (verifier name, reason when the verdict is not 1.0).
_ASSESSMENTS = {
    COL_JUDGE_EVALUATION: ("rewrite-judge", ""),
    COL_DETECTION_VALID: ("detection-validity", "detection_invalid"),
    COL_TYPE_FIDELITY_VALID: ("type-fidelity", "type_fidelity_invalid"),
    COL_RELATIONAL_CONSISTENCY_VALID: ("relational-consistency", "relational_inconsistent"),
    COL_ATTRIBUTE_FIDELITY_VALID: ("attribute-fidelity", "attribute_fidelity_invalid"),
}


class _Judge(NamedTuple):
    """One judge body: the runner call over the whole frame, its output, the verdict columns it returns and
    the ``context`` columns that output also carries for the verifiers, which judge nothing themselves."""

    name: str
    io: OperationIO[dict]
    columns: tuple[str, ...]
    run: Callable[[pd.DataFrame], tuple[pd.DataFrame, list[FailedRecord]]]
    context: tuple[str, ...] = ()


_UNPLACED_CAUSE = "unplaced"
"""The cause every verifier reports for a result row ``evaluate()`` cannot place; the row is unassessed."""


def _verdict(
    output: str, column: str, reason: str, *, graded: bool = True, applies: Callable[[dict], bool] | None = None
) -> Callable[..., Assessment]:
    """A model-free verifier over ``output``'s per-row metrics: ``None`` or NaN is unavailable, else ``== 1.0``.

    ``True == 1.0``, so one comparison serves boolean verdicts and fractions; ``graded=False`` records availability.
    An unavailable verdict on a row ``applies`` rejects is ``not_applicable``: the judge skips such rows by design.
    """

    def verify(assess: Assessor, **inputs: Any) -> Assessment:
        value = inputs[output].get(column)
        if is_missing(value):
            if applies is not None and not applies(inputs[output]):
                return assess(None, "not_applicable")
            return assess(None, "judge_unavailable")
        satisfied = not graded or bool(value == 1.0)
        return assess(satisfied, "" if satisfied else reason)

    return verify


def _evaluate_on_graph(
    frame: pd.DataFrame, candidate_column: str, judges: Sequence[_Judge]
) -> tuple[pd.DataFrame, list[FailedRecord], ProtectionResult]:
    """Run each judge body over the whole frame as one invocation, then the model-free verifiers per row.

    A row is a target whose datum is its candidate text; nothing reads it. Each body places its returned rows on
    their targets by record id (``source_positions``), so a row a judge dropped, could not score or returned
    without a unique id carries ``None`` verdicts, never a failed target. Each verifier answers an advisory check of
    its own name about its judge's output; the workflow requires none, so the verifiers report and qualify nothing.
    The output frame is the last body's, unfiltered; a body's own error is raised as 0.4.0 raised it.
    """
    texts = frame[candidate_column] if candidate_column in frame.columns else [None] * len(frame)
    graph = rows_as_graph(texts, none_as_empty=True)
    failures: list[FailedRecord] = []
    current = frame

    def body(judge: _Judge) -> Callable[[tuple], list[dict[str, Any]]]:
        def judge_rows(target: tuple) -> list[dict[str, Any]]:
            nonlocal current
            current, failed = judge.run(current)
            failures.extend(failed)
            present = [c for c in (*judge.columns, *judge.context) if c in current.columns]
            rows = current[present].to_dict("records") if present else [{} for _ in range(len(current))]
            # Place each returned row on its own target by record id; a target no row was placed on is unavailable.
            placed: list[dict[str, Any]] = [{} for _ in target]
            for row, p in zip(rows, source_positions(frame, current)):
                if p is not None:
                    placed[p] = row or {}
            return placed

        return judge_rows

    bodies = [Operation.phase_scoped(j.name, body(j), (TARGET,), (j.io,), Requests.opaque()) for j in judges]
    verifiers: list[Operation] = []
    for judge in judges:
        for column in judge.columns:
            inputs = (judge.io,)
            if column == COL_ENTITY_COVERAGE:
                verify = _verdict(judge.io.name, column, "entities_leaked")
                coverage = Operation.verifier("coverage", verify, (TEXT, *inputs), checks=("coverage",), subject=inputs)
                verifiers.insert(0, coverage)
            else:
                name, reason = _ASSESSMENTS[column]
                verify = (
                    _verdict(judge.io.name, column, reason, graded=False, applies=_judged_by_rewrite_judge)
                    if column == COL_JUDGE_EVALUATION
                    else _verdict(judge.io.name, column, reason)
                )
                verifiers.append(Operation.verifier(name, verify, inputs, checks=(name,), subject=inputs))
    operations = (*bodies, *verifiers)
    workflow = Workflow("evaluate", operations)
    limits = frame_limits(graph, workflow, max_mentions=0)
    result = run_invocation(graph, workflow, limits, on_empty=bodies)
    return current, failures, result


def _reported_outcomes(
    result: ProtectionResult,
    source: pd.DataFrame,
    output: pd.DataFrame,
    ran: Sequence[TargetOutcome] | None,
    ran_ids: Sequence[str] | None,
) -> tuple[TargetOutcome, ...]:
    """Each ``output`` row's outcome, one per row, even when no row can be placed in ``source``.

    Each row is placed in ``source`` only by its unique record id (``source_positions``), as ``_evaluate_on_graph``
    placed every judge's rows. A placed row's outcome is the evaluated result's outcome (``ran``) of the record with
    that id (``ran_ids``), or an unassessed outcome when the result carries no outcomes or no single row with that
    id, with each verifier appended as an advisory naming it, in verifier order, in place of any advisory an earlier
    evaluation of the result gave the same verifier; a row whose text was edited under a kept id keeps the run's
    verdict on the run's own text. A row that cannot be placed (no id, a null, an unknown or a repeated one) is unassessed
    and unprotected, and each verifier reads ``could_not_assess`` with cause ``unplaced``. A placed row's advisory
    is the one the evaluated result reports for that verifier, which already judged whether the verdict counts. A
    verifier that gave no assessment is ``could_not_assess`` with its execution code (``raised``, or ``blocked``
    when an earlier verifier of the row failed) as the cause. The ungraded rewrite judge reports ``scored`` when it
    returned scores and ``not_applicable`` on a row it skips by design."""
    ungraded = _ASSESSMENTS[COL_JUDGE_EVALUATION][0]
    names = result.prepared.names
    positions = source_positions(source, output)
    verifiers = [i for i, (_, op) in enumerate(result.prepared.workflow.flatten()) if op.is_verifier]
    errors = {(e.unit, e.node): e.reason for e in result.state.entries if e.status == KStatus.FAILED}
    ledger = result.ledger()  # target-major; a verifier that never ran is ``blocked``
    unassessed = TargetOutcome("success", "not_assessed", False, False)
    by_id: dict[str, TargetOutcome] = {}
    if ran is not None and ran_ids is not None and len(ran) == len(ran_ids):
        counts = Counter(ran_ids)
        by_id = {i: outcome for i, outcome in zip(ran_ids, ran) if counts[i] == 1}
    source_ids = record_ids(source) or ()

    def advisory(p: int, i: int) -> Advisory:
        found = next((a for a in result.outcomes[p].advisories if a.verifier == names[i]), None)
        if found is None:
            cause = errors.get((p, i), ledger[p * len(names) + i][2])
            return Advisory(names[i], names[i], "could_not_assess", cause)
        if (found.status, found.cause) == ("could_not_assess", "not_applicable"):
            return Advisory(names[i], names[i], "not_applicable")
        if found.status == "passed" and names[i] == ungraded:
            return replace(found, status="scored")
        return found

    # Every judge's advisory, active in this call or not: a result shows only this evaluation's judges.
    judges = {"coverage", *(name for name, _ in _ASSESSMENTS.values())}

    def reported(p: int | None) -> TargetOutcome:
        if p is None:
            unplaced = (Advisory(names[i], names[i], "could_not_assess", _UNPLACED_CAUSE) for i in verifiers)
            return replace(unassessed, advisories=tuple(unplaced))
        base = by_id.get(source_ids[p], unassessed)
        kept = (a for a in base.advisories if a.verifier not in judges)  # any earlier evaluation's judges
        return replace(base, advisories=(*kept, *(advisory(p, i) for i in verifiers)))

    return tuple(reported(p) for p in positions)


def _judged_by_rewrite_judge(metrics: dict) -> bool:
    """Whether the rewrite judge scores the row: it skips rows with neither an explicit nor a latent entity; unknown
    when the explicit column is absent. A trace without the latent column reads as having no latent entity."""
    if COL_ENTITIES_BY_VALUE not in metrics:
        return True
    return routes_to_rewrite(metrics[COL_ENTITIES_BY_VALUE], metrics.get(COL_LATENT_ENTITIES))


def _flag_missed_entities(df: pd.DataFrame) -> pd.DataFrame:
    """Set needs_human_review from the run's own flag and this evaluation's missed entities.

    The run's flag is kept in a private column the first time a result is evaluated, so a later evaluation of that
    result adds only its own coverage misses and never keeps an earlier evaluation's.
    """
    if COL_NEEDS_HUMAN_REVIEW not in df.columns or COL_MISSED_ENTITIES not in df.columns:
        return df
    run_flag = (
        df[COL_RUN_NEEDS_HUMAN_REVIEW] if COL_RUN_NEEDS_HUMAN_REVIEW in df.columns else df[COL_NEEDS_HUMAN_REVIEW]
    )
    # .str.len() sizes list and array cells and gives NaN for None or NaN; astype(object) keeps .str
    # usable when every cell is NaN.
    missed = df[COL_MISSED_ENTITIES].astype(object).str.len().gt(0)
    return df.assign(**{COL_RUN_NEEDS_HUMAN_REVIEW: run_flag, COL_NEEDS_HUMAN_REVIEW: run_flag.mask(missed, True)})


def _log_unavailable_scores(
    dataframe: pd.DataFrame,
    checks: list[tuple[str, str, pd.Series | None]],
    *,
    group_label: str,
) -> None:
    """Warn for unavailable active-judge scores."""
    unavailable_scores: list[tuple[str, int, int]] = []
    for label, column, expected_mask in checks:
        applicable = dataframe if expected_mask is None else dataframe.loc[expected_mask]
        applicable_count = len(applicable)
        if applicable_count == 0:
            continue
        unavailable = applicable_count if column not in applicable.columns else int(applicable[column].isna().sum())
        if unavailable:
            unavailable_scores.append((label, unavailable, applicable_count))
        else:
            logger.debug("%s score available for all %d applicable records.", label.capitalize(), applicable_count)
    if len(unavailable_scores) == 1:
        label, unavailable, applicable_count = unavailable_scores[0]
        logger.warning("%s score unavailable for %d/%d records.", label.capitalize(), unavailable, applicable_count)
    elif unavailable_scores:
        details = "; ".join(
            f"{label}: {unavailable}/{applicable_count}" for label, unavailable, applicable_count in unavailable_scores
        )
        logger.warning("%s scores unavailable — %s.", group_label, details)


def _input_unit(count: int, *, bound: bool, trace: bool) -> str:
    if bound:
        return "selected field" if count == 1 else "selected fields"
    if trace:
        return "trace leaf" if count == 1 else "trace leaves"
    return "records"


def _log_release(output: BoundResult | TraceResult, processed: int, failures: int) -> None:
    """Count actual published groups. A Record may contain several source rows."""
    if not logger.isEnabledFor(logging.INFO):
        return
    if isinstance(output, BoundResult):
        records = {field.record for field in output.fields}
        withheld = {
            field.record
            for field in output.fields
            if field.source.name not in output.released.get(field.source.row_id, {})
        }
        total, held = len(records), len(withheld)
        group = "Record" if total == 1 else "Records"
    else:
        total, held = len(output.traces), len(output.withheld)
        group = "trace" if total == 1 else "traces"
    logger.info(
        "🎉 Pipeline complete — %d %s processed, %d processing %s, %d %s (%d released, %d withheld)",
        processed,
        _input_unit(processed, bound=isinstance(output, BoundResult), trace=isinstance(output, TraceResult)),
        failures,
        "failure" if failures == 1 else "failures",
        total,
        group,
        total - held,
        held,
    )


def _log_session_changes(session_changes: SessionCallChanges | None) -> None:
    if session_changes is not None:
        logger.info(
            LOG_INDENT + "session changes: %s",
            ", ".join(f"{n} {name}" for name, n in dataclasses.asdict(session_changes).items()),
        )


@contextlib.contextmanager
def _session_changes_deferred(session: Session | None) -> Generator[None]:
    """The public call's boundary for a stable Session: the assignments the call decides reach the Session only when
    the block ends without raising, after the result is built. A call that raises leaves the Session as it was."""
    if session is None or not session.mode.stable_replacements:
        yield
        return
    with session._deferred():
        yield


def _override(owner: object, expected: type, names: Sequence[str]) -> str | None:
    """Identify replaced methods, including stock methods rebound to another instance."""
    for name in names:
        method = getattr(owner, name, None)
        if (
            getattr(method, "__func__", None) is not getattr(expected, name)
            or getattr(method, "__self__", None) is not owner
        ):
            return name
    return None


def _replacement_override(runner: ReplacementWorkflow) -> str | None:
    return _override(runner, ReplacementWorkflow, ("run", "run_with_detection"))


def _require_stock_replacement(runner: ReplacementWorkflow) -> None:
    if _replacement_override(runner):
        raise InvalidConfigError(
            "Binding declarations require the stock Substitute runner or a built-in local strategy."
        )


def _admit_runner(runner: ReplacementWorkflow, config: AnonymizerConfig, *, stable: bool) -> None:
    """A stable Session needs every hook. Record mode would silently skip a custom map hook."""
    hook = _replacement_override(runner) if stable else None
    workflow = getattr(runner, "_llm_workflow", None)
    if hook:
        name = f"{hook}()"
    elif (
        isinstance(config.replace, Substitute)
        and workflow is not None
        and _override(workflow, LlmReplaceWorkflow, ("generate_validated_maps",))
    ):
        name = "generate_validated_maps() on its replacement map workflow"
    else:
        return
    if stable:
        raise InvalidConfigError(
            f"A custom replace runner that overrides {name} cannot take part in a stable Session: Anonymizer "
            "cannot verify that an override passes the Session on, and one that does not would give substitutes "
            "the Session never records. This includes an override that forwards **kwargs. To change the replace "
            "model, set it through model_configs; to keep a custom runner, pass no stable Session and, for "
            "Substitute, use consistency 'record'."
        )
    else:
        raise InvalidConfigError(
            "A custom replace runner whose map workflow overrides generate_validated_maps() cannot run Substitute in "
            "record mode: a custom replacement-map workflow is not supported in record mode on this route. To change "
            "the replace model, set it through model_configs."
        )


def _detection_options(config: AnonymizerConfig) -> DetectionOptions:
    """Ask once for selected and preserved labels. Preservation never overrides an explicit exclusion."""
    detect = config.detect
    options = detect.resolve()
    if not config.rewrite or not config.rewrite.preserve:
        return options
    if set(config.rewrite.preserve) & label_keys(options.excluded_labels):
        raise InvalidConfigError("A preserved label cannot be excluded from detection.")
    selected = label_keys(options.ordered_labels)
    extra = [label for label in config.rewrite.preserve if label not in selected]
    if not extra:
        return options
    expanded = detect.model_copy(update={"entity_labels": [*options.ordered_labels, *extra]}).resolve()
    # An open label set stays open even after adding a preservation rule.
    return expanded if options.strict_labels else dataclasses.replace(expanded, entity_labels=None)


def _initialize_logging() -> None:
    """Run one-time logging setup if the user hasn't already called configure_logging()."""
    from anonymizer import logging as _logging_mod

    if _logging_mod._configured:
        return
    configure_logging()


@runtime_checkable
class _DetectionExport(Protocol):
    def build_detection_config(
        self, dataframe: pd.DataFrame, *, seed_path: str | Path, options: DetectionOptions, context: RunContext
    ) -> DataDesignerConfigBuilder: ...

    def build_detection_builder_for_seed(
        self, *, seed_path: str | Path, options: DetectionOptions, context: RunContext, job_index: int, num_jobs: int
    ) -> DataDesignerConfigBuilder: ...


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _in_copied_context(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """Run ``fn`` in a copy of the caller's context: it sees the caller's context values, and values it sets,
    including a caller-supplied runner's, do not leak back to the caller."""

    @functools.wraps(fn)
    def call(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        return contextvars.copy_context().run(fn, *args, **kwargs)

    return call


def _as_preview(result: AnonymizerResult, num_records: int, method: ReplaceMethod | None) -> PreviewResult:
    """Preserve the requested row count and the evidence used by subsequent evaluation."""
    # Transfer shared constructor fields shallowly, preserving frame identity and private evidence.
    values = {f.name: getattr(result, f.name) for f in dataclasses.fields(AnonymizerResult) if f.init}
    values["replace_method"] = method
    output = PreviewResult(preview_num_records=num_records, **values)
    output._occurrence_edits = result._occurrence_edits
    output._shaping_labels = result._shaping_labels
    return output


class _ObservationOptions(TypedDict, total=False):
    observation: Observation


def _provided(observation: Observation | None) -> _ObservationOptions:
    """Keep the original call shape for overrides that predate observation reuse."""
    return {} if observation is None else {"observation": observation}


@dataclasses.dataclass(frozen=True, repr=False)
class _DetectionCall:
    """Use the same admitted context for placement and downstream work."""

    context: RunContext
    detect: Callable[[pd.DataFrame], DetectionFrame]
    reused: bool = False


class _ReplayOptions(TypedDict, total=False):
    replay: _DetectionCall


def _replay_options(replay: _DetectionCall | None) -> _ReplayOptions:
    return {} if replay is None else {"replay": replay}


class Anonymizer:
    """Public facade for anonymization workflows."""

    def __init__(
        self,
        *,
        model_configs: str | Path | None = None,
        model_providers: list[ModelProvider] | str | Path | None = None,
        artifact_path: str | Path | None = None,
        data_designer: DataDesigner | None = None,
        data_designer_run_config: RunConfig | None = None,
        detection_workflow: DetectionWorkflow | EntityDetectionWorkflow | None = None,
        replace_runner: ReplacementWorkflow | None = None,
        rewrite_runner: RewriteWorkflow | None = None,
        combined_rewrite_runner: CombinedRewriteWorkflow | None = None,
    ) -> None:
        """Create an Anonymizer instance.

        The custom runner interfaces for replacement, staged rewrite and combined rewrite
        may change in a later release.

        Args:
            model_configs: Unified YAML (string or file path) defining the model
                pool and optional ``selected_models`` overrides. ``None`` uses
                bundled defaults. See ``default_model_configs/README.md``.
            model_providers: Provider definitions (list, YAML string, or file path).
                Each provider maps a name to an endpoint and API key. ``None`` uses
                bundled defaults from ``default_model_configs/providers.yaml``.
            artifact_path: Directory for intermediate artifacts. Defaults to
                ``.anonymizer-artifacts``.
            data_designer: Pre-configured DataDesigner instance (advanced usage).
            data_designer_run_config: Optional DataDesigner run configuration
                applied to the Anonymizer-managed or caller-supplied DataDesigner
                instance. Use this for DataDesigner execution knobs such as
                ``buffer_size`` and ``max_in_flight_tasks``.
            detection_workflow: Custom detection workflow (advanced/testing), called as
                ``run(dataframe, *, options, context, latent_goal)``; see
                ``anonymizer.interface.workflows``. Every detector's ``run`` returns a ``DetectorResult``,
                the built-in ``EntityDetectionWorkflow`` and its subclasses included; a result that
                cannot be placed against the input raises ``InvalidDetectorResultError``
                before any model call. The span rules and the failures a record can get
                are in "Custom detection workflows" on the detection concepts page.
            replace_runner: Custom replacement workflow (advanced/testing). Its ``evaluate()`` must keep each row's
                record id: ``evaluate()`` matches judge rows to records only by id, reports a row without one
                unassessed, and reports a row given another record's id as that record.
            rewrite_runner: Custom rewrite workflow (advanced/testing). Its ``evaluate()`` must keep each row's record
                id, as for ``replace_runner``.
            combined_rewrite_runner: Custom combined rewrite workflow (advanced/testing).
        """
        _initialize_logging()
        # Tag DataDesigner telemetry events so they're filterable as anonymizer traffic in
        # the shared NeMo dashboards. `setdefault` so users (or upstream hosts) can override.
        os.environ.setdefault("NEMO_SESSION_PREFIX", "anonymizer-")
        os.environ.setdefault("NEMO_DEPLOYMENT_TYPE", "sdk")
        resolved_artifact_path = Path(artifact_path or ".anonymizer-artifacts")
        try:
            parsed = parse_model_configs(model_configs)
            self._model_configs = parsed.model_configs
            self._selected_models = parsed.selected_models
            self._resolved_providers = parse_model_providers(model_providers)
            # When the caller supplies a preconfigured DataDesigner, provider
            # registration is owned by that instance — our resolved providers
            # (bundled defaults when model_providers is None) are never passed to it
            # and only feed telemetry host classification. Validating the user's
            # model_configs against our defaults would wrongly reject configs that
            # reference providers registered on their own DataDesigner.
            if data_designer is None:
                validate_model_configs_reference_providers(self._model_configs, self._resolved_providers)
        except ValueError as exc:
            raise InvalidConfigError(str(exc)) from exc
        logger.info("🔧 Anonymizer initialized with %d model configs", len(self._model_configs))
        det = self._selected_models.detection
        logger.info(LOG_INDENT + "🔎 detector configured")
        logger.info(LOG_INDENT + "✅ validator pool size: %d", len(det.entity_validator))
        logger.info(LOG_INDENT + "🧩 augmenter configured")

        if data_designer is not None:
            self._data_designer = data_designer
        else:
            self._data_designer = DataDesigner(
                artifact_path=resolved_artifact_path,
                model_providers=self._resolved_providers,
            )
            reapply_log_levels()
        if data_designer_run_config is not None:
            self._data_designer.set_run_config(data_designer_run_config)
        self._adapter = NddAdapter(data_designer=self._data_designer)
        self._detection_workflow: DetectionWorkflow | EntityDetectionWorkflow = (
            detection_workflow or EntityDetectionWorkflow(adapter=self._adapter)
        )
        self._replace_runner = replace_runner or ReplacementWorkflow(
            llm_workflow=LlmReplaceWorkflow(adapter=self._adapter),
            detection_judge=DetectionJudgeWorkflow(adapter=self._adapter),
            type_fidelity_judge=TypeFidelityJudgeWorkflow(adapter=self._adapter),
            relational_consistency_judge=RelationalConsistencyJudgeWorkflow(adapter=self._adapter),
            attribute_fidelity_judge=AttributeFidelityJudgeWorkflow(adapter=self._adapter),
            adapter=self._adapter,
        )
        self._rewrite_runner = rewrite_runner or RewriteWorkflow(adapter=self._adapter)
        self._combined_rewrite_runner = combined_rewrite_runner or CombinedRewriteWorkflow(adapter=self._adapter)

    @_in_copied_context
    def observe(
        self,
        *,
        data: BoundInput | TraceInput,
        detect: Detect,
        detector: Detector | None = None,
    ) -> Observation:
        """Detect selected fields or trace leaves once, without protection or release.

        Pass the result as ``observation`` to a compatible assessment or replacement.
        Use the same detection policy and, for custom field detection, the same callback.
        The returned evidence can contain sensitive input. Nothing is cached on this client.
        """
        plan = Plan(data, detect._snapshot(), detector)
        return cast(Observation, self._submit(plan, session=None, observing=True))

    def stock(self, plan: Plan[BoundInput]) -> StockWorkflow:
        """Declare an inspectable stock protection workflow for bound fields without running it."""
        stock = StockWorkflow(plan)
        self._check_stock_runner(stock)
        return stock

    def _check_stock_runner(self, stock: StockWorkflow) -> None:
        config = stock.plan.config
        assert config is not None
        if config.rewrite is not None:
            self._require_stock_rewrite(config.rewrite)
        else:
            _require_stock_replacement(self._replace_runner)

    @overload
    def execute(self, plan: DetectionPlan[BoundInput] | DetectionPlan[TraceInput]) -> Observation: ...

    @overload
    def execute(
        self,
        plan: Plan[BoundInput] | StockWorkflow,
        *,
        session: Session | None = None,
        observation: Observation | None = None,
    ) -> BoundResult: ...

    @overload
    def execute(
        self, plan: Plan[TraceInput], *, session: Session | None = None, observation: Observation | None = None
    ) -> TraceResult: ...

    @_in_copied_context
    def execute(
        self,
        plan: Plan[BoundInput]
        | Plan[TraceInput]
        | DetectionPlan[BoundInput]
        | DetectionPlan[TraceInput]
        | StockWorkflow,
        *,
        session: Session | None = None,
        observation: Observation | None = None,
    ) -> BoundResult | TraceResult | Observation:
        """Execute the declared task, optionally reusing detection for assessment or replacement."""
        if isinstance(plan, StockWorkflow):
            if type(plan) is not StockWorkflow:
                raise InvalidConfigError("Expected a stock workflow.")
            validate_plan(plan.plan)
            self._check_stock_runner(plan)
            return cast(BoundResult, self._submit(plan.plan, session=session, observation=observation, stock=plan))
        if isinstance(plan, DetectionPlan):
            if not isinstance(plan.data, (BoundInput, TraceInput)) or not isinstance(plan.config, Detect):
                raise InvalidConfigError("Expected bound fields or a trace and a detection policy.")
            if session is not None or observation is not None:
                raise InvalidConfigError("Detection alone cannot take a Session or an observation.")
            return self.observe(data=plan.data, detect=plan.config, detector=plan.detector)

        validate_plan(plan)
        options = _provided(observation)
        if plan.config is None:
            if session is not None or plan.check is None or not isinstance(plan.data, BoundInput):
                raise InvalidConfigError("Assessment requires bound fields and a check, without a Session.")
            return self.assess(data=plan.data, detect=plan.detect, check=plan.check, detector=plan.detector, **options)
        if isinstance(plan.data, TraceInput):
            return self.run(data=plan.data, config=plan.config, session=session, **options)
        return self.run(
            data=plan.data,
            config=plan.config,
            session=session,
            detector=plan.detector,
            proposer=plan.proposer,
            **options,
        )

    @_in_copied_context
    def assess(
        self,
        *,
        data: BoundInput,
        detect: Detect,
        check: Check,
        detector: Detector | None = None,
        observation: Observation | None = None,
    ) -> BoundResult:
        """Inspect selected fields from fresh or supplied detection, without protection or release."""
        plan = Plan(data, detect, detector, check=check)
        return cast(BoundResult, self._submit(plan, session=None, **_provided(observation)))

    def _detector(
        self,
        detection: DetectionOptions,
        run_context: RunContext,
        latent_goal: PrivacyGoal | None,
        bound: BoundCall | None,
        declared: Mapping[str, tuple[DetectedSpan, ...]] | None = None,
        *,
        keep_spans: bool = False,
    ) -> Callable[[pd.DataFrame], DetectionFrame]:
        def detect(frame: pd.DataFrame) -> DetectionFrame:
            # Resolve each answer against the unchanged input even when a custom workflow edits its copy.
            if bound is not None and bound.detector is not None:
                returned: object = bound.detect(frame)
            else:
                returned = self._detection_workflow.run(
                    frame.copy(), options=detection, context=run_context, latent_goal=latent_goal
                )
            validated = validate_detector_result(frame, returned)
            capture_spans = keep_spans or bound is not None
            rendered = (
                render_detector_result(frame, validated, declared=declared, keep_spans=capture_spans)
                if declared or capture_spans
                else render_detector_result(frame, validated)
            )
            return dataclasses.replace(rendered, labels=detection.ordered_labels, include_origins=bound is not None)

        return detect

    @overload
    def run(
        self,
        *,
        config: AnonymizerConfig,
        data: AnonymizerInput | TextRecordsInput,
        session: Session | None = None,
    ) -> AnonymizerResult: ...

    @overload
    def run(
        self,
        *,
        config: AnonymizerConfig,
        data: TraceInput,
        session: Session | None = None,
        observation: Observation | None = None,
    ) -> TraceResult: ...

    @overload
    def run(
        self,
        *,
        config: AnonymizerConfig,
        data: BoundInput,
        session: Session | None = None,
        detector: Detector | None = None,
        proposer: Proposer | None = None,
        observation: Observation | None = None,
    ) -> BoundResult: ...

    @_in_copied_context
    def run(
        self,
        *,
        config: AnonymizerConfig,
        data: AnonymizerInput | TextRecordsInput | TraceInput | BoundInput,
        session: Session | None = None,
        detector: Detector | None = None,
        proposer: Proposer | None = None,
        observation: Observation | None = None,
    ) -> AnonymizerResult | TraceResult | BoundResult:
        """Run the full anonymization pipeline (detection + replacement).

        No LLM evaluation judges run here — pass the result to
        :meth:`evaluate` when you want the Judge Agreement scores.

        Args:
            config: Workflow behavior — replace strategy, entity labels, thresholds.
            data: File-backed records, in-memory records, bound fields or selected traces.
            detector: Optional per-field detector for bound fields.
            proposer: Optional substitute proposals by alias for bound fields.
            observation: Reuse compatible detection for bound or trace replacement only.
            session: A ``Session`` from ``anonymizer.graph``. Pass the same
                ``Session(stable_replacements=True)`` to several calls and Substitute gives each
                normalized value (by subject and label too for bound mentions) the same substitute in every call; Redact,
                Annotate and Hash leave it unchanged. Rewrite, and a custom replace runner that
                overrides ``run()``, ``run_with_detection()`` or its map workflow's
                ``generate_validated_maps()``, even one that forwards ``**kwargs``, reject a stable
                Session with ``InvalidConfigError`` before detection; under Substitute, an override
                of ``generate_validated_maps()`` is rejected without one too. Under
                ``Substitute(consistency="session")`` without a ``session``, the call uses a fresh
                stable Session of its own; a passed Session must then be stable.
                Its snapshot holds original values in plain text. See the Replace concepts page.
        """
        plan = Plan(data, config.detect, detector, config, proposer)
        return cast(
            AnonymizerResult | TraceResult | BoundResult, self._submit(plan, session=session, **_provided(observation))
        )

    def export_detection_config(
        self,
        *,
        config: AnonymizerConfig,
        data: AnonymizerInput | TextRecordsInput,
        seed_path: str | Path,
    ) -> DataDesignerConfigBuilder:
        """Build (without running) the core detection workflow as a DataDesigner config.

        For handing the detection pipeline to an *external* at-scale executor (e.g. an
        on-SLURM DataDesigner orchestrator) instead of running it in-process. Reads
        ``data``, resolves the same detection model configs/selections as :meth:`run`,
        writes the seed dataset to ``seed_path``, and returns the
        ``DataDesignerConfigBuilder`` for the GLiNER + LLM-validate/augment workflow.
        The external runtime supplies the model providers (e.g. served vLLM endpoints);
        its per-record output carries the finalized entity columns to score.

        Args:
            config: Same workflow config as :meth:`run` (entity labels, thresholds).
            data: Input source (the records to detect over).
            seed_path: Destination parquet path for the seed dataset.
        """
        self._validate_preflight_config(config)
        exporter = self._detection_exporter()
        resolved = read_input(data)
        return exporter.build_detection_config(
            resolved.dataframe,
            seed_path=seed_path,
            options=_detection_options(config),
            context=self._run_context(data_summary=data.data_summary, preview_num_records=None),
        )

    def export_detection_builder_for_seed(
        self,
        *,
        config: AnonymizerConfig,
        seed_path: str | Path,
        job_index: int = 0,
        num_jobs: int = 1,
        data_summary: str | None = None,
    ) -> DataDesignerConfigBuilder:
        """Build the detection workflow reading an EXISTING seed parquet (no write).

        Like :meth:`export_detection_config`, but points at a seed dataset that the
        submitting side has already materialized. ``num_jobs > 1`` selects one ordered
        partition (``job_index`` of ``num_jobs``). Serialize the returned builder with
        ``builder.get_builder_config().to_json()`` and reconstruct it on a worker with
        ``DataDesignerConfigBuilder.from_config()``. The worker must have
        ``nemo-anonymizer`` installed so Data Designer can discover the detection plugins,
        and ``seed_path`` must resolve to an existing file when the worker reconstructs
        the config. Runtime model providers remain external to the serialized config.
        """
        self._validate_preflight_config(config)
        return self._detection_exporter().build_detection_builder_for_seed(
            seed_path=seed_path,
            options=_detection_options(config),
            context=self._run_context(data_summary=data_summary, preview_num_records=None),
            job_index=job_index,
            num_jobs=num_jobs,
        )

    def _detection_exporter(self) -> _DetectionExport:
        workflow = self._detection_workflow
        if not isinstance(workflow, _DetectionExport):
            raise InvalidConfigError("this detection_workflow does not support export")
        return workflow

    def _run_context(self, *, data_summary: str | None, preview_num_records: int | None) -> RunContext:
        """One context per call."""
        return RunContext(
            model_configs=tuple(self._model_configs),
            models=self._selected_models,
            data_summary=data_summary,
            preview_num_records=preview_num_records,
        )

    @overload
    def preview(
        self,
        *,
        config: AnonymizerConfig,
        data: AnonymizerInput | TextRecordsInput,
        num_records: int = 10,
        session: Session | None = None,
    ) -> PreviewResult: ...

    @overload
    def preview(
        self,
        *,
        config: AnonymizerConfig,
        data: TraceInput,
        num_records: int = 10,
        session: Session | None = None,
    ) -> TraceResult: ...

    @overload
    def preview(
        self,
        *,
        config: AnonymizerConfig,
        data: BoundInput,
        num_records: int = 10,
        session: Session | None = None,
        detector: Detector | None = None,
        proposer: Proposer | None = None,
    ) -> BoundResult: ...

    @_in_copied_context
    def preview(
        self,
        *,
        config: AnonymizerConfig,
        data: AnonymizerInput | TextRecordsInput | TraceInput | BoundInput,
        num_records: int = 10,
        session: Session | None = None,
        detector: Detector | None = None,
        proposer: Proposer | None = None,
    ) -> PreviewResult | TraceResult | BoundResult:
        """Run the pipeline on a subset of records for quick inspection.

        No LLM evaluation judges run here — pass the result to
        :meth:`evaluate` when you want the Judge Agreement scores.

        Args:
            config: Workflow behavior — replace strategy, entity labels, thresholds.
            data: File-backed records, in-memory records, bound fields or selected traces.
            detector: Optional per-field detector for bound fields.
            proposer: Optional substitute proposals by alias for bound fields.
            num_records: Maximum whole Records or traces to process (default 10).
            session: A ``Session`` kept across calls, as in :meth:`run`.
        """
        plan = Plan(data, config.detect, detector, config, proposer)
        return cast(
            PreviewResult | TraceResult | BoundResult,
            self._submit(plan, session=session, task=TaskEnum.PREVIEW, num_records=num_records),
        )

    def _submit(
        self,
        plan: Plan[PlanSource],
        *,
        session: Session | None,
        task: TaskEnum = TaskEnum.BATCH,
        num_records: int = 0,
        observing: bool = False,
        stock: StockWorkflow | None = None,
        observation: Observation | None = None,
    ) -> AnonymizerResult | PreviewResult | TraceResult | BoundResult | Observation:
        """Admit one declaration and bind whole Records before selecting the physical rows."""
        config = plan.config
        source = plan.data
        preview = task == TaskEnum.PREVIEW
        if config is not None:
            session = self._admit_config(config, session)
        elif observing:
            if not isinstance(source, (BoundInput, TraceInput)):
                raise InvalidConfigError("Observation requires bound fields or traces.")
        elif not isinstance(source, BoundInput):
            raise InvalidConfigError("Assessment requires bound fields.")

        check_cancelled()
        replay = None
        workflow = self._detection_workflow
        if observation is not None:
            if preview or not isinstance(source, (BoundInput, TraceInput)):
                raise InvalidConfigError("Observation reuse requires a full call on bound fields or traces.")
            if config is not None and config.rewrite is not None:
                raise InvalidConfigError("Rewrite cannot reuse an observation.")
            if config is not None:
                _require_stock_replacement(self._replace_runner)
            context = self._run_context(data_summary=None, preview_num_records=None)
            validate_observation(observation, source, plan.detect, plan.detector, workflow, context=context)
            replay = _DetectionCall(
                context,
                functools.partial(
                    reuse_observation, observation, source, plan.detect, plan.detector, workflow, context=context
                ),
                reused=True,
            )

        trace = None
        bound = None
        data: AnonymizerInput | TextRecordsInput
        if isinstance(source, BoundInput):
            if config is not None and config.rewrite is not None:
                self._require_stock_rewrite(config.rewrite)
            if preview:
                validate_bound(source)
            selected = source._preview(num_records) if preview else source
            if observing:
                bound = BoundCall(selected, None, None, plan.detector, None, observing=True)
            else:
                bound = BoundCall(selected, config, session, plan.detector, plan.proposer)
                if stock is not None:
                    stock._prepare(session)
                    bound.stock = stock
            binding = bound
            data = TextRecordsInput(records=bound.records)
        elif plan.detector is not None or plan.proposer is not None:
            raise InvalidConfigError("Custom callbacks require bound fields.")
        elif isinstance(source, TraceInput):
            if observing:
                trace = bind_trace(source)
            else:
                assert config is not None
                trace = bind_replacement(
                    config, source, self._replace_runner, session, num_records if preview else None
                )
            binding = trace
            if not (records := binding.records):
                if observing:
                    context = self._run_context(data_summary=None, preview_num_records=None)
                    return create_observation(
                        trace.data, plan.detect, None, workflow, None, None, binding=trace, context=context
                    )
                check_cancelled()
                empty = binding.release(())
                _log_release(empty, 0, 0)
                check_cancelled()
                return empty
            data = TextRecordsInput(records=records)
        else:
            binding = None
            data = source

        # For selected Records and traces the limit already applied to groups. Send all their members.
        limit = num_records if preview else None
        if preview and binding is not None and isinstance(data, TextRecordsInput):
            limit = len(data.records)
        resolved = read_input(data, nrows=limit)
        if trace is not None and replay is None and ((declared := trace.evidence()) or observing):
            context = self._run_context(data_summary=None, preview_num_records=limit)
            replay = _DetectionCall(
                context, self._detector(plan.detect.resolve(), context, None, None, declared, keep_spans=observing)
            )
        if config is None:
            frame = with_record_ids(resolved.dataframe)
            context = replay.context if replay else self._run_context(data_summary=None, preview_num_records=None)
            observe = replay.detect if replay else self._detector(plan.detect.resolve(), context, None, bound)
            if observing:
                assert isinstance(source, (BoundInput, TraceInput))
                return create_observation(
                    trace.data if trace is not None else source,
                    plan.detect,
                    plan.detector,
                    workflow,
                    frame,
                    observe,
                    binding=trace,
                    context=context,
                )
            assert bound is not None
            if plan.check is None:
                raise InvalidConfigError("Expected a synchronous callback.")
            return bound.assess(frame, observe, plan.check)

        input_df = resolved.dataframe
        t_start = time.perf_counter()
        status = TaskStatusEnum.COMPLETED
        result: AnonymizerResult | None = None
        # The Session takes the call's assignments when this block ends: after the result is built and telemetry
        # is sent, and not at all when either raises.
        with _session_changes_deferred(session):
            try:
                with trace_graph(binding) as graph:
                    result = self._run_internal(
                        config=config,
                        data=data,
                        resolved=resolved,
                        preview_num_records=limit,
                        session=session,
                        binding_graph=graph,
                        bound=bound,
                        **_replay_options(replay),
                    )
                check_cancelled()
                projected = binding.finish(result) if binding is not None else None
                check_cancelled()
                _log_session_changes(result.session_changes)
                if projected is None:
                    return _as_preview(result, num_records, config.replace) if preview else result
            except (
                KeyboardInterrupt,
                GeneratorExit,
                SystemExit,
                asyncio.CancelledError,
                concurrent.futures.CancelledError,
                WorkflowCancelled,
            ):
                status = TaskStatusEnum.CANCELED
                raise
            except Exception:
                # Some adapters wrap a cancellation in their own workflow exception.
                token = current_token()
                status = TaskStatusEnum.CANCELED if token is not None and token.cancelled else TaskStatusEnum.ERROR
                raise
            finally:
                self._maybe_emit_telemetry(
                    task=task,
                    status=status,
                    config=config,
                    data=data,
                    input_df=input_df,
                    result=result,
                    duration_sec=time.perf_counter() - t_start,
                )
                if status == TaskStatusEnum.COMPLETED:
                    check_cancelled()
            _log_release(projected, len(input_df), len(result.failed_records))
            check_cancelled()
            return projected

    @_in_copied_context
    def evaluate(
        self,
        output: AnonymizerResult | PreviewResult,
        *,
        config: EvaluateConfig | None = None,
    ) -> AnonymizerResult:
        """Run LLM-as-judge evaluation on a prior ``preview()`` / ``run()`` output.

        The anonymization strategy is read from the result (set when ``run()`` /
        ``preview()`` produced it), so users don't restate it and can't mis-state it.

        Typical flow::

            preview = anonymizer.preview(config=cfg, data=src, num_records=15)
            evaluated = anonymizer.evaluate(preview)
            evaluated.display_record(0)

        Save/reload across sessions::

            import pickle

            with open("/tmp/preview.pkl", "wb") as f:
                pickle.dump(preview, f)
            # … later …
            with open("/tmp/preview.pkl", "rb") as f:
                loaded = pickle.load(f)
            evaluated = anonymizer.evaluate(loaded)

        Args:
            output: An :class:`AnonymizerResult` or :class:`PreviewResult` from
                a prior ``preview()`` / ``run()``. Carries the trace dataframe,
                the resolved text-column name, and the anonymization config.
            config: Optional :class:`EvaluateConfig` for evaluation-specific
                knobs (placeholder today; reserved for metric selection,
                per-judge model/prompt overrides, etc.).
        """
        evaluate_config = config or EvaluateConfig()
        rewrite_config = cast(PrivacyGoal | None, getattr(output, "rewrite_config", None))
        replace_method = cast(ReplaceMethod | None, getattr(output, "replace_method", None))
        text_column = output.resolved_text_column
        is_rewrite = rewrite_config is not None

        if not is_rewrite and replace_method is None:
            raise ValueError(
                "Cannot evaluate this output — it has no associated anonymization config. "
                "Pass an AnonymizerResult / PreviewResult produced by run() / preview(). "
                "Hand-built or legacy results need their `replace_method` or `rewrite_config` "
                "attribute set before calling evaluate()."
            )
        try:
            validate_model_alias_references(
                self._model_configs,
                self._selected_models,
                check_substitute=isinstance(replace_method, Substitute),
                check_rewrite=False,
                check_evaluate=True,
                check_rewrite_judge=is_rewrite,
                check_detection_validity_judge=evaluate_config.compute_detection_validity,
            )
        except ValueError as exc:
            raise InvalidConfigError(str(exc)) from exc

        entity_labels = getattr(output, "entity_labels", None)
        effective_entity_labels = getattr(output, "effective_entity_labels", None)
        excluded_entity_labels = getattr(output, "excluded_entity_labels", None)
        data_summary = getattr(output, "data_summary", None)
        num_records = len(output.trace_dataframe)
        mode_name = "rewrite" if is_rewrite else "replace"
        active_judges = ["rewrite_judge", "entity_coverage_judge"] if is_rewrite else ["entity_coverage_judge"]
        if evaluate_config.compute_detection_validity:
            active_judges.append("detection_validity_judge")
        if isinstance(replace_method, Substitute):
            active_judges.extend(
                [
                    "replace_type_fidelity_judge",
                    "replace_relational_consistency_judge",
                    "replace_attribute_fidelity_judge",
                ]
            )
        logger.info("🧪 Running %s evaluation on %d records", mode_name, num_records)
        logger.debug(
            "evaluation config: mode=%s, detection_validity=%s, entity_labels=%s, data_summary_provided=%s",
            mode_name,
            evaluate_config.compute_detection_validity,
            len(entity_labels) if entity_labels is not None else "default",
            bool(data_summary),
        )
        logger.debug("active evaluation judges: %s", ", ".join(active_judges))
        logger.debug("evaluation models configured")
        evaluation_start = time.perf_counter()
        # trace_dataframe is in user-facing form (e.g., 'biography' instead of
        # '__nemo_anonymizer_text_input__'). The judge prompts reference the
        # internal names, so reverse the rename before the DD call and re-apply
        # it on the result.
        # Judges read rows by index label, so they get a 0..n-1 index; the input's labels come back by record id.
        internal_df = from_output_shape(
            _rename_output_columns(output.trace_dataframe, resolved_text_column=text_column, reverse=True)
        ).reset_index(drop=True)
        if not evaluate_config.compute_detection_validity:
            # A judge inactive in this call leaves no columns from an earlier evaluation.
            internal_df = internal_df.drop(columns=list(DETECTION_JUDGE_COLUMNS), errors="ignore")

        def placed_edits(frame: pd.DataFrame) -> OccurrenceEdits:
            """Place bound edits by unique run ID before judging and again on the returned rows."""
            if not output._occurrence_edits or output._outcome_ids is None:
                return ()
            ran = pd.DataFrame({RECORD_ID_COLUMN: output._outcome_ids})
            return tuple(None if p is None else output._occurrence_edits[p] for p in source_positions(ran, frame))

        if rewrite_config is not None:

            def run_rewrite_judges(df: pd.DataFrame) -> tuple[pd.DataFrame, list[FailedRecord]]:
                logger.info(LOG_INDENT + "⚖️ Running rewrite judges")
                stage_start = time.perf_counter()
                rewrite_result = self._rewrite_runner.evaluate(
                    df,
                    model_configs=self._model_configs,
                    selected_models=self._selected_models.evaluate,
                    privacy_goal=rewrite_config,
                    compute_detection_validity=evaluate_config.compute_detection_validity,
                )
                entity_mask = (
                    rewrite_result.dataframe.apply(_judged_by_rewrite_judge, axis=1)
                    if COL_ENTITIES_BY_VALUE in rewrite_result.dataframe.columns
                    else None
                )
                rewrite_checks = [("rewrite judge", COL_JUDGE_EVALUATION, entity_mask)]
                if evaluate_config.compute_detection_validity:
                    rewrite_checks.append(("detection validity", COL_DETECTION_VALID, None))
                _log_unavailable_scores(
                    rewrite_result.dataframe,
                    rewrite_checks,
                    group_label="Rewrite evaluation",
                )
                logger.info(
                    LOG_INDENT + "📋 Rewrite judges complete [%.1fs]",
                    time.perf_counter() - stage_start,
                )
                return rewrite_result.dataframe, list(rewrite_result.failed_records)

            def run_coverage(df: pd.DataFrame) -> tuple[pd.DataFrame, list[FailedRecord]]:
                coverage_wf = EntityCoverageWorkflow(
                    adapter=self._adapter,
                    effective_entity_labels=effective_entity_labels,
                    entity_labels=entity_labels,
                    excluded_entity_labels=excluded_entity_labels,
                    data_summary=data_summary,
                )
                logger.info(LOG_INDENT + "🔎 Running entity coverage")
                stage_start = time.perf_counter()
                judged, coverage_failed = coverage_wf.run_non_critical(
                    df,
                    model_configs=self._model_configs,
                    selected_models=self._selected_models.evaluate,
                )
                _log_unavailable_scores(
                    judged,
                    [("entity coverage", COL_ENTITY_COVERAGE, None)],
                    group_label="Entity coverage",
                )
                logger.info(
                    LOG_INDENT + "📋 Entity coverage complete [%.1fs]",
                    time.perf_counter() - stage_start,
                )
                return judged, coverage_failed

            rewrite_columns = (
                COL_JUDGE_EVALUATION,
                *((COL_DETECTION_VALID,) if evaluate_config.compute_detection_validity else ()),
            )
            judged_df, all_failed, evaluation = _evaluate_on_graph(
                internal_df,
                COL_REWRITTEN_TEXT,
                [
                    _Judge(
                        "rewrite-judges",
                        OperationIO("rewrite_metrics", REWRITE_METRICS),
                        rewrite_columns,
                        run_rewrite_judges,
                        context=(COL_ENTITIES_BY_VALUE, COL_LATENT_ENTITIES),
                    ),
                    _Judge(
                        "coverage-judge",
                        OperationIO("coverage_metrics", COVERAGE_METRICS),
                        (COL_ENTITY_COVERAGE,),
                        run_coverage,
                    ),
                ],
            )
            judged_df = _flag_missed_entities(judged_df)
        else:
            if replace_method is None:
                raise ValueError("Replace evaluation requires an associated replace method.")

            def run_replace_judges(df: pd.DataFrame) -> tuple[pd.DataFrame, list[FailedRecord]]:
                logger.info(LOG_INDENT + "⚖️ Running replace judges")
                stage_start = time.perf_counter()
                options: dict[str, Any] = {}
                if (
                    output._occurrence_edits
                    and getattr(self._replace_runner.evaluate, "__func__", None) is ReplacementWorkflow.evaluate
                ):
                    options["occurrence_edits"] = placed_edits(df)
                replace_result = self._replace_runner.evaluate(
                    df,
                    effective_entity_labels=effective_entity_labels,
                    replace_method=replace_method,
                    model_configs=self._model_configs,
                    selected_models=self._selected_models.evaluate,
                    entity_labels=entity_labels,
                    excluded_entity_labels=excluded_entity_labels,
                    compute_detection_validity=evaluate_config.compute_detection_validity,
                    data_summary=data_summary,
                    **options,
                )
                _log_unavailable_scores(
                    replace_result.dataframe,
                    replace_checks,
                    group_label="Replace evaluation",
                )
                logger.info(
                    LOG_INDENT + "📋 Replace judges complete [%.1fs]",
                    time.perf_counter() - stage_start,
                )
                return replace_result.dataframe, replace_result.failed_records

            replace_checks = [("entity coverage", COL_ENTITY_COVERAGE, None)]
            if evaluate_config.compute_detection_validity:
                replace_checks.append(("detection validity", COL_DETECTION_VALID, None))
            if isinstance(replace_method, Substitute):
                replace_checks.extend(
                    [
                        ("type fidelity", COL_TYPE_FIDELITY_VALID, None),
                        ("relational consistency", COL_RELATIONAL_CONSISTENCY_VALID, None),
                        ("attribute fidelity", COL_ATTRIBUTE_FIDELITY_VALID, None),
                    ]
                )
            judged_df, all_failed, evaluation = _evaluate_on_graph(
                internal_df,
                COL_REPLACED_TEXT,
                [
                    _Judge(
                        "replace-judges",
                        OperationIO("replace_metrics", REPLACE_METRICS),
                        tuple(column for _, column, _ in replace_checks),
                        run_replace_judges,
                    )
                ],
            )
        renamed_trace = to_output_shape(
            _rename_output_columns(
                _with_input_index(judged_df, output.trace_dataframe), resolved_text_column=text_column
            )
        )
        outcomes = _reported_outcomes(
            evaluation,
            internal_df,
            judged_df,
            getattr(output, "_outcomes", None),  # absent on results pickled before outcomes were kept
            getattr(output, "_outcome_ids", None),
        )
        # The run's advisory checks carry forward; the judges add none. A result the run gave no outcomes (a custom
        # runner's), or one pickled before the field existed, has none: no findings column from its judges alone.
        advisory_checks: tuple[str, ...] = (
            _recorded_checks(output) if getattr(output, "_outcomes", None) is not None else ()
        )
        renamed_trace = _with_review_findings(
            renamed_trace, resolved_text_column=text_column, outcomes=outcomes, checks=advisory_checks
        )
        result = AnonymizerResult(
            dataframe=_withhold_unmet(
                _build_user_dataframe(
                    renamed_trace,
                    resolved_text_column=text_column,
                    id_column=output.id_column,
                    compute_detection_validity=evaluate_config.compute_detection_validity,
                ),
                resolved_text_column=text_column,
                outcomes=outcomes,
            ),
            trace_dataframe=renamed_trace,
            resolved_text_column=text_column,
            failed_records=all_failed,
            id_column=output.id_column,
            replace_method=None if is_rewrite else replace_method,
            rewrite_config=rewrite_config,
            effective_entity_labels=effective_entity_labels,
            entity_labels=entity_labels,
            excluded_entity_labels=excluded_entity_labels,
            data_summary=data_summary,
            _outcomes=outcomes,
            _outcome_ids=record_ids(judged_df),
            _delivery=output._evaluated_delivery(judged_df, outcomes),
            _advisory_checks=advisory_checks,
        )
        result._occurrence_edits = placed_edits(judged_df)
        if output._shaping_labels and output._outcome_ids is not None:
            ran = pd.DataFrame({RECORD_ID_COLUMN: output._outcome_ids})
            result._shaping_labels = tuple(
                () if p is None else output._shaping_labels[p] for p in source_positions(ran, judged_df)
            )
        if result.failed_records:
            logger.debug("%d evaluation failed record(s).", len(result.failed_records))
        logger.info(
            "🎉 Evaluation complete — %d records processed [%.1fs]",
            num_records,
            time.perf_counter() - evaluation_start,
        )
        return result

    def validate_config(self, config: AnonymizerConfig) -> None:
        """Validate that the active workflow config is compatible with model selections, and that its replace runner
        can take the Session that ``consistency="session"`` starts. No record is read or processed."""
        self._admit_config(config, None)

    def _admit_config(self, config: AnonymizerConfig, session: Session | None) -> Session | None:
        self._validate_preflight_config(config)
        return self._resolve_session(config, session)

    def _run_internal(
        self,
        *,
        config: AnonymizerConfig,
        data: AnonymizerInput | TextRecordsInput,
        resolved: ResolvedInput,
        preview_num_records: int | None,
        session: Session | None = None,
        binding_graph: ProtectionGraph | None = None,
        bound: BoundCall | None = None,
        replay: _DetectionCall | None = None,
    ) -> AnonymizerResult:
        input_df = resolved.dataframe
        mode = "replace" if config.replace is not None else "rewrite"
        strategy = type(config.replace).__name__ if config.replace is not None else "Rewrite"
        with stage_timer(
            "Anonymizer._run_internal",
            mode=mode,
            strategy=strategy,
            input_row_count=len(input_df),
            preview_num_records=preview_num_records,
        ) as measurement:
            record_run_metadata(
                config=config,
                data=data,
                mode=mode,
                strategy=strategy,
                input_row_count=len(input_df),
                preview_num_records=preview_num_records,
                model_configs=self._model_configs,
            )
            result = self._run_internal_impl(
                config=config,
                data=data,
                resolved=resolved,
                preview_num_records=preview_num_records,
                session=session,
                binding_graph=binding_graph,
                bound=bound,
                **_replay_options(replay),
            )
            measurement.update(
                output_row_count=len(result.trace_dataframe),
                failed_record_count=len(result.failed_records),
            )
            return result

    def _run_internal_impl(
        self,
        *,
        config: AnonymizerConfig,
        data: AnonymizerInput | TextRecordsInput,
        resolved: ResolvedInput,
        preview_num_records: int | None,
        session: Session | None = None,
        binding_graph: ProtectionGraph | None = None,
        bound: BoundCall | None = None,
        replay: _DetectionCall | None = None,
    ) -> AnonymizerResult:
        if binding_graph is not None and (bound is None or config.replace is not None):
            runner = self._replace_runner
            trace_redact = isinstance(config.replace, Redact) and _Projection.collecting_for(binding_graph)
            if bound is None and not isinstance(config.replace, Substitute) and not trace_redact:
                raise InvalidConfigError(
                    "Binding declarations require the stock Substitute runner or a built-in local strategy."
                )
            _require_stock_replacement(runner)
        input_df = with_record_ids(resolved.dataframe)
        num_records = len(input_df)
        grouped = bound is not None or binding_graph is not None
        unit = _input_unit(num_records, bound=bound is not None, trace=binding_graph is not None)
        if replay is not None and replay.reused:
            logger.info("Reusing detection observation for %d %s", num_records, unit)
        elif preview_num_records is not None and preview_num_records != num_records:
            effective_records = min(preview_num_records, num_records)
            if effective_records < preview_num_records:
                logger.info(
                    LOG_INDENT + "🔍 Running entity detection on capped %d records (requested %d, available %d)",
                    effective_records,
                    preview_num_records,
                    num_records,
                )
            else:
                logger.info(
                    LOG_INDENT + "🔍 Running entity detection on %d of %d records", effective_records, num_records
                )
            preview_num_records = effective_records
        else:
            logger.info("🔍 Running entity detection on %d %s", num_records, unit)
        detection = _detection_options(config)
        if bound is not None and config.rewrite is not None:
            bound.rewrite_detection = (detection, self._detection_workflow)
        configured_labels = resolve_effective_detection_labels(
            config.detect.entity_labels, regex_rules=config.detect.regex_rules
        )
        configured_label_count = len(configured_labels)
        effective_label_count = len(detection.ordered_labels)
        # A preservation rule can add labels even as exclusions remove others.
        removed_label_count = len(label_keys(configured_labels) - label_keys(detection.ordered_labels))
        if logger.isEnabledFor(logging.DEBUG):
            text_lengths = input_df[COL_TEXT].astype(str).str.len()
            logger.debug(
                "input text lengths: min=%d, max=%d, mean=%.0f chars (%d records)",
                text_lengths.min(),
                text_lengths.max(),
                text_lengths.mean(),
                num_records,
            )
            logger.debug(
                "detection config: threshold=%.2f, configured_label_count=%d, "
                "effective_label_count=%d, removed_by_exclusions=%d",
                detection.gliner_threshold,
                configured_label_count,
                effective_label_count,
                removed_label_count,
            )
        else:
            logger.info(
                "effective detection scope: %d %s (configured: %d, removed by exclusions: %d)",
                effective_label_count,
                "label" if effective_label_count == 1 else "labels",
                configured_label_count,
                removed_label_count,
            )

        if replay is None:
            run_context = self._run_context(data_summary=data.data_summary, preview_num_records=preview_num_records)
            latent_goal = config.rewrite.privacy_goal if config.rewrite is not None else None
            detect = self._detector(detection, run_context, latent_goal, bound)
        else:
            run_context, detect = replay.context, replay.detect

        t0 = time.perf_counter()
        run = execute_protection(
            input_df,
            detect=detect,
            config=config,
            context=run_context,
            replace_runner=self._replace_runner,
            rewrite_runner=(
                self._combined_rewrite_runner
                if config.rewrite is not None and config.rewrite.use_combined_graph
                else self._rewrite_runner
            ),
            session=session,
            graph=binding_graph,
            bound=bound,
        )
        assert run.detection is not None
        detected_df = run.detection.dataframe
        detection_failures = run.detection.failed_records
        detection_elapsed = run.detection_elapsed
        replacement_elapsed = time.perf_counter() - t0 - detection_elapsed
        post_detection_failures = run.failed_records[len(detection_failures) :]
        outcomes = run.outcomes
        final_df = run.dataframe
        session_changes = None
        declared_checks = None
        if isinstance(run, ReplacementResult):
            declared_checks = run.advisory_checks
            if session is not None and session.mode.stable_replacements:
                session_changes = SessionCallChanges._of(run.session_changes, run.placeholder_counts)
        else:
            # Even an override that does not forward must surface unlocated augmenter values.
            final_df = flag_unlocated(final_df, detected_df)
            if bound is not None:
                bound.receipts = run.receipts
        entity_count, labels = _entity_summary(detected_df)
        # Rows the graph rejects at its ``detect`` step come back with the later steps' failures; count them here.
        rejected_at_detect = sum(f.step == "detect" for f in post_detection_failures)
        detection_failed = len(detection_failures) + rejected_at_detect
        answered = len(detected_df) - rejected_at_detect
        logger.info(
            LOG_INDENT + "📋 Detection complete — %d entities found across %d %s (%d failed) [%.1fs]",
            entity_count,
            answered,
            _input_unit(answered, bound=bound is not None, trace=binding_graph is not None),
            detection_failed,
            detection_elapsed,
        )
        if labels:
            logger.info(LOG_INDENT + "distinct entity labels: %d", len(labels))
        logger.info(
            LOG_INDENT + "📋 %s complete (%d failed) [%.1fs]",
            "Rewrite" if config.rewrite is not None else "Replacement",
            len(post_detection_failures) - rejected_at_detect,
            replacement_elapsed,
        )
        all_failures = [*detection_failures, *post_detection_failures]
        if all_failures:
            message = "%d record(s) failed during pipeline processing: %s."
            if grouped:
                message = "%d processing failure: %s." if len(all_failures) == 1 else "%d processing failures: %s."
            logger.warning(
                message,
                len(all_failures),
                _failure_tally(all_failures),
            )
        text_col = resolved.resolved_text_column
        renamed_trace = to_output_shape(
            _rename_output_columns(_with_input_index(final_df, input_df), resolved_text_column=text_col)
        )
        # The checks the workflow declares, whatever the data; a caller's runner that returns outcomes without them
        # falls back to the checks its rows report.
        advisory_checks: tuple[str, ...] = ()
        if outcomes is not None:
            advisory_checks = (
                tuple(declared_checks)
                if declared_checks is not None
                else advisory_checks_ran(((a.check, a.status) for a in o.advisories) for o in outcomes)
            )
        renamed_trace = _with_review_findings(
            renamed_trace, resolved_text_column=text_col, outcomes=outcomes, checks=advisory_checks
        )
        if not grouped:
            logger.info(
                "🎉 Pipeline complete — %d records processed, %d total failures", num_records, len(all_failures)
            )
        record_record_metrics(
            final_df,
            mode="replace" if config.replace is not None else "rewrite",
            strategy=type(config.replace).__name__ if config.replace is not None else "Rewrite",
            text_column=COL_TEXT,
            validation_max_entities_per_call=getattr(detection.validator, "max_entities_per_call", None),
        )
        result = AnonymizerResult(
            dataframe=_withhold_unmet(
                _build_user_dataframe(
                    renamed_trace,
                    resolved_text_column=text_col,
                    id_column=resolved.resolved_id_column,
                ),
                resolved_text_column=text_col,
                outcomes=outcomes,
            ),
            trace_dataframe=renamed_trace,
            resolved_text_column=text_col,
            failed_records=all_failures,
            id_column=resolved.resolved_id_column,
            replace_method=config.replace,
            rewrite_config=config.rewrite.privacy_goal if config.rewrite is not None else None,
            entity_labels=None if detection.entity_labels is None else list(detection.entity_labels),
            excluded_entity_labels=list(detection.excluded_labels) or None,
            detection_scope=DetectionScope.of(detection),
            data_summary=data.data_summary,
            _outcomes=outcomes,
            session_changes=session_changes,
            _outcome_ids=None if outcomes is None else record_ids(final_df),
            _advisory_checks=advisory_checks,
            effective_entity_labels=list(detection.ordered_labels),
        )
        if isinstance(run, ReplacementResult):
            if session_changes is not None:
                result._shaping_labels = run.shaping_labels
            if binding_graph is not None:
                result._occurrence_edits = run.occurrence_edits
        return result

    def _resolve_session(self, config: AnonymizerConfig, session: object) -> Session | None:
        """The Session this call uses, resolved once before any input is read: under Substitute's
        ``consistency="session"``, the caller's stable Session or else a fresh one; otherwise the caller's Session,
        if any. A Session this call cannot take is rejected here, before detection or any model call."""
        resolved = resolve_session(config, session)
        _admit_runner(self._replace_runner, config, stable=resolved is not None and resolved.mode.stable_replacements)
        return resolved

    def _require_stock_rewrite(self, strategy: Rewrite) -> None:
        """An opaque runner can silently ignore a required evaluator or split a Record."""
        runner = self._combined_rewrite_runner if strategy.use_combined_graph else self._rewrite_runner
        expected = CombinedRewriteWorkflow if strategy.use_combined_graph else RewriteWorkflow
        names = ["run", "run_with_detection", "_run_detected", "_produce"]
        if strategy.use_combined_graph:
            names.append("build_graph")
        else:
            names.append("_evaluate_repair_stages")
        if _override(runner, expected, names):
            raise InvalidConfigError("Bound inputs and local Rewrite rules require the built-in Rewrite runner.")

    def _validate_preflight_config(self, config: AnonymizerConfig) -> None:
        """Run semantic preflight checks shared by validate, run, and preview."""
        rewrite = config.rewrite
        if rewrite is not None and (
            rewrite.evaluator is not None
            or rewrite.repair is not None
            or rewrite.preserve
            or rewrite.targeted_repair is not False
        ):
            self._require_stock_rewrite(rewrite)
            Rewrite.model_validate(dict(rewrite))
            _detection_options(config)
        # A result keeps its Hash without the key; a config copied from one is refused here, before detection.
        if isinstance(config.replace, Hash) and config.replace.key is None:
            raise InvalidConfigError(HASH_KEY_REQUIRED_MESSAGE)
        try:
            validate_model_alias_references(
                self._model_configs,
                self._selected_models,
                check_substitute=isinstance(config.replace, Substitute) or config.rewrite is not None,
                check_rewrite=config.rewrite is not None,
            )
        except ValueError as exc:
            raise InvalidConfigError(str(exc)) from exc

    # ------------------------------------------------------------------ telemetry

    def _maybe_emit_telemetry(
        self,
        *,
        task: TaskEnum,
        status: TaskStatusEnum,
        config: AnonymizerConfig,
        data: AnonymizerInput | TextRecordsInput,
        input_df: pd.DataFrame,
        result: AnonymizerResult | None,
        duration_sec: float,
    ) -> None:
        """Build and fire-and-flush a single telemetry event.

        Telemetry is best-effort: any exception here is swallowed so that a
        broken telemetry path can never disrupt the anonymization pipeline.
        """
        try:
            if not getattr(config, "emit_telemetry", True):
                return
            # Short-circuit before _build_telemetry_event so we don't pay the
            # tiktoken cost on every record when telemetry is globally disabled
            # via NEMO_TELEMETRY_ENABLED=false.
            if not _telemetry_enabled():
                return
            event = self._build_telemetry_event(
                task=task,
                status=status,
                config=config,
                data=data,
                input_df=input_df,
                result=result,
                duration_sec=duration_sec,
            )
            from anonymizer import __version__ as _anonymizer_version

            with TelemetryHandler(
                source_client_version=_anonymizer_version,
                session_id=uuid.uuid4().hex,
            ) as handler:
                handler.enqueue(event)
        # Best-effort telemetry must not affect anonymization.
        except Exception:
            logger.debug("Failed to emit telemetry event")

    def _build_telemetry_event(
        self,
        *,
        task: TaskEnum,
        status: TaskStatusEnum,
        config: AnonymizerConfig,
        data: AnonymizerInput | TextRecordsInput,
        input_df: pd.DataFrame,
        result: AnonymizerResult | None,
        duration_sec: float,
    ) -> AnonymizerEvent:
        """Construct an AnonymizerEvent from the current pipeline state."""
        total_records = int(len(input_df))
        failed = list(result.failed_records) if result is not None else []
        failure_count = len(failed)
        success_count = max(total_records - failure_count, 0)

        avg_tokens = -1
        if total_records > 0 and COL_TEXT in input_df.columns:
            avg_tokens = avg_tokens_per_record(input_df[COL_TEXT].astype(str))

        transformation_type = _transformation_type_string(config)
        rewrite = config.rewrite
        substitute = config.replace if isinstance(config.replace, Substitute) else None

        models = _collect_step_models(
            selected=self._selected_models,
            has_substitute=substitute is not None,
            has_rewrite=rewrite is not None,
        )
        failure_counts = _collect_failure_counts(failed)
        hosts = _resolve_model_hosts(self._resolved_providers)

        return AnonymizerEvent.model_validate(
            {
                "task": task,
                "task_status": status,
                "job_duration_sec": duration_sec,
                "num_input_records": total_records,
                "num_success_records": success_count,
                "num_failure_records": failure_count,
                "avg_tokens_per_record": avg_tokens,
                "input_tokens": self._adapter.consume_input_tokens(),
                "transformation_type": transformation_type,
                "custom_data_summary_provided": bool(data.data_summary),
                "custom_privacy_goal_provided": _custom_privacy_goal_provided(rewrite),
                "custom_substitute_instructions_provided": bool(substitute is not None and substitute.instructions),
                "max_repair_iterations": rewrite.max_repair_iterations if rewrite is not None else -1,
                "strict_entity_protection": rewrite.strict_entity_protection if rewrite is not None else False,
                "repair_iterations_triggered": _repair_iterations_triggered(failed, rewrite is not None),
                "entity_detector_model": models["entity_detector"],
                "entity_validator_model": models["entity_validator"],
                "entity_augmenter_model": models["entity_augmenter"],
                "latent_detector_model": models["latent_detector"],
                "replacement_generator_model": models["replacement_generator"],
                "domain_classifier_model": models["domain_classifier"],
                "disposition_analyzer_model": models["disposition_analyzer"],
                "meaning_extractor_model": models["meaning_extractor"],
                "qa_generator_model": models["qa_generator"],
                "rewriter_model": models["rewriter"],
                "evaluator_model": models["evaluator"],
                "repairer_model": models["repairer"],
                "model_hosts": hosts,
                "entity_detection_failure_count": failure_counts["entity_detection"],
                "latent_detection_failure_count": failure_counts["latent_detection"],
                "replace_map_generation_failure_count": failure_counts["replace_map_generation"],
                "rewrite_pipeline_failure_count": failure_counts["rewrite_pipeline"],
                "rewrite_evaluate_failure_count": failure_counts["rewrite_evaluate"],
                "rewrite_repair_failure_count": failure_counts["rewrite_repair"],
                "rewrite_final_judge_failure_count": failure_counts["rewrite_final_judge"],
                "unknown_step_failure_count": failure_counts["unknown"],
            }
        )


def _unwrap_entities(raw: object) -> list:
    if isinstance(raw, dict):
        entities = raw.get("entities", [])
    elif isinstance(raw, list):
        entities = raw
    else:
        entities = getattr(raw, "entities", [])
    if _is_list_convertible(entities):
        entities = entities.tolist()
    return entities if isinstance(entities, list) else []


def _entity_summary(df: pd.DataFrame) -> tuple[int, set[str]]:
    """Include unlabeled entities in the total, counting each nonempty label once."""
    labels: set[str] = set()
    total = 0
    for raw in df.get(COL_FINAL_ENTITIES, ()):
        entities = _unwrap_entities(raw)
        total += len(entities)
        for entity in entities:
            label = entity.get("label") if isinstance(entity, dict) else getattr(entity, "label", None)
            if isinstance(label, str) and label:
                labels.add(label)
    return total, labels


def _with_input_index(frame: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    """``frame`` with the index labels and name of ``source``, each row taking the label of the ``source`` row with
    its record id. Stages return a fresh 0..n-1 index; a failed record's label is absent. ``frame`` is returned
    unchanged when any of its rows cannot be placed by a unique id."""
    positions = source_positions(source, frame)
    if any(p is None for p in positions):
        return frame
    frame = frame.copy()
    frame.index = source.index[list(cast("list[int]", positions))]
    return frame


def _rename_output_columns(df: pd.DataFrame, *, resolved_text_column: str, reverse: bool = False) -> pd.DataFrame:
    """Restore public names for output or recover internal names for evaluation."""
    if reverse and resolved_text_column != COL_TEXT and COL_TEXT in df.columns:
        return df
    names = {COL_TEXT: resolved_text_column, **derived_columns(resolved_text_column)}
    if reverse:
        names = {public: internal for internal, public in names.items()}
    return df.rename(columns=names) if any(name in df.columns for name in names) else df


def _build_user_dataframe(
    trace_dataframe: pd.DataFrame,
    *,
    resolved_text_column: str,
    id_column: str | None = None,
    compute_detection_validity: bool = False,
) -> pd.DataFrame:
    """Filter trace dataframe to the public column set for the active mode.

    The trace has been through ``to_output_shape``, so its nested columns already hold plain Python values.

    Replace:     {text_col}, {text_col}_replaced, {text_col}_with_spans, final_entities,
                 placeholder_in_text (Substitute only),
                 review_findings (Replace traces, only when an advisory check ran; see ``_with_review_findings``),
                 entity_coverage, missed_entities (always after evaluate()),
                 detection_valid, detection_invalid_entities (only when compute_detection_validity=True)
    Rewrite:     {text_col}, {text_col}_rewritten, utility_score, leakage_mass, weighted_leakage_rate,
                 any_high_leaked, needs_human_review
    Detect-only: {text_col}, {text_col}_with_spans, final_entities
    """
    t = trace_dataframe
    text_col = resolved_text_column

    if f"{text_col}_rewritten" in t.columns:
        allowed = {
            text_col,
            f"{text_col}_rewritten",
            COL_UTILITY_SCORE,
            COL_LEAKAGE_MASS,
            COL_WEIGHTED_LEAKAGE_RATE,
            COL_ANY_HIGH_LEAKED,
            COL_NEEDS_HUMAN_REVIEW,
            COL_JUDGE_EVALUATION,  # only present after evaluate()
            COL_ENTITY_COVERAGE,  # only present after evaluate()
            COL_MISSED_ENTITIES,  # only present after evaluate()
        }
        if compute_detection_validity:
            allowed |= {COL_DETECTION_VALID, COL_DETECTION_INVALID_ENTITIES}
    elif f"{text_col}_replaced" in t.columns:
        allowed = {
            text_col,
            f"{text_col}_replaced",
            f"{text_col}_with_spans",
            COL_FINAL_ENTITIES,
            COL_PLACEHOLDER_IN_TEXT,  # Substitute only
            COL_REVIEW_FINDINGS,  # only when an advisory check ran
            COL_ENTITY_COVERAGE,
            COL_MISSED_ENTITIES,
            COL_TYPE_FIDELITY_VALID,
            COL_TYPE_FIDELITY_INVALID_REPLACEMENTS,
            COL_RELATIONAL_CONSISTENCY_VALID,
            COL_RELATIONAL_CONSISTENCY_INVALID_RELATIONS,
            COL_ATTRIBUTE_FIDELITY_VALID,
            COL_ATTRIBUTE_FIDELITY_INVALID_ENTITIES,
        }
        if compute_detection_validity:
            allowed |= {COL_DETECTION_VALID, COL_DETECTION_INVALID_ENTITIES}
    else:
        allowed = {
            text_col,
            f"{text_col}_with_spans",
            COL_FINAL_ENTITIES,
        }

    if id_column is not None:
        allowed.add(id_column)
    return t[[col for col in t.columns if col in allowed]].copy()


def _withhold_unmet(
    frame: pd.DataFrame, *, resolved_text_column: str, outcomes: tuple[TargetOutcome, ...] | None
) -> pd.DataFrame:
    """A Replace table with the replaced text set to ``None`` on each row whose outcome is ``not_met``: a required
    check failed, could not decide or gave no assessment. Rewrite already gives such a row no rewritten text. The
    candidate stays in ``trace_dataframe`` for diagnosis. A table without outcomes (a custom runner's), with another
    row count, or without the replaced column is returned as it is; so is a ``not_assessed`` row, which has no
    required check to fail."""
    column = f"{resolved_text_column}_replaced"
    if outcomes is None or column not in frame.columns or len(outcomes) != len(frame):
        return frame
    unmet = [outcome.qualification == "not_met" for outcome in outcomes]
    if not any(unmet):
        return frame
    frame[column] = frame[column].astype(object).mask(pd.Series(unmet, index=frame.index), None)
    return frame


def _recorded_checks(result: object) -> tuple[str, ...]:
    """The advisory checks ``result`` records; none when it has no such field (a pickle from before it existed) or
    holds a value of an earlier shape, the safe default: no findings column, and ``findings(row)`` raises."""
    checks = getattr(result, "_advisory_checks", ())
    return checks if isinstance(checks, tuple) else ()


def _with_review_findings(
    trace: pd.DataFrame,
    *,
    resolved_text_column: str,
    outcomes: tuple[TargetOutcome, ...] | None,
    checks: tuple[str, ...],
) -> pd.DataFrame:
    """A Replace trace with ``review_findings`` set last from ``outcomes``, one per row by position: the names of each
    row's findings, empty when none; a row without an advisory for one of ``checks`` (the advisory checks the run
    performed) reads ``could_not_assess``. A Rewrite or Detect-only trace, or one where no advisory check ran
    (Annotate, a custom runner, an ``evaluate()`` of either), is returned without the column."""
    trace = trace.drop(columns=[COL_REVIEW_FINDINGS], errors="ignore")
    replace = f"{resolved_text_column}_replaced" in trace.columns and f"{resolved_text_column}_rewritten" not in trace
    if outcomes is None or not checks or not replace:
        return trace
    if len(outcomes) != len(trace):
        raise ValueError(f"{len(outcomes)} outcomes for {len(trace)} rows.")
    names = [[str(f) for f in findings_of(((a.check, a.status) for a in o.advisories), checks)] for o in outcomes]
    return trace.assign(**{COL_REVIEW_FINDINGS: names})


# ----------------------------------------------------------------- telemetry helpers


_REWRITE_REPAIR_RE = re.compile(r"^rewrite-repair-(\d+)$")


def _transformation_type_string(config: AnonymizerConfig) -> str:
    """Map AnonymizerConfig to the schema's transformationType value.

    Schema accepts exactly one of: ``annotate``, ``redact``, ``hash``,
    ``substitute``, ``rewrite``. AnonymizerConfig's validator enforces exactly one
    of replace/rewrite, so one of these branches always fires.
    """
    if config.rewrite is not None:
        return "rewrite"
    # The four ReplaceMethodBase subclasses (Annotate, Redact, Hash, Substitute)
    # lowercase directly to their schema values.
    return type(config.replace).__name__.lower()


def _custom_privacy_goal_provided(rewrite: Rewrite | None) -> bool:
    """Detect whether the user supplied a non-default privacy_goal.

    A goal equal to the default protect/preserve text counts as "not custom".
    """
    if rewrite is None:
        return False
    from anonymizer.config.rewrite import DEFAULT_PRESERVE_TEXT, DEFAULT_PROTECT_TEXT

    goal = rewrite.privacy_goal
    return goal.protect != DEFAULT_PROTECT_TEXT or goal.preserve != DEFAULT_PRESERVE_TEXT


def _collect_step_models(
    *,
    selected,  # ModelSelection
    has_substitute: bool,
    has_rewrite: bool,
) -> dict[str, str]:
    """Project the user's model selection into the schema's step-keyed shape."""
    det = selected.detection
    rewrite = selected.rewrite
    replace = selected.replace
    return {
        "entity_detector": det.entity_detector or NOT_APPLICABLE,
        "entity_validator": sort_join_aliases(det.entity_validator or []),
        "entity_augmenter": det.entity_augmenter or NOT_APPLICABLE,
        # latent_detector only runs in rewrite mode
        "latent_detector": (det.latent_detector or NOT_APPLICABLE) if has_rewrite else NOT_APPLICABLE,
        # replacement_generator only runs in Substitute mode
        "replacement_generator": replace.replacement_generator if has_substitute else NOT_APPLICABLE,
        # All rewrite-only roles
        "domain_classifier": rewrite.domain_classifier if has_rewrite else NOT_APPLICABLE,
        "disposition_analyzer": rewrite.disposition_analyzer if has_rewrite else NOT_APPLICABLE,
        "meaning_extractor": rewrite.meaning_extractor if has_rewrite else NOT_APPLICABLE,
        "qa_generator": rewrite.qa_generator if has_rewrite else NOT_APPLICABLE,
        "rewriter": rewrite.rewriter if has_rewrite else NOT_APPLICABLE,
        "evaluator": rewrite.evaluator if has_rewrite else NOT_APPLICABLE,
        "repairer": rewrite.repairer if has_rewrite else NOT_APPLICABLE,
    }


# Every reason Anonymizer gives a failed record.
_KNOWN_FAILURE_REASONS = frozenset(FailureReason)


def _failure_tally(failed: list[FailedRecord]) -> str:
    """``step/reason=count`` per failure kind, for a log line: never a record id or value.

    Only known steps and reason codes are named, since a caller's detector or runner can put anything in a failed
    record. A failure with any other reason is counted under its step alone, and one with any other step under
    ``other``.
    """

    def kind(failure: FailedRecord) -> str:
        step, reason = failure.step, failure.reason
        if step not in FailureStep.__members__.values() and FailureStep.count_of(step) == "unknown":
            return "other"
        return f"{step}/{reason}" if reason in _KNOWN_FAILURE_REASONS else step

    return ", ".join(f"{key}={count}" for key, count in sorted(Counter(map(kind, failed)).items()))


def _collect_failure_counts(failed: list[FailedRecord]) -> dict[str, int]:
    """Aggregate FailedRecord.step values into per-workflow failure counts."""
    counts = dict.fromkeys((*(step.count_field for step in FailureStep), "rewrite_evaluate", "rewrite_repair"), 0)
    for fr in failed:
        counts[FailureStep.count_of(fr.step)] += 1
    return counts


def _repair_iterations_triggered(failed: list[FailedRecord], is_rewrite: bool) -> int:
    """Count distinct repair iterations observed in FailedRecord step names.

    Falls back to -1 when the run wasn't a rewrite. Returns 0 when rewrite ran
    but no failures surfaced from repair iterations — note that this undercounts
    repair iterations that completed without producing FailedRecord entries. A
    follow-up could plumb a richer signal up from the rewrite workflow.
    """
    if not is_rewrite:
        return -1
    iterations: set[int] = set()
    for fr in failed:
        m = _REWRITE_REPAIR_RE.match(fr.step)
        if m:
            iterations.add(int(m.group(1)))
    return len(iterations)


def _resolve_model_hosts(providers: list[ModelProvider]) -> list[str]:
    """Sorted, deduplicated list of provider host classifications."""
    return collect_model_hosts([classify_model_host(p) for p in providers])
