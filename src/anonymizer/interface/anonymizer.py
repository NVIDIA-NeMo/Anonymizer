# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
import logging
import os
import re
import sys
import time
import uuid
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypedDict, TypeGuard, cast

from data_designer.config.models import ModelProvider
from data_designer.config.run_config import RunConfig
from data_designer.interface.data_designer import DataDesigner

from anonymizer.config.anonymizer_config import (
    AnonymizerConfig,
    AnonymizerInput,
    Detect,
    EvaluateConfig,
    Rewrite,
    TextRecordsInput,
)
from anonymizer.config.replace_strategies import ReplaceMethod, Substitute
from anonymizer.config.rewrite import PrivacyGoal
from anonymizer.engine.constants import (
    COL_ANY_HIGH_LEAKED,
    COL_ATTRIBUTE_FIDELITY_INVALID_ENTITIES,
    COL_ATTRIBUTE_FIDELITY_VALID,
    COL_DETECTED_ENTITIES,
    COL_DETECTED_TAGGED_TEXT,
    COL_DETECTION_INVALID_ENTITIES,
    COL_DETECTION_VALID,
    COL_ENTITIES_BY_VALUE,
    COL_ENTITY_COVERAGE,
    COL_FINAL_ENTITIES,
    COL_JUDGE_EVALUATION,
    COL_LEAKAGE_MASS,
    COL_MISSED_ENTITIES,
    COL_NEEDS_HUMAN_REVIEW,
    COL_RELATIONAL_CONSISTENCY_INVALID_RELATIONS,
    COL_RELATIONAL_CONSISTENCY_VALID,
    COL_REPLACED_TEXT,
    COL_REWRITTEN_TEXT,
    COL_TAGGED_TEXT,
    COL_TEXT,
    COL_TYPE_FIDELITY_INVALID_REPLACEMENTS,
    COL_TYPE_FIDELITY_VALID,
    COL_UTILITY_SCORE,
    COL_WEIGHTED_LEAKAGE_RATE,
    DEFAULT_ENTITY_LABELS,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.detection_workflow import (
    EntityDetectionResult,
    EntityDetectionWorkflow,
    _build_entities_by_value,
)
from anonymizer.engine.detection.entity_label_examples import resolve_entity_label_config
from anonymizer.engine.detection.finalization import materialize_final_entity_output
from anonymizer.engine.detection.ignored_entity_values import DEFAULT_IGNORED_ENTITY_VALUES
from anonymizer.engine.evaluation.detection_judge import DetectionJudgeWorkflow
from anonymizer.engine.evaluation.entity_coverage_judge import EntityCoverageWorkflow
from anonymizer.engine.evaluation.replace.attribute_fidelity_judge import AttributeFidelityJudgeWorkflow
from anonymizer.engine.evaluation.replace.relational_consistency_judge import RelationalConsistencyJudgeWorkflow
from anonymizer.engine.evaluation.replace.type_fidelity_judge import TypeFidelityJudgeWorkflow
from anonymizer.engine.evaluation.run_warnings import collect_evaluation_warnings, collect_run_warnings
from anonymizer.engine.execution_timing import capture_execution, record_elapsed
from anonymizer.engine.io.reader import read_input
from anonymizer.engine.ndd.adapter import FailedRecord, NddAdapter
from anonymizer.engine.ndd.model_loader import (
    parse_model_configs,
    parse_model_providers,
    validate_model_alias_references,
    validate_model_configs_reference_providers,
)
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow
from anonymizer.engine.replace.replace_runner import ReplacementWorkflow
from anonymizer.engine.resolved_input import ResolvedInput
from anonymizer.engine.rewrite.combined_rewrite_workflow import CombinedRewriteWorkflow
from anonymizer.engine.rewrite.rewrite_workflow import RewriteWorkflow
from anonymizer.engine.schemas import EntitiesByValueSchema, EntitiesSchema
from anonymizer.engine.workflow_columns.detection.config import DetectionTransformConfig, DetectionTransformOperation
from anonymizer.interface.errors import InvalidConfigError
from anonymizer.interface.model_metadata import evaluation_model_metadata, run_model_metadata
from anonymizer.interface.results import AnonymizerResult, PreviewResult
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
    import pandas as pd
    from data_designer.config.config_builder import DataDesignerConfigBuilder

if sys.version_info >= (3, 14):
    import annotationlib

logger = logging.getLogger("anonymizer")


def _has_entities_for_evaluation(raw: object) -> bool:
    """Return whether a row should receive entity-dependent evaluation scores."""
    return bool(EntitiesByValueSchema.from_raw(raw).entities_by_value)


def _flag_missed_entities(df: pd.DataFrame) -> pd.DataFrame:
    """Set needs_human_review on rows whose coverage judge reported missed entities."""
    if COL_NEEDS_HUMAN_REVIEW not in df.columns or COL_MISSED_ENTITIES not in df.columns:
        return df
    # .str.len() sizes list and array cells and gives NaN for None or NaN; astype(object) keeps .str
    # usable when every cell is NaN.
    missed = df[COL_MISSED_ENTITIES].astype(object).str.len().gt(0)
    return df.assign(**{COL_NEEDS_HUMAN_REVIEW: df[COL_NEEDS_HUMAN_REVIEW].mask(missed, True)})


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


def _initialize_logging() -> None:
    """Run one-time logging setup if the user hasn't already called configure_logging()."""
    from anonymizer import logging as _logging_mod

    if _logging_mod._configured:
        return
    configure_logging()


class _DetectionExampleKwargs(TypedDict, total=False):
    entity_label_examples: dict[str, list[str]]


def _accepts_keyword(method: Callable[..., object], keyword: str) -> bool:
    """Check keyword support; preserve forwarding when a callable cannot be inspected."""
    try:
        if sys.version_info >= (3, 14):
            # Leave unresolvable lazy annotations (e.g. TYPE_CHECKING-only types) as forward references.
            signature = inspect.signature(method, annotation_format=annotationlib.Format.FORWARDREF)
        else:
            signature = inspect.signature(method)
        parameters = signature.parameters
    except (TypeError, ValueError):
        return True
    parameter = parameters.get(keyword)
    return any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()) or (
        parameter is not None
        and parameter.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    )


def _accepts_entity_label_examples(method: Callable[..., object]) -> bool:
    return _accepts_keyword(method, "entity_label_examples")


class _IgnoredValueKwargs(TypedDict, total=False):
    ignored_entity_values: list[str]


def _ignored_value_kwargs(method: Callable[..., object], values: list[str]) -> _IgnoredValueKwargs:
    if _accepts_keyword(method, "ignored_entity_values"):
        return {"ignored_entity_values": values}
    return {}


def _build_legacy_finalization_config(detect: Detect) -> DetectionTransformConfig:
    return DetectionTransformConfig(
        name=COL_FINAL_ENTITIES,
        operation=DetectionTransformOperation.MATERIALIZE_FINAL_ENTITIES,
        allowed_entity_labels=detect.entity_labels,
        excluded_entity_labels=list(detect.excluded_entity_labels or []),
        ignored_entity_values=sorted(DEFAULT_IGNORED_ENTITY_VALUES.union(detect.ignored_entity_values)),
    )


def _finalize_legacy_detection_result(result: EntityDetectionResult, detect: Detect) -> EntityDetectionResult:
    frame = result.dataframe.copy()
    if COL_DETECTED_ENTITIES not in frame.columns:
        if COL_FINAL_ENTITIES in frame.columns:
            frame[COL_DETECTED_ENTITIES] = frame[COL_FINAL_ENTITIES]
        elif frame.empty:
            frame[COL_DETECTED_ENTITIES] = []
        else:
            raise InvalidConfigError(
                "The configured detection_workflow must return _detected_entities or final_entities."
            )
    if COL_TAGGED_TEXT in frame.columns:
        frame[COL_DETECTED_TAGGED_TEXT] = frame[COL_TAGGED_TEXT]
    source_column = COL_FINAL_ENTITIES if COL_FINAL_ENTITIES in frame.columns else COL_DETECTED_ENTITIES
    config = _build_legacy_finalization_config(detect)
    rows = []
    positions = []
    failed_records = list(result.failed_records)
    for position, row in enumerate(frame.to_dict(orient="records")):
        try:
            EntitiesSchema.from_raw(row[source_column], strict=True)
        except ValueError as exc:
            record_id = row.get(RECORD_ID_COLUMN, frame.index[position])
            failed_records.append(
                FailedRecord(
                    record_id=str(record_id),
                    step="entity-finalization",
                    reason=f"malformed entities: {exc}",
                )
            )
            continue
        rows.append(
            materialize_final_entity_output(
                {**row, COL_DETECTED_ENTITIES: row[source_column]},
                allowed_labels=set(config.allowed_entity_labels) if config.allowed_entity_labels is not None else None,
                excluded_entity_labels=set(config.excluded_entity_labels),
                ignored_entity_values=frozenset(config.ignored_entity_values),
            )
        )
        positions.append(position)
    frame = frame.iloc[positions].copy()
    for column in (COL_FINAL_ENTITIES, COL_TAGGED_TEXT):
        frame[column] = [row[column] for row in rows]
    frame[COL_ENTITIES_BY_VALUE] = frame[COL_FINAL_ENTITIES].apply(_build_entities_by_value)
    return EntityDetectionResult(dataframe=frame, failed_records=failed_records)


def _detection_example_kwargs(method: Callable[..., object], examples: dict[str, list[str]]) -> _DetectionExampleKwargs:
    """Adapt pre-#275 detectors without dropping explicitly configured examples."""
    if _accepts_entity_label_examples(method):
        return {"entity_label_examples": examples}
    if examples:
        raise InvalidConfigError(
            "The configured detection_workflow does not accept entity_label_examples. "
            "Update the workflow to accept this keyword or remove detect.entity_label_examples."
        )
    return {}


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
        detection_workflow: EntityDetectionWorkflow | None = None,
        replace_runner: ReplacementWorkflow | None = None,
        rewrite_runner: RewriteWorkflow | None = None,
        combined_rewrite_runner: CombinedRewriteWorkflow | None = None,
    ) -> None:
        """Create an Anonymizer instance.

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
            detection_workflow: Custom detection workflow (advanced/testing). Methods
                without an ``entity_label_examples`` keyword remain supported when no
                examples are configured; configuring examples raises ``InvalidConfigError``
                if the method does not accept them.
            replace_runner: Custom replacement workflow (advanced/testing).
            rewrite_runner: Custom rewrite workflow (advanced/testing).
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
        logger.info(LOG_INDENT + "🔎 detector:  %s", det.entity_detector)
        logger.info(LOG_INDENT + "✅ validator: %s", ", ".join(det.entity_validator))
        logger.info(LOG_INDENT + "🧩 augmenter: %s", det.entity_augmenter)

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
        self._detection_workflow = detection_workflow or EntityDetectionWorkflow(adapter=self._adapter)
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

    def run(
        self,
        *,
        config: AnonymizerConfig,
        data: AnonymizerInput | TextRecordsInput,
    ) -> AnonymizerResult:
        """Run the full anonymization pipeline (detection + replacement).

        No LLM evaluation judges run here — pass the result to
        :meth:`evaluate` when you want the Judge Agreement scores.

        Args:
            config: Workflow behavior — replace strategy, entity labels, thresholds.
            data: File-backed or in-memory records and optional dataset context.
        """
        self._validate_preflight_config(config)
        context = read_input(data)
        input_df = context.dataframe
        t_start = time.perf_counter()
        status = TaskStatusEnum.COMPLETED
        result: AnonymizerResult | None = None
        try:
            result = self._run_internal(config=config, data=data, context=context, preview_num_records=None)
            return result
        except KeyboardInterrupt:
            status = TaskStatusEnum.CANCELED
            raise
        except Exception:
            status = TaskStatusEnum.ERROR
            raise
        finally:
            self._maybe_emit_telemetry(
                task=TaskEnum.BATCH,
                status=status,
                config=config,
                data=data,
                input_df=input_df,
                result=result,
                duration_sec=time.perf_counter() - t_start,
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
        its per-record output includes pre-filter ``_detected_entities`` and filtered
        ``final_entities``. The serialized config includes built-in and user-configured
        ignored values, using exact, case-sensitive matching after overlap resolution.
        Workers must use a compatible NeMo Anonymizer version that supports the serialized
        detection operations. Using the same version for export and execution is recommended.

        Args:
            config: Same workflow config as :meth:`run` (entity labels, thresholds).
            data: Input source (the records to detect over).
            seed_path: Destination parquet path for the seed dataset.
        """
        self._validate_preflight_config(config)
        context = read_input(data)
        builder = self._detection_workflow.build_detection_config(
            context.dataframe,
            **_ignored_value_kwargs(
                self._detection_workflow.build_detection_config, config.detect.ignored_entity_values
            ),
            seed_path=seed_path,
            model_configs=self._model_configs,
            selected_models=self._selected_models.detection,
            gliner_detection_threshold=config.detect.gliner_threshold,
            validation_max_entities_per_call=config.detect.validation_max_entities_per_call,
            validation_excerpt_window_chars=config.detect.validation_excerpt_window_chars,
            entity_labels=config.detect.entity_labels,
            excluded_entity_labels=config.detect.excluded_entity_labels,
            **_detection_example_kwargs(
                self._detection_workflow.build_detection_config, config.detect.entity_label_examples
            ),
            data_summary=data.data_summary,
        )
        if not _accepts_keyword(self._detection_workflow.build_detection_config, "ignored_entity_values"):
            builder.add_column(**_build_legacy_finalization_config(config.detect).model_dump())
        return builder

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
        The serialized config includes the effective ignored-value list and produces
        both pre-filter ``_detected_entities`` and filtered ``final_entities``.
        Workers must use a compatible NeMo Anonymizer version that supports the serialized
        detection operations. Using the same version for export and execution is recommended.
        """
        self._validate_preflight_config(config)
        builder = self._detection_workflow.build_detection_builder_for_seed(
            **_ignored_value_kwargs(
                self._detection_workflow.build_detection_builder_for_seed, config.detect.ignored_entity_values
            ),
            seed_path=seed_path,
            model_configs=self._model_configs,
            selected_models=self._selected_models.detection,
            gliner_detection_threshold=config.detect.gliner_threshold,
            validation_max_entities_per_call=config.detect.validation_max_entities_per_call,
            validation_excerpt_window_chars=config.detect.validation_excerpt_window_chars,
            entity_labels=config.detect.entity_labels,
            excluded_entity_labels=config.detect.excluded_entity_labels,
            **_detection_example_kwargs(
                self._detection_workflow.build_detection_builder_for_seed, config.detect.entity_label_examples
            ),
            data_summary=data_summary,
            job_index=job_index,
            num_jobs=num_jobs,
        )
        if not _accepts_keyword(self._detection_workflow.build_detection_builder_for_seed, "ignored_entity_values"):
            builder.add_column(**_build_legacy_finalization_config(config.detect).model_dump())
        return builder

    def preview(
        self,
        *,
        config: AnonymizerConfig,
        data: AnonymizerInput | TextRecordsInput,
        num_records: int = 10,
    ) -> PreviewResult:
        """Run the pipeline on a subset of records for quick inspection.

        No LLM evaluation judges run here — pass the result to
        :meth:`evaluate` when you want the Judge Agreement scores.

        Args:
            config: Workflow behavior — replace strategy, entity labels, thresholds.
            data: File-backed or in-memory records and optional dataset context.
            num_records: Maximum records to process (default 10).
        """
        self._validate_preflight_config(config)
        context = read_input(data, nrows=num_records)
        input_df = context.dataframe
        t_start = time.perf_counter()
        status = TaskStatusEnum.COMPLETED
        result: AnonymizerResult | None = None
        try:
            result = self._run_internal(config=config, data=data, context=context, preview_num_records=num_records)
            return PreviewResult(
                dataframe=result.dataframe,
                trace_dataframe=result.trace_dataframe,
                resolved_text_column=result.resolved_text_column,
                failed_records=result.failed_records,
                preview_num_records=num_records,
                id_column=result.id_column,
                replace_method=config.replace,
                rewrite_config=config.rewrite.privacy_goal if config.rewrite is not None else None,
                rewrite_evaluation=result.rewrite_evaluation,
                model_metadata=[dict(entry) for entry in result.model_metadata],
                execution_settings=dict(result.execution_settings),
                show_leave_as_is=getattr(result, "show_leave_as_is", False),
                execution_timings={phase: dict(tasks) for phase, tasks in result.execution_timings.items()},
                warning_metadata={
                    phase: [dict(event) for event in events] for phase, events in result.warning_metadata.items()
                },
                entity_labels=config.detect.entity_labels,
                excluded_entity_labels=config.detect.excluded_entity_labels,
                data_summary=result.data_summary,
            )
        except KeyboardInterrupt:
            status = TaskStatusEnum.CANCELED
            raise
        except Exception:
            status = TaskStatusEnum.ERROR
            raise
        finally:
            self._maybe_emit_telemetry(
                task=TaskEnum.PREVIEW,
                status=status,
                config=config,
                data=data,
                input_df=input_df,
                result=result,
                duration_sec=time.perf_counter() - t_start,
            )

    @capture_execution("evaluate")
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
            config: Optional :class:`EvaluateConfig` to enable detection validity
                or privacy leakage evaluation of Replace output.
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
        inference_enabled = (
            is_rewrite
            if evaluate_config.compute_privacy_inference is None
            else evaluate_config.compute_privacy_inference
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
                check_privacy_leakage=inference_enabled and not is_rewrite,
            )
        except ValueError as exc:
            raise InvalidConfigError(str(exc)) from exc

        entity_labels = getattr(output, "entity_labels", None)
        excluded_entity_labels = getattr(output, "excluded_entity_labels", None)
        data_summary = getattr(output, "data_summary", None)
        num_records = len(output.trace_dataframe)
        mode_name = "rewrite" if is_rewrite else type(replace_method).__name__
        active_judges = ["rewrite_judge", "entity_coverage_judge"] if is_rewrite else ["entity_coverage_judge"]
        if inference_enabled and not is_rewrite:
            active_judges.extend(["privacy_entity_classifier", "privacy_sensitivity_analyzer", "privacy_qa_judge"])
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
            "evaluation config: mode=%s, text_column=%s, detection_validity=%s, "
            "entity_labels=%s, data_summary_provided=%s",
            mode_name,
            text_column,
            evaluate_config.compute_detection_validity,
            len(entity_labels) if entity_labels is not None else "default",
            bool(data_summary),
        )
        logger.debug("active evaluation judges: %s", ", ".join(active_judges))
        logger.debug("evaluation models: %s", self._selected_models.evaluate)
        evaluation_start = time.perf_counter()
        # trace_dataframe is in user-facing form (e.g., 'biography' instead of
        # '__nemo_anonymizer_text_input__'). The judge prompts reference the
        # internal names, so reverse the rename before the DD call and re-apply
        # it on the result.
        internal_df = _unrename_output_columns(output.trace_dataframe, resolved_text_column=text_column)
        if is_rewrite:
            logger.info(LOG_INDENT + "⚖️ Running rewrite judges")
            stage_start = time.perf_counter()
            rewrite_result = self._rewrite_runner.evaluate(
                internal_df,
                model_configs=self._model_configs,
                selected_models=self._selected_models.evaluate,
                privacy_goal=rewrite_config,
                compute_detection_validity=evaluate_config.compute_detection_validity,
            )
            entity_mask = (
                rewrite_result.dataframe[COL_ENTITIES_BY_VALUE].apply(_has_entities_for_evaluation)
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
            all_failed: list[FailedRecord] = list(rewrite_result.failed_records)
            coverage_wf = EntityCoverageWorkflow(
                adapter=self._adapter,
                entity_labels=entity_labels,
                excluded_entity_labels=excluded_entity_labels,
                data_summary=data_summary,
            )
            logger.info(LOG_INDENT + "🔎 Running entity coverage")
            stage_start = time.perf_counter()
            judged_df, coverage_failed = coverage_wf.run_non_critical(
                rewrite_result.dataframe,
                model_configs=self._model_configs,
                selected_models=self._selected_models.evaluate,
            )
            _log_unavailable_scores(
                judged_df,
                [("entity coverage", COL_ENTITY_COVERAGE, None)],
                group_label="Entity coverage",
            )
            logger.info(
                LOG_INDENT + "📋 Entity coverage complete [%.1fs]",
                time.perf_counter() - stage_start,
            )
            all_failed.extend(coverage_failed)
            judged_df = _flag_missed_entities(judged_df)
            renamed_trace = _rename_output_columns(judged_df, resolved_text_column=text_column)
            result = AnonymizerResult(
                dataframe=_build_user_dataframe(
                    renamed_trace,
                    resolved_text_column=text_column,
                    id_column=output.id_column,
                    compute_detection_validity=evaluate_config.compute_detection_validity,
                ),
                trace_dataframe=renamed_trace,
                resolved_text_column=text_column,
                failed_records=all_failed,
                id_column=output.id_column,
                rewrite_config=rewrite_config,
                rewrite_evaluation=output.rewrite_evaluation,
                entity_labels=entity_labels,
                excluded_entity_labels=excluded_entity_labels,
                data_summary=data_summary,
            )
        else:
            if replace_method is None:
                raise ValueError("Replace evaluation requires an associated replace method.")
            logger.info(LOG_INDENT + "⚖️ Running replace judges")
            stage_start = time.perf_counter()
            replace_result = self._replace_runner.evaluate(
                internal_df,
                replace_method=replace_method,
                model_configs=self._model_configs,
                selected_models=self._selected_models.evaluate,
                entity_labels=entity_labels,
                excluded_entity_labels=excluded_entity_labels,
                compute_detection_validity=evaluate_config.compute_detection_validity,
                compute_privacy_inference=inference_enabled,
                privacy_qa_batch_size=evaluate_config.privacy_qa_batch_size,
                data_summary=data_summary,
            )
            replace_checks = [("entity coverage", COL_ENTITY_COVERAGE, None)]
            if inference_enabled:
                replace_checks.append(("privacy leakage", COL_LEAKAGE_MASS, None))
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
            _log_unavailable_scores(
                replace_result.dataframe,
                replace_checks,
                group_label="Replace evaluation",
            )
            logger.info(
                LOG_INDENT + "📋 Replace judges complete [%.1fs]",
                time.perf_counter() - stage_start,
            )
            renamed_trace = _rename_output_columns(replace_result.dataframe, resolved_text_column=text_column)
            result = AnonymizerResult(
                dataframe=_build_user_dataframe(
                    renamed_trace,
                    resolved_text_column=text_column,
                    id_column=output.id_column,
                    compute_detection_validity=evaluate_config.compute_detection_validity,
                ),
                trace_dataframe=renamed_trace,
                resolved_text_column=text_column,
                failed_records=replace_result.failed_records,
                id_column=output.id_column,
                replace_method=replace_method,
                entity_labels=entity_labels,
                excluded_entity_labels=excluded_entity_labels,
                data_summary=data_summary,
            )

        result.execution_timings = {
            phase: dict(tasks)
            for phase, tasks in getattr(output, "execution_timings", {}).items()
            if phase != "evaluate"
        }
        result.warning_metadata = {
            phase: [dict(event) for event in events]
            for phase, events in getattr(output, "warning_metadata", {}).items()
            if phase != "evaluate"
        }
        result.warning_metadata["evaluate"] = collect_evaluation_warnings(result.trace_dataframe)
        result.privacy_inference_enabled = inference_enabled
        result.show_leave_as_is = evaluate_config.show_leave_as_is
        result.execution_settings = dict(output.execution_settings)
        if rewrite_config is None and inference_enabled:
            result.execution_settings["privacy_qa_batch_size"] = evaluate_config.privacy_qa_batch_size
        result.model_metadata = [dict(entry) for entry in output.model_metadata if entry.get("phase") != "evaluate"]
        result.model_metadata.extend(
            evaluation_model_metadata(
                evaluate_config,
                self._selected_models,
                self._model_configs,
                rewrite=rewrite_config is not None,
                substitute=isinstance(replace_method, Substitute),
            )
        )
        # Preserve pipeline failures through evaluation; repeated evaluations must
        # not multiply identical failure entries.
        failures = {
            (failure.record_id, failure.step, failure.reason): failure
            for failure in [*output.failed_records, *result.failed_records]
        }
        result.failed_records = list(failures.values())
        if result.failed_records:
            logger.debug("%d saved failed record entries.", len(result.failed_records))
            for failure in result.failed_records:
                logger.debug("  %s (%s: %s)", failure.record_id, failure.step, failure.reason)
        logger.info(
            "🎉 Evaluation complete — %d records processed [%.1fs]",
            num_records,
            time.perf_counter() - evaluation_start,
        )
        return result

    def validate_config(self, config: AnonymizerConfig) -> None:
        """Validate that the active workflow config is compatible with model selections."""
        self._validate_preflight_config(config)

    @capture_execution("run")
    def _run_internal(
        self,
        *,
        config: AnonymizerConfig,
        data: AnonymizerInput | TextRecordsInput,
        context: ResolvedInput,
        preview_num_records: int | None,
    ) -> AnonymizerResult:
        input_df = context.dataframe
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
                context=context,
                preview_num_records=preview_num_records,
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
        context: ResolvedInput,
        preview_num_records: int | None,
    ) -> AnonymizerResult:
        input_df = context.dataframe
        num_records = len(input_df)
        if preview_num_records is not None and preview_num_records != num_records:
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
            logger.info("🔍 Running entity detection on %d records", num_records)
        label_config = resolve_entity_label_config(
            entity_labels=config.detect.entity_labels,
            excluded_entity_labels=config.detect.excluded_entity_labels,
            entity_label_examples=config.detect.entity_label_examples,
        )
        configured_label_count = len(
            config.detect.entity_labels if config.detect.entity_labels is not None else DEFAULT_ENTITY_LABELS
        )
        effective_label_count = len(label_config.labels)
        removed_label_count = configured_label_count - effective_label_count
        label_scope: list[str] | str
        if config.detect.entity_labels is None:
            label_scope = "(defaults; see anonymizer.DEFAULT_ENTITY_LABELS for the pre-exclusion list)"
        else:
            label_scope = label_config.labels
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
                "effective_label_count=%d, removed_by_exclusions=%d, labels=%s",
                config.detect.gliner_threshold,
                configured_label_count,
                effective_label_count,
                removed_label_count,
                label_scope,
            )
        else:
            logger.info(
                "effective detection scope: %d %s (configured: %d, removed by exclusions: %d): %s",
                effective_label_count,
                "label" if effective_label_count == 1 else "labels",
                configured_label_count,
                removed_label_count,
                label_scope,
            )

        t0 = time.perf_counter()
        detection_result = self._detection_workflow.run(
            input_df,
            model_configs=self._model_configs,
            selected_models=self._selected_models.detection,
            **_ignored_value_kwargs(self._detection_workflow.run, config.detect.ignored_entity_values),
            gliner_detection_threshold=config.detect.gliner_threshold,
            validation_max_entities_per_call=config.detect.validation_max_entities_per_call,
            validation_excerpt_window_chars=config.detect.validation_excerpt_window_chars,
            entity_labels=config.detect.entity_labels,
            excluded_entity_labels=config.detect.excluded_entity_labels,
            **_detection_example_kwargs(self._detection_workflow.run, config.detect.entity_label_examples),
            privacy_goal=config.rewrite.privacy_goal if config.rewrite else None,
            data_summary=data.data_summary,
            tag_latent_entities=config.rewrite is not None,
            compute_grouped_entities=config.replace is not None or config.rewrite is not None,
            preview_num_records=preview_num_records,
        )
        if not _accepts_keyword(self._detection_workflow.run, "ignored_entity_values"):
            detection_result = _finalize_legacy_detection_result(detection_result, config.detect)
        detection_elapsed = time.perf_counter() - t0
        record_elapsed("Total detection", detection_elapsed)
        entity_count = _count_entities(detection_result.dataframe)
        detection_failed = len(detection_result.failed_records)
        logger.info(
            LOG_INDENT + "📋 Detection complete — %d entities found across %d records (%d failed) [%.1fs]",
            entity_count,
            len(detection_result.dataframe),
            detection_failed,
            detection_elapsed,
        )
        if COL_DETECTED_ENTITIES in detection_result.dataframe.columns:
            label_counts = _count_labels(detection_result.dataframe[COL_DETECTED_ENTITIES])
            if label_counts:
                summary = ", ".join(f"{label}={count}" for label, count in label_counts.most_common())
                logger.info(LOG_INDENT + "labels: %s", summary)
        if config.replace is not None:
            strategy_name = type(config.replace).__name__
            logger.info("🔄 Running %s replacement", strategy_name)
            t0 = time.perf_counter()
            replace_result = self._replace_runner.run(
                detection_result.dataframe,
                replace_method=config.replace,
                model_configs=self._model_configs,
                selected_models=self._selected_models.replace,
                preview_num_records=preview_num_records,
            )
            replace_elapsed = time.perf_counter() - t0
            record_elapsed(f"{strategy_name} replacement", replace_elapsed)
            final_df = replace_result.dataframe
            post_detection_failures = replace_result.failed_records
            logger.info(
                LOG_INDENT + "📋 Replacement complete (%d failed) [%.1fs]",
                len(post_detection_failures),
                replace_elapsed,
            )
        elif config.rewrite is not None:
            logger.info("✏️ Running rewrite pipeline")
            t0 = time.perf_counter()
            privacy_goal = config.rewrite.privacy_goal
            if privacy_goal is None:
                raise InvalidConfigError("rewrite.privacy_goal must not be None")
            rewrite_runner = (
                self._combined_rewrite_runner if config.rewrite.use_combined_graph else self._rewrite_runner
            )
            rewrite_result = rewrite_runner.run(
                detection_result.dataframe,
                model_configs=self._model_configs,
                selected_models=self._selected_models.rewrite,
                replace_model_selection=self._selected_models.replace,
                privacy_goal=privacy_goal,
                evaluation=config.rewrite.evaluation,
                data_summary=data.data_summary,
                preview_num_records=preview_num_records,
                strict_entity_protection=config.rewrite.strict_entity_protection,
            )
            rewrite_elapsed = time.perf_counter() - t0
            record_elapsed("Total rewrite", rewrite_elapsed)
            final_df = rewrite_result.dataframe
            post_detection_failures = rewrite_result.failed_records
            logger.info(
                LOG_INDENT + "📋 Rewrite complete (%d failed) [%.1fs]",
                len(post_detection_failures),
                rewrite_elapsed,
            )
        else:
            final_df = detection_result.dataframe
            post_detection_failures = []

        all_failures = [*detection_result.failed_records, *post_detection_failures]
        if all_failures:
            logger.warning("%d record(s) failed during pipeline processing.", len(all_failures))
            # Counts only: record ids can be caller-supplied identifiers, so they stay at DEBUG.
            for (step, reason), count in Counter((f.step, " ".join(f.reason.split())) for f in all_failures).items():
                logger.warning("  %d × %s: %s", count, step, reason)
            for f in all_failures:
                logger.debug("  %s (%s: %s)", f.record_id, f.step, f.reason)
        text_col = context.resolved_text_column
        renamed_trace = _rename_output_columns(final_df, resolved_text_column=text_col)
        logger.info("🎉 Pipeline complete — %d records processed, %d total failures", num_records, len(all_failures))
        record_record_metrics(
            final_df,
            mode="replace" if config.replace is not None else "rewrite",
            strategy=type(config.replace).__name__ if config.replace is not None else "Rewrite",
            text_column=COL_TEXT,
            validation_max_entities_per_call=config.detect.validation_max_entities_per_call,
        )
        return AnonymizerResult(
            dataframe=_build_user_dataframe(
                renamed_trace,
                resolved_text_column=text_col,
                id_column=context.resolved_id_column,
            ),
            trace_dataframe=renamed_trace,
            resolved_text_column=text_col,
            failed_records=all_failures,
            id_column=context.resolved_id_column,
            model_metadata=run_model_metadata(config, self._selected_models, self._model_configs),
            warning_metadata={"run": collect_run_warnings(detection_result.dataframe, final_df)},
            execution_settings={
                "validation_max_entities_per_call": config.detect.validation_max_entities_per_call,
                **(
                    {
                        "privacy_qa_batch_size": config.rewrite.privacy_qa_batch_size,
                        "strict_entity_protection": config.rewrite.strict_entity_protection,
                    }
                    if config.rewrite is not None
                    else {}
                ),
            },
            replace_method=config.replace,
            rewrite_config=config.rewrite.privacy_goal if config.rewrite is not None else None,
            rewrite_evaluation=config.rewrite.evaluation.model_copy(deep=True) if config.rewrite is not None else None,
            entity_labels=config.detect.entity_labels,
            excluded_entity_labels=config.detect.excluded_entity_labels,
            data_summary=data.data_summary,
        )

    def _validate_preflight_config(self, config: AnonymizerConfig) -> None:
        """Run semantic preflight checks shared by validate, run, and preview."""
        if config.rewrite is not None and config.rewrite.privacy_goal is None:
            raise InvalidConfigError("rewrite.privacy_goal must not be None")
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
        except Exception:  # noqa: BLE001 - best-effort
            logger.debug("Failed to emit telemetry event", exc_info=True)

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


class _ListConvertible(Protocol):
    def tolist(self) -> object: ...


def _is_list_convertible(value: object) -> TypeGuard[_ListConvertible]:
    return callable(getattr(value, "tolist", None))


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


def _entity_label(entity: object) -> str | None:
    if isinstance(entity, dict):
        label = entity.get("label")
    else:
        label = getattr(entity, "label", None)
    return label if isinstance(label, str) else None


def _count_labels_for_row(raw: object) -> Counter[str]:
    counts: Counter[str] = Counter()
    for entity in _unwrap_entities(raw):
        label = _entity_label(entity)
        if label:
            counts[label] += 1
    return counts


def _count_labels(entities_column: pd.Series) -> Counter[str]:
    counts: Counter[str] = Counter()
    for raw in entities_column:
        counts += _count_labels_for_row(raw)
    return counts


def _count_entities(df: pd.DataFrame) -> int:
    if COL_DETECTED_ENTITIES not in df.columns:
        return 0
    return int(df[COL_DETECTED_ENTITIES].apply(lambda raw: len(_unwrap_entities(raw))).sum())


def _resolve_model_providers(
    model_providers: list[ModelProvider] | str | Path | None,
) -> list[ModelProvider]:
    """Backward-compatible private wrapper around the shared provider parser."""
    return parse_model_providers(model_providers)


def _rename_output_columns(df: pd.DataFrame, *, resolved_text_column: str) -> pd.DataFrame:
    """Rename internal column names to user-facing names."""
    rename_map: dict[str, str] = {}
    if COL_TEXT in df.columns:
        rename_map[COL_TEXT] = resolved_text_column
    if COL_REPLACED_TEXT in df.columns:
        rename_map[COL_REPLACED_TEXT] = f"{resolved_text_column}_replaced"
    if COL_TAGGED_TEXT in df.columns:
        rename_map[COL_TAGGED_TEXT] = f"{resolved_text_column}_with_spans"
    if COL_REWRITTEN_TEXT in df.columns:
        rename_map[COL_REWRITTEN_TEXT] = f"{resolved_text_column}_rewritten"
    if not rename_map:
        return df
    return df.rename(columns=rename_map)


def _unrename_output_columns(df: pd.DataFrame, *, resolved_text_column: str) -> pd.DataFrame:
    """Reverse of :func:`_rename_output_columns`.

    Converts user-facing column names (``biography``, ``biography_replaced``, …)
    back to the internal names (``__nemo_anonymizer_text_input__``, …) that the
    judges' prompt templates reference. No-op if the dataframe is already in
    internal form (``COL_TEXT`` already present).
    """
    if COL_TEXT in df.columns:
        return df
    rename_map: dict[str, str] = {}
    if resolved_text_column in df.columns:
        rename_map[resolved_text_column] = COL_TEXT
    if f"{resolved_text_column}_replaced" in df.columns:
        rename_map[f"{resolved_text_column}_replaced"] = COL_REPLACED_TEXT
    if f"{resolved_text_column}_with_spans" in df.columns:
        rename_map[f"{resolved_text_column}_with_spans"] = COL_TAGGED_TEXT
    if f"{resolved_text_column}_rewritten" in df.columns:
        rename_map[f"{resolved_text_column}_rewritten"] = COL_REWRITTEN_TEXT
    if not rename_map:
        return df
    return df.rename(columns=rename_map)


def _build_user_dataframe(
    trace_dataframe: pd.DataFrame,
    *,
    resolved_text_column: str,
    id_column: str | None = None,
    compute_detection_validity: bool = False,
) -> pd.DataFrame:
    """Filter trace dataframe to the public column set for the active mode.

    Replace:     {text_col}, {text_col}_replaced, {text_col}_with_spans, final_entities,
                 entity_coverage, missed_entities (always after evaluate()),
                 leakage_mass, weighted_leakage_rate (after optional privacy leakage evaluation),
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
            COL_ENTITY_COVERAGE,
            COL_MISSED_ENTITIES,
            COL_TYPE_FIDELITY_VALID,
            COL_TYPE_FIDELITY_INVALID_REPLACEMENTS,
            COL_RELATIONAL_CONSISTENCY_VALID,
            COL_RELATIONAL_CONSISTENCY_INVALID_RELATIONS,
            COL_ATTRIBUTE_FIDELITY_VALID,
            COL_ATTRIBUTE_FIDELITY_INVALID_ENTITIES,
            COL_LEAKAGE_MASS,
            COL_WEIGHTED_LEAKAGE_RATE,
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
    user_df = t[[col for col in t.columns if col in allowed]].copy()
    for col in (COL_FINAL_ENTITIES, COL_JUDGE_EVALUATION):
        if col in user_df.columns and user_df[col].dtype != object:
            # run() can load final_entities, and Rewrite evaluate() judge_evaluation, as an Arrow struct, which
            # pandas cannot read back from parquet; plain Python objects match preview() and round-trip.
            user_df[col] = user_df[col].tolist()
    return user_df


# ----------------------------------------------------------------- telemetry helpers


_REWRITE_REPAIR_RE = re.compile(r"^rewrite-repair-(\d+)$")
_REWRITE_EVALUATE_RE = re.compile(r"^rewrite-evaluate-(\d+)$")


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

    ``Rewrite.populate_default_privacy_goal`` always populates a default if the
    user passed None, so we treat the default protect/preserve text as "not custom".
    """
    if rewrite is None or rewrite.privacy_goal is None:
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


def _step_to_field(step: str) -> str:
    """Map a FailedRecord.step (workflow_name) to a schema failure-count field key."""
    match step:
        case "entity-detection":
            return "entity_detection"
        case "latent-entity-detection":
            return "latent_detection"
        case "replace-map-generation":
            return "replace_map_generation"
        case "rewrite-pipeline" | "rewrite-combined" | "rewrite-label-classification":
            return "rewrite_pipeline"
        case "rewrite-final-judge":
            return "rewrite_final_judge"
        case _ if _REWRITE_EVALUATE_RE.match(step):
            return "rewrite_evaluate"
        case _ if _REWRITE_REPAIR_RE.match(step):
            return "rewrite_repair"
        case _:
            return "unknown"


def _collect_failure_counts(failed: list[FailedRecord]) -> dict[str, int]:
    """Aggregate FailedRecord.step values into per-workflow failure counts."""
    counts = {
        "entity_detection": 0,
        "latent_detection": 0,
        "replace_map_generation": 0,
        "rewrite_pipeline": 0,
        "rewrite_evaluate": 0,
        "rewrite_repair": 0,
        "rewrite_final_judge": 0,
        "unknown": 0,
    }
    for fr in failed:
        counts[_step_to_field(fr.step)] += 1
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
