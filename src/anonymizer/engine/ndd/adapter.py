# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import inspect
import json
import logging
import re
import tempfile
import time
import uuid
from collections import Counter
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from functools import partial, wraps
from pathlib import Path
from threading import Lock, RLock
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypedDict, cast

from data_designer.config.column_configs import CustomColumnConfig, LLMStructuredColumnConfig, LLMTextColumnConfig
from data_designer.config.column_types import ColumnConfigT
from data_designer.config.config_builder import DataDesignerConfigBuilder
from data_designer.config.models import ModelConfig, ModelProvider
from data_designer.config.run_config import RunConfig
from data_designer.config.seed import PartitionBlock, SamplingStrategy
from data_designer.config.seed_source import LocalFileSeedSource
from data_designer.config.utils.constants import TRACE_COLUMN_POSTFIX
from data_designer.config.utils.trace_type import TraceType
from data_designer.engine.column_generators.utils.errors import CustomColumnGenerationError
from data_designer.engine.dataset_builders.errors import DatasetGenerationError
from data_designer.engine.models.clients.types import ChatCompletionRequest
from data_designer.engine.models.errors import ModelContextWindowExceededError, ModelGenerationValidationFailureError
from data_designer.engine.models.registry import ModelRegistry
from data_designer.interface.errors import DataDesignerGenerationError

from anonymizer.config.regex import REGEX_WALL_CEILING_FACTOR
from anonymizer.engine.constants import (
    CALLER_VALIDATOR_DUPLICATE_ANSWERS,
    CALLER_VALIDATOR_INVALID_RETURN,
    CALLER_VALIDATOR_RAISED,
    COL_AUGMENTED_ENTITIES,
    COL_REGEX_ENTITIES,
    COL_VALIDATION_DECISIONS,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.caller_validation import CallerValidatorError
from anonymizer.engine.detection.detector_reply import DETECTOR_REPLY_RETRIES
from anonymizer.engine.detection.view_calls import ViewCallError
from anonymizer.engine.errors import AnonymizerWorkflowError
from anonymizer.engine.graph_core.observe import report_requests
from anonymizer.engine.ndd._source_frame import WorkflowSourceFrame, _restore_attribute, designer_hook
from anonymizer.engine.ndd.context_budget import has_deployments, install_guard, should_trace, trace_checked_calls
from anonymizer.engine.ndd.failed_record import FailedRecord as FailedRecord
from anonymizer.engine.ndd.failed_record import FailureCause
from anonymizer.engine.ndd.model_response import STOPPED_EARLY, Refusals, RunStop, run_stop
from anonymizer.engine.ndd.request_size import reply_limit, resolve_payload
from anonymizer.engine.ndd.slot_column import SlotColumn, bind_slot_generators
from anonymizer.engine.ndd.storage import prepare_json_storage_column, prepare_json_storage_seed
from anonymizer.measurement import current_collector, record_ndd_workflow

if TYPE_CHECKING:
    import pandas as pd
    from data_designer.interface.data_designer import DataDesigner

logger = logging.getLogger("anonymizer.ndd")

_BACKEND_PACKAGE = "data_designer"
_BACKEND_CLASS_PREFIX = "DataDesigner"


def exception_class_label(exc: BaseException) -> str:
    """Return the exception class name for a log line, never the message.

    Classes from the workflow backend package lose the backend prefix so log lines do not name the backend:
    ``DataDesignerGenerationError`` becomes ``GenerationError`` and the bare base class becomes ``BackendError``.
    Classes from other modules keep their name.
    """
    cls = type(exc)
    name = cls.__name__
    module = cls.__module__ or ""
    if module != _BACKEND_PACKAGE and not module.startswith(_BACKEND_PACKAGE + "."):
        return name
    if not name.startswith(_BACKEND_CLASS_PREFIX):
        return name
    stripped = name.removeprefix(_BACKEND_CLASS_PREFIX)
    return "BackendError" if stripped in ("", "Error") else stripped


# DataDesigner records the cause of a failed task only while task tracing is on.
# Tracing keeps one small record per task attempt for the whole run, so this
# switch turns it off for every run when memory at very large row counts matters.
TRACE_TASKS_BY_DEFAULT = True

_MISSING_RECORD_REASON = "Record missing from workflow output"
_UNTRACED_REASON = (
    f"{_MISSING_RECORD_REASON}: not completed: no error was recorded for this row; other rows in the run failed"
)
_MAX_REASON_CHARS = 500
# Like the summaries below, these only choose a fixed regex reason; the matched text is never returned.
_REGEX_CPU_BUDGET_FAILURE = re.compile(r"(?:^|: )Regex rule '[^'\n]*' timed out after \S+ CPU seconds? ")
_REGEX_STARVED_FAILURE = re.compile(r"(?:^|: )Regex rule '[^'\n]*' was starved: ")
_PARSE_FAILURE_CAUSE = re.compile(r"The model output from .+ could not be parsed into the requested format while .+")
# A request refused because the row's input does not fit the model's context width: a property of that row's input.
_CONTEXT_WIDTH_CAUSE = re.compile(
    r"The input data for model .+ was found to exceed its supported context width while .+"
)
_MAX_TOKENS_SOLUTION = "The response appears to have been cut off because it reached max_tokens"
_CONTEXT_WINDOW_SOLUTION = "The response appears to have been cut off because the model context window"
# The trace text of a cell whose view failed every attempt with an unreadable reply (``ViewCallError`` from
# ``ViewReplyError``): it names the column, step and view only.
_VIEW_REPLY_FAILURE = re.compile(
    r"Generator failed for column '[^'\n]+' during cell generation: "
    r"[^\n]+: view \d+ of \d+ failed after \d+ attempt\(s\) \(ViewReplyError\)"
)
# The row-level causes ``_row_drop_cause`` names for a run in which every row was dropped.
_VIEW_UNREAD = "view_unread"
_CALLER_FAILED = "caller_failed"
_UNPARSED = "unparsed"
_OVER_WIDTH = "over_width"
_CAUSE_LINE = re.compile(r"^\s*\|\s*Cause:\s*(.+)", re.MULTILINE)
_SOLUTION_LINE = re.compile(r"^\s*\|\s*Solution:\s*(.+)", re.MULTILINE)
# Task traces retain only strings. Exception text can impersonate even a complete classified error,
# so these markers select fixed summaries; captured cause/solution text is never returned to users.
_SAFE_FAILURE_SUMMARIES = {
    r"The API key provided for model .+ was found to be invalid or expired while .+": (
        "The API key is invalid or expired; Verify the model provider's API key"
    ),
    r"You have exceeded the rate limit for model .+ while .+": "Model rate limit exceeded; Wait and try again",
    r"The request to model .+ timed out while .+": (
        "The model request timed out; Check your connection or increase inference_parameters.timeout"
    ),
    r"Local request admission for model .+ timed out while .+": (
        "Local request admission timed out; The provider request was not sent. "
        "Reduce concurrency or tune max_parallel_requests and RunConfig.max_in_flight_tasks"
    ),
    r"The specified model .+ could not be found while .+": (
        "The model could not be found; Check the model name and provider configuration"
    ),
    r"Your API key was found to lack the necessary permissions to use model .+ while .+": (
        "The API key lacks model permissions; Check the model provider's API key"
    ),
    r"One or more of the parameters you provided were found to be unsupported by model .+ while .+": (
        "The model does not support the request parameters; Check the model provider's documentation"
    ),
    r"Model provider .+ rejected the request for model .+ with HTTP status .+ while .+": (
        "The model provider rejected the request; Check the model name, credentials, configuration and quota"
    ),
    r"Model provider .+ reported insufficient credits or quota for model .+ while .+": (
        "The model provider reported insufficient credits or quota; Add credits or increase quota"
    ),
    r"The input data for model .+ was found to exceed its supported context width while .+": (
        "The input data exceeds the model's supported context width; Reduce input or completion length"
    ),
    r"The request for model .+ was found to be malformed or missing required parameters while .+": (
        "The request was malformed or missing required parameters; Check the model's request parameters"
    ),
    r"Connection to model .+ hosted on model provider .+ failed while .+": (
        "Connection to the model failed; Check your network, proxy and firewall settings"
    ),
    r"An unexpected error occurred while .+": "An unexpected error occurred; Review the stack trace for more details",
    r"An unexpected API error occurred with model .+ while .+": (
        "An unexpected API error occurred; Try again or check with the model provider"
    ),
    r"Model .+ is currently experiencing internal server issues while .+": (
        "The model provider is experiencing internal server issues; Try again later"
    ),
    r"Model .+ is not a multimodal model, but it looks like you are trying to provide multimodal context while .+": (
        "The model does not support multimodal context; Check the request parameters"
    ),
    r"The request to model .+ failed despite correct request format while .+": (
        "The model could not process the request; Try again later"
    ),
}
# Anonymizer's own failure text, safe to show because it carries only offsets.
_KNOWN_FAILURE = re.compile(
    r"Detector entity text does not match the source span at offsets \[\d+, \d+\)"
    r"|Detector entity span \[[0-9]+, [0-9]+\) ends past the source text of length [0-9]+(?![0-9])"
)

_TRACEABLE_LLM_COLUMN_TYPES = (LLMTextColumnConfig, LLMStructuredColumnConfig)
_MODEL_TRACE_COLUMN: ContextVar[str | None] = ContextVar("anonymizer_dd_model_trace_column", default=None)
_MODEL_TRACE_PURPOSE: ContextVar[str | None] = ContextVar("anonymizer_dd_model_trace_purpose", default=None)


def _normalize_column_for_data_designer(column: ColumnConfigT) -> ColumnConfigT:
    """Prepare a column config for DataDesigner's JSON storage."""
    return prepare_json_storage_column(column.native() if isinstance(column, SlotColumn) else column)


def _config_builder(
    *,
    model_configs: list[ModelConfig],
    columns: list[ColumnConfigT],
    seed_source: LocalFileSeedSource,
    selection: PartitionBlock | None = None,
) -> DataDesignerConfigBuilder:
    """The DataDesigner config for ``columns`` over ``seed_source``, read in order (one partition when given)."""
    config_builder = DataDesignerConfigBuilder(model_configs=model_configs)
    config_builder.with_seed_dataset(
        seed_source, sampling_strategy=SamplingStrategy.ORDERED, selection_strategy=selection
    )
    for column in columns:
        config_builder.add_column(_normalize_column_for_data_designer(column))
    return config_builder


@dataclass(frozen=True)
class WorkflowRunResult:
    """Result of a single NDD workflow execution."""

    dataframe: pd.DataFrame
    failed_records: list[FailedRecord]
    source_positions: tuple[int, ...] | None = None
    observed_requests: int | None = None


@dataclass(frozen=True)
class _NativeTraceColumn:
    column_name: str
    trace_column_name: str
    model_alias: str | None
    model_name: str | None
    model_provider_name: str | None


@dataclass(frozen=True)
class _PrivateFacadeTraceColumn:
    column_name: str


@dataclass(frozen=True)
class _DDMessageTracePlan:
    columns: list[ColumnConfigT]
    native_columns: list[_NativeTraceColumn]
    private_columns: list[_PrivateFacadeTraceColumn]
    unsupported_columns: list[ColumnConfigT]

    @classmethod
    def from_columns(
        cls,
        *,
        columns: list[ColumnConfigT],
        model_configs: list[ModelConfig],
        collector: Any | None,
    ) -> _DDMessageTracePlan:
        if collector is None or not collector.dd_trace_enabled:
            return cls(columns=columns, native_columns=[], private_columns=[], unsupported_columns=[])

        model_configs_by_alias = {model_config.alias: model_config for model_config in model_configs}
        native_columns: list[_NativeTraceColumn] = []
        private_columns: list[_PrivateFacadeTraceColumn] = []
        unsupported_columns: list[ColumnConfigT] = []
        configured_columns: list[ColumnConfigT] = []

        for column in columns:
            if isinstance(column, _TRACEABLE_LLM_COLUMN_TYPES):
                configured_columns.append(
                    cast(ColumnConfigT, column.model_copy(update={"with_trace": cls.trace_type()}))
                )
                model_config = model_configs_by_alias.get(column.model_alias)
                native_columns.append(
                    _NativeTraceColumn(
                        column_name=column.name,
                        trace_column_name=f"{column.name}{TRACE_COLUMN_POSTFIX}",
                        model_alias=column.model_alias,
                        model_name=getattr(model_config, "model", None),
                        model_provider_name=getattr(model_config, "provider", None),
                    )
                )
                continue

            if _column_has_private_facade_model_calls(column):
                configured_columns.append(
                    _custom_column_with_trace_context(column) if isinstance(column, CustomColumnConfig) else column
                )
                private_columns.append(_PrivateFacadeTraceColumn(column_name=column.name))
                continue

            unsupported_columns.append(column)
            configured_columns.append(column)

        return cls(
            columns=configured_columns,
            native_columns=native_columns,
            private_columns=private_columns,
            unsupported_columns=unsupported_columns,
        )

    @staticmethod
    def trace_type() -> TraceType:
        # Preserve Anonymizer's existing dd_trace=last_message semantics: the trace
        # sink records the final prompt message and response separately, while DD's
        # native LAST_MESSAGE side effect only keeps the final assistant message.
        return TraceType.ALL_MESSAGES

    def record_coverage(self, *, workflow_name: str, collector: Any | None) -> None:
        if collector is None or not collector.dd_trace_enabled:
            return

        traced_column_names = [column.column_name for column in self.native_columns] + [
            column.column_name for column in self.private_columns
        ]
        collector.record(
            "dd_trace_coverage",
            workflow_name=workflow_name,
            trace_backend=self.backend,
            trace_mode=collector.dd_trace_mode,
            native_trace_type=self.trace_type().value,
            traced_column_count=len(traced_column_names),
            traced_column_names=traced_column_names,
            native_trace_column_count=len(self.native_columns),
            native_trace_column_names=[column.column_name for column in self.native_columns],
            private_trace_column_count=len(self.private_columns),
            private_trace_column_names=[column.column_name for column in self.private_columns],
            private_trace_backend="anonymizer_private_model_facade" if self.private_columns else None,
            private_trace_note=(
                "temporary private DataDesigner model registry/facade instrumentation" if self.private_columns else None
            ),
            unsupported_column_count=len(self.unsupported_columns),
            unsupported_column_names=[column.name for column in self.unsupported_columns],
            unsupported_column_types=[_column_type_name(column) for column in self.unsupported_columns],
        )

    @property
    def backend(self) -> str:
        if self.native_columns and self.private_columns:
            return "mixed"
        if self.private_columns:
            return "anonymizer_private_model_facade"
        return "data_designer_column"

    def record_and_strip_native_traces(
        self,
        *,
        output_df: pd.DataFrame,
        workflow_name: str,
        collector: Any | None,
    ) -> pd.DataFrame:
        if not self.native_columns:
            return output_df

        trace_column_names = [column.trace_column_name for column in self.native_columns]
        if collector is not None and collector.dd_trace_enabled:
            for _, row in output_df.iterrows():
                for trace_column in self.native_columns:
                    if trace_column.trace_column_name not in output_df.columns:
                        continue
                    self._record_native_trace(
                        trace_column=trace_column,
                        trace_value=row.get(trace_column.trace_column_name),
                        workflow_name=workflow_name,
                        collector=collector,
                    )

        existing_trace_columns = [column_name for column_name in trace_column_names if column_name in output_df.columns]
        if not existing_trace_columns:
            return output_df
        return output_df.drop(columns=existing_trace_columns)

    @staticmethod
    def _record_native_trace(
        *,
        trace_column: _NativeTraceColumn,
        trace_value: Any,
        workflow_name: str,
        collector: Any,
    ) -> None:
        trace_messages = _native_trace_messages(trace_value)
        if not trace_messages:
            return
        collector.record_dd_message_trace(
            workflow_name=workflow_name,
            trace_source="data_designer_column",
            column_name=trace_column.column_name,
            trace_column_name=trace_column.trace_column_name,
            model_alias=trace_column.model_alias,
            model_name=trace_column.model_name,
            model_provider_name=trace_column.model_provider_name,
            modality="chat",
            is_async=None,
            status="completed",
            error_type=None,
            elapsed_sec=None,
            messages=_select_native_trace_messages(trace_messages, mode=collector.dd_trace_mode),
            response=_native_trace_response(trace_messages),
            usage=None,
        )


class _TaskTraceLike(Protocol):
    column: Any
    row_group: Any
    row_index: Any
    task_type: Any
    status: Any
    error: Any
    dispatched_at: Any
    slot_acquired_at: Any
    completed_at: Any


_TaskTrace = Mapping[str, Any] | _TaskTraceLike


class _DDTaskTraceFields(TypedDict):
    workflow_name: str
    trace_source: Literal["data_designer_scheduler"]
    column: Any
    row_group: Any
    row_index: Any
    task_type: Any
    status: Any
    error_present: bool
    dispatched_offset_sec: float | None
    slot_acquired_offset_sec: float | None
    completed_offset_sec: float | None
    queue_wait_sec: float | None
    execution_sec: float | None
    total_sec: float | None


class NddAdapter:
    """Adapter for running NDD workflows with uniform I/O and record tracking."""

    def __init__(self, data_designer: DataDesigner) -> None:
        self._data_designer = data_designer
        self._run_lock = RLock()
        self._input_tokens_lock = Lock()
        self._cumulative_input_tokens: int = 0
        logger.debug("NDD adapter initialized")

    @property
    def run_config(self) -> RunConfig | None:
        """The DataDesigner run config this adapter's runs use; None for a stand-in designer without one."""
        run_config = getattr(self._data_designer, "run_config", None)
        return run_config if isinstance(run_config, RunConfig) else None

    @contextmanager
    def slot_budget(
        self,
        column: LLMStructuredColumnConfig,
        model_configs: list[ModelConfig],
        max_prompt_chars: int,
    ) -> Generator[Callable[[dict[str, object]], bool | None]]:
        """Size candidate rows with the selected deployment without submitting a workflow or sending requests."""
        from anonymizer.engine.replace.packing import slot_fits

        alias = column.model_alias
        with closing(self._data_designer.get_models([alias], model_configs=model_configs)[alias]) as facade:
            yield partial(slot_fits, facade, column, run_config=self.run_config, max_prompt_chars=max_prompt_chars)

    @property
    def total_input_tokens(self) -> int:
        """Cumulative input tokens across all run_workflow calls. 0 if none observed."""
        with self._input_tokens_lock:
            return self._cumulative_input_tokens if self._cumulative_input_tokens > 0 else 0

    def consume_input_tokens(self) -> int:
        """Atomically return and reset the cumulative input token count.

        Callers (e.g. telemetry) should use this instead of ``total_input_tokens``
        so that each telemetry event reports only its own invocation's tokens rather
        than a lifetime total that grows across multiple ``run()`` / ``preview()`` calls.
        """
        with self._input_tokens_lock:
            tokens = self._cumulative_input_tokens
            self._cumulative_input_tokens = 0
            return tokens

    def _add_input_tokens(self, model_usage: dict[str, Any] | None) -> None:
        input_tokens = 0
        for usage in (model_usage or {}).values():
            if not isinstance(usage, Mapping):
                continue
            token_usage = usage.get("token_usage")
            if isinstance(token_usage, Mapping):
                tokens = token_usage.get("input_tokens")
                if isinstance(tokens, int) and tokens > 0:
                    input_tokens += tokens
        if input_tokens <= 0:
            return
        with self._input_tokens_lock:
            self._cumulative_input_tokens += input_tokens

    def run_workflow(
        self,
        df: pd.DataFrame,
        *,
        model_configs: list[ModelConfig],
        columns: list[ColumnConfigT],
        workflow_name: str,
        preview_num_records: int | None = None,
    ) -> WorkflowRunResult:
        """Run one workflow and return output with missing-record tracking.

        Wraps a DataFrame slice plus NDD column configs into a DataDesigner
        run and returns `WorkflowRunResult(dataframe, failed_records)`.
        Records missing from the output surface as `FailedRecord` objects
        rather than silently disappearing.

        This is the engine boundary for *executing* DataDesigner workflows.
        Engine sub-workflows declare column configs and call this method;
        they do not call `DataDesigner.create()` or `.preview()` directly.
        Registered nested engine columns use DD JSON storage at seed and
        artifact boundaries; callers continue to receive logical dict/list
        values. Existing field-level storage metadata is preserved.

        Args:
            df: Input DataFrame.
            model_configs: NDD model aliases available to the workflow.
            columns: NDD column configs to add to the workflow.
            workflow_name: Identifier used in logs and on `FailedRecord` entries.
            preview_num_records: If set, run in preview mode against this many rows.

        Returns:
            `WorkflowRunResult` with the output DataFrame and any `FailedRecord` entries.
        """
        workflow_input_df = self._attach_record_ids(df=df)
        if workflow_input_df.empty:  # e.g. an earlier stage stopped early before any row finished
            return WorkflowRunResult(_empty_output(workflow_input_df, columns), [], (), 0)
        source_frame = WorkflowSourceFrame.capture(workflow_input_df)
        logger.debug("NDD workflow starting with %d records", len(workflow_input_df))
        col_names = [c.name for c in columns]
        logger.debug("NDD workflow column count: %d", len(col_names))
        available_model_aliases = [m.alias for m in model_configs]
        model_aliases = _extract_workflow_model_aliases(columns) or available_model_aliases
        record_count = (
            min(preview_num_records, len(workflow_input_df))
            if preview_num_records is not None
            else len(workflow_input_df)
        )
        buffer_size = record_count if preview_num_records is not None else _run_buffer_size(self._data_designer)
        started = time.perf_counter()
        collector = current_collector()
        trace_plan = _DDMessageTracePlan.from_columns(
            columns=columns,
            model_configs=model_configs,
            collector=collector,
        )
        columns = trace_plan.columns
        usage_probe = _DataDesignerUsageProbe(
            self._data_designer,
            enabled=True,
            collector=collector,
            workflow_name=workflow_name,
            private_trace_columns=trace_plan.private_columns,
            native_trace_columns=trace_plan.native_columns,
        )
        trace_plan.record_coverage(workflow_name=workflow_name, collector=collector)
        account = _RunAccount(
            adapter=self,
            usage_probe=usage_probe,
            workflow_name=workflow_name,
            model_aliases=model_aliases,
            record_count=record_count,
            seed_row_count=len(workflow_input_df),
            preview_num_records=preview_num_records,
            column_names=col_names,
            started=started,
        )

        with tempfile.TemporaryDirectory(prefix=f"anonymizer_{workflow_name}_") as tmp_dir:
            stop = RunStop.from_run_config(
                getattr(self._data_designer, "run_config", None), row_key=source_frame.key_column
            )
            try:
                output_df, source_positions, task_traces, refusals = self._execute(
                    source_frame,
                    model_configs=model_configs,
                    columns=columns,
                    seed_path=str(Path(tmp_dir) / "seed.parquet"),
                    workflow_name=workflow_name,
                    preview_num_records=preview_num_records,
                    record_count=record_count,
                    usage_probe=usage_probe,
                    collector=collector,
                    stop=stop,
                )
            except Exception as exc:
                raise account.failed(exc) from exc
            refused = _refused_positions(source_frame.keys[:record_count], refusals)
            if refused and not source_positions and len(refused) < record_count:
                # The stop refused some rows and every other row failed: an error the stop did not cause.
                error = AnonymizerWorkflowError("no row was returned, and a row the early stop did not refuse failed")
                raise account.failed(error) from error

            output_df = trace_plan.record_and_strip_native_traces(
                output_df=output_df,
                workflow_name=workflow_name,
                collector=collector,
            )
            _record_dd_task_traces(
                workflow_name=workflow_name,
                collector=collector,
                task_traces=task_traces,
            )
            usage_probe.flush_private_trace_records()

        logger.debug("NDD workflow returned %d records", len(output_df))
        column_models = None
        if len(source_positions) < record_count:
            providers = getattr(self._data_designer, "_model_providers", None) or ()
            column_models = _column_models(columns, model_configs, {getattr(p, "name", ""): p for p in providers})
        failed_records = _missing_records(
            workflow_name=workflow_name,
            record_ids=workflow_input_df[RECORD_ID_COLUMN].astype(str).tolist()[:record_count],
            surviving_positions=set(source_positions),
            task_traces=task_traces,
            buffer_size=buffer_size,
            refused=refused,
            column_models=column_models,
        )
        observed_requests = account.succeeded(output_row_count=len(output_df), failed_record_count=len(failed_records))
        return WorkflowRunResult(
            dataframe=output_df,
            failed_records=failed_records,
            source_positions=source_positions,
            observed_requests=observed_requests,
        )

    def _execute(
        self,
        source_frame: WorkflowSourceFrame,
        *,
        model_configs: list[ModelConfig],
        columns: list[ColumnConfigT],
        seed_path: str,
        workflow_name: str,
        preview_num_records: int | None,
        record_count: int,
        usage_probe: _DataDesignerUsageProbe,
        collector: Any | None,
        stop: RunStop,
    ) -> tuple[pd.DataFrame, tuple[int, ...], list[_TaskTrace], Refusals]:
        """Run the workflow once: write the seed, build the config, create or preview under ``stop``, and project the
        output onto its source rows, leaving out the rows the stop refused.

        Returns the projected output, its source positions, the run's task traces and the stop's refusals.
        """
        seed_df = prepare_json_storage_seed(source_frame.seed())
        seed_source = LocalFileSeedSource.from_dataframe(seed_df, seed_path)

        config_builder = _config_builder(model_configs=model_configs, columns=columns, seed_source=seed_source)

        builders: list[Any] = []
        with (
            self._run_lock,
            usage_probe,
            _temporary_dd_task_trace(self._data_designer, collector=collector),
            source_frame.bind_generators(self._data_designer),
            _captured_builders(
                self._data_designer, builders, {c.name: c for c in columns if isinstance(c, SlotColumn)}
            ),
            run_stop(stop) as refusals,
        ):
            try:
                if preview_num_records is None:
                    run_results = self._data_designer.create(
                        config_builder,
                        num_records=len(source_frame.dataframe),
                        dataset_name=workflow_name,
                    )
                    task_traces = _task_traces_from_result(run_results)
                    output_df = run_results.load_dataset()
                else:
                    preview_results = self._data_designer.preview(config_builder, num_records=record_count)
                    task_traces = _task_traces_from_result(preview_results)
                    if preview_results.dataset is None:
                        output_df = _empty_output(source_frame.dataframe, columns)
                    else:
                        output_df = preview_results.dataset
            except DataDesignerGenerationError as exc:
                buffer_size = (
                    record_count
                    if preview_num_records is not None
                    else _run_buffer_size(self._data_designer) or record_count
                )
                every_row_dropped = _every_row_dropped(
                    exc,
                    builders[-1] if len(builders) == 1 else None,
                    record_count=record_count,
                    buffer_size=buffer_size,
                )
                if every_row_dropped is None:
                    raise
                # Every row failed for a cause of its own. Only name causes that the gate found.
                traces, causes = every_row_dropped
                over_width = causes[_OVER_WIDTH]
                if causes[_CALLER_FAILED]:
                    message = (
                        "All %d record(s) in '%s' failed, including at least one caller validator failure. "
                        "Each is listed as a failed record."
                    )
                elif over_width and over_width == sum(causes.values()):
                    message = (
                        "All %d record(s) in '%s' failed because their inputs exceeded the model's context width; "
                        "each is listed as a failed record."
                    )
                elif over_width:
                    message = (
                        "All %d record(s) in '%s' failed, each for a cause of its own: an input that exceeded the "
                        "model's context width, or a model reply that could not be parsed into the requested format "
                        "or could not be read for a view; each is listed as a failed record."
                    )
                else:
                    message = (
                        "All %d record(s) in '%s' failed because their model replies could not be parsed into the "
                        "requested format; each is listed as a failed record."
                    )
                logger.warning(message, record_count, workflow_name)
                task_traces, output_df = traces, _empty_output(source_frame.dataframe, columns)
            # A refused row completed in DataDesigner with empty cells; it is listed, not returned.
            output_df, source_positions = source_frame.project(output_df, requested=record_count, excluded=refusals)
        return output_df, source_positions, task_traces, refusals

    def build_config(
        self,
        df: pd.DataFrame,
        *,
        model_configs: list[ModelConfig],
        columns: list[ColumnConfigT],
        seed_path: str | Path,
    ) -> DataDesignerConfigBuilder:
        """Assemble (but do NOT execute) the DataDesigner config for a workflow.

        Writes the record-id-tagged input to ``seed_path`` as the seed dataset and
        returns the assembled ``DataDesignerConfigBuilder`` for an *external* executor
        (e.g. an at-scale SLURM orchestrator) to run. This mirrors the config assembly
        in :meth:`run_workflow` without the ``DataDesigner.create()/.preview()`` call,
        so callers can hand the same workflow to a different DataDesigner runtime.

        Args:
            df: Input DataFrame.
            model_configs: NDD model aliases available to the workflow.
            columns: NDD column configs to add to the workflow.
            seed_path: Destination parquet path for the seed dataset (persisted; the
                caller owns its lifetime, unlike ``run_workflow``'s tempdir).

        Returns:
            The assembled ``DataDesignerConfigBuilder`` (seed dataset + columns added).
        """
        workflow_input_df = self._attach_record_ids(df=df)
        try:
            workflow_input_df = prepare_json_storage_seed(workflow_input_df)
            seed_source = LocalFileSeedSource.from_dataframe(workflow_input_df, str(seed_path))
        except Exception as exc:
            raise AnonymizerWorkflowError(f"Workflow seed preparation failed: {exc}") from exc
        return _config_builder(model_configs=model_configs, columns=columns, seed_source=seed_source)

    def build_config_for_seed(
        self,
        *,
        model_configs: list[ModelConfig],
        columns: list[ColumnConfigT],
        seed_path: str | Path,
        job_index: int = 0,
        num_jobs: int = 1,
    ) -> DataDesignerConfigBuilder:
        """Assemble the workflow config reading an EXISTING seed parquet (no write).

        Like :meth:`build_config` but the seed dataset points at an already-written
        ``seed_path`` (record ids assumed already attached) instead of materializing a
        DataFrame. Use this on the submitting side to build a serializable config for an
        existing shared seed. ``num_jobs > 1`` selects one worker's ordered partition
        (``job_index`` of ``num_jobs``), matching how the orchestrator shards the seed.
        """
        if num_jobs < 1:
            raise ValueError(f"num_jobs must be >= 1, got {num_jobs}")
        if not (0 <= job_index < num_jobs):
            raise ValueError(f"job_index must be in [0, num_jobs), got job_index={job_index}, num_jobs={num_jobs}")

        return _config_builder(
            model_configs=model_configs,
            columns=columns,
            seed_source=LocalFileSeedSource(path=str(seed_path)),
            selection=PartitionBlock(index=job_index, num_partitions=num_jobs) if num_jobs > 1 else None,
        )

    def _attach_record_ids(self, df: pd.DataFrame) -> pd.DataFrame:
        if RECORD_ID_COLUMN in df.columns:
            return df.copy()

        dataframe = df.copy()
        dataframe[RECORD_ID_COLUMN] = dataframe.apply(self.compute_record_id, axis=1)
        return dataframe

    @staticmethod
    def compute_record_id(row: pd.Series) -> str:
        # uuid5 is deterministic so input/output IDs match for missing-record tracking.
        # Include row index so duplicate rows get distinct IDs.
        row_data = {**row.to_dict(), "__row_idx__": row.name}
        serialized = json.dumps(row_data, default=str, sort_keys=True, separators=(",", ":"))
        return uuid.uuid5(uuid.NAMESPACE_URL, serialized).hex


@contextmanager
def _captured_builders(data_designer: Any, builders: list[Any], slots: Mapping[str, SlotColumn]) -> Generator[None]:
    """Append each dataset builder this run's ``create`` or ``preview`` makes to ``builders``."""
    if not callable(getattr(data_designer, "_create_dataset_builder", None)):
        yield
        return

    def capture(original: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        builder = original(*args, **kwargs)
        builders.append(builder)
        if slots:
            bindings.enter_context(bind_slot_generators(builder, slots))
        return builder

    with ExitStack() as bindings, designer_hook(data_designer, "_create_dataset_builder", capture):
        yield


def _every_row_dropped(
    exc: DataDesignerGenerationError, builder: Any | None, *, record_count: int, buffer_size: int
) -> tuple[list[_TaskTrace], Counter[str]] | None:
    """Return task traces and cause counts only when every requested row failed for a row-local reason.

    Data Designer raises when all rows are dropped. Its first non-retryable error must be a typed
    parse, view, context width or caller validation failure. Also require complete unrecovered task
    traces with only recognized row failures. A bad configuration, provider error, early shutdown
    or missing evidence keeps the workflow error.
    """
    cause = exc.__cause__
    if builder is None or not (
        isinstance(cause, ModelGenerationValidationFailureError)
        or _is_view_failure(cause)
        or (
            isinstance(cause, DatasetGenerationError)
            and isinstance(cause.__cause__, CallerValidatorError)
            and str(cause.__cause__) in _CALLER_VALIDATOR_FAILURES
        )
        or _is_context_width_failure(cause)
    ):
        return None
    if (
        getattr(builder, "first_non_retryable_error", None) is not cause
        or getattr(builder, "actual_num_records", None) != 0
        or getattr(builder, "early_shutdown", True)
    ):
        return None
    task_traces = _task_traces_from_result(builder)
    causes = _row_drop_causes(task_traces, record_count=record_count, buffer_size=buffer_size)
    return None if causes is None else (task_traces, causes)


def _row_drop_causes(task_traces: list[_TaskTrace], *, record_count: int, buffer_size: int) -> Counter[str] | None:
    """The causes of the failures that dropped a row, counted, when every requested row has an unrecovered failure and
    each such failure belongs to its row (``_row_drop_cause``); otherwise None. A column that later recovered is left
    out. The one classification both decides whether a run in which every row was dropped is row-level and chooses
    the warning's wording."""
    errors = _unrecovered_errors(record_count=record_count, task_traces=task_traces, buffer_size=buffer_size)
    if set(errors) != set(range(record_count)):
        return None
    causes: Counter[str] = Counter()
    for by_column in errors.values():
        for column, trace in by_column.items():
            cause = _row_drop_cause(str(_trace_attr(trace, "error") or ""), column=column)
            if cause is None:
                return None
            causes[cause] += 1
    return causes


def _row_drop_cause(error: str, *, column: object) -> str | None:
    """Classify an exact caller or view marker, model parse failure or input over the context width."""
    if column == COL_VALIDATION_DECISIONS and error in _CALLER_VALIDATOR_TRACES:
        return _CALLER_FAILED
    if _VIEW_REPLY_FAILURE.fullmatch(error):
        return _VIEW_UNREAD
    cause_line = _CAUSE_LINE.search(error)
    if cause_line is None:
        return None
    if _PARSE_FAILURE_CAUSE.fullmatch(cause_line.group(1)):
        return _UNPARSED
    if _CONTEXT_WIDTH_CAUSE.fullmatch(cause_line.group(1)):
        return _OVER_WIDTH
    return None


def _is_context_width_failure(cause: BaseException | None) -> bool:
    """Whether ``cause`` is the model refusing a request because its input exceeds the context width, raised by a
    model column directly or as the cause of a custom column's cell error (e.g. the augmenter or repair). Other provider errors
    (authentication, a missing model, rate limits, timeouts) say nothing about one row and never match."""
    if isinstance(cause, (DatasetGenerationError, CustomColumnGenerationError)):
        cause = cause.__cause__
    return isinstance(cause, ModelContextWindowExceededError)


def _is_view_failure(cause: BaseException | None) -> bool:
    """Whether ``cause`` is DataDesigner's cell error raised by a ``ViewCallError``: a view of a long record that
    failed every attempt. ``call_per_view`` raises one only for a retried reply error and re-raises a provider error
    unwrapped, so a provider error never matches. The ``ViewCallError`` is recognised by type because its own cause is
    cleared when ``call_per_view`` re-raises it out of its task group; the per-row trace check names the reply error."""
    return isinstance(cause, DatasetGenerationError) and isinstance(cause.__cause__, ViewCallError)


def _empty_output(frame: pd.DataFrame, columns: list[ColumnConfigT]) -> pd.DataFrame:
    """A workflow's output with no rows: ``frame``'s columns plus the ones ``columns`` declare, so a later stage
    still finds the columns it reads. Used for a run on no rows and for a preview that returns no dataset."""
    declared = [name for c in columns for name in (c.name, *getattr(c, "side_effect_columns", []))]
    return frame.iloc[0:0].reindex(columns=list(dict.fromkeys([*frame.columns, *declared])))


def _refused_positions(keys: Sequence[str], refusals: Refusals) -> dict[int, str]:
    """The position of each row in ``keys`` the stop refused, with the step that refused it."""
    return {position: refusals[key] for position, key in enumerate(keys) if key in refusals}


@dataclass(frozen=True)
class _RunAccount:
    """One run's accounting: input tokens, observed requests and the workflow record, for a failed or a finished
    run."""

    adapter: NddAdapter
    usage_probe: _DataDesignerUsageProbe
    workflow_name: str
    model_aliases: list[str]
    record_count: int
    seed_row_count: int
    preview_num_records: int | None
    column_names: list[str]
    started: float

    def failed(self, exc: Exception) -> AnonymizerWorkflowError:
        """Log and record a failed run; return the error to raise from ``exc``."""
        logger.warning(
            "Workflow failed for %d input record(s): %s.",
            self.record_count,
            exception_class_label(exc),
        )
        logger.debug(
            "Workflow failure context: input_records=%d column_count=%d",
            self.record_count,
            len(self.column_names),
        )
        try:
            self.usage_probe.flush_private_trace_records()
        except Exception:
            logger.warning("Failed to write DataDesigner private message trace records after workflow failure")
        model_usage = self._model_usage()
        _report_observed_requests(model_usage)
        self._record(model_usage, status="error", output_row_count=None, failed_record_count=None)
        return AnonymizerWorkflowError(f"Workflow failed: {exc}")

    def succeeded(self, *, output_row_count: int, failed_record_count: int) -> int | None:
        """Record a finished run; return its observed request count."""
        model_usage = self._model_usage()
        observed_requests = _report_observed_requests(model_usage)
        self._record(
            model_usage, status="completed", output_row_count=output_row_count, failed_record_count=failed_record_count
        )
        return observed_requests

    def _model_usage(self) -> dict[str, Any] | None:
        model_usage = self.usage_probe.model_usage()
        with self.adapter._run_lock:
            self.adapter._add_input_tokens(model_usage)
        return model_usage

    def _record(
        self,
        model_usage: dict[str, Any] | None,
        *,
        status: str,
        output_row_count: int | None,
        failed_record_count: int | None,
    ) -> None:
        record_ndd_workflow(
            workflow_name=self.workflow_name,
            model_aliases=self.model_aliases,
            input_row_count=self.record_count,
            seed_row_count=self.seed_row_count,
            output_row_count=output_row_count,
            failed_record_count=failed_record_count,
            elapsed_sec=time.perf_counter() - self.started,
            status=status,
            preview_num_records=self.preview_num_records,
            column_count=len(self.column_names),
            column_names=self.column_names,
            model_usage=model_usage,
        )


def _missing_records(
    *,
    workflow_name: str,
    record_ids: list[str],
    surviving_positions: set[int],
    task_traces: list[_TaskTrace],
    buffer_size: int | None,
    refused: Mapping[int, str] | None = None,
    column_models: Mapping[str, _ColumnModel] | None = None,
) -> list[FailedRecord]:
    """Fail each input row absent from the output, with the cause its own task traces recorded.

    A row at a position in ``refused`` was refused by a stopped step and is listed as ``stopped_early (<step>)``,
    naming that step, unless its traces recorded another failure, whose reason it keeps.
    """
    refused = refused or {}
    buffer_size = buffer_size or len(record_ids)
    errors = _unrecovered_errors(record_count=len(record_ids), task_traces=task_traces, buffer_size=buffer_size)
    # Use the same earliest unrecovered column for the human reason and the optional row cause.
    first = {position: next(iter(columns.values())) for position, columns in errors.items()}
    missing = [position for position in range(len(record_ids)) if position not in surviving_positions]
    untraced = [position for position in missing if position not in first and position not in refused]
    if untraced and first:
        # Log lines omit model aliases, so the cause is summarized again without the aliases the reasons name.
        log_reasons = [_failure_reason(trace) for trace in first.values()]
        logger.warning(
            "%d record(s) in '%s' failed with no recorded error; the run's most common failure was: %s",
            len(untraced),
            workflow_name,
            _most_common_cause(log_reasons),
        )
    untraced_reason = _UNTRACED_REASON if first else _MISSING_RECORD_REASON
    failed = [
        FailedRecord(
            record_id=record_ids[position],
            step=workflow_name,
            cause=_regex_cause(first[position], buffer_size) if position in first else None,
            reason=_failure_reason(first[position], column_models=column_models)
            if position in first
            else f"{STOPPED_EARLY} ({refused[position]})"
            if position in refused
            else untraced_reason,
        )
        for position in missing
    ]
    return sorted(failed, key=lambda record: record.record_id)


def _most_common_cause(reasons: list[str]) -> str:
    """The most common classified cause among ``reasons``, the first recorded on a tie."""
    causes = [reason.removeprefix(f"{_MISSING_RECORD_REASON}: ") for reason in reasons]
    return Counter(causes).most_common(1)[0][0]


def _run_buffer_size(data_designer: DataDesigner) -> int | None:
    buffer_size = getattr(getattr(data_designer, "run_config", None), "buffer_size", None)
    return buffer_size if isinstance(buffer_size, int) else None


def _regex_cause(trace: _TaskTrace, buffer_size: int) -> FailureCause | None:
    """Recognize only the stock cell errors. A group failure cannot identify a particular occurrence."""
    row = _trace_attr(trace, "row_index")
    group = _trace_attr(trace, "row_group")
    if type(row) is not int or not 0 <= row < buffer_size or type(group) is not int or group < 0:
        return None
    if _trace_attr(trace, "column") != COL_REGEX_ENTITIES:
        return None
    prefix = f"Generator failed for column '{COL_REGEX_ENTITIES}' during cell generation: "
    error = str(_trace_attr(trace, "error") or "")
    if not error.startswith(prefix):
        return None
    message = error[len(prefix) :]
    if re.fullmatch(r"Regex validator '[^'\n]+' failed for rule '[^'\n]+' with \w+\.", message):
        return "regex_validator_raised"
    if re.fullmatch(
        r"Regex rule '[^'\n]+' exceeded the maximum of [0-9]+ locally validated matches for one record\. "
        r"If this volume is expected, increase detect\.regex_limits\.max_matches_per_rule\. "
        r"The record failed; no partial regex result was returned\.",
        message,
    ):
        return "regex_match_limit"
    return None


def _unrecovered_errors(
    *,
    record_count: int,
    task_traces: list[_TaskTrace],
    buffer_size: int,
) -> dict[int, dict[object, _TaskTrace]]:
    """Each row position's failed columns, in order of failure, with their traces; a column that later recovered is
    left out."""
    errors: dict[int, dict[object, _TaskTrace]] = {}
    for trace in task_traces:
        status = _trace_attr(trace, "status")
        row_group = _trace_attr(trace, "row_group")
        row_index = _trace_attr(trace, "row_index")
        if status not in ("error", "ok") or not isinstance(row_group, int):
            continue
        start = row_group * buffer_size
        positions = range(start, min(start + buffer_size, record_count)) if row_index is None else [start + row_index]
        column = _trace_attr(trace, "column")
        for position in positions:
            if status == "error":
                errors.setdefault(position, {})[column] = trace
            else:
                errors.get(position, {}).pop(column, None)
    return {position: by_column for position, by_column in errors.items() if by_column and position < record_count}


_CALLER_VALIDATOR_FAILURES: dict[str, str] = {
    CALLER_VALIDATOR_RAISED: "The caller's EntityValidator raised an exception.",
    CALLER_VALIDATOR_INVALID_RETURN: "The caller's EntityValidator did not return a sequence of EntityDecision.",
    CALLER_VALIDATOR_DUPLICATE_ANSWERS: "The caller's EntityValidator answered one candidate id more than once.",
}
_CALLER_VALIDATOR_TRACES = {
    f"Generator failed for column '{COL_VALIDATION_DECISIONS}' during cell generation: {marker}"
    for marker in _CALLER_VALIDATOR_FAILURES
}


def _failure_reason(trace: _TaskTrace, *, column_models: Mapping[str, _ColumnModel] | None = None) -> str:
    """Classify untrusted trace text into fixed diagnostics, never echoing the underlying exception message.

    A parse failure names the column's aliases from ``column_models`` when the column is in it. The column is named as
    the trace reports it, so a combined rewrite round keeps its ``__iteration_N`` suffix.
    """
    prefix = f"{_MISSING_RECORD_REASON}: {_trace_attr(trace, 'column')}: "
    if _trace_attr(trace, "column") == COL_REGEX_ENTITIES:
        # Trace strings are untrusted, including custom-validator exceptions.
        # Give fixed guidance without echoing exception text into public results.
        error = str(_trace_attr(trace, "error") or "")
        if _REGEX_STARVED_FAILURE.search(error):
            return (
                f"{prefix}Regex rule was starved: the process was too busy to run its scan within the wall-clock "
                f"ceiling of {REGEX_WALL_CEILING_FACTOR} times its CPU budget; reduce concurrent load. "
                "No partial regex result was returned."
            )
        if _REGEX_CPU_BUDGET_FAILURE.search(error):
            return (
                f"{prefix}Regex rule used its CPU-time budget; review custom pattern efficiency, or raise "
                "detect.regex_limits.min_timeout_seconds or detect.regex_limits.timeout_seconds_per_million_characters "
                "(CPU seconds). No partial regex result was returned."
            )
        return (
            f"{prefix}Regex detection failed; review detect.regex_limits.max_matches_per_rule, "
            "detect.regex_limits.min_timeout_seconds, detect.regex_limits.timeout_seconds_per_million_characters "
            "and custom rule/validator efficiency. See diagnostics for the specific cause. "
            "No partial regex result was returned."
        )
    error = str(_trace_attr(trace, "error") or "")
    if _trace_attr(trace, "column") == COL_VALIDATION_DECISIONS:
        for marker, summary in _CALLER_VALIDATOR_FAILURES.items():
            if marker in error:
                return f"{prefix}{summary} No text from this record was released."
    cause_match = _CAUSE_LINE.search(error)
    if cause_match is None:
        if _VIEW_REPLY_FAILURE.search(error) and _trace_attr(trace, "column") != COL_AUGMENTED_ENTITIES:
            return f"{prefix}the detector reply did not parse after {DETECTOR_REPLY_RETRIES + 1} attempt(s)"
        known = _KNOWN_FAILURE.search(error)
        return f"{prefix}{known.group(0) if known else 'generation failed'}"
    cause = cause_match.group(1)
    solution_match = _SOLUTION_LINE.search(error)
    solution = solution_match.group(1) if solution_match else ""
    column = _trace_attr(trace, "column")
    model = (column_models or {}).get(str(column))
    if model is not None and _PARSE_FAILURE_CAUSE.fullmatch(cause):
        reason = f"{_MISSING_RECORD_REASON}: {column} ({model.describe()}): {_parse_failure_summary(solution, model)}"
    else:
        reason = prefix + _summarize_failure(cause, solution)
    return reason if len(reason) <= _MAX_REASON_CHARS else f"{reason[: _MAX_REASON_CHARS - 3]}..."


def _summarize_failure(cause: str, solution: str) -> str:
    if _PARSE_FAILURE_CAUSE.fullmatch(cause):
        return _parse_failure_summary(solution, None)
    for pattern, summary in _SAFE_FAILURE_SUMMARIES.items():
        if re.fullmatch(pattern, cause):
            return summary
    return "generation failed"


def _parse_failure_summary(solution: str, model: _ColumnModel | None) -> str:
    """Summarize a reply that did not parse, with the alias's max_tokens when ``model`` is known.

    DataDesigner gives the max_tokens solution only when the reply's finish_reason was ``length`` (or ``max_tokens``),
    so only that reply is called cut off at max_tokens.
    """
    if solution.startswith(_CONTEXT_WINDOW_SOLUTION):
        legacy = "Reduce input or schema size, or use a model with a larger context window"
        detail = " because it was cut off by the model's context window"
        remedy = "reduce input or schema size, or use a model with a larger context window"
    elif solution.startswith(_MAX_TOKENS_SOLUTION):
        legacy = "Increase inference_parameters.max_tokens in the model config"
        limit = f" {model.max_tokens}" if model is not None and model.max_tokens is not None else ""
        detail = f" because it was cut off at max_tokens{limit}"
        remedy = "raise its max_tokens" if model is not None and len(model.aliases) == 1 else "raise their max_tokens"
    else:
        legacy = "Simplify or modify the output schema and try again"
        detail = ""
        remedy = "simplify or modify the output schema and try again"
    if model is None:
        return f"The model output could not be parsed into the requested format; {legacy}"
    return f"reply could not be parsed into the requested format{detail}; {remedy}"


@dataclass(frozen=True)
class _ColumnModel:
    """The aliases and shared max_tokens of one model-backed column, for its failure reason."""

    aliases: tuple[str, ...]
    max_tokens: int | None

    def describe(self) -> str:
        noun = "alias" if len(self.aliases) == 1 else "aliases"
        return f"{noun} {', '.join(self.aliases)}"


def _configured_limits(model_config: object, provider: object) -> dict[str, Any]:
    """Read only static cap fields. Materializing DD generation kwargs here would sample distributions."""
    parameters = getattr(model_config, "inference_parameters", None)
    limits = {}
    if (limit := getattr(parameters, "max_tokens", None)) is not None:
        limits["max_tokens"] = limit
    for body in (getattr(parameters, "extra_body", None), getattr(provider, "extra_body", None)):
        if isinstance(body, Mapping):
            for field in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
                if field in body:
                    limits[field] = body[field]
    return limits


def configured_max_tokens(model_config: object, provider: object) -> int | None:
    """Explicit max_tokens for the augmenter's quality ceiling. Omission retains its own parser default."""
    limit = _configured_limits(model_config, provider).get("max_tokens")
    return limit if type(limit) is int else None


def effective_max_tokens(model_config: object, provider: object) -> int | None:
    """The configured cap after provider translation, for failed-row diagnostics only."""
    limits = _configured_limits(model_config, provider)
    request = ChatCompletionRequest(
        model=str(getattr(model_config, "model", "")),
        messages=[{"role": "user", "content": "."}],
        api="responses" if getattr(model_config, "api", None) == "responses" else "chat-completions",
        max_tokens=limits.pop("max_tokens", None),
        extra_body=limits or None,
    )
    try:
        payload = resolve_payload(request, provider if isinstance(provider, ModelProvider) else None)
        return reply_limit(payload)
    except ValueError:
        # No shared diagnostic limit can be inferred from conflicting fields.
        return None


def _column_models(
    columns: list[ColumnConfigT],
    model_configs: list[ModelConfig],
    providers: Mapping[str, object] | None = None,
) -> dict[str, _ColumnModel]:
    """Keep a model-backed column's diagnostic cap only when every alias shares it."""
    providers = providers or {}
    configs = {config.alias: config for config in model_configs}
    models: dict[str, _ColumnModel] = {}
    for column in columns:
        aliases = tuple(_extract_workflow_model_aliases([column]))
        if not aliases:
            continue
        limits = {
            effective_max_tokens(configs.get(alias), providers.get(getattr(configs.get(alias), "provider", None) or ""))
            for alias in aliases
        }
        shared = next(iter(limits)) if len(limits) == 1 else None
        models[column.name] = _ColumnModel(
            aliases=aliases,
            max_tokens=shared if isinstance(shared, int) else None,
        )
    return models


def _extract_workflow_model_aliases(columns: list[ColumnConfigT]) -> list[str]:
    aliases: list[str] = []
    for column in columns:
        aliases.extend(_as_alias_list(column.get_model_aliases()))
        generator = getattr(column, "generator_function", None)
        metadata = getattr(generator, "custom_column_metadata", None)
        if isinstance(metadata, dict):
            aliases.extend(_as_alias_list(metadata.get("model_aliases")))
    return list(dict.fromkeys(alias for alias in aliases if alias))


def _as_alias_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, (list, tuple, set)):
        return [str(item) for item in raw if item is not None and str(item)]
    return [str(raw)]


class _DataDesignerUsageProbe:
    """Capture DataDesigner model usage from the per-run private ResourceProvider."""

    def __init__(
        self,
        data_designer: DataDesigner,
        *,
        enabled: bool,
        collector: Any | None = None,
        workflow_name: str | None = None,
        private_trace_columns: list[_PrivateFacadeTraceColumn] | None = None,
        native_trace_columns: list[_NativeTraceColumn] | None = None,
    ) -> None:
        self._data_designer = data_designer
        self._enabled = enabled
        self._collector = collector
        self._workflow_name = workflow_name
        self._native_trace_column_names = {column.column_name for column in native_trace_columns or []}
        self._private_trace_column_names = {column.column_name for column in private_trace_columns or []}
        self._hook = ExitStack()
        self._resource_providers: list[Any] = []
        self._guarded: set[int] = set()
        self._traced: set[int] = set()
        self._private_trace_records: list[dict[str, Any]] = []

    def __enter__(self) -> _DataDesignerUsageProbe:
        if not self._enabled:
            return self

        if not callable(getattr(self._data_designer, "_create_resource_provider", None)):
            return self

        def wrapper(original: Any, *args: Any, **kwargs: Any) -> Any:
            resource_provider = original(*args, **kwargs)
            self._resource_providers.append(resource_provider)
            self._install_model_hooks(resource_provider)
            return resource_provider

        # __exit__ won't run if setup is interrupted after the trace binder is active.
        with ExitStack() as installing:
            if self._private_trace_enabled():
                installing.enter_context(trace_checked_calls(self._bind_checked_trace))
            installing.enter_context(designer_hook(self._data_designer, "_create_resource_provider", wrapper))
            self._hook = installing.pop_all()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        try:
            self._hook.close()
        finally:
            self._guarded.clear()
            self._traced.clear()

    def model_usage(self) -> dict[str, Any] | None:
        usage: dict[str, Any] = {}
        for resource_provider in self._resource_providers:
            model_registry = getattr(resource_provider, "model_registry", None)
            snapshot = _get_model_usage_snapshot(model_registry)
            if not snapshot:
                continue
            for model_name, stats in snapshot.items():
                usage[str(model_name)] = _model_usage_as_json(stats)
        return usage or None

    def flush_private_trace_records(self) -> None:
        collector = self._collector
        if collector is None:
            self._private_trace_records.clear()
            return
        while self._private_trace_records:
            collector.record_dd_message_trace(**self._private_trace_records.pop(0))

    def _private_trace_enabled(self) -> bool:
        return bool(
            self._collector is not None
            and self._collector.dd_trace_enabled
            and self._workflow_name
            and self._private_trace_column_names
        )

    def _install_model_hooks(self, resource_provider: Any) -> None:
        """Guard the run's own facades before any plugin or native column can use one.

        DD 1.2 constructs every alias through _create_model, including bulk lookups.
        Existing models and test registries with only get_model share the same handler.
        A worker creating a model must inherit the invocation's deployment contracts.
        """
        guard = has_deployments()
        tracing = self._private_trace_enabled()
        if not guard and not tracing:
            return
        registry = getattr(resource_provider, "model_registry", None)
        name = "_create_model" if isinstance(registry, ModelRegistry) else "get_model"
        original = getattr(registry, name, None)
        if not callable(original):
            return
        context = copy_context() if guard else None

        def install(facade: Any) -> Any:
            if id(facade) not in self._guarded:
                if context is not None:
                    self._hook.callback(context.copy().run(install_guard, facade))
                self._guarded.add(id(facade))
                if tracing:
                    self._patch_model_facade(facade)
            return facade

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            return install(original(*args, **kwargs))

        if isinstance(registry, ModelRegistry):
            for facade in registry.models.values():
                install(facade)
        self._patch(registry, name, wrapped)

    def _patch(self, target: Any, name: str, method: Any) -> None:
        # Each override needs its own undo even if a later method lookup or install raises.
        attributes = vars(target)
        self._hook.callback(_restore_attribute, target, name, attributes.get(name), owned=name in attributes)
        setattr(target, name, method)

    def _patch_model_facade(self, facade: Any) -> None:
        if id(facade) in self._traced:
            return
        for name in ("completion", "acompletion", "generate", "agenerate"):
            method = getattr(facade, name, None)
            if callable(method):
                self._patch(facade, name, self._wrap_facade_method(facade, name, method))
                self._traced.add(id(facade))

    def _bind_checked_trace(self, original: Any, scoped: Any, dispatched: Callable[[], bool]) -> None:
        if id(original) in self._traced:
            scoped.agenerate = self._wrap_async_generate(scoped.agenerate)
            scoped.acompletion = self._wrap_async_completion(scoped, scoped.acompletion, dispatched=dispatched)

    def _wrap_facade_method(self, facade: Any, method_name: str, method: Any) -> Any:
        if method_name == "acompletion":
            return self._wrap_async_completion(facade, method)
        if method_name == "completion":
            return self._wrap_completion(facade, method)
        if method_name == "agenerate":
            return self._wrap_async_generate(method)
        return self._wrap_generate(method)

    def _wrap_generate(self, method: Any) -> Any:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            token = _MODEL_TRACE_PURPOSE.set(_purpose_from_kwargs(kwargs))
            try:
                return method(*args, **kwargs)
            finally:
                _MODEL_TRACE_PURPOSE.reset(token)

        return wrapper

    def _wrap_async_generate(self, method: Any) -> Any:
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            token = _MODEL_TRACE_PURPOSE.set(_purpose_from_kwargs(kwargs))
            try:
                return await method(*args, **kwargs)
            finally:
                _MODEL_TRACE_PURPOSE.reset(token)

        return wrapper

    def _wrap_completion(self, facade: Any, method: Any) -> Any:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            error: Exception | None = None
            response: Any = None
            try:
                response = method(*args, **kwargs)
                return response
            except Exception as exc:
                error = exc
                raise
            finally:
                if should_trace(facade):
                    self._record_private_completion_trace(
                        facade, args, kwargs, started, response, error, is_async=False
                    )

        return wrapper

    def _wrap_async_completion(self, facade: Any, method: Any, *, dispatched: Callable[[], bool] | None = None) -> Any:
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            error: Exception | None = None
            response: Any = None
            try:
                response = await method(*args, **kwargs)
                return response
            except Exception as exc:
                error = exc
                raise
            finally:
                if should_trace(facade) and (dispatched is None or dispatched()):
                    self._record_private_completion_trace(facade, args, kwargs, started, response, error, is_async=True)

        return wrapper

    def _record_private_completion_trace(
        self,
        facade: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        started: float,
        response: Any,
        error: Exception | None,
        *,
        is_async: bool,
    ) -> None:
        if not self._private_trace_enabled():
            return
        column_name = _private_trace_column_name(
            column_names=self._private_trace_column_names,
            native_names=self._native_trace_column_names,
            purpose=_purpose_from_kwargs(kwargs) or _MODEL_TRACE_PURPOSE.get(),
        )
        if column_name is None:
            return
        collector = self._collector
        if collector is None:
            return
        self._private_trace_records.append(
            _private_completion_trace_fields(
                workflow_name=self._workflow_name,
                column_name=column_name,
                facade=facade,
                args=args,
                kwargs=kwargs,
                response=response,
                error=error,
                elapsed_sec=time.perf_counter() - started,
                is_async=is_async,
                trace_mode=collector.dd_trace_mode,
            )
        )


def _get_model_usage_snapshot(model_registry: object) -> Mapping[str, object] | None:
    alias_snapshot = _get_model_usage_snapshot_by_alias(model_registry)
    if alias_snapshot:
        return alias_snapshot

    get_snapshot = getattr(model_registry, "get_model_usage_snapshot", None)
    if not callable(get_snapshot):
        return None
    snapshot = get_snapshot()
    if isinstance(snapshot, Mapping):
        return snapshot
    return None


def _get_model_usage_snapshot_by_alias(model_registry: object) -> Mapping[str, object] | None:
    models = getattr(model_registry, "_models", None)
    if not isinstance(models, Mapping):
        return None

    snapshot: dict[str, object] = {}
    for model_alias, model_facade in models.items():
        stats = getattr(model_facade, "usage_stats", None)
        if stats is None or not getattr(stats, "has_usage", False):
            continue
        payload = _model_usage_as_json(stats)
        if isinstance(payload, Mapping):
            payload = {
                **payload,
                "model_alias": getattr(model_facade, "model_alias", str(model_alias)),
                "model_name": getattr(model_facade, "model_name", None),
                "model_provider_name": getattr(model_facade, "model_provider_name", None),
            }
        snapshot[str(model_alias)] = payload
    return snapshot or None


def _report_observed_requests(model_usage: Mapping[str, Any] | None) -> int | None:
    """Report this run's request count to the running graph step, or return ``None`` if the probe cannot tell.

    The count is DataDesigner model requests as the usage probe reports them, not strictly LLM calls made through
    DataDesigner; counting those strictly needs further work.
    """
    reported = [
        usage["request_usage"]
        for usage in (model_usage or {}).values()
        if isinstance(usage, Mapping) and isinstance(usage.get("request_usage"), Mapping)
    ]
    if not reported:
        return None
    total = sum(
        int(r.get("total_requests") or r.get("successful_requests", 0) + r.get("failed_requests", 0)) for r in reported
    )
    report_requests(total)
    return total


def _model_usage_as_json(stats: object) -> Any:
    model_dump = getattr(stats, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json")
    return stats


def _purpose_from_kwargs(kwargs: Mapping[str, Any]) -> str | None:
    purpose = kwargs.get("purpose")
    return purpose if isinstance(purpose, str) and purpose else None


def _private_trace_column_name(*, column_names: set[str], native_names: set[str], purpose: str | None) -> str | None:
    context_column = _MODEL_TRACE_COLUMN.get()
    if context_column in column_names:
        return context_column

    task_column = _runtime_correlation_task_column()
    if task_column in column_names:
        return task_column

    purpose_column = _column_name_from_purpose(purpose)
    if purpose_column in column_names:
        return purpose_column

    # A shared facade also sees native completions. Never attribute their calls to a lone private column.
    if task_column in native_names or purpose_column in native_names:
        return None
    if len(column_names) == 1:
        return next(iter(column_names))
    return None


def _runtime_correlation_task_column() -> str | None:
    try:
        observability = importlib.import_module("data_designer.engine.observability")
    except Exception:
        return None

    runtime_correlation_provider = getattr(observability, "runtime_correlation_provider", None)
    current = getattr(runtime_correlation_provider, "current", None)
    if not callable(current):
        return None
    correlation = current()
    task_column = getattr(correlation, "task_column", None)
    return task_column if isinstance(task_column, str) and task_column else None


def _column_name_from_purpose(purpose: str | None) -> str | None:
    if not purpose:
        return None
    match = re.search(r"column '([^']+)'", purpose)
    if match:
        return match.group(1)
    return None


def _model_provider_endpoint(facade: Any) -> str | None:
    provider = getattr(facade, "model_provider", None)
    endpoint = getattr(provider, "endpoint", None)
    return endpoint if isinstance(endpoint, str) and endpoint else None


def _private_trace_messages(*, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> list[dict[str, Any]]:
    messages = args[0] if args else kwargs.get("messages")
    if isinstance(messages, list):
        return [_trace_message(message) for message in messages]
    return []


def _private_completion_trace_fields(
    *,
    workflow_name: str | None,
    column_name: str,
    facade: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    response: Any,
    error: Exception | None,
    elapsed_sec: float,
    is_async: bool,
    trace_mode: str,
) -> dict[str, Any]:
    return {
        "workflow_name": workflow_name,
        "trace_source": "anonymizer_private_model_facade",
        "column_name": column_name,
        "trace_column_name": None,
        "model_alias": getattr(facade, "model_alias", None),
        "model_name": getattr(facade, "model_name", None),
        "model_provider_name": getattr(facade, "model_provider_name", None),
        "model_provider_endpoint": _model_provider_endpoint(facade),
        "modality": "chat",
        "is_async": is_async,
        "status": "error" if error is not None else "completed",
        "error_type": type(error).__name__ if error is not None else None,
        "elapsed_sec": elapsed_sec,
        "messages": _select_native_trace_messages(_private_trace_messages(args=args, kwargs=kwargs), mode=trace_mode),
        "response": _model_trace_response(response),
        "usage": _model_trace_usage(response),
    }


def _model_trace_response(response: Any) -> dict[str, Any] | None:
    message = getattr(response, "message", None)
    if message is None:
        return None
    return {
        "content": getattr(message, "content", None),
        "reasoning_content": getattr(message, "reasoning_content", None),
        "tool_calls": _trace_tool_calls(getattr(message, "tool_calls", [])),
    }


def _model_trace_usage(response: Any) -> Any:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    model_dump = getattr(usage, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json")
    if isinstance(usage, Mapping):
        return dict(usage)
    fields = ("input_tokens", "output_tokens", "total_tokens", "reasoning_tokens")
    payload = {field: getattr(usage, field) for field in fields if getattr(usage, field, None) is not None}
    return payload or None


@contextmanager
def _temporary_dd_task_trace(data_designer: DataDesigner, *, collector: Any | None) -> Generator[None]:
    if not TRACE_TASKS_BY_DEFAULT and (collector is None or not collector.dd_task_trace_enabled):
        yield
        return

    if not callable(getattr(data_designer, "_create_resource_provider", None)):
        yield
        return

    def traced(original: Any, *args: Any, **kwargs: Any) -> Any:
        # The run's own resources carry the trace flag; the designer's run config, shared by other runs, is untouched.
        resource_provider = original(*args, **kwargs)
        run_config = getattr(resource_provider, "run_config", None)
        if run_config is not None:
            resource_provider.run_config = _run_config_with_async_trace(run_config)
        return resource_provider

    with designer_hook(data_designer, "_create_resource_provider", traced):
        yield


def _run_config_with_async_trace(run_config: Any) -> Any:
    model_copy = getattr(run_config, "model_copy", None)
    if callable(model_copy):
        return model_copy(update={"async_trace": True})
    if isinstance(run_config, RunConfig):
        return run_config.model_copy(update={"async_trace": True})
    return run_config


def _task_traces_from_result(result: Any) -> list[_TaskTrace]:
    raw_traces = getattr(result, "task_traces", None)
    if raw_traces is None:
        return []
    if isinstance(raw_traces, list):
        return cast(list[_TaskTrace], raw_traces)
    try:
        return list(raw_traces)
    except TypeError:
        return []


def _custom_column_with_trace_context(column: CustomColumnConfig) -> ColumnConfigT:
    generator = column.generator_function

    if inspect.iscoroutinefunction(inspect.unwrap(generator)):

        @wraps(generator)
        async def traced_generator(*args: Any, **kwargs: Any) -> Any:
            token = _MODEL_TRACE_COLUMN.set(column.name)
            try:
                return await generator(*args, **kwargs)
            finally:
                _MODEL_TRACE_COLUMN.reset(token)

    else:

        @wraps(generator)
        def traced_generator(*args: Any, **kwargs: Any) -> Any:
            token = _MODEL_TRACE_COLUMN.set(column.name)
            try:
                return generator(*args, **kwargs)
            finally:
                _MODEL_TRACE_COLUMN.reset(token)

    setattr(traced_generator, "custom_column_metadata", getattr(generator, "custom_column_metadata", {}))
    return cast(ColumnConfigT, column.model_copy(update={"generator_function": traced_generator}))


def _column_has_private_facade_model_calls(column: ColumnConfigT) -> bool:
    return bool(_extract_workflow_model_aliases([column]))


def _column_type_name(column: ColumnConfigT) -> str:
    column_type = getattr(column, "column_type", None)
    return str(column_type) if column_type is not None else type(column).__name__


def _native_trace_messages(value: Any) -> list[dict[str, Any]]:
    if value is None or isinstance(value, (str, bytes, Mapping)):
        return []
    try:
        messages = list(value)
    except TypeError:
        return []
    return [_trace_message(message) for message in messages]


def _select_native_trace_messages(messages: list[dict[str, Any]], *, mode: str) -> list[dict[str, Any]]:
    if mode == "all_messages":
        return messages
    last_prompt = next((message for message in reversed(messages) if message.get("role") != "assistant"), None)
    return [last_prompt] if last_prompt is not None else []


def _native_trace_response(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    assistant_message = next((message for message in reversed(messages) if message.get("role") == "assistant"), None)
    if assistant_message is None:
        return None
    return {
        "content": assistant_message.get("content"),
        "reasoning_content": assistant_message.get("reasoning_content"),
        "tool_calls": _trace_tool_calls(assistant_message.get("tool_calls", [])),
    }


def _trace_message(message: Any) -> dict[str, Any]:
    to_dict = getattr(message, "to_dict", None)
    if callable(to_dict):
        return cast(dict[str, Any], to_dict())
    if isinstance(message, Mapping):
        return dict(message)
    return {"role": getattr(message, "role", None), "content": getattr(message, "content", None)}


def _trace_tool_calls(tool_calls: Any) -> list[Any]:
    if isinstance(tool_calls, list):
        return [getattr(tool_call, "__dict__", tool_call) for tool_call in tool_calls]
    return []


def _record_dd_task_traces(*, workflow_name: str, collector: Any | None, task_traces: list[_TaskTrace]) -> None:
    if collector is None or not collector.dd_task_trace_enabled:
        return
    trace_origin = _task_trace_origin(task_traces)
    for task_trace in task_traces:
        collector.record_dd_task_trace(**_dd_task_trace_fields(workflow_name, task_trace, trace_origin))


def _dd_task_trace_fields(
    workflow_name: str,
    task_trace: _TaskTrace,
    trace_origin: float | None,
) -> _DDTaskTraceFields:
    dispatched_at = _trace_attr(task_trace, "dispatched_at")
    slot_acquired_at = _trace_attr(task_trace, "slot_acquired_at")
    completed_at = _trace_attr(task_trace, "completed_at")
    return {
        "workflow_name": workflow_name,
        "trace_source": "data_designer_scheduler",
        "column": _trace_attr(task_trace, "column"),
        "row_group": _trace_attr(task_trace, "row_group"),
        "row_index": _trace_attr(task_trace, "row_index"),
        "task_type": _trace_attr(task_trace, "task_type"),
        "status": _trace_attr(task_trace, "status"),
        "error_present": bool(_trace_attr(task_trace, "error")),
        "dispatched_offset_sec": _trace_offset(trace_origin, dispatched_at),
        "slot_acquired_offset_sec": _trace_offset(trace_origin, slot_acquired_at),
        "completed_offset_sec": _trace_offset(trace_origin, completed_at),
        "queue_wait_sec": _trace_duration(dispatched_at, slot_acquired_at),
        "execution_sec": _trace_duration(slot_acquired_at, completed_at),
        "total_sec": _trace_duration(dispatched_at, completed_at),
    }


def _task_trace_origin(task_traces: list[_TaskTrace]) -> float | None:
    dispatch_times: list[float] = []
    for task_trace in task_traces:
        dispatched_at = _trace_attr(task_trace, "dispatched_at")
        if isinstance(dispatched_at, (int, float)) and dispatched_at > 0:
            dispatch_times.append(float(dispatched_at))
    return min(dispatch_times) if dispatch_times else None


def _trace_attr(task_trace: _TaskTrace, name: str) -> Any:
    if isinstance(task_trace, Mapping):
        return cast(Mapping[str, Any], task_trace).get(name)
    return getattr(task_trace, name, None)


def _trace_offset(origin: float | None, timestamp: Any) -> float | None:
    if origin is None or not isinstance(timestamp, (int, float)):
        return None
    if timestamp <= 0 or timestamp < origin:
        return None
    return float(timestamp - origin)


def _trace_duration(start: Any, end: Any) -> float | None:
    if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
        return None
    if start <= 0 or end <= 0 or end < start:
        return None
    return float(end - start)
