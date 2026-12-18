#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run Anonymizer benchmark suites and export measurement tables.

Usage:
    uv run python tools/measurement/run_benchmarks.py suite.yaml --output benchmark-runs/suite
    uv run python tools/measurement/run_benchmarks.py suite.yaml --dry-run --json
"""

import logging
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from enum import StrEnum
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated, Any

import cyclopts
import pandas as pd
import pyarrow.parquet as pq
import yaml
from analyze_detection_artifacts import (
    analyze_artifacts,
    iter_detection_parquet_files,
)
from data_designer.config.models import ModelProvider
from data_designer.config.utils.io_helpers import load_config_file
from export_measurements import export_tables, read_measurements
from measurement_tools.cli import LogFormat, configure_logging, log_bad_input, summarize_validation_error
from measurement_tools.execution import benchmark_execution_metadata, stable_metadata_hash
from measurement_tools.tables import ExportFormat
from measurement_tools.wandb_setup import (
    WANDB_SANITIZER_VERSION,
    BenchmarkWandbFinalization,
    ResolvedWandbConfig,
    WandbMode,
    WandbRunMetadata,
    publish_benchmark_wandb_best_effort,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from anonymizer.config.anonymizer_config import (
    AnonymizerConfig,
    AnonymizerInput,
    Detect,
    Rewrite,
    infer_input_source_suffix,
    is_remote_input_source,
)
from anonymizer.config.replace_strategies import Annotate, Hash, Redact, Substitute
from anonymizer.config.rewrite import DEFAULT_PRESERVE_TEXT, DEFAULT_PROTECT_TEXT, PrivacyGoal, RiskTolerance
from anonymizer.engine.constants import DEFAULT_ENTITY_LABELS
from anonymizer.engine.io.constants import SUPPORTED_IO_FORMATS
from anonymizer.engine.ndd.model_loader import parse_model_configs, validate_model_alias_references
from anonymizer.interface.anonymizer import Anonymizer
from anonymizer.measurement import (
    MEASUREMENT_SCHEMA_VERSION,
    MeasurementConfig,
    configured_measurement_session,
    record_evaluation_metrics,
)

app = cyclopts.App(help=__doc__)
logger = logging.getLogger("measurement.benchmark")


class CaseStatus(StrEnum):
    planned = "planned"
    completed = "completed"
    error = "error"


class DDTraceMode(StrEnum):
    none = "none"
    last_message = "last_message"
    all_messages = "all_messages"


class ReplaceKind(StrEnum):
    redact = "redact"
    hash = "hash"
    annotate = "annotate"
    substitute = "substitute"


class WorkloadSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    source: str
    text_column: str = "text"
    id_column: str | None = None
    data_summary: str | None = None
    row_limit: int | None = Field(default=None, ge=1)
    row_offset: int = Field(default=0, ge=0)


class ReplaceSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: ReplaceKind
    format_template: str | None = None
    normalize_label: bool | None = None
    algorithm: str | None = None
    digest_length: int | None = None
    instructions: str | None = None


class RewriteSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protect: str | None = None
    preserve: str | None = None
    instructions: str | None = None
    risk_tolerance: RiskTolerance = RiskTolerance.low
    max_repair_iterations: int = 3
    strict_entity_protection: bool = False


class ConfigSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    detect: dict[str, Any] = Field(default_factory=dict)
    replace: str | ReplaceSpec | None = None
    rewrite: RewriteSpec | None = None
    evaluate: bool = False
    emit_telemetry: bool = False

    @model_validator(mode="after")
    def validate_mode(self) -> "ConfigSpec":
        if self.replace is None and self.rewrite is None:
            raise ValueError("config must define replace or rewrite")
        if self.replace is not None and self.rewrite is not None:
            raise ValueError("config cannot define both replace and rewrite")
        if self.evaluate and self.rewrite is not None:
            raise ValueError("evaluate is only supported for replace configs")
        return self


class MatrixEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workload: str
    config: str
    repetitions: int = Field(default=1, ge=1)


RESERVED_RUN_TAG_KEYS = frozenset({"suite_id", "workload_id", "config_id", "repetition", "case_id"})
BENCHMARK_SUITE_SCHEMA_VERSION = 1
WANDB_METADATA_SCHEMA_VERSION = 2


def _duplicates(values: list[str]) -> list[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    return sorted(duplicates)


class BenchmarkSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suite_id: str
    model_configs: str | None = None
    model_providers: str | None = None
    artifact_path: str | None = None
    run_tags: dict[str, Any] = Field(default_factory=dict)
    case_retries: int = Field(default=0, ge=0)
    case_retry_backoff_sec: float = Field(default=0.0, ge=0.0)
    workloads: list[WorkloadSpec] = Field(min_length=1)
    configs: list[ConfigSpec] = Field(min_length=1)
    matrix: list[MatrixEntry] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_ids(self) -> "BenchmarkSpec":
        workload_ids = [workload.id for workload in self.workloads]
        config_ids = [config.id for config in self.configs]
        if duplicate_workloads := _duplicates(workload_ids):
            raise ValueError(f"duplicate workload id(s): {', '.join(duplicate_workloads)}")
        if duplicate_configs := _duplicates(config_ids):
            raise ValueError(f"duplicate config id(s): {', '.join(duplicate_configs)}")
        self._validate_matrix_references(set(workload_ids), set(config_ids))
        self._validate_run_tags()
        return self

    def _validate_matrix_references(self, workload_ids: set[str], config_ids: set[str]) -> None:
        if self.matrix is None:
            return
        missing_workloads = sorted({entry.workload for entry in self.matrix} - workload_ids)
        missing_configs = sorted({entry.config for entry in self.matrix} - config_ids)
        if missing_workloads:
            raise ValueError(f"matrix references unknown workload id(s): {', '.join(missing_workloads)}")
        if missing_configs:
            raise ValueError(f"matrix references unknown config id(s): {', '.join(missing_configs)}")
        duplicate_entries = _duplicate_matrix_entries(self.matrix)
        if duplicate_entries:
            formatted = ", ".join(f"{workload}/{config}" for workload, config in duplicate_entries)
            raise ValueError(f"duplicate matrix workload/config entry(s): {formatted}; use repetitions for repeats")

    def _validate_run_tags(self) -> None:
        reserved_tags = sorted(set(self.run_tags) & RESERVED_RUN_TAG_KEYS)
        if reserved_tags:
            formatted = ", ".join(reserved_tags)
            raise ValueError(f"run_tags cannot define reserved benchmark tag(s): {formatted}")


class BenchmarkCase(BaseModel):
    suite_id: str
    workload_id: str
    config_id: str
    repetition: int
    case_id: str
    status: CaseStatus = CaseStatus.planned
    elapsed_sec: float | None = None
    measurement_path: str | None = None
    detection_artifact_path: str | None = None
    trace_path: str | None = None
    task_trace_path: str | None = None
    error: str | None = None
    attempt_count: int = 0
    attempt_errors: list[str] = Field(default_factory=list)


class BenchmarkResult(BaseModel):
    suite_id: str
    output_dir: str
    measurement_path: str
    summary_path: str
    table_dir: str | None
    detection_artifact_analysis_path: str | None = None
    cases: list[BenchmarkCase]
    execution: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class _CaseRunPaths:
    raw_path: Path
    artifact_output_path: Path
    trace_path: Path | None
    task_trace_path: Path | None
    artifact_snapshot: dict[str, int] | None
    export_detection_artifacts: bool


def load_spec(path: Path) -> BenchmarkSpec:
    if not path.exists() or path.is_dir():
        raise ValueError(f"spec path is not a file: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("benchmark spec must be a YAML mapping")
    return BenchmarkSpec.model_validate(raw)


def build_cases(spec: BenchmarkSpec) -> list[BenchmarkCase]:
    matrix = spec.matrix or _cross_product_matrix(spec)
    return [
        BenchmarkCase(
            suite_id=spec.suite_id,
            workload_id=entry.workload,
            config_id=entry.config,
            repetition=repetition,
            case_id=f"{entry.workload}__{entry.config}__r{repetition:03d}",
        )
        for entry in matrix
        for repetition in range(entry.repetitions)
    ]


def _cross_product_matrix(spec: BenchmarkSpec) -> list[MatrixEntry]:
    return [
        MatrixEntry(workload=workload.id, config=config.id, repetitions=1)
        for workload in spec.workloads
        for config in spec.configs
    ]


def _duplicate_matrix_entries(matrix: list[MatrixEntry]) -> list[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    duplicates: set[tuple[str, str]] = set()
    for entry in matrix:
        key = (entry.workload, entry.config)
        if key in seen:
            duplicates.add(key)
        seen.add(key)
    return sorted(duplicates)


def prepare_output_dir(output_dir: Path, *, overwrite: bool, dry_run: bool) -> None:
    if dry_run:
        return
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"output path exists and is not a directory: {output_dir}")
    if output_dir.exists():
        if overwrite:
            shutil.rmtree(output_dir)
        elif any(output_dir.iterdir()):
            raise ValueError(f"output directory is not empty: {output_dir}; pass --overwrite to replace it")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "raw").mkdir(exist_ok=True)


def preflight_suite(spec: BenchmarkSpec, *, spec_path: Path) -> None:
    """Validate cheap suite inputs before any benchmark case consumes model time."""
    base_dir = spec_path.parent
    errors: list[str] = []
    parsed_models = _preflight_model_configs(spec, base_dir=base_dir, errors=errors)

    _preflight_model_providers_with_errors(spec, base_dir=base_dir, errors=errors)
    errors.extend(_preflight_workload_errors(spec, base_dir=base_dir))
    errors.extend(_preflight_config_errors(spec, parsed_models=parsed_models))
    if errors:
        raise ValueError("Benchmark preflight failed:\n- " + "\n- ".join(errors))


def _preflight_model_configs(spec: BenchmarkSpec, *, base_dir: Path, errors: list[str]) -> Any | None:
    try:
        return parse_model_configs(_resolve_config_source(spec.model_configs, base_dir))
    except Exception as exc:
        errors.append(f"model_configs invalid: {exc}")
        return None


def _preflight_model_providers_with_errors(
    spec: BenchmarkSpec,
    *,
    base_dir: Path,
    errors: list[str],
) -> None:
    try:
        _preflight_model_providers(spec, base_dir=base_dir)
    except Exception as exc:
        errors.append(f"model_providers invalid: {exc}")


def _preflight_workload_errors(spec: BenchmarkSpec, *, base_dir: Path) -> list[str]:
    errors: list[str] = []
    for workload in spec.workloads:
        try:
            _preflight_workload(workload, base_dir=base_dir)
        except Exception as exc:
            errors.append(str(exc))
    return errors


def _preflight_config_errors(spec: BenchmarkSpec, *, parsed_models: Any | None) -> list[str]:
    errors: list[str] = []
    active_config_ids = _active_config_ids(spec)
    for config in spec.configs:
        if config.id not in active_config_ids:
            continue
        try:
            anonymizer_config = build_anonymizer_config(config)
        except Exception as exc:
            errors.append(f"config '{config.id}' invalid: {exc}")
            continue
        if parsed_models is None:
            continue
        try:
            validate_model_alias_references(
                parsed_models.model_configs,
                parsed_models.selected_models,
                check_substitute=isinstance(anonymizer_config.replace, Substitute)
                or anonymizer_config.rewrite is not None,
                check_rewrite=anonymizer_config.rewrite is not None,
                check_evaluate=config.evaluate,
            )
        except ValueError as exc:
            errors.append(f"config '{config.id}' model aliases invalid: {exc}")
    return errors


def _active_config_ids(spec: BenchmarkSpec) -> set[str]:
    if spec.matrix is None:
        return {config.id for config in spec.configs}
    return {entry.config for entry in spec.matrix}


def _preflight_model_providers(spec: BenchmarkSpec, *, base_dir: Path) -> None:
    raw = _resolve_config_source(spec.model_providers, base_dir)
    if raw is None:
        return
    if "\n" in raw:
        config_dict = yaml.safe_load(raw)
    else:
        candidate = Path(raw.strip()).expanduser()
        if candidate.suffix in (".yaml", ".yml"):
            if not candidate.is_file():
                raise FileNotFoundError(f"Providers config file not found: {candidate}")
            config_dict = load_config_file(candidate)
        else:
            config_dict = yaml.safe_load(raw)
    raw_providers = config_dict.get("providers") if isinstance(config_dict, dict) else None
    if not isinstance(raw_providers, list):
        raise ValueError("model_providers YAML must contain a top-level 'providers' list.")
    for provider in raw_providers:
        ModelProvider.model_validate(provider)


def _preflight_workload(workload: WorkloadSpec, *, base_dir: Path) -> None:
    resolved_source = _resolve_input_source(workload.source, base_dir)
    if _workload_has_row_slice(workload) and not _is_local_input_source(str(resolved_source)):
        raise ValueError(f"workload '{workload.id}' row slicing requires a local workload source")
    input_data = AnonymizerInput(
        source=str(resolved_source),
        text_column=workload.text_column,
        id_column=workload.id_column,
        data_summary=workload.data_summary,
    )
    columns = _input_columns(input_data.source)
    if columns is None:
        return
    if workload.text_column not in columns:
        raise ValueError(
            f"workload '{workload.id}' text_column '{workload.text_column}' not found in {input_data.source}; "
            f"available columns: {sorted(columns)}"
        )
    if workload.id_column is not None and workload.id_column not in columns:
        raise ValueError(
            f"workload '{workload.id}' id_column '{workload.id_column}' not found in {input_data.source}; "
            f"available columns: {sorted(columns)}"
        )


def _input_columns(source: str) -> set[str] | None:
    suffix = infer_input_source_suffix(source)
    if suffix not in SUPPORTED_IO_FORMATS:
        supported_formats = " or ".join(SUPPORTED_IO_FORMATS)
        raise ValueError(f"Unsupported input format: {suffix}. Use {supported_formats}.")
    if is_remote_input_source(source):
        return None
    if suffix == ".csv":
        return set(pd.read_csv(source, nrows=0).columns)
    return set(pq.ParquetFile(source).schema_arrow.names)


def run_suite(
    spec: BenchmarkSpec,
    *,
    spec_path: Path,
    output_dir: Path,
    export: bool,
    fail_fast: bool,
    dd_trace: DDTraceMode,
    trace_dir: Path | None,
    dd_task_trace: bool = False,
    task_trace_dir: Path | None = None,
) -> BenchmarkResult:
    contexts = _build_contexts(
        spec,
        spec_path=spec_path,
        output_dir=output_dir,
        dd_trace=dd_trace,
        trace_dir=trace_dir,
        dd_task_trace=dd_task_trace,
        task_trace_dir=task_trace_dir,
    )
    anonymizer = Anonymizer(**contexts["anonymizer_kwargs"])
    cases = _run_cases(spec, contexts=contexts, anonymizer=anonymizer, fail_fast=fail_fast, export=export)
    measurement_path = combine_measurements(cases, output_dir / "measurements.jsonl")
    should_export = _should_export_measurements(export=export, measurement_path=measurement_path)
    table_dir = _export_suite_tables(measurement_path, output_dir=output_dir, should_export=should_export)
    artifact_analysis_path = _combine_suite_detection_artifacts(
        cases, output_dir=output_dir, should_export=should_export
    )
    result = _benchmark_result(
        spec,
        output_dir=output_dir,
        measurement_path=measurement_path,
        table_dir=table_dir,
        artifact_analysis_path=artifact_analysis_path,
        cases=cases,
        execution=_execution_metadata(
            output_dir=output_dir,
            export=export,
            fail_fast=fail_fast,
            dd_trace=dd_trace,
            dd_task_trace=dd_task_trace,
        ),
    )
    write_summary(result)
    return result


def _run_cases(
    spec: BenchmarkSpec,
    *,
    contexts: dict[str, Any],
    anonymizer: Anonymizer,
    fail_fast: bool,
    export: bool,
) -> list[BenchmarkCase]:
    return [
        _run_case(
            case,
            spec,
            contexts=contexts,
            anonymizer=anonymizer,
            fail_fast=fail_fast,
            export_detection_artifacts=export,
        )
        for case in build_cases(spec)
    ]


def _should_export_measurements(*, export: bool, measurement_path: Path) -> bool:
    return export and measurement_path.stat().st_size > 0


def _export_suite_tables(measurement_path: Path, *, output_dir: Path, should_export: bool) -> Path | None:
    if not should_export:
        return None
    return export_measurement_tables(measurement_path, output_dir / "tables")


def _combine_suite_detection_artifacts(
    cases: list[BenchmarkCase],
    *,
    output_dir: Path,
    should_export: bool,
) -> Path | None:
    if not should_export:
        return None
    return combine_detection_artifact_analysis(cases, output_dir / "detection-artifacts.jsonl")


def _benchmark_result(
    spec: BenchmarkSpec,
    *,
    output_dir: Path,
    measurement_path: Path,
    table_dir: Path | None,
    artifact_analysis_path: Path | None,
    cases: list[BenchmarkCase],
    execution: dict[str, Any] | None = None,
) -> BenchmarkResult:
    return BenchmarkResult(
        suite_id=spec.suite_id,
        output_dir=str(output_dir),
        measurement_path=str(measurement_path),
        summary_path=str(output_dir / "summary.json"),
        table_dir=str(table_dir) if table_dir is not None else None,
        detection_artifact_analysis_path=str(artifact_analysis_path) if artifact_analysis_path is not None else None,
        cases=cases,
        execution=execution or {},
    )


def _build_contexts(
    spec: BenchmarkSpec,
    *,
    spec_path: Path,
    output_dir: Path,
    dd_trace: DDTraceMode,
    trace_dir: Path | None,
    dd_task_trace: bool = False,
    task_trace_dir: Path | None = None,
) -> dict[str, Any]:
    base_dir = spec_path.parent
    artifact_path = _resolve_optional_path(spec.artifact_path, base_dir) or output_dir / "artifacts"
    return {
        "base_dir": base_dir,
        "workloads": {workload.id: workload for workload in spec.workloads},
        "configs": {config.id: config for config in spec.configs},
        "raw_dir": output_dir / "raw",
        "dd_trace": dd_trace,
        "trace_dir": trace_dir or output_dir / "traces",
        "dd_task_trace": dd_task_trace,
        "task_trace_dir": task_trace_dir or output_dir / "task-traces",
        "artifact_path": artifact_path,
        "anonymizer_kwargs": {
            "model_configs": _resolve_config_source(spec.model_configs, base_dir),
            "model_providers": _resolve_config_source(spec.model_providers, base_dir),
            "artifact_path": artifact_path,
        },
    }


def _run_case(
    case: BenchmarkCase,
    spec: BenchmarkSpec,
    *,
    contexts: dict[str, Any],
    anonymizer: Anonymizer,
    fail_fast: bool,
    export_detection_artifacts: bool,
) -> BenchmarkCase:
    started = time.perf_counter()
    attempt_errors: list[str] = []
    max_attempts = 1 if fail_fast else spec.case_retries + 1
    for attempt_number in range(1, max_attempts + 1):
        paths = _case_run_paths(case, contexts=contexts, export_detection_artifacts=export_detection_artifacts)
        try:
            return _run_case_success(
                case,
                spec,
                contexts=contexts,
                anonymizer=anonymizer,
                paths=paths,
                started=started,
                attempt_count=attempt_number,
                attempt_errors=attempt_errors,
            )
        except Exception as exc:
            if fail_fast:
                raise
            attempt_errors.append(str(exc))
            if attempt_number >= max_attempts:
                return _run_case_error(
                    case,
                    contexts=contexts,
                    paths=paths,
                    started=started,
                    error=exc,
                    attempt_count=attempt_number,
                    attempt_errors=attempt_errors,
                )
            _sleep_before_case_retry(spec, case=case, attempt_number=attempt_number, error=exc)

    raise RuntimeError("unreachable benchmark retry state")


def _sleep_before_case_retry(
    spec: BenchmarkSpec,
    *,
    case: BenchmarkCase,
    attempt_number: int,
    error: Exception,
) -> None:
    logger.warning(
        "case %s attempt %d failed; retrying after %.2fs: %s",
        case.case_id,
        attempt_number,
        spec.case_retry_backoff_sec,
        error,
    )
    if spec.case_retry_backoff_sec > 0:
        time.sleep(spec.case_retry_backoff_sec)


def _case_run_paths(
    case: BenchmarkCase,
    *,
    contexts: dict[str, Any],
    export_detection_artifacts: bool,
) -> _CaseRunPaths:
    return _CaseRunPaths(
        raw_path=contexts["raw_dir"] / f"{case.case_id}.jsonl",
        artifact_output_path=contexts["raw_dir"] / f"{case.case_id}.detection-artifacts.jsonl",
        trace_path=_case_trace_path(case, contexts=contexts),
        task_trace_path=_case_task_trace_path(case, contexts=contexts),
        artifact_snapshot=snapshot_detection_artifacts(contexts["artifact_path"])
        if export_detection_artifacts
        else None,
        export_detection_artifacts=export_detection_artifacts,
    )


def _run_case_success(
    case: BenchmarkCase,
    spec: BenchmarkSpec,
    *,
    contexts: dict[str, Any],
    anonymizer: Anonymizer,
    paths: _CaseRunPaths,
    started: float,
    attempt_count: int,
    attempt_errors: list[str],
) -> BenchmarkCase:
    workload = _get_item(contexts["workloads"], case.workload_id, "workload")
    config = _get_item(contexts["configs"], case.config_id, "config")
    _execute_case(
        anonymizer,
        workload,
        config,
        raw_path=paths.raw_path,
        trace_path=paths.trace_path,
        task_trace_path=paths.task_trace_path,
        case=case,
        spec=spec,
        base_dir=contexts["base_dir"],
        dd_trace=contexts["dd_trace"],
    )
    detection_artifact_path = _case_detection_artifact_path(
        contexts,
        paths,
        case=case,
    )
    return _case_with_result(
        case,
        status=CaseStatus.completed,
        started=started,
        raw_path=paths.raw_path,
        detection_artifact_path=detection_artifact_path,
        trace_path=paths.trace_path,
        task_trace_path=paths.task_trace_path,
        attempt_count=attempt_count,
        attempt_errors=attempt_errors,
    )


def _run_case_error(
    case: BenchmarkCase,
    *,
    contexts: dict[str, Any],
    paths: _CaseRunPaths,
    started: float,
    error: Exception,
    attempt_count: int,
    attempt_errors: list[str],
) -> BenchmarkCase:
    detection_artifact_path = _export_case_detection_artifacts_if_requested(
        contexts,
        paths.artifact_output_path,
        case=case,
        artifact_snapshot=paths.artifact_snapshot,
    )
    return _case_with_result(
        case,
        status=CaseStatus.error,
        started=started,
        raw_path=paths.raw_path,
        detection_artifact_path=detection_artifact_path,
        trace_path=paths.trace_path,
        task_trace_path=paths.task_trace_path,
        error=str(error),
        attempt_count=attempt_count,
        attempt_errors=attempt_errors,
    )


def _case_detection_artifact_path(
    contexts: dict[str, Any],
    paths: _CaseRunPaths,
    *,
    case: BenchmarkCase,
) -> Path | None:
    detection_artifact_path = _export_case_detection_artifacts_if_requested(
        contexts,
        paths.artifact_output_path,
        case=case,
        artifact_snapshot=paths.artifact_snapshot,
    )
    if detection_artifact_path is not None or paths.artifact_snapshot is None:
        return detection_artifact_path
    return None


def _case_with_result(
    case: BenchmarkCase,
    *,
    status: CaseStatus,
    started: float,
    raw_path: Path,
    detection_artifact_path: Path | None,
    trace_path: Path | None,
    task_trace_path: Path | None,
    attempt_count: int,
    attempt_errors: list[str],
    error: str | None = None,
) -> BenchmarkCase:
    return case.model_copy(
        update={
            "status": status,
            "elapsed_sec": time.perf_counter() - started,
            "measurement_path": str(raw_path),
            "detection_artifact_path": (str(detection_artifact_path) if detection_artifact_path is not None else None),
            "trace_path": str(trace_path) if trace_path is not None else None,
            "task_trace_path": str(task_trace_path) if task_trace_path is not None else None,
            "error": error,
            "attempt_count": attempt_count,
            "attempt_errors": list(attempt_errors),
        }
    )


def _export_case_detection_artifacts_if_requested(
    contexts: dict[str, Any],
    output_path: Path,
    *,
    case: BenchmarkCase,
    artifact_snapshot: dict[str, int] | None,
) -> Path | None:
    if artifact_snapshot is None:
        return None
    return export_case_detection_artifact_analysis(
        contexts["artifact_path"],
        output_path,
        case=case,
        artifact_snapshot=artifact_snapshot,
    )


def _case_trace_path(case: BenchmarkCase, *, contexts: dict[str, Any]) -> Path | None:
    if contexts["dd_trace"] == DDTraceMode.none:
        return None
    return contexts["trace_dir"] / f"{case.case_id}.jsonl"


def _case_task_trace_path(case: BenchmarkCase, *, contexts: dict[str, Any]) -> Path | None:
    if not contexts["dd_task_trace"]:
        return None
    return contexts["task_trace_dir"] / f"{case.case_id}.jsonl"


def _execute_case(
    anonymizer: Anonymizer,
    workload: WorkloadSpec,
    config: ConfigSpec,
    *,
    raw_path: Path,
    trace_path: Path | None,
    task_trace_path: Path | None,
    case: BenchmarkCase,
    spec: BenchmarkSpec,
    base_dir: Path,
    dd_trace: DDTraceMode,
) -> None:
    anonymizer_config = build_anonymizer_config(config)
    input_data = build_input(
        workload,
        base_dir,
        slice_dir=raw_path.parent / "inputs",
        case_id=case.case_id,
    )
    measurement = MeasurementConfig(
        output_path=raw_path,
        run_id=case.case_id,
        run_tags=_run_tags(case, spec),
        streaming=True,
        keep_records=False,
        dd_trace=dd_trace.value,
        dd_trace_path=trace_path,
        dd_task_trace_path=task_trace_path,
        fail_on_write_error=True,
    )
    with configured_measurement_session(measurement):
        result = anonymizer.run(
            config=anonymizer_config,
            data=input_data,
        )
        if config.evaluate:
            evaluated = anonymizer.evaluate(result)
            record_evaluation_metrics(
                evaluated.trace_dataframe,
                mode="replace",
                strategy=type(anonymizer_config.replace).__name__,
                text_column=evaluated.resolved_text_column,
            )


def build_input(
    workload: WorkloadSpec,
    base_dir: Path,
    *,
    slice_dir: Path | None = None,
    case_id: str | None = None,
) -> AnonymizerInput:
    resolved_source = _resolve_input_source(workload.source, base_dir)
    source = (
        _materialize_sliced_source(workload, resolved_source, slice_dir=slice_dir, case_id=case_id)
        if _workload_has_row_slice(workload)
        else resolved_source
    )
    return AnonymizerInput(
        source=str(source),
        text_column=workload.text_column,
        id_column=workload.id_column,
        data_summary=workload.data_summary,
    )


def _workload_has_row_slice(workload: WorkloadSpec) -> bool:
    return workload.row_limit is not None or workload.row_offset > 0


def _is_local_input_source(source: str) -> bool:
    return "://" not in source


def _materialize_sliced_source(
    workload: WorkloadSpec,
    source: str | Path,
    *,
    slice_dir: Path | None,
    case_id: str | None,
) -> Path:
    if not _is_local_input_source(str(source)):
        raise ValueError(f"workload '{workload.id}' row slicing requires a local workload source")
    if slice_dir is None or case_id is None:
        raise ValueError("row slicing requires slice_dir and case_id")
    source_path = Path(source)
    suffix = infer_input_source_suffix(str(source_path))
    dataframe = _read_local_input_dataframe(source_path, suffix=suffix)
    sliced = dataframe.iloc[_slice_bounds(workload)]
    slice_dir.mkdir(parents=True, exist_ok=True)
    destination = slice_dir / f"{_safe_case_filename(case_id)}{suffix}"
    _write_local_input_dataframe(sliced, destination, suffix=suffix)
    return destination


def _slice_bounds(workload: WorkloadSpec) -> slice:
    start = workload.row_offset
    stop = start + workload.row_limit if workload.row_limit is not None else None
    return slice(start, stop)


def _read_local_input_dataframe(source: Path, *, suffix: str) -> pd.DataFrame:
    if suffix == ".csv":
        return pd.read_csv(source)
    if suffix == ".parquet":
        return pd.read_parquet(source)
    supported_formats = " or ".join(SUPPORTED_IO_FORMATS)
    raise ValueError(f"Unsupported input format: {suffix}. Use {supported_formats}.")


def _write_local_input_dataframe(dataframe: pd.DataFrame, destination: Path, *, suffix: str) -> None:
    if suffix == ".csv":
        dataframe.to_csv(destination, index=False)
        return
    if suffix == ".parquet":
        dataframe.to_parquet(destination, index=False)
        return
    supported_formats = " or ".join(SUPPORTED_IO_FORMATS)
    raise ValueError(f"Unsupported input format: {suffix}. Use {supported_formats}.")


def _safe_case_filename(case_id: str) -> str:
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in case_id)


def build_anonymizer_config(config: ConfigSpec) -> AnonymizerConfig:
    detect = Detect.model_validate(config.detect)
    if config.replace is not None:
        return AnonymizerConfig(
            detect=detect, replace=build_replace(config.replace), emit_telemetry=config.emit_telemetry
        )
    return AnonymizerConfig(detect=detect, rewrite=build_rewrite(config.rewrite), emit_telemetry=config.emit_telemetry)


def build_replace(raw: str | ReplaceSpec) -> Redact | Hash | Annotate | Substitute:
    spec = ReplaceSpec(strategy=ReplaceKind(raw)) if isinstance(raw, str) else raw
    if spec.strategy == ReplaceKind.redact:
        return Redact(**_present({"format_template": spec.format_template, "normalize_label": spec.normalize_label}))
    if spec.strategy == ReplaceKind.hash:
        return Hash(
            **_present(
                {
                    "format_template": spec.format_template,
                    "algorithm": spec.algorithm,
                    "digest_length": spec.digest_length,
                }
            ),
            key=os.environ.get("ANONYMIZER_HASH_KEY"),
        )
    if spec.strategy == ReplaceKind.annotate:
        return Annotate(**_present({"format_template": spec.format_template}))
    return Substitute(**_present({"instructions": spec.instructions}))


def build_rewrite(spec: RewriteSpec | None) -> Rewrite:
    if spec is None:
        raise ValueError("rewrite config is missing")
    privacy_goal = _privacy_goal(spec)
    return Rewrite(
        privacy_goal=privacy_goal,
        instructions=spec.instructions,
        risk_tolerance=spec.risk_tolerance,
        max_repair_iterations=spec.max_repair_iterations,
        strict_entity_protection=spec.strict_entity_protection,
    )


def _privacy_goal(spec: RewriteSpec) -> PrivacyGoal | None:
    if spec.protect is None and spec.preserve is None:
        return None
    return PrivacyGoal(
        protect=spec.protect or DEFAULT_PROTECT_TEXT,
        preserve=spec.preserve or DEFAULT_PRESERVE_TEXT,
    )


def combine_measurements(cases: list[BenchmarkCase], destination: Path) -> Path:
    with destination.open("w", encoding="utf-8") as output:
        for case in cases:
            if case.measurement_path is None:
                continue
            source = Path(case.measurement_path)
            if source.exists():
                output.write(source.read_text(encoding="utf-8"))
    return destination


def combine_detection_artifact_analysis(cases: list[BenchmarkCase], destination: Path) -> Path | None:
    chunks: list[str] = []
    for case in cases:
        if case.detection_artifact_path is None:
            continue
        source = Path(case.detection_artifact_path)
        if source.exists():
            chunks.append(_jsonl_chunk(source.read_text(encoding="utf-8")))
    if not chunks:
        return None
    destination.write_text("".join(chunks), encoding="utf-8")
    return destination


def _jsonl_chunk(text: str) -> str:
    if not text or text.endswith("\n"):
        return text
    return text + "\n"


def export_measurement_tables(measurement_path: Path, table_dir: Path) -> Path:
    dataframe = read_measurements(measurement_path)
    export_tables(
        dataframe, input_path=measurement_path, output_dir=table_dir, export_format=ExportFormat.parquet, overwrite=True
    )
    return table_dir


def snapshot_detection_artifacts(artifact_path: Path) -> dict[str, int]:
    if not artifact_path.exists():
        return {}
    return {
        str(parquet_file.relative_to(artifact_path)): parquet_file.stat().st_mtime_ns
        for parquet_file in iter_detection_parquet_files(artifact_path)
    }


def changed_detection_artifact_files(artifact_path: Path, snapshot: dict[str, int]) -> list[Path]:
    if not artifact_path.exists():
        return []
    changed: list[Path] = []
    for parquet_file in iter_detection_parquet_files(artifact_path):
        key = str(parquet_file.relative_to(artifact_path))
        if snapshot.get(key) != parquet_file.stat().st_mtime_ns:
            changed.append(parquet_file)
    return changed


def export_detection_artifact_analysis(
    artifact_path: Path,
    output_path: Path,
    *,
    artifact_snapshot: dict[str, int] | None = None,
) -> Path | None:
    if not artifact_path.exists():
        return None
    parquet_files = (
        changed_detection_artifact_files(artifact_path, artifact_snapshot) if artifact_snapshot is not None else None
    )
    analysis = analyze_artifacts(artifact_path, parquet_files=parquet_files)
    if not analysis.rows:
        return None
    write_detection_artifact_payloads([row.model_dump() for row in analysis.rows], output_path)
    return output_path


def export_case_detection_artifact_analysis(
    artifact_path: Path,
    output_path: Path,
    *,
    case: BenchmarkCase,
    artifact_snapshot: dict[str, int],
) -> Path | None:
    if not artifact_path.exists():
        return None
    parquet_files = changed_detection_artifact_files(artifact_path, artifact_snapshot)
    analysis = analyze_artifacts(artifact_path, parquet_files=parquet_files)
    if not analysis.rows:
        return None
    write_detection_artifact_payloads(
        [_with_case_metadata(row.model_dump(), case=case) for row in analysis.rows],
        output_path,
    )
    return output_path


def _with_case_metadata(row: dict[str, Any], *, case: BenchmarkCase) -> dict[str, Any]:
    return {
        "suite_id": case.suite_id,
        "workload_id": case.workload_id,
        "config_id": case.config_id,
        "repetition": case.repetition,
        "case_id": case.case_id,
        "run_id": case.case_id,
        **row,
    }


def write_detection_artifact_payloads(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.json_normalize(rows, sep=".").to_json(output_path, orient="records", lines=True)


def write_summary(result: BenchmarkResult) -> None:
    Path(result.summary_path).write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")


def render_result(result: BenchmarkResult, *, json_output: bool) -> str:
    if json_output:
        return result.model_dump_json(indent=2)
    completed = sum(case.status == CaseStatus.completed for case in result.cases)
    errored = sum(case.status == CaseStatus.error for case in result.cases)
    planned = sum(case.status == CaseStatus.planned for case in result.cases)
    if planned and completed == 0 and errored == 0:
        return f"Planned {planned} case(s); output={result.output_dir}"
    return f"Ran {completed}/{len(result.cases)} case(s); errors={errored}; output={result.output_dir}"


def _run_tags(case: BenchmarkCase, spec: BenchmarkSpec) -> dict[str, Any]:
    return {
        **spec.run_tags,
        "suite_id": spec.suite_id,
        "workload_id": case.workload_id,
        "config_id": case.config_id,
        "repetition": case.repetition,
        "case_id": case.case_id,
    }


def _present(values: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}


def _get_item(items: dict[str, Any], item_id: str, item_type: str) -> Any:
    if item_id not in items:
        raise ValueError(f"unknown {item_type}: {item_id}")
    return items[item_id]


def _resolve_input_source(source: str, base_dir: Path) -> str | Path:
    if "://" in source:
        return source
    return _resolve_path(source, base_dir)


def _resolve_optional_path(raw: str | None, base_dir: Path) -> Path | None:
    if raw is None:
        return None
    return _resolve_path(raw, base_dir)


def _resolve_config_source(raw: str | None, base_dir: Path) -> str | None:
    if raw is None or "\n" in raw:
        return raw
    candidate = Path(raw).expanduser()
    if candidate.suffix in {".yaml", ".yml"}:
        return str(_resolve_path(raw, base_dir))
    return raw


def _resolve_path(raw: str, base_dir: Path) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else base_dir / path


def dry_run_result(
    spec: BenchmarkSpec,
    *,
    output_dir: Path,
    export: bool,
    fail_fast: bool,
    dd_trace: DDTraceMode,
    trace_dir: Path | None,
    dd_task_trace: bool = False,
    task_trace_dir: Path | None = None,
) -> BenchmarkResult:
    cases = build_cases(spec)
    if dd_trace != DDTraceMode.none:
        resolved_trace_dir = trace_dir or output_dir / "traces"
        cases = [
            case.model_copy(update={"trace_path": str(resolved_trace_dir / f"{case.case_id}.jsonl")}) for case in cases
        ]
    if dd_task_trace:
        resolved_task_trace_dir = task_trace_dir or output_dir / "task-traces"
        cases = [
            case.model_copy(update={"task_trace_path": str(resolved_task_trace_dir / f"{case.case_id}.jsonl")})
            for case in cases
        ]
    return BenchmarkResult(
        suite_id=spec.suite_id,
        output_dir=str(output_dir),
        measurement_path=str(output_dir / "measurements.jsonl"),
        summary_path=str(output_dir / "summary.json"),
        table_dir=str(output_dir / "tables") if export else None,
        detection_artifact_analysis_path=str(output_dir / "detection-artifacts.jsonl") if export else None,
        cases=cases,
        execution=_execution_metadata(
            output_dir=output_dir,
            export=export,
            fail_fast=fail_fast,
            dd_trace=dd_trace,
            dd_task_trace=dd_task_trace,
        ),
    )


def plan_suite(
    spec: BenchmarkSpec,
    *,
    spec_path: Path,
    output_dir: Path,
    export: bool,
    fail_fast: bool,
    dd_trace: DDTraceMode = DDTraceMode.none,
    trace_dir: Path | None = None,
    dd_task_trace: bool = False,
    task_trace_dir: Path | None = None,
) -> BenchmarkResult:
    preflight_suite(spec, spec_path=spec_path)
    return dry_run_result(
        spec,
        output_dir=output_dir,
        export=export,
        fail_fast=fail_fast,
        dd_trace=dd_trace,
        trace_dir=trace_dir,
        dd_task_trace=dd_task_trace,
        task_trace_dir=task_trace_dir,
    )


def build_wandb_metadata(
    spec: BenchmarkSpec,
    *,
    spec_path: Path,
    output_dir: Path,
    export: bool,
    fail_fast: bool,
    dd_trace: DDTraceMode,
    dd_task_trace: bool,
) -> WandbRunMetadata:
    sweep = _sweep_metadata(spec.run_tags)
    metadata = {
        "run_kind": "sweep_arm" if sweep is not None else "native_suite",
        "benchmark": _benchmark_metadata(spec, spec_path=spec_path),
        "execution": _execution_metadata(
            output_dir=output_dir,
            export=export,
            fail_fast=fail_fast,
            dd_trace=dd_trace,
            dd_task_trace=dd_task_trace,
        ),
        "runtime": _runtime_metadata(),
        "git": _git_metadata(Path.cwd()),
        "model_sources": _model_source_metadata(spec),
        "workloads": [_workload_metadata(workload) for workload in spec.workloads],
        "configs": [_config_metadata(config) for config in spec.configs],
        "matrix": [entry.model_dump(mode="json") for entry in (spec.matrix or _cross_product_matrix(spec))],
        "sweep": sweep,
    }
    return WandbRunMetadata.model_validate(metadata, strict=True)


def _benchmark_metadata(spec: BenchmarkSpec, *, spec_path: Path) -> dict[str, Any]:
    matrix = spec.matrix or _cross_product_matrix(spec)
    metadata = {
        "metadata_schema_version": WANDB_METADATA_SCHEMA_VERSION,
        "suite_schema_version": BENCHMARK_SUITE_SCHEMA_VERSION,
        "wandb_sanitizer_version": WANDB_SANITIZER_VERSION,
        "measurement_schema_version": MEASUREMENT_SCHEMA_VERSION,
        "suite_id": spec.suite_id,
        "workload_count": len(spec.workloads),
        "config_count": len(spec.configs),
        "matrix_entry_count": len(matrix),
        "case_count": sum(entry.repetitions for entry in matrix),
        "case_retries": spec.case_retries,
        "case_retry_backoff_sec": spec.case_retry_backoff_sec,
    }
    if spec_hash := _file_hash(spec_path):
        metadata["suite_file_hash"] = spec_hash
    return metadata


def _execution_metadata(
    *,
    output_dir: Path,
    export: bool,
    fail_fast: bool,
    dd_trace: DDTraceMode,
    dd_task_trace: bool,
) -> dict[str, Any]:
    metadata = benchmark_execution_metadata(
        output_dir=output_dir,
        export=export,
        fail_fast=fail_fast,
        dd_trace=dd_trace.value,
        dd_task_trace=dd_task_trace,
    )
    metadata.pop("output_dir_hash", None)
    return metadata


def _runtime_metadata() -> dict[str, Any]:
    return {
        **_package_versions(),
        "python_version": platform.python_version(),
        "platform_machine": platform.machine(),
        "platform_system": platform.system(),
    }


def _package_versions() -> dict[str, str | None]:
    return {
        "anonymizer_version": _package_version("nemo-anonymizer"),
        "datadesigner_version": _package_version("data-designer"),
        "wandb_version": _package_version("wandb"),
    }


def _package_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _model_source_metadata(spec: BenchmarkSpec) -> dict[str, bool]:
    return {
        "has_model_configs": spec.model_configs is not None,
        "has_model_providers": spec.model_providers is not None,
        "has_artifact_path": spec.artifact_path is not None,
    }


def _workload_metadata(workload: WorkloadSpec) -> dict[str, Any]:
    return {
        "id": workload.id,
        "source": _source_metadata(workload.source),
        "text_column": workload.text_column,
        "has_id_column": workload.id_column is not None,
        "has_data_summary": workload.data_summary is not None,
        "row_limit": workload.row_limit,
        "row_offset": workload.row_offset,
    }


def _source_metadata(source: str) -> dict[str, str | None]:
    return {
        "kind": "remote_file" if is_remote_input_source(source) else "local_file",
        "suffix": _source_suffix(source),
    }


def _source_suffix(source: str) -> str | None:
    try:
        return infer_input_source_suffix(source)
    except ValueError:
        return None


def _config_metadata(config: ConfigSpec) -> dict[str, Any]:
    return {
        "id": config.id,
        "mode": "rewrite" if config.rewrite is not None else "replace",
        "detect": _detect_metadata(config.detect),
        "replace": _replace_metadata(config.replace),
        "rewrite": _rewrite_metadata(config.rewrite),
        "evaluate": config.evaluate,
        "emit_telemetry": config.emit_telemetry,
    }


def _sweep_metadata(run_tags: dict[str, Any]) -> dict[str, Any] | None:
    sweep = run_tags.get("wandb_sweep")
    return sweep if isinstance(sweep, dict) else None


def _detect_metadata(detect: dict[str, Any]) -> dict[str, Any]:
    entity_labels = detect.get("entity_labels")
    validated = Detect.model_validate(detect)
    configured_labels = (
        list(DEFAULT_ENTITY_LABELS) if validated.entity_labels is None else list(validated.entity_labels)
    )
    excluded_labels = set(validated.excluded_entity_labels or [])
    effective_entity_labels = [label for label in configured_labels if label not in excluded_labels]
    metadata = {
        "entity_label_source": "custom" if isinstance(entity_labels, list) else "default",
        "entity_label_count": len(entity_labels) if isinstance(entity_labels, list) else None,
        "effective_entity_labels": effective_entity_labels,
        "effective_entity_label_count": len(effective_entity_labels),
    }
    if isinstance(entity_labels, list):
        metadata["entity_label_set_hash"] = _stable_hash(",".join(sorted(map(str, entity_labels))))
    for key in ("gliner_threshold", "detector_view_chars"):
        if key in detect:
            metadata[key] = detect[key]
    # The run metadata keeps its flat validation_* keys; the spec gives them under detect.validator.
    validator = detect.get("validator")
    if isinstance(validator, dict):
        for key in ("max_entities_per_call", "excerpt_window_chars"):
            if key in validator:
                metadata[f"validation_{key}"] = validator[key]
    return metadata


def _replace_metadata(replace: str | ReplaceSpec | None) -> dict[str, Any] | None:
    if replace is None:
        return None
    if isinstance(replace, str):
        return {"strategy": replace}
    metadata: dict[str, Any] = {"strategy": replace.strategy.value}
    for key in ("normalize_label", "algorithm", "digest_length"):
        value = getattr(replace, key)
        if value is not None:
            metadata[key] = value
    if replace.format_template is not None:
        metadata["has_format_template"] = True
    if replace.instructions is not None:
        metadata["has_instructions"] = True
    return metadata


def _rewrite_metadata(rewrite: RewriteSpec | None) -> dict[str, Any] | None:
    if rewrite is None:
        return None
    return {
        "risk_tolerance": rewrite.risk_tolerance.value,
        "max_repair_iterations": rewrite.max_repair_iterations,
        "strict_entity_protection": rewrite.strict_entity_protection,
        "has_privacy_goal": rewrite.protect is not None or rewrite.preserve is not None,
        "has_protect": rewrite.protect is not None,
        "has_preserve": rewrite.preserve is not None,
        "has_instructions": rewrite.instructions is not None,
    }


def _git_metadata(cwd: Path) -> dict[str, str | bool | None]:
    commit = _git_output(cwd, "rev-parse", "HEAD")
    branch = _git_output(cwd, "rev-parse", "--abbrev-ref", "HEAD")
    status = _git_output(cwd, "status", "--short")
    return {"commit": commit, "branch": branch, "dirty": bool(status) if status is not None else None}


def _git_output(cwd: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _file_hash(path: Path) -> str | None:
    if not path.is_file():
        return None
    return _stable_hash(path.read_text(encoding="utf-8"))


def _stable_hash(value: str) -> str:
    return stable_metadata_hash(value)


@app.default
def main(
    spec: Path,
    *,
    output: Annotated[Path | None, cyclopts.Parameter(("--output", "-o"))] = None,
    overwrite: Annotated[bool, cyclopts.Parameter("--overwrite")] = False,
    dry_run: Annotated[bool, cyclopts.Parameter("--dry-run")] = False,
    export: Annotated[bool, cyclopts.Parameter("--export")] = True,
    fail_fast: Annotated[bool, cyclopts.Parameter("--fail-fast")] = False,
    dd_trace: Annotated[DDTraceMode, cyclopts.Parameter("--dd-trace")] = DDTraceMode.none,
    trace_dir: Annotated[Path | None, cyclopts.Parameter("--trace-dir")] = None,
    dd_task_trace: Annotated[bool, cyclopts.Parameter("--dd-task-trace")] = False,
    task_trace_dir: Annotated[Path | None, cyclopts.Parameter("--task-trace-dir")] = None,
    json_output: Annotated[bool, cyclopts.Parameter("--json")] = False,
    log_format: Annotated[LogFormat, cyclopts.Parameter("--log-format")] = LogFormat.plain,
    wandb_mode: Annotated[WandbMode | None, cyclopts.Parameter("--wandb-mode")] = None,
    wandb_entity: Annotated[str | None, cyclopts.Parameter("--wandb-entity")] = None,
    wandb_project: Annotated[str | None, cyclopts.Parameter("--wandb-project")] = None,
    wandb_base_url: Annotated[str | None, cyclopts.Parameter("--wandb-base-url")] = None,
    wandb_group: Annotated[str | None, cyclopts.Parameter("--wandb-group")] = None,
    wandb_job_type: Annotated[str | None, cyclopts.Parameter("--wandb-job-type")] = None,
    wandb_run_name: Annotated[str | None, cyclopts.Parameter("--wandb-run-name")] = None,
    wandb_tags: Annotated[str | None, cyclopts.Parameter("--wandb-tags")] = None,
    wandb_log_tables: Annotated[bool | None, cyclopts.Parameter("--wandb-log-tables")] = None,
) -> None:
    configure_logging(log_format)
    try:
        wandb_settings = resolve_wandb_settings(
            wandb_mode=wandb_mode,
            wandb_entity=wandb_entity,
            wandb_project=wandb_project,
            wandb_base_url=wandb_base_url,
            wandb_group=wandb_group,
            wandb_job_type=wandb_job_type,
            wandb_run_name=wandb_run_name,
            wandb_tags=wandb_tags,
            wandb_log_tables=wandb_log_tables,
        )
        result = run_or_plan(
            spec,
            output=output,
            overwrite=overwrite,
            dry_run=dry_run,
            export=export,
            fail_fast=fail_fast,
            dd_trace=dd_trace,
            trace_dir=trace_dir,
            dd_task_trace=dd_task_trace,
            task_trace_dir=task_trace_dir,
            wandb_settings=wandb_settings,
        )
    except ValidationError as exc:
        log_bad_input(logger, summarize_validation_error(exc))
        raise SystemExit(125) from exc
    except ValueError as exc:
        log_bad_input(logger, str(exc))
        raise SystemExit(125) from exc
    sys.stdout.write(render_result(result, json_output=json_output) + "\n")
    if any(case.status == CaseStatus.error for case in result.cases):
        raise SystemExit(1)


def resolve_wandb_settings(
    *,
    wandb_mode: WandbMode | None = None,
    wandb_entity: str | None = None,
    wandb_project: str | None = None,
    wandb_base_url: str | None = None,
    wandb_group: str | None = None,
    wandb_job_type: str | None = None,
    wandb_run_name: str | None = None,
    wandb_tags: str | None = None,
    wandb_log_tables: bool | None = None,
) -> ResolvedWandbConfig:
    return ResolvedWandbConfig.from_env_and_overrides(
        wandb_mode=wandb_mode,
        wandb_entity=wandb_entity,
        wandb_project=wandb_project,
        wandb_base_url=wandb_base_url,
        wandb_group=wandb_group,
        wandb_job_type=wandb_job_type,
        wandb_run_name=wandb_run_name,
        wandb_tags=wandb_tags,
        wandb_log_tables=wandb_log_tables,
    )


def run_or_plan(
    spec_path: Path,
    *,
    output: Path | None,
    overwrite: bool,
    dry_run: bool,
    export: bool,
    fail_fast: bool,
    dd_trace: DDTraceMode = DDTraceMode.none,
    trace_dir: Path | None = None,
    dd_task_trace: bool = False,
    task_trace_dir: Path | None = None,
    wandb_settings: ResolvedWandbConfig | None = None,
) -> BenchmarkResult:
    benchmark_spec = load_spec(spec_path)
    output_dir = output or Path("benchmark-runs") / benchmark_spec.suite_id
    resolved_wandb = wandb_settings or ResolvedWandbConfig()
    if trace_dir is not None and dd_trace == DDTraceMode.none:
        raise ValueError("--trace-dir requires --dd-trace")
    if task_trace_dir is not None and not dd_task_trace:
        raise ValueError("--task-trace-dir requires --dd-task-trace")
    if dry_run:
        return plan_suite(
            benchmark_spec,
            spec_path=spec_path,
            output_dir=output_dir,
            export=export,
            fail_fast=fail_fast,
            dd_trace=dd_trace,
            trace_dir=trace_dir,
            dd_task_trace=dd_task_trace,
            task_trace_dir=task_trace_dir,
        )
    preflight_suite(benchmark_spec, spec_path=spec_path)
    prepare_output_dir(output_dir, overwrite=overwrite, dry_run=dry_run)
    result = run_suite(
        benchmark_spec,
        spec_path=spec_path,
        output_dir=output_dir,
        export=export,
        fail_fast=fail_fast,
        dd_trace=dd_trace,
        trace_dir=trace_dir,
        dd_task_trace=dd_task_trace,
        task_trace_dir=task_trace_dir,
    )
    publish_benchmark_wandb_best_effort(
        resolved_wandb,
        suite_id=benchmark_spec.suite_id,
        output_dir=output_dir,
        finalization=BenchmarkWandbFinalization(
            measurement_path=Path(result.measurement_path),
            cases=result.cases,
        ),
        metadata_factory=lambda: build_wandb_metadata(
            benchmark_spec,
            spec_path=spec_path,
            output_dir=output_dir,
            export=export,
            fail_fast=fail_fast,
            dd_trace=dd_trace,
            dd_task_trace=dd_task_trace,
        ),
    )
    return result


if __name__ == "__main__":
    app()
