# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from tests.tools.measurement_test_support import (
    _minimal_benchmark_spec,
    _strict_record_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _wandb_metadata_spec(tool: ModuleType) -> Any:
    return tool.BenchmarkSpec(
        suite_id="suite-a",
        model_configs="models.yaml",
        model_providers="providers.yaml",
        artifact_path="artifacts",
        run_tags={"ci_job": "123", "api_key": "sk-secret-token"},
        case_retries=2,
        case_retry_backoff_sec=3.5,
        workloads=[
            tool.WorkloadSpec(
                id="workload-a",
                source="/private/path/input.csv",
                text_column="body",
                id_column="id",
                data_summary="contains Alice and raw secret",
                row_limit=5,
                row_offset=10,
            )
        ],
        configs=[_hash_config(tool), _rewrite_config(tool)],
        matrix=[tool.MatrixEntry(workload="workload-a", config="hash-a", repetitions=2)],
    )


def _hash_config(tool: ModuleType) -> Any:
    return tool.ConfigSpec(
        id="hash-a",
        detect={"entity_labels": ["person", "api_key"], "gliner_threshold": 0.4},
        replace=tool.ReplaceSpec(strategy=tool.ReplaceKind.hash, digest_length=12, instructions="raw secret"),
        evaluate=True,
    )


def _rewrite_config(tool: ModuleType) -> Any:
    return tool.ConfigSpec(
        id="rewrite-a",
        rewrite=tool.RewriteSpec(
            protect="protect Alice",
            preserve="preserve raw secret",
            instructions="raw prompt",
            risk_tolerance=tool.RiskTolerance.minimal,
            max_repair_iterations=1,
            strict_entity_protection=True,
        ),
    )


def _patch_stable_wandb_metadata(monkeypatch: pytest.MonkeyPatch, tool: ModuleType) -> None:
    monkeypatch.setattr(tool, "_git_metadata", lambda _cwd: {"commit": "abc123", "branch": "main", "dirty": False})
    monkeypatch.setattr(
        tool,
        "_package_versions",
        lambda: {"anonymizer_version": "1.2.3", "datadesigner_version": "4.5.6", "wandb_version": "7.8.9"},
    )


def _assert_wandb_metadata(metadata: dict[str, Any]) -> None:
    assert metadata["benchmark"]["suite_id"] == "suite-a"
    assert metadata["benchmark"]["case_count"] == 2
    assert metadata["git"] == {"commit": "abc123", "branch": "main", "dirty": False}
    assert metadata["runtime"]["anonymizer_version"] == "1.2.3"
    assert metadata["model_sources"] == {
        "has_model_configs": True,
        "has_model_providers": True,
        "has_artifact_path": True,
    }
    assert metadata["workloads"] == [_expected_wandb_workload(metadata)]
    assert metadata["configs"][0]["replace"] == {
        "strategy": "hash",
        "digest_length": 12,
        "has_instructions": True,
    }
    assert metadata["configs"][1]["rewrite"] == {
        "risk_tolerance": "minimal",
        "max_repair_iterations": 1,
        "strict_entity_protection": True,
        "has_privacy_goal": True,
        "has_protect": True,
        "has_preserve": True,
        "has_instructions": True,
    }


def _expected_wandb_workload(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "workload-a",
        "source": {
            "kind": "local_file",
            "suffix": ".csv",
        },
        "text_column": "body",
        "has_id_column": True,
        "has_data_summary": True,
        "row_limit": 5,
        "row_offset": 10,
    }


def test_benchmark_detect_metadata_includes_post_exclusion_effective_labels(
    run_benchmarks_tool: ModuleType,
) -> None:
    metadata = run_benchmarks_tool._detect_metadata(
        {
            "entity_labels": ["email", "city"],
            "excluded_entity_labels": ["email"],
        }
    )

    assert metadata["entity_label_count"] == 2
    assert metadata["effective_entity_labels"] == ["city"]
    assert metadata["effective_entity_label_count"] == 1


def test_benchmark_detect_metadata_reads_the_validator_into_flat_keys(run_benchmarks_tool: ModuleType) -> None:
    metadata = run_benchmarks_tool._detect_metadata(
        {"gliner_threshold": 0.4, "validator": {"max_entities_per_call": 12, "excerpt_window_chars": 200}}
    )

    assert metadata["gliner_threshold"] == 0.4
    assert metadata["validation_max_entities_per_call"] == 12
    assert metadata["validation_excerpt_window_chars"] == 200


def test_build_wandb_metadata_projects_sweep_run_tags(tmp_path: Path, run_benchmarks_tool: ModuleType) -> None:
    spec = _minimal_benchmark_spec(
        run_benchmarks_tool,
        run_tags={
            "wandb_sweep": {
                "id": "threshold",
                "arm_id": "arm-000",
                "params": {"configs_all_detect_gliner_threshold": 0.2},
            },
        },
    )
    spec_path = tmp_path / "suite.yaml"
    spec_path.write_text("suite_id: suite\n", encoding="utf-8")

    metadata = run_benchmarks_tool.build_wandb_metadata(
        spec,
        spec_path=spec_path,
        output_dir=tmp_path / "out",
        export=True,
        fail_fast=False,
        dd_trace=run_benchmarks_tool.DDTraceMode.none,
        dd_task_trace=False,
    )

    assert metadata.sweep is not None
    assert metadata.sweep.id == "threshold"
    assert metadata.sweep.arm_id == "arm-000"
    assert metadata.sweep.params["configs_all_detect_gliner_threshold"] == 0.2


def test_build_wandb_metadata_includes_slurm_execution_context(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    run_benchmarks_tool: ModuleType,
) -> None:
    monkeypatch.setenv("SLURM_JOB_ID", "98765")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "private-node")
    spec = _minimal_benchmark_spec(run_benchmarks_tool)
    spec_path = tmp_path / "suite.yaml"
    spec_path.write_text("suite_id: suite\n", encoding="utf-8")

    metadata = run_benchmarks_tool.build_wandb_metadata(
        spec,
        spec_path=spec_path,
        output_dir=tmp_path / "private-output",
        export=True,
        fail_fast=True,
        dd_trace=run_benchmarks_tool.DDTraceMode.last_message,
        dd_task_trace=True,
    )
    serialized = metadata.model_dump_json()

    assert metadata.execution is not None
    assert metadata.execution.backend == "slurm"
    assert metadata.execution.dd_trace == "last_message"
    assert metadata.execution.slurm is not None
    assert metadata.execution.slurm.job_id == "98765"
    assert metadata.execution.slurm.array_task_id == "3"
    assert str(tmp_path) not in serialized
    assert "private-node" not in serialized


def test_wandb_typed_metrics_and_tables_exclude_local_fields(
    wandb_ingress_tool: ModuleType,
    wandb_logging_tool: ModuleType,
) -> None:
    canary = "alice@example.com/private/input"
    record = wandb_ingress_tool.RecordMeasurement.model_validate(
        _strict_record_payload(run_tags={"customer": canary}),
        strict=True,
    )

    metrics = wandb_logging_tool.extract_scalar_metrics(record)
    tables = wandb_logging_tool._typed_tables((record,))
    serialized = json.dumps(
        {"metrics": metrics, "tables": [table.model_dump(mode="json") for table in tables]},
        sort_keys=True,
    )

    assert metrics["measurement/record/final_entity_count"] == 1
    assert "text_length_chars" not in tables[0].columns
    assert "text_length_chars_bucket" in tables[0].columns
    assert canary not in serialized


@pytest.mark.parametrize("field", ["strategy", "row_index"])
def test_wandb_typed_ingress_rejects_arbitrary_table_strings(
    field: str,
    wandb_ingress_tool: ModuleType,
) -> None:
    with pytest.raises(ValidationError):
        wandb_ingress_tool.RecordMeasurement.model_validate(
            _strict_record_payload(**{field: "alice@example.com/private/input"}),
            strict=True,
        )


def test_wandb_aggregates_with_explicit_metric_policy(
    wandb_ingress_tool: ModuleType,
    wandb_logging_tool: ModuleType,
) -> None:
    records = tuple(
        wandb_ingress_tool.RecordMeasurement.model_validate(payload, strict=True)
        for payload in (
            _strict_record_payload(
                final_entity_count=2,
                utility_score=0.8,
                leakage_mass=0.4,
                weighted_leakage_rate=0.1,
                entity_precision=0.5,
                entity_recall=0.25,
                entity_f1=1 / 3,
            ),
            _strict_record_payload(
                timestamp_unix_sec=2.0,
                final_entity_count=1,
                utility_score=1.0,
                leakage_mass=0.2,
                weighted_leakage_rate=0.3,
                entity_precision=1.0,
                entity_recall=0.75,
                entity_f1=6 / 7,
            ),
        )
    )
    aggregated = wandb_logging_tool.aggregate_measurement_scalars(records)

    assert aggregated["measurement/record/final_entity_count"] == 3.0
    assert aggregated["measurement/record/utility_score_mean"] == pytest.approx(0.9)
    assert aggregated["measurement/record/leakage_mass_mean"] == pytest.approx(0.3)
    assert aggregated["measurement/record/weighted_leakage_rate_mean"] == pytest.approx(0.2)
    assert aggregated["measurement/record/entity_precision_mean"] == pytest.approx(0.75)
    assert aggregated["measurement/record/entity_recall_mean"] == pytest.approx(0.5)
    assert aggregated["measurement/record/entity_f1_mean"] == pytest.approx(25 / 42)
    assert not any("schema_version" in key for key in aggregated)
    assert not any("timestamp_unix_sec" in key for key in aggregated)
    assert not any("input_has_id_column" in key for key in aggregated)


def test_wandb_stage_summary_uses_only_terminal_stage_but_table_preserves_all(
    wandb_ingress_tool: ModuleType,
    wandb_logging_tool: ModuleType,
) -> None:
    records = tuple(
        wandb_ingress_tool.StageMeasurement.model_validate(
            {
                "schema_version": 1,
                "record_type": "stage",
                "run_id": "run-a",
                "run_tags": {},
                "timestamp_unix_sec": float(index),
                "stage": stage,
                "status": "completed",
                "elapsed_sec": elapsed_sec,
                "input_row_count": 10,
                "output_row_count": 10,
            },
            strict=True,
        )
        for index, (stage, elapsed_sec) in enumerate(
            (
                ("EntityDetectionWorkflow.run", 60.0),
                ("ReplacementWorkflow.run", 30.0),
                ("Anonymizer._run_internal", 100.0),
            ),
            start=1,
        )
    )

    aggregated = wandb_logging_tool.aggregate_measurement_scalars(records)
    tables = wandb_logging_tool._typed_tables(records)

    assert aggregated["measurement/stage/elapsed_sec"] == 100.0
    assert aggregated["measurement/stage/input_row_count"] == 10.0
    assert aggregated["measurement/stage/output_row_count"] == 10.0
    assert len(tables) == 1
    assert [row.stage for row in tables[0].rows] == [
        "EntityDetectionWorkflow.run",
        "ReplacementWorkflow.run",
        "Anonymizer._run_internal",
    ]
    assert tables[0].columns == ("elapsed_sec", "input_row_count", "output_row_count", "record_type", "stage", "status")


def test_wandb_stage_table_keeps_graph_stage_counts(
    wandb_ingress_tool: ModuleType,
    wandb_logging_tool: ModuleType,
) -> None:
    record = wandb_ingress_tool.StageMeasurement.model_validate(
        {
            "schema_version": 2,
            "record_type": "stage",
            "run_id": "run-a",
            "run_tags": {},
            "timestamp_unix_sec": 1.0,
            "stage": "graph_protect",
            "status": "completed",
            "elapsed_sec": 2.5,
            "operation_count": 3,
            "target_count": 10,
            "terminal_counts": {"success": 8, "failed": 2},
        },
        strict=True,
    )

    (table,) = wandb_logging_tool._typed_tables((record,))

    assert table.data[0][table.columns.index("operation_count")] == 3
    assert table.data[0][table.columns.index("target_count")] == 10
    assert table.data[0][table.columns.index("terminal_counts")] == '{"failed":2,"success":8}'


def test_wandb_stage_table_keeps_substitute_fold_counts(
    wandb_ingress_tool: ModuleType,
    wandb_logging_tool: ModuleType,
) -> None:
    record = wandb_ingress_tool.StageMeasurement.model_validate(
        {
            "schema_version": 2,
            "record_type": "stage",
            "run_id": "run-a",
            "run_tags": {},
            "timestamp_unix_sec": 1.0,
            "stage": "LlmReplaceWorkflow.fold",
            "status": "completed",
            "elapsed_sec": 0.5,
            "consistency": "run",
            "entry_count": 4,
            "records_with_placeholder": 1,
            "fallback_counts": {"last_name": {"own": 1}, "first_name": {"placeholder_taken": 2, "own": 1}},
        },
        strict=True,
    )

    (table,) = wandb_logging_tool._typed_tables((record,))

    row = dict(zip(table.columns, table.data[0], strict=True))
    assert (row["consistency"], row["entry_count"], row["records_with_placeholder"]) == ("run", 4, 1)
    assert row["fallback_counts"] == '{"first_name":{"own":1,"placeholder_taken":2},"last_name":{"own":1}}'


def test_wandb_scalar_registry_matches_package_field_catalog(wandb_logging_tool: ModuleType) -> None:
    from anonymizer.measurement.fields import (
        SCALAR_ADDITIVE_FIELDS,
        SCALAR_AVERAGED_FIELDS,
        SCALAR_LAST_VALUE_FIELDS,
    )

    metric_schema = sys.modules["measurement_tools.wandb_metric_schema"]
    models = sys.modules["measurement_tools.wandb_models"]
    field_groups = (SCALAR_LAST_VALUE_FIELDS, SCALAR_ADDITIVE_FIELDS, SCALAR_AVERAGED_FIELDS)
    expected_fields = frozenset().union(*field_groups)

    assert sum(map(len, field_groups)) == len(expected_fields)
    assert frozenset(metric_schema.SCALAR_AGGREGATION_BY_FIELD) == expected_fields
    for field_name in metric_schema.AGGREGATED_MEASUREMENT_FIELDS:
        models.WandbHistoryPayload(metrics={f"measurement/record/{field_name}": 0})


def test_wandb_aggregates_rat_bench_reidentification_record(
    wandb_ingress_tool: ModuleType,
    wandb_logging_tool: ModuleType,
) -> None:
    record = wandb_ingress_tool.RatBenchReidentificationMeasurement.model_validate(
        {
            "schema_version": 1,
            "record_type": "rat_bench_reidentification",
            "run_id": "run-a",
            "run_tags": {},
            "timestamp_unix_sec": 1.0,
            "rows_processed": 10,
            "rows_failed": 1,
            "reidentified_rows": 2,
            "direct_reidentified_rows": 1,
            "correctmatch_reidentified_rows": 1,
            "reid_error_rows": 0,
            "reidentification_rate_pct": 20.0,
            "coverage_pct": 55.0,
            "correct_guess_count": 9,
            "incorrect_guess_count": 11,
            "total_guess_count": 20,
            "mean_reid_score": 0.12,
            "reid_threshold": 0.2,
            "missing_output_rows": 0,
            "elapsed_sec": 3.5,
            "attacker_model": "openai/gpt-oss-120b",
            "attacker_endpoint_kind": "self_hosted",
        },
        strict=True,
    )

    aggregated = wandb_logging_tool.aggregate_measurement_scalars((record,))

    assert aggregated["measurement/rat_bench_reidentification/rows_processed"] == 10.0
    assert aggregated["measurement/rat_bench_reidentification/reidentified_rows"] == 2.0
    assert aggregated["measurement/rat_bench_reidentification/reidentification_rate_pct_mean"] == pytest.approx(20.0)
    assert aggregated["measurement/rat_bench_reidentification/coverage_pct_mean"] == pytest.approx(55.0)
    assert aggregated["measurement/rat_bench_reidentification/mean_reid_score_mean"] == pytest.approx(0.12)
    assert aggregated["measurement/rat_bench_reidentification/reid_threshold"] == 0.2
    assert "measurement/rat_bench_reidentification/reid_threshold_mean" not in aggregated
    assert aggregated["measurement/rat_bench_reidentification/attacker_endpoint_kind"] == "self_hosted"
    assert "measurement/rat_bench_reidentification/attacker_model" not in aggregated


def test_wandb_report_metric_names_match_aggregated_names(
    wandb_ingress_tool: ModuleType,
    wandb_logging_tool: ModuleType,
    wandb_report_tool: ModuleType,
) -> None:
    record = wandb_ingress_tool.RecordMeasurement.model_validate(
        _strict_record_payload(
            entity_precision=0.9,
            entity_recall=0.8,
            entity_f1=0.85,
            leakage_mass=0.1,
            repair_iterations=2,
        ),
        strict=True,
    )
    aggregated = wandb_logging_tool.aggregate_measurement_scalars((record,))

    expected = {
        "measurement/record/entity_precision_mean",
        "measurement/record/entity_recall_mean",
        "measurement/record/entity_f1_mean",
        "measurement/record/leakage_mass_mean",
        "measurement/record/repair_iterations_mean",
    }
    assert expected <= set(aggregated)
    assert expected <= set(wandb_report_tool._all_report_metrics())


def test_wandb_config_excludes_suite_run_tags(wandb_setup_tool: ModuleType) -> None:
    config = wandb_setup_tool.WandbConfigPayload.from_run_metadata(
        wandb_setup_tool.ResolvedWandbConfig(wandb_mode=wandb_setup_tool.WandbMode.offline),
        suite_id="suite-a",
        metadata=wandb_setup_tool.WandbRunMetadata(benchmark=wandb_setup_tool.BenchmarkMetadata(suite_id="suite-a")),
    )

    assert "run_tags" not in config.sdk_values()
    assert config.sdk_values()["measurement_schema_version"] == 1


def test_wandb_config_projects_only_declared_metadata(wandb_setup_tool: ModuleType) -> None:
    with pytest.raises(ValidationError, match="Extra inputs"):
        wandb_setup_tool.WandbRunMetadata.model_validate(
            {"benchmark": {"suite_id": "suite-a", "owner_email": "alice@example.com"}},
            strict=True,
        )

    metadata = wandb_setup_tool.WandbRunMetadata.model_validate(
        {
            "run_kind": "sweep_arm",
            "benchmark": {
                "suite_id": "suite-a",
                "case_count": 2,
                "suite_file_hash": "content-hash",
                "measurement_schema_version": 2,
            },
            "execution": {"backend": "slurm", "export": True, "slurm": {"job_id": "123"}},
            "workloads": [{"id": "workload-a", "row_limit": 5, "source": {"kind": "local_file", "suffix": ".csv"}}],
            "configs": [
                {
                    "id": "redact",
                    "mode": "replace",
                    "detect": {"gliner_threshold": 0.3, "entity_label_count": 4},
                    "replace": {"strategy": "redact"},
                }
            ],
            "matrix": [{"workload": "workload-a", "config": "redact", "repetitions": 1}],
            "sweep": {
                "id": "threshold-sweep",
                "arm_id": "arm-001",
                "params": {"configs_all_detect_gliner_threshold": 0.3},
            },
        },
        strict=True,
    )
    config = wandb_setup_tool.WandbConfigPayload.from_run_metadata(
        wandb_setup_tool.ResolvedWandbConfig(wandb_mode=wandb_setup_tool.WandbMode.offline),
        suite_id="suite-a",
        metadata=metadata,
    )

    assert config.benchmark == metadata.benchmark
    assert config.execution == metadata.execution
    assert config.sweep_params == {"configs_all_detect_gliner_threshold": 0.3}
    assert config.sdk_values()["sweep_param_configs_all_detect_gliner_threshold"] == 0.3
    assert config.sdk_values()["measurement_schema_version"] == 2


def test_wandb_comparer_prefers_effective_entity_label_count_with_historical_fallback(
    wandb_setup_tool: ModuleType,
) -> None:
    models = sys.modules["measurement_tools.wandb_models"]
    metadata = wandb_setup_tool.WandbRunMetadata(
        benchmark=wandb_setup_tool.BenchmarkMetadata(suite_id="suite-a"),
        configs=(
            models.ConfigMetadata(
                id="new",
                detect=models.DetectMetadata(
                    entity_label_count=5,
                    effective_entity_labels=["email", "city"],
                    effective_entity_label_count=2,
                ),
            ),
            models.ConfigMetadata(
                id="historical",
                detect=models.DetectMetadata(entity_label_count=3),
            ),
        ),
    )

    assert metadata.comparer_values()["benchmark_entity_label_counts"] == "2,3"


def test_wandb_detect_metadata_rejects_inconsistent_effective_label_count(
    wandb_setup_tool: ModuleType,
) -> None:
    assert wandb_setup_tool is not None
    models = sys.modules["measurement_tools.wandb_models"]

    with pytest.raises(ValidationError, match="must equal the length"):
        models.DetectMetadata(
            effective_entity_labels=["email", "city"],
            effective_entity_label_count=3,
        )


@pytest.mark.parametrize(
    "metadata",
    [
        {"effective_entity_labels": ["email"]},
        {"effective_entity_label_count": 1},
    ],
)
def test_wandb_detect_metadata_requires_effective_fields_together(
    wandb_setup_tool: ModuleType,
    metadata: dict[str, Any],
) -> None:
    assert wandb_setup_tool is not None
    models = sys.modules["measurement_tools.wandb_models"]

    with pytest.raises(ValidationError, match="must be provided together"):
        models.DetectMetadata(**metadata)


def test_wandb_benchmark_identity_requires_pr_for_candidate_branch(wandb_import_tool: ModuleType) -> None:
    with pytest.raises(ValidationError, match="requires pr_number"):
        wandb_import_tool.BenchmarkIdentityMetadata(kind="branch", branch="feature/candidate")


def test_wandb_benchmark_identity_rejects_inconsistent_commit_identifiers(wandb_import_tool: ModuleType) -> None:
    with pytest.raises(ValidationError, match="commit_short must match"):
        wandb_import_tool.BenchmarkIdentityMetadata(
            kind="experiment",
            commit_sha="abcdef0123456789abcdef0123456789abcdef01",
            commit_short="1234567",
        )


@pytest.mark.parametrize(
    ("role", "kind"),
    [
        ("main-baseline", "pr"),
        ("release-baseline", "main"),
        ("candidate", "main"),
        ("candidate", "release"),
    ],
)
def test_wandb_benchmark_identity_rejects_incompatible_role_kind_pairs(
    role: str, kind: str, wandb_import_tool: ModuleType
) -> None:
    with pytest.raises(ValidationError, match="incompatible"):
        wandb_import_tool.BenchmarkIdentityMetadata(
            role=role, kind=kind, pr_number=210 if kind in {"pr", "branch"} else None
        )


def test_wandb_run_tags_filter_sensitive_generated_values(wandb_setup_tool: ModuleType) -> None:
    metadata = wandb_setup_tool.WandbRunMetadata.model_validate(
        {
            "benchmark": {"suite_id": "suite-a"},
            "git": {"branch": "feature/token-fix", "dirty": False},
        },
        strict=True,
    )
    tags = wandb_setup_tool._effective_wandb_tags(
        wandb_setup_tool.ResolvedWandbConfig(
            wandb_mode=wandb_setup_tool.WandbMode.offline,
            wandb_tags="tag-a,tag-b",
        ),
        suite_id="suite-a",
        metadata=metadata,
    )

    assert tags == ["tag-a", "tag-b", "suite:suite-a", "clean"]


def test_wandb_run_tags_bound_long_slurm_case_identity(wandb_setup_tool: ModuleType) -> None:
    case_id = "rat_bench-diff1__val-gpt-oss-120b-low__aug-gpt-oss-120b-medium__rep-gpt-oss-120b-low__r000"
    metadata = wandb_setup_tool.WandbRunMetadata.model_validate(
        {
            "run_kind": "imported_case",
            "benchmark": {"suite_id": case_id},
            "configs": [{"id": "config-a"}],
            "imported": {
                "completion_seal_schema_version": 1,
                "completion_seal_sha256": "a" * 64,
                "producer_repository": "anonymizer-experiments",
                "producer_commit": "b" * 40,
                "phase": "baseline",
                "case_id": case_id,
            },
        },
        strict=True,
    )

    tags = wandb_setup_tool._effective_wandb_tags(
        wandb_setup_tool.ResolvedWandbConfig(
            wandb_mode=wandb_setup_tool.WandbMode.offline,
            wandb_tags="release",
        ),
        suite_id=case_id,
        metadata=metadata,
    )

    assert tags == ["release", "suite:rat_bench-diff1__val-gpt-oss-120b-low__aug-gp-cc0ea432483a"]
    assert all(1 <= len(tag) <= 64 for tag in tags)


def test_wandb_init_payload_rejects_sdk_invalid_tag_length(
    tmp_path: Path,
    wandb_setup_tool: ModuleType,
) -> None:
    with pytest.raises(ValidationError, match="tags.0"):
        wandb_setup_tool.WandbInitPayload(
            run_id="run-a",
            project="project-a",
            name="run-a",
            mode=wandb_setup_tool.WandbMode.offline,
            directory=tmp_path,
            group="group-a",
            job_type="benchmark",
            tags=("x" * 65,),
        )


def test_wandb_environment_isolates_routing_and_restores_exactly(
    monkeypatch: pytest.MonkeyPatch,
    wandb_setup_tool: ModuleType,
) -> None:
    monkeypatch.setenv("WANDB_GROUP", "ambient-group")
    monkeypatch.setenv("WANDB_API_KEY", "auth-token")
    monkeypatch.setenv("WANDB_ERROR_REPORTING", "true")
    monkeypatch.setenv("UNRELATED", "unchanged")
    before = dict(os.environ)
    settings = wandb_setup_tool.ResolvedWandbConfig(
        wandb_mode=wandb_setup_tool.WandbMode.offline,
        wandb_project="resolved-project",
        wandb_group="resolved-group",
    )

    with wandb_setup_tool.WandbSdkEnvironment(settings):
        assert os.environ["WANDB_GROUP"] == "resolved-group"
        assert os.environ["WANDB_PROJECT"] == "resolved-project"
        assert os.environ["WANDB_API_KEY"] == "auth-token"
        assert os.environ["WANDB_ERROR_REPORTING"] == "false"
        assert "UNRELATED" not in os.environ
        with pytest.raises(RuntimeError, match="nested or concurrent"):
            with wandb_setup_tool.WandbSdkEnvironment(settings):
                pass

    assert dict(os.environ) == before


def test_wandb_output_allows_root_owned_group_writable_intermediate_directory(
    monkeypatch: pytest.MonkeyPatch,
    wandb_setup_tool: ModuleType,
) -> None:
    descriptor_paths: dict[int, str] = {}

    def fake_open(path: Any, flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:
        descriptor = 100 + len(descriptor_paths)
        descriptor_paths[descriptor] = str(path)
        return descriptor

    def fake_close(descriptor: int) -> None:
        pass

    def fake_fstat(descriptor: int) -> Any:
        name = descriptor_paths[descriptor]
        directory_mode = wandb_setup_tool.stat.S_IFDIR | 0o755
        uid = 0
        if name == "shared-project":
            directory_mode = wandb_setup_tool.stat.S_IFDIR | 0o2770
        if name == "wandb-output":
            uid = wandb_setup_tool.os.geteuid()
        return SimpleNamespace(st_mode=directory_mode, st_uid=uid)

    monkeypatch.setattr(wandb_setup_tool.os, "open", fake_open)
    monkeypatch.setattr(wandb_setup_tool.os, "close", fake_close)
    monkeypatch.setattr(wandb_setup_tool.os, "fstat", fake_fstat)

    descriptor = wandb_setup_tool._open_directory_no_follow(
        Path("/shared/projects/shared-project/users/test-user/wandb-output")
    )

    assert descriptor_paths[descriptor] == "wandb-output"
    assert any(path == "shared-project" for path in descriptor_paths.values())


def test_wandb_environment_uses_namespaced_base_url(
    monkeypatch: pytest.MonkeyPatch,
    wandb_setup_tool: ModuleType,
) -> None:
    monkeypatch.setenv("WANDB_BASE_URL", "https://ambient.invalid")
    monkeypatch.setenv("ANONYMIZER_MEASUREMENT_WANDB_BASE_URL", "https://resolved.example")
    settings = wandb_setup_tool.ResolvedWandbConfig.from_env_and_overrides()

    with wandb_setup_tool.WandbSdkEnvironment(settings):
        assert os.environ["WANDB_BASE_URL"] == "https://resolved.example"


def test_wandb_settings_validation_does_not_echo_credential_url(wandb_setup_tool: ModuleType) -> None:
    canary = "alice:super-secret"

    with pytest.raises(ValidationError) as raised:
        wandb_setup_tool.ResolvedWandbConfig(wandb_base_url=f"https://{canary}@example.com")

    assert canary not in str(raised.value)


def test_wandb_cli_validation_does_not_log_credential_url(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    run_benchmarks_tool: ModuleType,
) -> None:
    canary = "alice:super-secret"

    with caplog.at_level(logging.ERROR, logger="measurement.benchmark"), pytest.raises(SystemExit) as raised:
        run_benchmarks_tool.main(
            tmp_path / "unused-suite.yaml",
            wandb_base_url=f"https://{canary}@example.com",
        )

    assert raised.value.code == 125
    assert canary not in caplog.text
    assert "wandb_base_url:value_error" in caplog.text


def test_wandb_native_failure_log_does_not_echo_exception(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
    wandb_setup_tool: ModuleType,
) -> None:
    canary = "alice@example.com/private/input"

    def fail_publish(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError(canary)

    monkeypatch.setattr(wandb_setup_tool.WandbPublisher, "publish", fail_publish)
    with caplog.at_level(logging.WARNING, logger="measurement.wandb"):
        result = wandb_setup_tool.publish_benchmark_wandb_best_effort(
            wandb_setup_tool.ResolvedWandbConfig(wandb_mode=wandb_setup_tool.WandbMode.offline),
            suite_id="suite",
            output_dir=tmp_path,
            finalization=wandb_setup_tool.BenchmarkWandbFinalization(
                measurement_path=tmp_path / "missing.jsonl",
                cases=[],
            ),
        )

    assert result.published is False
    assert canary not in caplog.text
    assert "ValueError" in caplog.text


def test_wandb_outbound_models_structurally_exclude_sensitive_fields(wandb_setup_tool: ModuleType) -> None:
    models = sys.modules[wandb_setup_tool.WandbPublishPayload.__module__]

    with pytest.raises(ValidationError, match="Extra inputs"):
        models.WandbHistoryPayload(metrics={}, text="Alice")
    with pytest.raises(ValidationError, match="no aggregate exposure policy"):
        models.WandbHistoryPayload(metrics={"measurement/record/text": "Alice"})
    with pytest.raises(ValidationError, match="Extra inputs"):
        models.WandbConfigPayload(
            suite_id="suite",
            wandb_mode=models.WandbMode.offline,
            wandb_log_tables=False,
            benchmark={"prompt": "Alice"},
        )
    assert all(
        policy.exposure != models.Exposure.never
        for policies in models.OUTBOUND_FIELD_POLICIES.values()
        for policy in policies.values()
    )
    assert set(models._METRIC_TABLE_POLICY_FIELDS) == set(models._MetricTableRow.model_fields)
    with pytest.raises(ValidationError):
        models.BenchmarkMetadata(case_retry_backoff_sec=-1.0)
    with pytest.raises(ValidationError):
        models.DetectMetadata(gliner_threshold=1.1)
    with pytest.raises(ValidationError):
        models.SweepMetadata(
            id="sweep",
            arm_id="arm",
            params={"configs_all_detect_gliner_threshold": -0.1},
        )


def test_build_wandb_metadata_includes_sanitized_configs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    run_benchmarks_tool: ModuleType,
) -> None:
    spec = _wandb_metadata_spec(run_benchmarks_tool)
    _patch_stable_wandb_metadata(monkeypatch, run_benchmarks_tool)

    metadata = run_benchmarks_tool.build_wandb_metadata(
        spec,
        spec_path=tmp_path / "suite.yaml",
        output_dir=tmp_path / "output",
        export=True,
        fail_fast=True,
        dd_trace=run_benchmarks_tool.DDTraceMode.none,
        dd_task_trace=False,
    )
    serialized = metadata.model_dump_json()

    _assert_wandb_metadata(metadata.model_dump(mode="json", exclude_none=True))
    for forbidden in ("Alice", "raw secret", "raw prompt", "/private/path", "models.yaml", "providers.yaml"):
        assert forbidden not in serialized


def test_wandb_extract_scalar_metrics_rejects_trace_record_types(wandb_logging_tool: ModuleType) -> None:
    metrics = wandb_logging_tool.extract_scalar_metrics(
        {
            "record_type": "dd_message_trace",
            "workflow_name": "entity-detection",
            "messages": [{"role": "user", "content": "secret prompt"}],
        }
    )

    assert metrics == {}


def test_wandb_case_elapsed_metrics_reject_negative_and_nonfinite(wandb_logging_tool: ModuleType) -> None:
    status = SimpleNamespace(value="completed")
    for elapsed_sec in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and non-negative"):
            wandb_logging_tool.summarize_benchmark_cases([SimpleNamespace(status=status, elapsed_sec=elapsed_sec)])


@pytest.mark.parametrize(
    ("schema_version", "param"),
    [
        (1, "configs_all_detect_validation_max_entities_per_call"),
        (1, "configs_all_detect_validation_excerpt_window_chars"),
        (2, "configs_all_detect_validation_max_entities_per_call"),
        (2, "configs_all_detect_validation_excerpt_window_chars"),
        (2, "configs_all_detect_validator_max_entities_per_call"),
        (2, "configs_all_detect_validator_excerpt_window_chars"),
    ],
)
def test_wandb_metadata_reads_old_and_current_validator_sweep_params(
    wandb_setup_tool: ModuleType, schema_version: int, param: str
) -> None:
    metadata = wandb_setup_tool.WandbRunMetadata.model_validate(
        {
            "run_kind": "sweep_arm",
            "benchmark": {"suite_id": "suite-a", "measurement_schema_version": schema_version},
            "sweep": {"id": "validator-sweep", "arm_id": "arm-001", "params": {param: 50}},
        },
        strict=True,
    )

    assert metadata.sweep.params == {param: 50}
