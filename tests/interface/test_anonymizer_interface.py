# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import inspect
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

import pandas as pd
import pytest
from data_designer.config.config_builder import DataDesignerConfigBuilder
from data_designer.config.models import ModelConfig

from anonymizer import RunConfig
from anonymizer.config.anonymizer_config import (
    AnonymizerConfig,
    AnonymizerInput,
    Detect,
    EvaluateConfig,
    Rewrite,
    TextRecord,
    TextRecordsInput,
)
from anonymizer.config.models import ModelSelection, ReplaceModelSelection
from anonymizer.config.replace_strategies import Annotate, Hash, Redact, Substitute
from anonymizer.engine.constants import (
    COL_DETECTED_ENTITIES,
    COL_DETECTED_TAGGED_TEXT,
    COL_DETECTION_VALID,
    COL_ENTITIES_BY_VALUE,
    COL_ENTITY_COVERAGE,
    COL_FINAL_ENTITIES,
    COL_JUDGE_EVALUATION,
    COL_LEAKAGE_MASS,
    COL_MISSED_ENTITIES,
    COL_NEEDS_HUMAN_REVIEW,
    COL_PRIVACY_LEAKAGE_CONTRIBUTIONS,
    COL_REPLACED_TEXT,
    COL_REPLACEMENT_MAP,
    COL_REWRITTEN_TEXT,
    COL_TAGGED_TEXT,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.detection_workflow import EntityDetectionResult, EntityDetectionWorkflow
from anonymizer.engine.ndd.adapter import FailedRecord
from anonymizer.engine.ndd.model_loader import load_default_model_providers, validate_model_alias_references
from anonymizer.engine.replace.replace_runner import ReplacementResult, ReplacementWorkflow
from anonymizer.engine.rewrite.rewrite_workflow import RewriteResult, RewriteWorkflow
from anonymizer.engine.workflow_columns.detection.config import DetectionTransformConfig, DetectionTransformOperation
from anonymizer.engine.workflow_columns.detection.impl import DetectionTransformGenerator
from anonymizer.interface.anonymizer import (
    Anonymizer,
    _accepts_entity_label_examples,
    _finalize_legacy_detection_result,
    _resolve_model_providers,
)
from anonymizer.interface.errors import InvalidConfigError, InvalidInputError


@pytest.mark.parametrize("strategy", [Substitute(), Redact(), Hash(), Annotate()])
def test_evaluate_replace_privacy_opt_in_exposes_mass_and_trace_details(
    stub_input: AnonymizerInput, strategy: Substitute | Redact | Hash | Annotate
) -> None:
    anonymizer, _, runner, _ = _make_anonymizer()
    original = anonymizer.run(config=AnonymizerConfig(replace=strategy), data=stub_input)
    frame = pd.DataFrame(
        {
            COL_TEXT: ["Alice"],
            COL_REPLACED_TEXT: ["Maya"],
            COL_LEAKAGE_MASS: [0.3],
            COL_PRIVACY_LEAKAGE_CONTRIBUTIONS: [[{"leakage_contribution": 0.3}]],
        }
    )
    runner.evaluate.return_value = ReplacementResult(dataframe=frame, failed_records=[])
    evaluated = anonymizer.evaluate(
        original, config=EvaluateConfig(compute_privacy_inference=True, privacy_qa_batch_size=5)
    )
    assert runner.evaluate.call_args.kwargs["compute_privacy_inference"] is True
    assert runner.evaluate.call_args.kwargs["privacy_qa_batch_size"] == 5
    assert evaluated.dataframe[COL_LEAKAGE_MASS].tolist() == [0.3]
    assert COL_PRIVACY_LEAKAGE_CONTRIBUTIONS not in evaluated.dataframe
    assert COL_PRIVACY_LEAKAGE_CONTRIBUTIONS in evaluated.trace_dataframe
    assert COL_LEAKAGE_MASS not in original.trace_dataframe


def test_privacy_roles_validated_only_for_opted_in_replace(stub_input: AnonymizerInput) -> None:
    anonymizer, _, runner, _ = _make_anonymizer()
    original = anonymizer.run(config=AnonymizerConfig(replace=Redact()), data=stub_input)
    anonymizer._selected_models.evaluate.privacy_qa_judge = "unknown-privacy-model"
    runner.evaluate.return_value = ReplacementResult(dataframe=original.trace_dataframe, failed_records=[])
    anonymizer.evaluate(original)
    assert runner.evaluate.call_args.kwargs["compute_privacy_inference"] is False
    with pytest.raises(InvalidConfigError, match="privacy_qa_judge"):
        anonymizer.evaluate(original, config=EvaluateConfig(compute_privacy_inference=True))


def test_privacy_option_does_not_rerun_rewrite_privacy(stub_input: AnonymizerInput) -> None:
    anonymizer, _, replace_runner, rewrite_runner = _make_anonymizer()
    original = anonymizer.run(config=AnonymizerConfig(rewrite=Rewrite()), data=stub_input)
    anonymizer._selected_models.evaluate.privacy_qa_judge = "unknown-privacy-model"
    rewrite_runner.evaluate.return_value = RewriteResult(
        dataframe=rewrite_runner.run.return_value.dataframe, failed_records=[]
    )
    evaluated = anonymizer.evaluate(original, config=EvaluateConfig(compute_privacy_inference=True))
    assert evaluated.dataframe[COL_LEAKAGE_MASS].tolist() == [0.3]
    assert "compute_privacy_inference" not in rewrite_runner.evaluate.call_args.kwargs
    replace_runner.evaluate.assert_not_called()


@pytest.fixture
def stub_input(tmp_path: Path) -> AnonymizerInput:
    csv_path = tmp_path / "input.csv"
    pd.DataFrame({"text": ["Alice"]}).to_csv(csv_path, index=False)
    return AnonymizerInput(source=str(csv_path))


def _make_anonymizer(
    detection_return: EntityDetectionResult | None = None,
    replace_return: ReplacementResult | None = None,
    rewrite_return: RewriteResult | None = None,
) -> tuple[Anonymizer, Mock, Mock, Mock]:
    detection_workflow = Mock(spec=EntityDetectionWorkflow)
    detection_workflow.run.return_value = detection_return or EntityDetectionResult(
        dataframe=pd.DataFrame({COL_TEXT: ["Alice works at Acme"], COL_FINAL_ENTITIES: [{"entities": []}]}),
        failed_records=[],
    )
    _replace_df = pd.DataFrame(
        {COL_TEXT: ["Alice works at Acme"], COL_REPLACED_TEXT: ["[REDACTED] works at [REDACTED]"]}
    )
    replace_runner = Mock(spec=ReplacementWorkflow)
    replace_runner.run.return_value = replace_return or ReplacementResult(
        dataframe=_replace_df,
        failed_records=[],
    )
    _rewrite_df = pd.DataFrame(
        {
            COL_TEXT: ["Alice works at Acme"],
            COL_REWRITTEN_TEXT: ["Beth works at Globex"],
            "utility_score": [0.85],
            "leakage_mass": [0.3],
            "weighted_leakage_rate": [0.23],
            "any_high_leaked": [False],
            "needs_human_review": [False],
        }
    )
    rewrite_runner = Mock(spec=RewriteWorkflow)
    rewrite_runner.run.return_value = rewrite_return or RewriteResult(
        dataframe=_rewrite_df,
        failed_records=[],
    )
    anonymizer = Anonymizer(
        detection_workflow=detection_workflow,
        replace_runner=replace_runner,
        rewrite_runner=rewrite_runner,
    )
    return anonymizer, detection_workflow, replace_runner, rewrite_runner


def test_run_merges_failed_records_from_both_stages(
    stub_anonymizer_config: AnonymizerConfig,
    stub_input: AnonymizerInput,
) -> None:
    detection_failures = [FailedRecord(record_id="r1", step="detection", reason="timeout")]
    replace_failures = [FailedRecord(record_id="r2", step="replace", reason="parse error")]

    detection_result = EntityDetectionResult(
        dataframe=pd.DataFrame({COL_TEXT: ["Alice"], COL_FINAL_ENTITIES: [{"entities": []}]}),
        failed_records=detection_failures,
    )
    _replace_df = pd.DataFrame({COL_TEXT: ["Alice"], COL_REPLACED_TEXT: ["Alice"]})
    replace_return = ReplacementResult(dataframe=_replace_df, failed_records=replace_failures)

    anonymizer, _, _, _ = _make_anonymizer(detection_return=detection_result, replace_return=replace_return)
    result = anonymizer.run(config=stub_anonymizer_config, data=stub_input)

    assert len(result.failed_records) == 2
    assert result.failed_records[0].step == "detection"
    assert result.failed_records[1].step == "replace"


def test_run_in_memory_records_exposes_ids_and_entities_in_public_dataframe() -> None:
    ids = ["turn-2", "turn-1"]
    texts = ["Bob works at Acme", "Alice works at Globex"]
    entities = [
        {"entities": [{"value": "Bob", "label": "first_name", "start_position": 0, "end_position": 3}]},
        {"entities": [{"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5}]},
    ]
    detected = pd.DataFrame({"id": ids, COL_TEXT: texts, COL_FINAL_ENTITIES: entities})
    replaced = detected.assign(
        **{
            COL_REPLACED_TEXT: ["[REDACTED_FIRST_NAME] works at Acme", "[REDACTED_FIRST_NAME] works at Globex"],
            COL_TAGGED_TEXT: ["<Bob, first_name> works at Acme", "<Alice, first_name> works at Globex"],
        }
    )
    anonymizer, detection_workflow, _, _ = _make_anonymizer(
        detection_return=EntityDetectionResult(dataframe=detected, failed_records=[]),
        replace_return=ReplacementResult(dataframe=replaced, failed_records=[]),
    )

    result = anonymizer.run(
        config=AnonymizerConfig(replace=Redact(), emit_telemetry=False),
        data=TextRecordsInput(
            records=[TextRecord(id=record_id, text=text) for record_id, text in zip(ids, texts, strict=True)]
        ),
    )

    assert detection_workflow.run.call_args.args[0]["id"].tolist() == ids
    assert detection_workflow.run.call_args.args[0][RECORD_ID_COLUMN].tolist() == ids
    assert result.dataframe["id"].tolist() == ids
    assert result.dataframe["final_entities"].tolist() == entities


def test_run_in_memory_records_tracks_dropped_caller_id_and_survivor_order() -> None:
    from data_designer.interface.data_designer import DataDesigner

    ids = ["turn-2", "dropped", "turn-1"]
    texts = ["Bob works at Acme", "Drop this record", "Alice works at Globex"]
    surviving_ids = ["turn-2", "turn-1"]
    surviving_texts = [texts[0], texts[2]]
    detected = pd.DataFrame(
        {
            "id": surviving_ids,
            COL_TEXT: surviving_texts,
            RECORD_ID_COLUMN: surviving_ids,
            COL_DETECTED_ENTITIES: [{"entities": []}, {"entities": []}],
            COL_TAGGED_TEXT: surviving_texts,
        }
    )
    data_designer = Mock(spec=DataDesigner)
    data_designer.create.return_value = SimpleNamespace(load_dataset=Mock(return_value=detected))

    result = Anonymizer(data_designer=data_designer).run(
        config=AnonymizerConfig(replace=Redact(), emit_telemetry=False),
        data=TextRecordsInput(
            records=[TextRecord(id=record_id, text=text) for record_id, text in zip(ids, texts, strict=True)]
        ),
    )

    assert result.dataframe["id"].tolist() == surviving_ids
    assert result.failed_records == [
        FailedRecord(
            record_id="dropped",
            step="entity-detection",
            reason="Record missing from workflow output",
        )
    ]


def test_run_enables_latent_detection_when_rewrite_configured(stub_input: AnonymizerInput) -> None:
    config = AnonymizerConfig(rewrite=Rewrite())
    anonymizer, detection_wf, _, _ = _make_anonymizer()
    anonymizer.run(config=config, data=stub_input)

    assert detection_wf.run.call_args.kwargs["tag_latent_entities"] is True


def test_run_disables_latent_detection_without_rewrite(
    stub_anonymizer_config: AnonymizerConfig,
    stub_input: AnonymizerInput,
) -> None:
    anonymizer, detection_wf, _, _ = _make_anonymizer()
    anonymizer.run(config=stub_anonymizer_config, data=stub_input)

    assert detection_wf.run.call_args.kwargs["tag_latent_entities"] is False


def test_run_passes_detect_entity_labels_to_detection_workflow(stub_input: AnonymizerInput) -> None:
    config = AnonymizerConfig(detect={"entity_labels": ["server_name"]}, replace=Redact())
    anonymizer, detection_wf, _, _ = _make_anonymizer()

    anonymizer.run(config=config, data=stub_input)

    assert detection_wf.run.call_args.kwargs["entity_labels"] == ["server_name"]


def test_run_passes_entity_label_examples_only_to_detection_workflow(stub_input: AnonymizerInput) -> None:
    examples = {"vendor_api_key": ["acme_live_abc123"]}
    config = AnonymizerConfig(
        detect={"entity_labels": ["vendor_api_key"], "entity_label_examples": examples},
        replace=Redact(),
    )
    anonymizer, detection_wf, replace_runner, _ = _make_anonymizer()

    result = anonymizer.run(config=config, data=stub_input)

    assert detection_wf.run.call_args.kwargs["entity_label_examples"] == examples
    assert result.entity_labels == ["vendor_api_key"]
    assert not hasattr(result, "entity_label_examples")
    assert "entity_label_examples" not in replace_runner.run.call_args.kwargs
    assert "acme_live_abc123" not in (result.dataframe.to_json() or "")


def test_rewrite_run_passes_entity_label_examples_to_detection_workflow(stub_input: AnonymizerInput) -> None:
    examples = {"vendor_api_key": ["acme_live_abc123"]}
    config = AnonymizerConfig(
        detect={"entity_labels": ["vendor_api_key"], "entity_label_examples": examples},
        rewrite=Rewrite(),
    )
    anonymizer, detection_wf, _, rewrite_runner = _make_anonymizer()

    result = anonymizer.run(config=config, data=stub_input)

    assert detection_wf.run.call_args.kwargs["entity_label_examples"] == examples
    assert detection_wf.run.call_args.kwargs["tag_latent_entities"] is True
    assert result.entity_labels == ["vendor_api_key"]
    assert "entity_label_examples" not in rewrite_runner.run.call_args.kwargs
    assert "acme_live_abc123" not in (result.dataframe.to_json() or "")


def test_preview_passes_entity_label_examples_to_detection_workflow(stub_input: AnonymizerInput) -> None:
    examples = {"api_key": ["sk-ant-api03-abc123"]}
    config = AnonymizerConfig(detect={"entity_label_examples": examples}, replace=Redact())
    anonymizer, detection_wf, _, _ = _make_anonymizer()

    anonymizer.preview(config=config, data=stub_input, num_records=1)

    assert detection_wf.run.call_args.kwargs["entity_label_examples"] == examples


class _Replay040DetectionWorkflow:
    """Duck-types v0.4.0's EntityDetectionWorkflow.run()/build_* signatures exactly: no
    entity_label_examples parameter, no **kwargs to swallow it (added in #275, after v0.4.0)."""

    def __init__(self, result: EntityDetectionResult) -> None:
        self._result = result
        self.calls: list[str] = []
        self.config_sentinel = Mock(name="config_sentinel")
        self.builder_sentinel = Mock(name="builder_sentinel")

    def run(
        self,
        dataframe: pd.DataFrame,
        *,
        model_configs: list[ModelConfig],
        selected_models: object,
        gliner_detection_threshold: float,
        validation_max_entities_per_call: int = 20,
        validation_excerpt_window_chars: int = 200,
        validation_single_chunk_full_text: bool = True,
        entity_labels: list[str] | None = None,
        excluded_entity_labels: list[str] | None = None,
        privacy_goal: object | None = None,
        data_summary: str | None = None,
        tag_latent_entities: bool = True,
        compute_grouped_entities: bool | None = None,
        preview_num_records: int | None = None,
    ) -> EntityDetectionResult:
        self.calls.append("run")
        return self._result

    def build_detection_config(
        self,
        dataframe: pd.DataFrame,
        *,
        seed_path: str | Path,
        model_configs: list[ModelConfig],
        selected_models: object,
        gliner_detection_threshold: float,
        validation_max_entities_per_call: int = 100,
        validation_excerpt_window_chars: int = 500,
        validation_single_chunk_full_text: bool = True,
        entity_labels: list[str] | None = None,
        excluded_entity_labels: list[str] | None = None,
        data_summary: str | None = None,
    ) -> Mock:
        self.calls.append("config")
        return self.config_sentinel

    def build_detection_builder_for_seed(
        self,
        *,
        seed_path: str | Path,
        model_configs: list[ModelConfig],
        selected_models: object,
        gliner_detection_threshold: float,
        validation_max_entities_per_call: int = 100,
        validation_excerpt_window_chars: int = 500,
        validation_single_chunk_full_text: bool = True,
        entity_labels: list[str] | None = None,
        excluded_entity_labels: list[str] | None = None,
        data_summary: str | None = None,
        job_index: int = 0,
        num_jobs: int = 1,
    ) -> Mock:
        self.calls.append("builder")
        return self.builder_sentinel


# #311 supports legacy injection without examples; configured examples must be honored or rejected.
@pytest.mark.parametrize("mode", ["run", "preview"])
@pytest.mark.parametrize("rewrite", [False, True], ids=["replace", "rewrite"])
def test_legacy_detection_workflow_without_examples(stub_input: AnonymizerInput, mode: str, rewrite: bool) -> None:
    detect = Detect(ignored_entity_values=["Example Corp"])
    config = (
        AnonymizerConfig(detect=detect, rewrite=Rewrite())
        if rewrite
        else AnonymizerConfig(detect=detect, replace=Redact())
    )
    frame = pd.DataFrame({COL_TEXT: ["Alice"], COL_FINAL_ENTITIES: [{"entities": []}], COL_ENTITIES_BY_VALUE: [{}]})
    detector = _Replay040DetectionWorkflow(EntityDetectionResult(dataframe=frame, failed_records=[]))
    anonymizer = Anonymizer(detection_workflow=cast(EntityDetectionWorkflow, detector))

    result = getattr(anonymizer, mode)(config=config, data=stub_input)

    assert result.dataframe["text"].tolist() == ["Alice"]
    assert result.failed_records == []
    assert detector.calls == ["run"]
    assert result.trace_dataframe[COL_FINAL_ENTITIES].iloc[0] == {"entities": []}


def test_legacy_detection_exports_without_examples(stub_input: AnonymizerInput, tmp_path: Path) -> None:
    config = AnonymizerConfig(detect=Detect(ignored_entity_values=["Example Corp"]), replace=Redact())
    detector = _Replay040DetectionWorkflow(
        EntityDetectionResult(
            dataframe=pd.DataFrame(
                {COL_TEXT: ["Alice"], COL_FINAL_ENTITIES: [{"entities": []}], COL_ENTITIES_BY_VALUE: [{}]}
            ),
            failed_records=[],
        )
    )
    anonymizer = Anonymizer(detection_workflow=cast(EntityDetectionWorkflow, detector))
    seed_path = tmp_path / "seed.parquet"

    assert anonymizer.export_detection_config(config=config, data=stub_input, seed_path=seed_path) is (
        detector.config_sentinel
    )
    assert anonymizer.export_detection_builder_for_seed(config=config, seed_path=seed_path) is (
        detector.builder_sentinel
    )
    assert detector.calls == ["config", "builder"]
    for builder in (detector.config_sentinel, detector.builder_sentinel):
        kwargs = builder.add_column.call_args.kwargs
        assert kwargs["name"] == COL_FINAL_ENTITIES
        assert {"Visa", "email", "Example Corp"} <= set(kwargs["ignored_entity_values"])


@pytest.mark.parametrize("mode", ["run", "preview", "export_detection_config", "export_detection_builder_for_seed"])
@pytest.mark.parametrize("rewrite", [False, True], ids=["replace", "rewrite"])
def test_legacy_detection_workflow_rejects_configured_examples(
    stub_input: AnonymizerInput, tmp_path: Path, mode: str, rewrite: bool, caplog: pytest.LogCaptureFixture
) -> None:
    examples = {"vendor_api_key": ["acme_live_x"]}
    config = AnonymizerConfig(
        detect={"entity_labels": ["vendor_api_key"], "entity_label_examples": examples},
        replace=None if rewrite else Redact(),
        rewrite=Rewrite() if rewrite else None,
    )
    detector = _Replay040DetectionWorkflow(
        EntityDetectionResult(
            dataframe=pd.DataFrame(
                {COL_TEXT: ["Alice"], COL_FINAL_ENTITIES: [{"entities": []}], COL_ENTITIES_BY_VALUE: [{}]}
            ),
            failed_records=[],
        )
    )
    anonymizer = Anonymizer(detection_workflow=cast(EntityDetectionWorkflow, detector))

    with pytest.raises(InvalidConfigError, match="does not accept entity_label_examples") as exc_info:
        if mode == "export_detection_config":
            anonymizer.export_detection_config(config=config, data=stub_input, seed_path=tmp_path / "seed.parquet")
        elif mode == "export_detection_builder_for_seed":
            anonymizer.export_detection_builder_for_seed(config=config, seed_path=tmp_path / "seed.parquet")
        else:
            getattr(anonymizer, mode)(config=config, data=stub_input)

    assert detector.calls == []
    assert "acme_live_x" not in str(exc_info.value)
    assert "acme_live_x" not in caplog.text
    assert "vendor_api_key" not in str(exc_info.value)
    assert not (tmp_path / "seed.parquet").exists()


class _DetectorSignatures:
    @staticmethod
    def keyword(*, entity_label_examples: object) -> None:
        pass

    @staticmethod
    def positional_or_keyword(entity_label_examples: object) -> None:
        pass

    @staticmethod
    def kwargs(**kwargs: object) -> None:
        pass

    @staticmethod
    def positional_only(entity_label_examples: object, /) -> None:
        pass

    @staticmethod
    def positional_only_with_kwargs(entity_label_examples: object, /, **kwargs: object) -> None:
        pass

    @staticmethod
    def varargs(*entity_label_examples: object) -> None:
        pass


@pytest.mark.parametrize(
    ("name", "accepts"),
    [
        ("keyword", True),
        ("positional_or_keyword", True),
        ("kwargs", True),
        ("positional_only", False),
        ("positional_only_with_kwargs", True),
        ("varargs", False),
    ],
)
def test_detector_signature_keyword_acceptance(name: str, accepts: bool) -> None:
    assert _accepts_entity_label_examples(getattr(_DetectorSignatures, name)) is accepts


@pytest.mark.skipif(sys.version_info < (3, 14), reason="needs PEP 649 lazy annotations")
@pytest.mark.parametrize(("name", "accepts"), [("keyword", True), ("positional_only", False)])
def test_detector_signature_ignores_unresolvable_lazy_annotations(name: str, accepts: bool) -> None:
    # Compile without this module's future import so annotations stay lazy, like a TYPE_CHECKING-only type.
    source = (
        "def keyword(dataframe: Missing, *, entity_label_examples: Missing) -> None: ...\n"
        "def positional_only(dataframe: Missing, /) -> None: ...\n"
    )
    namespace: dict[str, Callable[..., object]] = {}
    exec(compile(source, "<detector>", "exec", dont_inherit=True), namespace)

    assert _accepts_entity_label_examples(namespace[name]) is accepts


def _invalid_signature(run: Mock) -> Callable[..., object]:
    run.__signature__ = object()
    return run


def _misbound_partial(run: Mock) -> Callable[..., object]:
    run.__signature__ = inspect.Signature()
    return functools.partial(run, unbound=None)


@pytest.mark.parametrize(
    ("error", "make_opaque"),
    [(TypeError, _invalid_signature), (ValueError, _misbound_partial)],
)
def test_non_introspectable_detector_keeps_configured_examples(
    stub_input: AnonymizerInput,
    error: type[Exception],
    make_opaque: Callable[[Mock], Callable[..., object]],
) -> None:
    examples = {"api_key": ["acme_live_x"]}
    config = AnonymizerConfig(detect={"entity_label_examples": examples}, replace=Redact())
    anonymizer, detector, _, _ = _make_anonymizer()
    run = detector.run
    detector.run = make_opaque(run)
    with pytest.raises(error):
        inspect.signature(detector.run)

    anonymizer.run(config=config, data=stub_input)

    assert run.call_args.kwargs["entity_label_examples"] == examples


def test_export_detection_paths_pass_entity_label_examples(
    stub_input: AnonymizerInput,
    tmp_path: Path,
) -> None:
    examples = {"vendor_api_key": ["acme_live_abc123"]}
    config = AnonymizerConfig(
        detect={"entity_labels": ["vendor_api_key"], "entity_label_examples": examples},
        replace=Redact(),
    )
    anonymizer, detection_wf, _, _ = _make_anonymizer()
    detection_wf.build_detection_config.return_value = Mock()
    detection_wf.build_detection_builder_for_seed.return_value = Mock()
    seed_path = tmp_path / "seed.parquet"

    anonymizer.export_detection_config(config=config, data=stub_input, seed_path=seed_path)
    anonymizer.export_detection_builder_for_seed(config=config, seed_path=seed_path)

    assert detection_wf.build_detection_config.call_args.kwargs["entity_label_examples"] == examples
    assert detection_wf.build_detection_builder_for_seed.call_args.kwargs["entity_label_examples"] == examples


def test_run_propagates_excluded_entity_labels(stub_input: AnonymizerInput) -> None:
    config = AnonymizerConfig(detect={"excluded_entity_labels": ["email"]}, replace=Redact())
    anonymizer, detection_wf, _, _ = _make_anonymizer()

    result = anonymizer.run(config=config, data=stub_input)

    assert detection_wf.run.call_args.kwargs["excluded_entity_labels"] == ["email"]
    assert result.excluded_entity_labels == ["email"]


def test_preview_propagates_excluded_entity_labels(stub_input: AnonymizerInput) -> None:
    config = AnonymizerConfig(detect={"excluded_entity_labels": ["email"]}, replace=Redact())
    anonymizer, detection_wf, _, _ = _make_anonymizer()

    result = anonymizer.preview(config=config, data=stub_input, num_records=1)

    assert detection_wf.run.call_args.kwargs["excluded_entity_labels"] == ["email"]
    assert result.excluded_entity_labels == ["email"]


def test_resolve_model_providers_raises_on_invalid_yaml(tmp_path: Path) -> None:
    yaml_path = tmp_path / "bad.yaml"
    yaml_path.write_text("not_providers: []")

    with pytest.raises(ValueError, match="providers"):
        _resolve_model_providers(yaml_path)


def test_anonymizer_default_passes_bundled_providers_to_data_designer() -> None:
    bundled = load_default_model_providers()
    with patch("anonymizer.interface.anonymizer.DataDesigner") as mock_data_designer:
        Anonymizer(
            detection_workflow=Mock(),
            replace_runner=Mock(),
            rewrite_runner=Mock(),
        )
    mock_data_designer.assert_called_once()
    passed_providers = mock_data_designer.call_args.kwargs["model_providers"]
    assert {provider.name for provider in passed_providers} == {provider.name for provider in bundled}


def test_anonymizer_custom_model_providers_override_bundled_defaults() -> None:
    from anonymizer import ModelProvider

    # Custom providers replace the full list, so retain the local detector while overriding OpenRouter.
    custom_providers = [
        ModelProvider(name="local-gliner2", endpoint="http://127.0.0.1:8001/v1"),
        ModelProvider(name="openrouter", endpoint="https://example.com/v1"),
    ]
    with patch("anonymizer.interface.anonymizer.DataDesigner") as mock_data_designer:
        Anonymizer(
            model_providers=custom_providers,
            detection_workflow=Mock(),
            replace_runner=Mock(),
            rewrite_runner=Mock(),
        )
    passed_providers = mock_data_designer.call_args.kwargs["model_providers"]
    assert passed_providers is custom_providers


def test_anonymizer_applies_data_designer_run_config_to_managed_instance() -> None:
    run_config = RunConfig(buffer_size=20, max_in_flight_tasks=64)

    with patch("anonymizer.interface.anonymizer.DataDesigner") as mock_data_designer:
        Anonymizer(
            data_designer_run_config=run_config,
            detection_workflow=Mock(),
            replace_runner=Mock(),
            rewrite_runner=Mock(),
        )

    mock_data_designer.return_value.set_run_config.assert_called_once_with(run_config)


def test_anonymizer_applies_data_designer_run_config_to_supplied_instance() -> None:
    from data_designer.interface.data_designer import DataDesigner

    data_designer = Mock(spec=DataDesigner)
    run_config = RunConfig(buffer_size=20, max_in_flight_tasks=64)

    Anonymizer(
        data_designer=data_designer,
        data_designer_run_config=run_config,
        detection_workflow=Mock(),
        replace_runner=Mock(),
        rewrite_runner=Mock(),
    )

    data_designer.set_run_config.assert_called_once_with(run_config)


def test_anonymizer_rejects_missing_provider_as_invalid_config_error() -> None:
    yaml_str = """
model_configs:
  - alias: custom-detector
    model: test/model
"""
    with pytest.raises(InvalidConfigError, match="missing required field 'provider'"):
        Anonymizer(
            model_configs=yaml_str,
            detection_workflow=Mock(),
            replace_runner=Mock(),
            rewrite_runner=Mock(),
        )


def test_anonymizer_rejects_unknown_model_provider_as_invalid_config_error() -> None:
    from anonymizer import ModelProvider

    yaml_str = """
model_configs:
  - alias: custom-detector
    model: test/model
    provider: unknown-provider
"""
    providers = [ModelProvider(name="nvidia", endpoint="https://example.com/v1")]
    with pytest.raises(InvalidConfigError, match="unknown-provider"):
        Anonymizer(
            model_configs=yaml_str,
            model_providers=providers,
            detection_workflow=Mock(),
            replace_runner=Mock(),
            rewrite_runner=Mock(),
        )


def test_anonymizer_rejects_empty_model_providers_list() -> None:
    with pytest.raises(InvalidConfigError, match="at least one provider"):
        Anonymizer(
            model_providers=[],
            detection_workflow=Mock(),
            replace_runner=Mock(),
            rewrite_runner=Mock(),
        )


def test_anonymizer_skips_provider_validation_with_supplied_data_designer() -> None:
    from data_designer.interface.data_designer import DataDesigner

    # Provider not in bundled defaults; would raise if validated against them.
    yaml_str = """
model_configs:
  - alias: custom-detector
    model: test/model
    provider: my-own-provider
"""
    anonymizer = Anonymizer(
        model_configs=yaml_str,
        data_designer=Mock(spec=DataDesigner),
        detection_workflow=Mock(),
        replace_runner=Mock(),
        rewrite_runner=Mock(),
    )
    assert {config.provider for config in anonymizer._model_configs} == {"my-own-provider"}


def test_run_exposes_trace_dataframe_and_filters_internal_columns(
    stub_anonymizer_config: AnonymizerConfig,
    stub_input: AnonymizerInput,
) -> None:
    _replace_df = pd.DataFrame(
        {
            COL_TEXT: ["Alice"],
            COL_REPLACED_TEXT: ["[REDACTED]"],
            COL_TAGGED_TEXT: ["<first_name>Alice</first_name>"],
            COL_DETECTED_ENTITIES: [{"entities": [{"value": "Alice", "label": "first_name"}]}],
            COL_REPLACEMENT_MAP: [{"replacements": []}],
        }
    )
    replace_return = ReplacementResult(dataframe=_replace_df, failed_records=[])
    anonymizer, _, _, _ = _make_anonymizer(replace_return=replace_return)

    result = anonymizer.run(config=stub_anonymizer_config, data=stub_input)

    assert COL_DETECTED_ENTITIES in result.trace_dataframe.columns
    assert COL_REPLACEMENT_MAP in result.trace_dataframe.columns
    assert COL_DETECTED_ENTITIES not in result.dataframe.columns
    assert COL_REPLACEMENT_MAP not in result.dataframe.columns
    assert set(result.dataframe.columns) == {"text", "text_replaced", "text_with_spans"}


def test_preview_exposes_trace_dataframe_for_display(
    stub_anonymizer_config: AnonymizerConfig,
    stub_input: AnonymizerInput,
) -> None:
    _replace_df = pd.DataFrame(
        {
            COL_TEXT: ["Alice"],
            COL_REPLACED_TEXT: ["[REDACTED]"],
            COL_DETECTED_ENTITIES: [{"entities": [{"value": "Alice", "label": "first_name"}]}],
            COL_REPLACEMENT_MAP: [{"replacements": []}],
        }
    )
    replace_return = ReplacementResult(dataframe=_replace_df, failed_records=[])
    anonymizer, _, _, _ = _make_anonymizer(replace_return=replace_return)

    preview = anonymizer.preview(
        config=stub_anonymizer_config,
        data=stub_input,
        num_records=1,
    )

    assert COL_DETECTED_ENTITIES in preview.trace_dataframe.columns
    assert COL_DETECTED_ENTITIES not in preview.dataframe.columns


def test_run_restores_original_text_column_names_for_user_dataframe(
    stub_anonymizer_config: AnonymizerConfig,
    tmp_path: Path,
) -> None:
    replace_df = pd.DataFrame(
        {
            COL_TEXT: ["Alice bio text"],
            COL_REPLACED_TEXT: ["[REDACTED] bio text"],
            COL_TAGGED_TEXT: ["<first_name>Alice</first_name> bio text"],
            COL_DETECTED_ENTITIES: [{"entities": [{"value": "Alice", "label": "first_name"}]}],
        }
    )
    replace_return = ReplacementResult(dataframe=replace_df, failed_records=[])
    anonymizer, _, _, _ = _make_anonymizer(replace_return=replace_return)

    input_csv = tmp_path / "input.csv"
    pd.DataFrame({"bio": ["Alice bio text"]}).to_csv(input_csv, index=False)

    result = anonymizer.run(
        config=stub_anonymizer_config,
        data=AnonymizerInput(source=str(input_csv), text_column="bio"),
    )

    assert "bio" in result.dataframe.columns
    assert "bio_replaced" in result.dataframe.columns
    assert "bio_with_spans" in result.dataframe.columns
    assert "text" not in result.dataframe.columns
    assert "replaced_text" not in result.dataframe.columns
    assert result.dataframe["bio"].iloc[0] == "Alice bio text"
    assert result.dataframe["bio_replaced"].iloc[0] == "[REDACTED] bio text"
    assert result.resolved_text_column == "bio"


def test_run_ignores_workflow_output_attrs_for_text_column_resolution(
    stub_anonymizer_config: AnonymizerConfig,
    tmp_path: Path,
) -> None:
    """Behavioral guarantee: the orchestrator's text-column resolution comes
    from :class:`ResolvedInput`, never from workflow output ``DataFrame.attrs``.

    Construct workflow mocks whose returned dataframes carry deliberately
    misleading ``attrs`` (a key that historical implementations might have
    relied on). If the orchestrator silently consulted ``attrs`` it would
    produce a column named ``WRONG_COL`` instead of ``bio``, and
    ``display_record`` would fail to find the text. We assert the user-facing
    dataframe and the display HTML both reflect the user's actual
    ``text_column`` request.
    """
    detection_df = pd.DataFrame(
        {
            COL_TEXT: ["Alice bio text"],
            COL_FINAL_ENTITIES: [{"entities": [{"value": "Alice", "label": "first_name"}]}],
        }
    )
    detection_df.attrs.update({"resolved_text_column": "WRONG_COL", "requested_text_column": "WRONG_COL"})
    replace_df = pd.DataFrame(
        {
            COL_TEXT: ["Alice bio text"],
            COL_REPLACED_TEXT: ["[REDACTED] bio text"],
            COL_TAGGED_TEXT: ["<first_name>Alice</first_name> bio text"],
            COL_DETECTED_ENTITIES: [
                {"entities": [{"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5}]}
            ],
            COL_REPLACEMENT_MAP: [
                {"replacements": [{"original": "Alice", "label": "first_name", "synthetic": "[REDACTED]"}]}
            ],
        }
    )
    replace_df.attrs.update({"resolved_text_column": "WRONG_COL", "extra": "noise"})

    anonymizer, _, _, _ = _make_anonymizer(
        detection_return=EntityDetectionResult(dataframe=detection_df, failed_records=[]),
        replace_return=ReplacementResult(dataframe=replace_df, failed_records=[]),
    )

    input_csv = tmp_path / "input.csv"
    pd.DataFrame({"bio": ["Alice bio text"]}).to_csv(input_csv, index=False)
    result = anonymizer.run(
        config=stub_anonymizer_config,
        data=AnonymizerInput(source=str(input_csv), text_column="bio"),
    )

    assert result.resolved_text_column == "bio"
    assert "bio" in result.dataframe.columns
    assert "bio_replaced" in result.dataframe.columns
    assert "WRONG_COL" not in result.dataframe.columns
    assert "WRONG_COL" not in result.trace_dataframe.columns

    from anonymizer.interface.display import render_record_html

    rendered = render_record_html(
        result.trace_dataframe.iloc[0],
        record_index=0,
        resolved_text_column=result.resolved_text_column,
    )
    assert "Alice" in rendered
    assert "bio text" in rendered
    assert "[REDACTED]" in rendered
    assert "WRONG_COL" not in rendered


def test_run_with_colliding_internal_text_column_raises(
    stub_anonymizer_config: AnonymizerConfig,
    tmp_path: Path,
) -> None:
    input_csv = tmp_path / "input.csv"
    pd.DataFrame({COL_TEXT: ["internal"], "bio": ["Alice bio text"]}).to_csv(input_csv, index=False)
    anonymizer, _, _, _ = _make_anonymizer()

    with pytest.raises(InvalidInputError, match="reserved internal column"):
        anonymizer.run(
            config=stub_anonymizer_config,
            data=AnonymizerInput(source=str(input_csv), text_column="bio"),
        )


def test_run_with_colliding_output_column_renames_input_and_warns(
    stub_anonymizer_config: AnonymizerConfig,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Colliding input columns are renamed (not blocked) and a warning is logged.

    We use a custom ``replace_return`` that propagates the renamed input column
    so we can verify that it survives into the trace dataframe alongside the
    fresh pipeline output. This documents the lossless behaviour: the user's
    original ``bio_replaced`` data ends up under ``bio_replaced__input`` while
    the pipeline writes its own ``bio_replaced``.
    """
    input_csv = tmp_path / "input.csv"
    pd.DataFrame({"bio": ["Alice bio text"], "bio_replaced": ["pre-existing"]}).to_csv(input_csv, index=False)

    replace_df = pd.DataFrame(
        {
            COL_TEXT: ["Alice bio text"],
            COL_REPLACED_TEXT: ["[REDACTED] bio text"],
            "bio_replaced__input": ["pre-existing"],
        }
    )
    anonymizer, _, _, _ = _make_anonymizer(
        replace_return=ReplacementResult(dataframe=replace_df, failed_records=[]),
    )

    with caplog.at_level("WARNING", logger="anonymizer"):
        result = anonymizer.run(
            config=stub_anonymizer_config,
            data=AnonymizerInput(source=str(input_csv), text_column="bio"),
        )

    assert any("collide with Anonymizer output column names" in rec.message for rec in caplog.records)
    assert result.dataframe["bio_replaced"].iloc[0] == "[REDACTED] bio text"
    assert result.trace_dataframe["bio_replaced__input"].iloc[0] == "pre-existing"


def test_run_with_text_column_matching_static_output_preserves_both_columns(
    stub_anonymizer_config: AnonymizerConfig,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Setting ``text_column`` to a fixed output name (e.g. ``final_entities``)
    must not produce duplicate columns in the trace/user dataframes.

    The reader renames the input column to ``final_entities__input`` so the
    pipeline's own ``final_entities`` output (the detected entities dict) and
    the user's original text live side-by-side as distinct columns.
    """
    input_csv = tmp_path / "input.csv"
    pd.DataFrame({"final_entities": ["Alice bio text"]}).to_csv(input_csv, index=False)

    entities_payload = {"entities": [{"value": "Alice", "label": "first_name"}]}
    replace_df = pd.DataFrame(
        {
            COL_TEXT: ["Alice bio text"],
            COL_REPLACED_TEXT: ["[REDACTED] bio text"],
            COL_TAGGED_TEXT: ["<first_name>Alice</first_name> bio text"],
            COL_FINAL_ENTITIES: [entities_payload],
        }
    )
    anonymizer, _, _, _ = _make_anonymizer(
        replace_return=ReplacementResult(dataframe=replace_df, failed_records=[]),
    )

    with caplog.at_level("WARNING", logger="anonymizer"):
        result = anonymizer.run(
            config=stub_anonymizer_config,
            data=AnonymizerInput(source=str(input_csv), text_column="final_entities"),
        )

    assert any("collide with Anonymizer output column names" in rec.message for rec in caplog.records)

    for frame_name, frame in (("dataframe", result.dataframe), ("trace_dataframe", result.trace_dataframe)):
        assert list(frame.columns).count("final_entities") == 1, (
            f"{frame_name} has duplicate 'final_entities' columns: {list(frame.columns)}"
        )
        assert "final_entities__input" in frame.columns, f"{frame_name} missing renamed user text column"
        assert frame["final_entities__input"].iloc[0] == "Alice bio text"
        assert frame["final_entities"].iloc[0] == entities_payload


def test_validate_config_passes_for_valid_replace_config(stub_anonymizer_config: AnonymizerConfig) -> None:
    anonymizer, _, _, _ = _make_anonymizer()
    anonymizer.validate_config(stub_anonymizer_config)


def test_validate_config_passes_for_valid_substitute_config() -> None:
    anonymizer, _, _, _ = _make_anonymizer()
    anonymizer.validate_config(AnonymizerConfig(replace=Substitute()))


def test_validate_config_passes_for_valid_rewrite_config() -> None:
    anonymizer, _, _, _ = _make_anonymizer()
    anonymizer.validate_config(AnonymizerConfig(rewrite=Rewrite()))


def test_validate_config_raises_on_unknown_detection_alias(
    stub_anonymizer_config: AnonymizerConfig,
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    anonymizer, _, _, _ = _make_anonymizer()
    anonymizer._model_configs = stub_known_model_configs
    anonymizer._selected_models = stub_slim_model_selection
    anonymizer._selected_models = anonymizer._selected_models.model_copy(
        update={
            "detection": anonymizer._selected_models.detection.model_copy(
                update={"entity_detector": "bad-detection-alias"}
            )
        }
    )

    with pytest.raises(InvalidConfigError, match="bad-detection-alias"):
        anonymizer.validate_config(stub_anonymizer_config)


def test_validate_config_raises_on_unknown_replace_alias_for_substitute(
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    anonymizer, _, _, _ = _make_anonymizer()
    anonymizer._model_configs = stub_known_model_configs
    anonymizer._selected_models = stub_slim_model_selection
    anonymizer._selected_models = anonymizer._selected_models.model_copy(
        update={
            "replace": ReplaceModelSelection(
                replacement_generator="bad-replace-alias",
            )
        }
    )

    with pytest.raises(InvalidConfigError, match="bad-replace-alias"):
        anonymizer.validate_config(AnonymizerConfig(replace=Substitute()))


def test_validate_config_skips_replace_alias_for_non_substitute(
    stub_anonymizer_config: AnonymizerConfig,
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    anonymizer, _, _, _ = _make_anonymizer()
    anonymizer._model_configs = stub_known_model_configs
    anonymizer._selected_models = stub_slim_model_selection
    anonymizer._selected_models = anonymizer._selected_models.model_copy(
        update={
            "replace": ReplaceModelSelection(
                replacement_generator="bad-replace-alias",
            )
        }
    )

    anonymizer.validate_config(stub_anonymizer_config)


def test_validate_config_raises_on_unknown_rewrite_alias(
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    anonymizer, _, _, _ = _make_anonymizer()
    anonymizer._model_configs = stub_known_model_configs
    anonymizer._selected_models = stub_slim_model_selection
    anonymizer._selected_models = anonymizer._selected_models.model_copy(
        update={"rewrite": anonymizer._selected_models.rewrite.model_copy(update={"rewriter": "bad-rewrite-alias"})}
    )

    with pytest.raises(InvalidConfigError, match="bad-rewrite-alias"):
        anonymizer.validate_config(AnonymizerConfig(rewrite=Rewrite()))


def test_validate_config_skips_latent_detector_without_rewrite(
    stub_anonymizer_config: AnonymizerConfig,
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    anonymizer, _, _, _ = _make_anonymizer()
    anonymizer._model_configs = stub_known_model_configs
    anonymizer._selected_models = stub_slim_model_selection.model_copy(
        update={"rewrite": stub_slim_model_selection.rewrite.model_copy(update={"rewriter": "bad-rewrite-alias"})}
    )

    anonymizer.validate_config(stub_anonymizer_config)


def test_validate_config_raises_on_unknown_latent_detector_in_rewrite(
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    anonymizer, _, _, _ = _make_anonymizer()
    anonymizer._model_configs = stub_known_model_configs
    anonymizer._selected_models = stub_slim_model_selection.model_copy(
        update={
            "detection": stub_slim_model_selection.detection.model_copy(update={"latent_detector": "bad-latent-alias"})
        }
    )

    with pytest.raises(InvalidConfigError, match="bad-latent-alias"):
        anonymizer.validate_config(AnonymizerConfig(rewrite=Rewrite()))


def test_validate_config_skips_rewrite_alias_without_rewrite(
    stub_anonymizer_config: AnonymizerConfig,
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    anonymizer, _, _, _ = _make_anonymizer()
    anonymizer._model_configs = stub_known_model_configs
    anonymizer._selected_models = stub_slim_model_selection
    anonymizer._selected_models = anonymizer._selected_models.model_copy(
        update={"rewrite": anonymizer._selected_models.rewrite.model_copy(update={"rewriter": "bad-rewrite-alias"})}
    )

    anonymizer.validate_config(stub_anonymizer_config)


def test_run_raises_invalid_config_before_workflows(
    stub_input: AnonymizerInput,
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    anonymizer, detection_wf, replace_runner, _ = _make_anonymizer()
    anonymizer._model_configs = stub_known_model_configs
    anonymizer._selected_models = stub_slim_model_selection
    anonymizer._selected_models = anonymizer._selected_models.model_copy(
        update={
            "replace": ReplaceModelSelection(
                replacement_generator="bad-replace-alias",
            )
        }
    )

    with pytest.raises(InvalidConfigError, match="bad-replace-alias"):
        anonymizer.run(config=AnonymizerConfig(replace=Substitute()), data=stub_input)

    detection_wf.run.assert_not_called()
    replace_runner.run.assert_not_called()


def test_preview_raises_invalid_config_before_workflows(
    stub_input: AnonymizerInput,
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    anonymizer, detection_wf, replace_runner, _ = _make_anonymizer()
    anonymizer._model_configs = stub_known_model_configs
    anonymizer._selected_models = stub_slim_model_selection
    anonymizer._selected_models = anonymizer._selected_models.model_copy(
        update={"rewrite": anonymizer._selected_models.rewrite.model_copy(update={"rewriter": "bad-rewrite-alias"})}
    )

    with pytest.raises(InvalidConfigError, match="bad-rewrite-alias"):
        anonymizer.preview(config=AnonymizerConfig(rewrite=Rewrite()), data=stub_input, num_records=1)

    detection_wf.run.assert_not_called()
    replace_runner.run.assert_not_called()


# ---------------------------------------------------------------------------
# Rewrite wiring tests
# ---------------------------------------------------------------------------


def test_run_rewrite_calls_rewrite_runner(stub_input: AnonymizerInput) -> None:
    config = AnonymizerConfig(rewrite=Rewrite())
    anonymizer, _, _, rewrite_runner = _make_anonymizer()

    anonymizer.run(config=config, data=stub_input)

    rewrite_runner.run.assert_called_once()
    call_kwargs = rewrite_runner.run.call_args.kwargs
    assert config.rewrite is not None
    assert call_kwargs["privacy_goal"] == config.rewrite.privacy_goal
    assert call_kwargs["evaluation"] == config.rewrite.evaluation


def test_run_rewrite_uses_combined_runner_when_enabled(stub_input: AnonymizerInput) -> None:
    config = AnonymizerConfig(rewrite=Rewrite(use_combined_graph=True))
    anonymizer, _, _, rewrite_runner = _make_anonymizer()
    combined_runner = Mock(spec=RewriteWorkflow)
    combined_runner.run.return_value = rewrite_runner.run.return_value
    anonymizer._combined_rewrite_runner = combined_runner

    anonymizer.run(config=config, data=stub_input)

    rewrite_runner.run.assert_not_called()
    combined_runner.run.assert_called_once()


def test_run_rewrite_rejects_missing_privacy_goal_before_workflows(stub_input: AnonymizerInput) -> None:
    config = AnonymizerConfig(rewrite=Rewrite())
    assert config.rewrite is not None
    config.rewrite.privacy_goal = None
    anonymizer, detection_workflow, _, rewrite_runner = _make_anonymizer()

    with pytest.raises(InvalidConfigError, match="privacy_goal"):
        anonymizer.run(config=config, data=stub_input)

    detection_workflow.run.assert_not_called()
    rewrite_runner.run.assert_not_called()


def test_run_rewrite_output_columns(stub_input: AnonymizerInput) -> None:
    config = AnonymizerConfig(rewrite=Rewrite())
    anonymizer, _, _, _ = _make_anonymizer()

    result = anonymizer.run(config=config, data=stub_input)

    assert "text_rewritten" in result.dataframe.columns
    assert "utility_score" in result.dataframe.columns
    assert "leakage_mass" in result.dataframe.columns
    assert "weighted_leakage_rate" in result.dataframe.columns
    assert "any_high_leaked" in result.dataframe.columns
    assert "needs_human_review" in result.dataframe.columns


def test_run_rewrite_internal_columns_only_in_trace(stub_input: AnonymizerInput) -> None:
    rewrite_df = pd.DataFrame(
        {
            COL_TEXT: ["Alice works at Acme"],
            COL_REWRITTEN_TEXT: ["Beth works at Globex"],
            "_domain": ["general"],
            "_sensitivity_disposition": [None],
            "utility_score": [0.85],
            "leakage_mass": [0.3],
            "weighted_leakage_rate": [0.23],
            "any_high_leaked": [False],
            "needs_human_review": [False],
        }
    )
    rewrite_return = RewriteResult(dataframe=rewrite_df, failed_records=[])
    config = AnonymizerConfig(rewrite=Rewrite())
    anonymizer, _, _, _ = _make_anonymizer(rewrite_return=rewrite_return)

    result = anonymizer.run(config=config, data=stub_input)

    assert "_domain" in result.trace_dataframe.columns
    assert "_domain" not in result.dataframe.columns
    assert "_sensitivity_disposition" in result.trace_dataframe.columns
    assert "_sensitivity_disposition" not in result.dataframe.columns


def test_run_rewrite_merges_failed_records(stub_input: AnonymizerInput) -> None:
    detection_failures = [FailedRecord(record_id="r1", step="detection", reason="timeout")]
    rewrite_failures = [FailedRecord(record_id="r2", step="rewrite", reason="parse error")]

    detection_result = EntityDetectionResult(
        dataframe=pd.DataFrame({COL_TEXT: ["Alice"], COL_FINAL_ENTITIES: [{"entities": []}]}),
        failed_records=detection_failures,
    )
    _rewrite_df = pd.DataFrame(
        {
            COL_TEXT: ["Alice"],
            COL_REWRITTEN_TEXT: ["Beth"],
            "utility_score": [0.85],
            "leakage_mass": [0.3],
            "weighted_leakage_rate": [0.23],
            "any_high_leaked": [False],
            "needs_human_review": [False],
        }
    )
    rewrite_return = RewriteResult(dataframe=_rewrite_df, failed_records=rewrite_failures)

    config = AnonymizerConfig(rewrite=Rewrite())
    anonymizer, _, _, _ = _make_anonymizer(detection_return=detection_result, rewrite_return=rewrite_return)
    result = anonymizer.run(config=config, data=stub_input)

    assert len(result.failed_records) == 2
    assert result.failed_records[0].step == "detection"
    assert result.failed_records[1].step == "rewrite"


def test_run_rewrite_passes_compute_grouped_entities(stub_input: AnonymizerInput) -> None:
    config = AnonymizerConfig(rewrite=Rewrite())
    anonymizer, detection_wf, _, _ = _make_anonymizer()

    anonymizer.run(config=config, data=stub_input)

    assert detection_wf.run.call_args.kwargs["compute_grouped_entities"] is True


def test_validate_config_raises_on_unknown_replace_alias_in_rewrite_mode(
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    """Rewrite mode uses replace aliases for the replacement map; validate them up front."""
    anonymizer, _, _, _ = _make_anonymizer()
    anonymizer._model_configs = stub_known_model_configs
    anonymizer._selected_models = stub_slim_model_selection
    anonymizer._selected_models = anonymizer._selected_models.model_copy(
        update={
            "replace": ReplaceModelSelection(
                replacement_generator="bad-replace-alias",
            )
        }
    )

    with pytest.raises(InvalidConfigError, match="bad-replace-alias"):
        anonymizer.validate_config(AnonymizerConfig(rewrite=Rewrite()))


def test_evaluate_raises_value_error_on_legacy_result_without_replace_method() -> None:
    """A pickled result from before `replace_method` existed should surface the
    actionable ValueError, not an AttributeError from the missing attribute."""
    anonymizer, _, _, _ = _make_anonymizer()
    legacy_result = SimpleNamespace(
        dataframe=pd.DataFrame(),
        trace_dataframe=pd.DataFrame(),
        resolved_text_column="text",
    )

    with pytest.raises(ValueError, match="replace_method"):
        anonymizer.evaluate(legacy_result)  # ty: ignore[invalid-argument-type]


# ---------------------------------------------------------------------------
# Tests: Anonymizer.evaluate() for rewrite results
# ---------------------------------------------------------------------------


def test_run_rewrite_does_not_include_judge_in_user_dataframe(stub_input: AnonymizerInput) -> None:
    """run() output must not include COL_JUDGE_EVALUATION — it only appears after evaluate()."""
    config = AnonymizerConfig(rewrite=Rewrite())
    anonymizer, _, _, _ = _make_anonymizer()

    result = anonymizer.run(config=config, data=stub_input)

    assert COL_JUDGE_EVALUATION not in result.dataframe.columns


def test_evaluate_rewrite_result_adds_judge_columns(stub_input: AnonymizerInput) -> None:
    """anonymizer.evaluate() on a rewrite result must add COL_JUDGE_EVALUATION."""
    config = AnonymizerConfig(
        detect={
            "entity_labels": ["vendor_api_key"],
            "entity_label_examples": {"vendor_api_key": ["acme_live_abc123"]},
        },
        rewrite=Rewrite(),
    )
    anonymizer, _, _, rewrite_runner = _make_anonymizer()

    run_result = anonymizer.run(config=config, data=stub_input)

    eval_df = pd.DataFrame(
        {
            COL_TEXT: ["Alice works at Acme"],
            COL_REWRITTEN_TEXT: ["Beth works at Globex"],
            "utility_score": [0.85],
            "leakage_mass": [0.3],
            "weighted_leakage_rate": [0.23],
            "any_high_leaked": [False],
            "needs_human_review": [False],
            COL_JUDGE_EVALUATION: [{"privacy": {"score": "high"}}],
            COL_DETECTION_VALID: [1.0],
        }
    )
    rewrite_runner.evaluate.return_value = RewriteResult(dataframe=eval_df, failed_records=[])

    evaluated = anonymizer.evaluate(run_result)

    assert COL_JUDGE_EVALUATION in evaluated.dataframe.columns
    assert "entity_label_examples" not in rewrite_runner.evaluate.call_args.kwargs
    assert "acme_live_abc123" not in (evaluated.dataframe.to_json() or "")


def test_evaluate_rewrite_result_adds_detection_valid(stub_input: AnonymizerInput) -> None:
    """anonymizer.evaluate() on a rewrite result must add COL_DETECTION_VALID."""
    config = AnonymizerConfig(rewrite=Rewrite())
    anonymizer, _, _, rewrite_runner = _make_anonymizer()

    run_result = anonymizer.run(config=config, data=stub_input)

    eval_df = pd.DataFrame(
        {
            COL_TEXT: ["Alice works at Acme"],
            COL_REWRITTEN_TEXT: ["Beth works at Globex"],
            "utility_score": [0.85],
            "leakage_mass": [0.3],
            "weighted_leakage_rate": [0.23],
            "any_high_leaked": [False],
            "needs_human_review": [False],
            COL_JUDGE_EVALUATION: [None],
            COL_DETECTION_VALID: [0.9],
            COL_ENTITIES_BY_VALUE: [{}],
        }
    )
    rewrite_runner.evaluate.return_value = RewriteResult(dataframe=eval_df, failed_records=[])

    evaluated = anonymizer.evaluate(run_result, config=EvaluateConfig(compute_detection_validity=True))

    assert COL_DETECTION_VALID in evaluated.dataframe.columns


def test_evaluate_config_detection_validity_defaults_off() -> None:
    """Goal 2: detection-validity scoring is opt-in — the config default must be False
    so a plain ``EvaluateConfig()`` never triggers the extra detection judge."""
    assert EvaluateConfig().compute_detection_validity is False


def test_evaluate_defaults_skip_detection_validity_in_runner_call(stub_input: AnonymizerInput) -> None:
    """With the default ``EvaluateConfig()``, evaluate() must forward
    ``compute_detection_validity=False`` to the rewrite runner (the judge is not run)."""
    config = AnonymizerConfig(rewrite=Rewrite())
    anonymizer, _, _, rewrite_runner = _make_anonymizer()

    run_result = anonymizer.run(config=config, data=stub_input)

    eval_df = pd.DataFrame(
        {
            COL_TEXT: ["Alice works at Acme"],
            COL_REWRITTEN_TEXT: ["Beth works at Globex"],
            "utility_score": [0.85],
            "leakage_mass": [0.3],
            "weighted_leakage_rate": [0.23],
            "any_high_leaked": [False],
            "needs_human_review": [False],
            COL_JUDGE_EVALUATION: [None],
            COL_ENTITIES_BY_VALUE: [{}],
        }
    )
    rewrite_runner.evaluate.return_value = RewriteResult(dataframe=eval_df, failed_records=[])

    anonymizer.evaluate(run_result, config=EvaluateConfig())

    assert rewrite_runner.evaluate.call_args.kwargs["compute_detection_validity"] is False


def test_evaluate_rewrite_raises_without_rewrite_config() -> None:
    """evaluate() must raise ValueError when result has no rewrite_config and no replace_method."""
    anonymizer, _, _, _ = _make_anonymizer()
    bare_result = SimpleNamespace(
        dataframe=pd.DataFrame(),
        trace_dataframe=pd.DataFrame(),
        resolved_text_column="text",
        rewrite_config=None,
    )

    with pytest.raises(ValueError):
        anonymizer.evaluate(bare_result)  # ty: ignore[invalid-argument-type]


def test_evaluate_rewrite_raises_on_bad_rewrite_judge_alias(
    stub_input: AnonymizerInput,
    stub_known_model_configs: list[ModelConfig],
    stub_slim_model_selection: ModelSelection,
) -> None:
    """evaluate() on a rewrite result must raise InvalidConfigError for an unknown rewrite_judge alias.

    This is the integration-level counterpart to the unit tests on
    validate_model_alias_references — it guards the path from Anonymizer.evaluate()
    through to the validator so that a misconfigured evaluate.rewrite_judge is caught
    before any LLM call is made.
    """
    config = AnonymizerConfig(rewrite=Rewrite())
    anonymizer, _, _, _ = _make_anonymizer()
    anonymizer._model_configs = stub_known_model_configs
    anonymizer._selected_models = stub_slim_model_selection.model_copy(
        update={
            "evaluate": stub_slim_model_selection.evaluate.model_copy(
                update={"rewrite_judge": "bad-rewrite-judge-alias"}
            )
        }
    )

    run_result = anonymizer.run(config=config, data=stub_input)

    with pytest.raises(InvalidConfigError, match="bad-rewrite-judge-alias"):
        anonymizer.evaluate(run_result)


def test_evaluate_rewrite_calls_validate_with_check_rewrite_false(stub_input: AnonymizerInput) -> None:
    """evaluate() on a rewrite result must NOT validate rewrite pipeline model aliases.

    Passing check_rewrite=True would require domain-classifier / rewrite-generator
    aliases that are irrelevant for post-hoc evaluation. This test asserts the call
    uses check_rewrite=False so users with evaluate-only configs are not blocked.
    """
    from unittest.mock import patch as _patch

    config = AnonymizerConfig(rewrite=Rewrite())
    anonymizer, _, _, rewrite_runner = _make_anonymizer()

    run_result = anonymizer.run(config=config, data=stub_input)

    eval_df = pd.DataFrame(
        {
            COL_TEXT: ["Alice works at Acme"],
            COL_REWRITTEN_TEXT: ["Beth works at Globex"],
            "utility_score": [0.85],
            "leakage_mass": [0.3],
            "weighted_leakage_rate": [0.23],
            "any_high_leaked": [False],
            "needs_human_review": [False],
            COL_JUDGE_EVALUATION: [None],
            COL_DETECTION_VALID: [1.0],
        }
    )
    rewrite_runner.evaluate.return_value = RewriteResult(dataframe=eval_df, failed_records=[])

    with _patch(
        "anonymizer.interface.anonymizer.validate_model_alias_references",
        wraps=validate_model_alias_references,
    ) as mock_validate:
        anonymizer.evaluate(run_result)

    rewrite_eval_calls = [call for call in mock_validate.call_args_list if call.kwargs.get("check_evaluate") is True]
    assert rewrite_eval_calls, "validate_model_alias_references was not called with check_evaluate=True"
    for call in rewrite_eval_calls:
        assert call.kwargs.get("check_rewrite") is False, (
            "evaluate() on a rewrite result must pass check_rewrite=False to avoid "
            "requiring rewrite pipeline model aliases that are unused during evaluation"
        )


def test_run_and_preview_persist_data_summary(stub_input: AnonymizerInput) -> None:
    """run()/preview() must preserve input context for later evaluation."""
    data = stub_input.model_copy(update={"data_summary": "Customer support transcripts."})
    config = AnonymizerConfig(rewrite=Rewrite())
    anonymizer, _, _, _ = _make_anonymizer()

    result = anonymizer.run(config=config, data=data)
    preview = anonymizer.preview(config=config, data=data, num_records=1)

    assert result.data_summary == "Customer support transcripts."
    assert preview.data_summary == "Customer support transcripts."


def test_evaluate_passes_detection_context_to_coverage_judge(stub_input: AnonymizerInput) -> None:
    """evaluate() must forward persisted detection context to EntityCoverageWorkflow."""
    data = stub_input.model_copy(update={"data_summary": "Customer support transcripts."})
    config = AnonymizerConfig(detect={"excluded_entity_labels": ["email"]}, rewrite=Rewrite())
    anonymizer, _, _, rewrite_runner = _make_anonymizer()
    run_result = anonymizer.run(config=config, data=data)

    eval_df = pd.DataFrame(
        {
            COL_TEXT: ["Alice works at Acme"],
            COL_REWRITTEN_TEXT: ["Beth works at Globex"],
            "utility_score": [0.85],
            "leakage_mass": [0.3],
            "weighted_leakage_rate": [0.23],
            "any_high_leaked": [False],
            "needs_human_review": [False],
            COL_JUDGE_EVALUATION: [None],
            COL_DETECTION_VALID: [1.0],
        }
    )
    rewrite_runner.evaluate.return_value = RewriteResult(dataframe=eval_df, failed_records=[])

    with patch("anonymizer.interface.anonymizer.EntityCoverageWorkflow") as mock_coverage_wf:
        mock_coverage_wf.return_value.run_non_critical.return_value = (eval_df, [])
        evaluated = anonymizer.evaluate(run_result)

    assert mock_coverage_wf.call_args.kwargs["data_summary"] == "Customer support transcripts."
    assert mock_coverage_wf.call_args.kwargs["excluded_entity_labels"] == ["email"]
    assert evaluated.data_summary == "Customer support transcripts."
    assert evaluated.excluded_entity_labels == ["email"]


_MISSED = [{"value": "Smith", "label": "last_name", "reasoning": "kept verbatim"}]


@pytest.mark.parametrize(
    ("initial_flag", "coverage", "missed", "expected_flag"),
    [
        (False, 0.5, _MISSED, True),
        (True, 0.5, _MISSED, True),
        (False, 1.0, [], False),
        (False, None, None, False),
    ],
    ids=["missed-flags", "already-flagged", "no-missed-unchanged", "coverage-unavailable-unchanged"],
)
def test_evaluate_rewrite_flags_rows_with_missed_entities(
    stub_input: AnonymizerInput,
    initial_flag: bool,
    coverage: float | None,
    missed: list[dict[str, str]] | None,
    expected_flag: bool,
) -> None:
    """evaluate() sets needs_human_review when the coverage judge reports missed entities."""
    anonymizer, _, _, rewrite_runner = _make_anonymizer()
    run_result = anonymizer.run(config=AnonymizerConfig(rewrite=Rewrite()), data=stub_input)
    eval_df = pd.DataFrame(
        {
            COL_TEXT: ["Alice Smith works at Acme"],
            COL_REWRITTEN_TEXT: ["Beth Smith works at Globex"],
            COL_NEEDS_HUMAN_REVIEW: pd.array([initial_flag], dtype="boolean"),
        }
    )
    rewrite_runner.evaluate.return_value = RewriteResult(dataframe=eval_df, failed_records=[])
    coverage_df = eval_df.assign(**{COL_ENTITY_COVERAGE: [coverage], COL_MISSED_ENTITIES: [missed]})

    with patch("anonymizer.interface.anonymizer.EntityCoverageWorkflow") as mock_coverage_wf:
        mock_coverage_wf.return_value.run_non_critical.return_value = (coverage_df, [])
        evaluated = anonymizer.evaluate(run_result)

    assert evaluated.dataframe[COL_NEEDS_HUMAN_REVIEW].tolist() == [expected_flag]
    assert str(evaluated.dataframe[COL_NEEDS_HUMAN_REVIEW].dtype) == "boolean"
    assert run_result.dataframe[COL_NEEDS_HUMAN_REVIEW].tolist() == [False] * len(run_result.dataframe)


@pytest.mark.parametrize("mode", ["run", "preview"])
@pytest.mark.parametrize("ignored", [[], ["Alice"]])
def test_legacy_detection_applies_ignored_values_and_updates_public_tags(
    stub_input: AnonymizerInput, mode: str, ignored: list[str]
) -> None:
    text = "Alice uses Visa"
    raw = {
        "entities": [
            {"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5},
            {"value": "Visa", "label": "credit_debit_card", "start_position": 11, "end_position": 15},
        ]
    }
    frame = pd.DataFrame({COL_TEXT: [text], COL_DETECTED_ENTITIES: [raw], COL_TAGGED_TEXT: ["old tags"]})
    detector = _Replay040DetectionWorkflow(EntityDetectionResult(dataframe=frame, failed_records=[]))
    anonymizer = Anonymizer(detection_workflow=cast(EntityDetectionWorkflow, detector))
    config = AnonymizerConfig(detect=Detect(ignored_entity_values=ignored), replace=Redact())
    result = getattr(anonymizer, mode)(config=config, data=stub_input)
    assert result.dataframe["text_with_spans"].iloc[0] == (
        text if ignored else "<first_name>Alice</first_name> uses Visa"
    )
    assert result.dataframe["text_replaced"].iloc[0] == (text if ignored else "[REDACTED_FIRST_NAME] uses Visa")
    assert result.trace_dataframe[COL_DETECTED_ENTITIES].iloc[0] == raw
    assert result.trace_dataframe[COL_DETECTED_TAGGED_TEXT].iloc[0] == "old tags"
    assert frame[COL_TAGGED_TEXT].iloc[0] == "old tags"


@pytest.mark.parametrize("mode", ["export_detection_config", "export_detection_builder_for_seed"])
def test_legacy_export_appends_serializable_ignore_filter(
    stub_input: AnonymizerInput, tmp_path: Path, mode: str
) -> None:
    builder = DataDesignerConfigBuilder()
    detector = _Replay040DetectionWorkflow(EntityDetectionResult(dataframe=pd.DataFrame(), failed_records=[]))
    detector.config_sentinel = cast(Mock, builder)
    detector.builder_sentinel = cast(Mock, builder)
    anonymizer = Anonymizer(detection_workflow=cast(EntityDetectionWorkflow, detector))
    config = AnonymizerConfig(detect=Detect(ignored_entity_values=["Example Corp"]), replace=Redact())
    if mode == "export_detection_config":
        exported = anonymizer.export_detection_config(
            config=config, data=stub_input, seed_path=tmp_path / "seed.parquet"
        )
    else:
        exported = anonymizer.export_detection_builder_for_seed(config=config, seed_path=tmp_path / "seed.parquet")
    payload = exported.get_builder_config().to_json()
    assert payload is not None
    restored = DataDesignerConfigBuilder.from_config(payload)
    column = next(column for column in restored.get_column_configs() if column.name == COL_FINAL_ENTITIES)
    assert isinstance(column, DetectionTransformConfig)
    assert {"Visa", "email", "Example Corp"} <= set(column.ignored_entity_values)
    assert column.operation == DetectionTransformOperation.MATERIALIZE_FINAL_ENTITIES
    raw = {"entities": [{"value": "Example Corp", "label": "full_name", "start_position": 0, "end_position": 12}]}
    row = DetectionTransformGenerator(column, resource_provider=Mock()).generate(
        {COL_TEXT: "Example Corp", COL_DETECTED_ENTITIES: raw}
    )
    assert row[COL_FINAL_ENTITIES] == {"entities": []}
    assert row[COL_TAGGED_TEXT] == "Example Corp"


def test_legacy_finalization_preserves_existing_final_scope(stub_input: AnonymizerInput) -> None:
    raw = {"entities": [{"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5}]}
    frame = pd.DataFrame({COL_TEXT: ["Alice"], COL_DETECTED_ENTITIES: [raw], COL_FINAL_ENTITIES: [{"entities": []}]})
    detector = _Replay040DetectionWorkflow(EntityDetectionResult(dataframe=frame, failed_records=[]))
    anonymizer = Anonymizer(detection_workflow=cast(EntityDetectionWorkflow, detector))
    result = anonymizer.preview(config=AnonymizerConfig(replace=Redact()), data=stub_input)
    assert result.dataframe[COL_FINAL_ENTITIES].iloc[0] == {"entities": []}
    assert result.dataframe["text_with_spans"].iloc[0] == "Alice"
    assert result.dataframe["text_replaced"].iloc[0] == "Alice"
    assert result.trace_dataframe[COL_DETECTED_ENTITIES].iloc[0] == raw


def test_legacy_finalization_preserves_all_failed_records() -> None:
    failures = [FailedRecord(record_id="dropped", step="entity-detection", reason="provider failure")]
    original = EntityDetectionResult(dataframe=pd.DataFrame({COL_TEXT: []}), failed_records=failures)
    result = _finalize_legacy_detection_result(original, Detect())
    assert result.dataframe.empty
    assert {COL_FINAL_ENTITIES, COL_TAGGED_TEXT, COL_ENTITIES_BY_VALUE} <= set(result.dataframe.columns)
    assert result.failed_records == failures
    assert COL_FINAL_ENTITIES not in original.dataframe.columns


@pytest.mark.parametrize("source_column", [COL_FINAL_ENTITIES, COL_DETECTED_ENTITIES])
@pytest.mark.parametrize(
    "malformed", ["{not json", {"entities": [{"value": "SecretName", "start_position": "bad"}]}, 42]
)
def test_legacy_finalization_drops_malformed_rows_and_preserves_valid_rows(
    source_column: str, malformed: object
) -> None:
    valid = {"entities": [{"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5}]}
    frame = pd.DataFrame(
        {
            COL_TEXT: ["Alice", "SecretName", "nothing sensitive"],
            source_column: [valid, malformed, {"entities": []}],
            RECORD_ID_COLUMN: ["good", "bad", "empty"],
        },
        index=pd.Index([7, 7, 9]),
    )
    if source_column == COL_FINAL_ENTITIES:
        frame[COL_DETECTED_ENTITIES] = [valid, valid, valid]
    previous = [FailedRecord(record_id="previous", step="entity-detection", reason="provider failure")]
    original = EntityDetectionResult(dataframe=frame, failed_records=previous)
    result = _finalize_legacy_detection_result(original, Detect())
    assert result.dataframe[RECORD_ID_COLUMN].tolist() == ["good", "empty"]
    assert result.dataframe.index.tolist() == [7, 9]
    assert result.dataframe[COL_TAGGED_TEXT].tolist() == ["<first_name>Alice</first_name>", "nothing sensitive"]
    assert result.failed_records[0] == previous[0]
    assert [(failure.record_id, failure.step) for failure in result.failed_records[1:]] == [
        ("bad", "entity-finalization")
    ]
    assert "malformed entities" in result.failed_records[1].reason
    assert "SecretName" not in result.failed_records[1].reason
    assert previous == original.failed_records
    assert len(previous) == 1
    assert frame[source_column].iloc[1] == malformed


@pytest.mark.parametrize("mode", ["run", "preview"])
@pytest.mark.parametrize("all_malformed", [False, True])
def test_legacy_malformed_payloads_never_pass_through_redaction(
    stub_input: AnonymizerInput, mode: str, all_malformed: bool
) -> None:
    valid = {"entities": [{"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5}]}
    frame = pd.DataFrame(
        {
            COL_TEXT: ["Alice", "SecretName"],
            COL_FINAL_ENTITIES: ["{not json" if all_malformed else valid, "{not json"],
            RECORD_ID_COLUMN: ["first", "second"],
        }
    )
    detector = _Replay040DetectionWorkflow(EntityDetectionResult(dataframe=frame, failed_records=[]))
    anonymizer = Anonymizer(detection_workflow=cast(EntityDetectionWorkflow, detector))
    result = getattr(anonymizer, mode)(config=AnonymizerConfig(replace=Redact()), data=stub_input)
    assert result.dataframe["text_replaced"].tolist() == ([] if all_malformed else ["[REDACTED_FIRST_NAME]"])
    assert [failure.record_id for failure in result.failed_records] == (
        ["first", "second"] if all_malformed else ["second"]
    )
    assert all(failure.step == "entity-finalization" for failure in result.failed_records)
    assert "SecretName" not in str(result.failed_records)


def test_legacy_malformed_payload_failure_falls_back_to_dataframe_index() -> None:
    frame = pd.DataFrame({COL_TEXT: ["SecretName"], COL_FINAL_ENTITIES: ["{not json"]}, index=pd.Index([42]))
    result = _finalize_legacy_detection_result(EntityDetectionResult(dataframe=frame, failed_records=[]), Detect())
    assert result.dataframe.empty
    assert result.failed_records[0].record_id == "42"


@pytest.mark.parametrize("is_rewrite", [False, True])
def test_evaluate_preserves_prior_failures_without_duplicating_entries(
    stub_input: AnonymizerInput, is_rewrite: bool
) -> None:
    anonymizer, _, replace_runner, rewrite_runner = _make_anonymizer()
    config = AnonymizerConfig(rewrite=Rewrite()) if is_rewrite else AnonymizerConfig(replace=Redact())
    original = anonymizer.run(config=config, data=stub_input)
    prior = FailedRecord(record_id="r1", step="detection", reason="Parse failed")
    current = FailedRecord(record_id="r2", step="judge", reason="Timeout")
    original.failed_records = [prior]
    if is_rewrite:
        rewrite_runner.evaluate.return_value = RewriteResult(
            dataframe=rewrite_runner.run.return_value.dataframe, failed_records=[prior, current]
        )
    else:
        replace_runner.evaluate.return_value = ReplacementResult(
            dataframe=replace_runner.run.return_value.dataframe, failed_records=[prior, current]
        )
    evaluated = anonymizer.evaluate(original)
    assert evaluated.failed_records == [prior, current]
    assert original.failed_records == [prior]
    repeated = anonymizer.evaluate(evaluated)
    assert repeated.failed_records == [prior, current]


@pytest.mark.parametrize("strategy", [Redact(), Substitute(), Hash(), Annotate()])
def test_run_saves_only_applicable_model_assignments(stub_input: AnonymizerInput, strategy: object) -> None:
    anonymizer, _, _, _ = _make_anonymizer()
    config = AnonymizerConfig.model_validate({"replace": strategy})
    result = anonymizer.run(config=config, data=stub_input)
    tasks = {entry["task"] for entry in result.model_metadata}
    assert {"Entity detection", "Entity validation", "Entity augmentation"} <= tasks
    assert ("Replacement generation" in tasks) == isinstance(strategy, Substitute)
    assert "Repair (when needed)" not in tasks
    assert all(entry["model"] != "Unknown" and entry["provider"] != "Unknown" for entry in result.model_metadata)
    assert all(
        set(entry) == {"phase", "group", "task", "alias", "model", "provider"} for entry in result.model_metadata
    )


def test_model_metadata_preserves_original_run_and_updates_only_evaluation_roles(stub_input: AnonymizerInput) -> None:
    anonymizer, _, runner, _ = _make_anonymizer()
    original = anonymizer.preview(config=AnonymizerConfig(replace=Redact()), data=stub_input)
    saved = [dict(entry) for entry in original.model_metadata]
    for model in anonymizer._model_configs:
        model.model = "new-model-for-evaluation"
    runner.evaluate.return_value = ReplacementResult(dataframe=runner.run.return_value.dataframe, failed_records=[])
    evaluated = anonymizer.evaluate(original)
    assert [entry for entry in evaluated.model_metadata if entry["phase"] == "run"] == saved
    assert all(
        entry["model"] == "new-model-for-evaluation"
        for entry in evaluated.model_metadata
        if entry["phase"] == "evaluate"
    )
    assert original.model_metadata == saved
    repeated = anonymizer.evaluate(evaluated)
    assert repeated.model_metadata == evaluated.model_metadata


def test_rewrite_model_metadata_omits_disabled_repair(stub_input: AnonymizerInput) -> None:
    anonymizer, _, _, _ = _make_anonymizer()
    result = anonymizer.run(config=AnonymizerConfig(rewrite=Rewrite(max_repair_iterations=0)), data=stub_input)
    tasks = {entry["task"] for entry in result.model_metadata}
    assert {"Rewriting", "QA generation", "Privacy / quality QA evaluation", "Latent detection"} <= tasks
    assert "Repair (when needed)" not in tasks


@pytest.mark.parametrize("is_rewrite", [False, True])
def test_batch_settings_snapshot_preserves_run_values_through_evaluation(
    stub_input: AnonymizerInput, is_rewrite: bool
) -> None:
    anonymizer, _, replace_runner, rewrite_runner = _make_anonymizer()
    config = (
        AnonymizerConfig(detect=Detect(validation_max_entities_per_call=17), rewrite=Rewrite(privacy_qa_batch_size=2))
        if is_rewrite
        else AnonymizerConfig(detect=Detect(validation_max_entities_per_call=17), replace=Redact())
    )
    original = anonymizer.preview(config=config, data=stub_input)
    assert original.execution_settings["validation_max_entities_per_call"] == 17
    config.detect.validation_max_entities_per_call = 99
    if is_rewrite:
        assert original.execution_settings["privacy_qa_batch_size"] == 2
        rewrite_runner.evaluate.return_value = RewriteResult(
            dataframe=rewrite_runner.run.return_value.dataframe, failed_records=[]
        )
    else:
        replace_runner.evaluate.return_value = ReplacementResult(
            dataframe=replace_runner.run.return_value.dataframe, failed_records=[]
        )
    evaluated = anonymizer.evaluate(
        original, config=EvaluateConfig(compute_privacy_inference=not is_rewrite, privacy_qa_batch_size=None)
    )
    assert evaluated.execution_settings["validation_max_entities_per_call"] == 17
    assert evaluated.execution_settings["privacy_qa_batch_size"] == (2 if is_rewrite else None)
    if not is_rewrite:
        assert "privacy_qa_batch_size" not in original.execution_settings


@pytest.mark.parametrize("is_rewrite", [False, True])
@pytest.mark.parametrize("choice", [None, False, True])
def test_inference_mode_defaults_and_explicit_overrides(
    stub_input: AnonymizerInput, is_rewrite: bool, choice: bool | None
) -> None:
    anonymizer, _, replace_runner, rewrite_runner = _make_anonymizer()
    original = anonymizer.run(
        config=AnonymizerConfig(rewrite=Rewrite()) if is_rewrite else AnonymizerConfig(replace=Redact()),
        data=stub_input,
    )
    if is_rewrite:
        rewrite_runner.evaluate.return_value = RewriteResult(
            dataframe=rewrite_runner.run.return_value.dataframe, failed_records=[]
        )
    else:
        replace_runner.evaluate.return_value = ReplacementResult(
            dataframe=replace_runner.run.return_value.dataframe, failed_records=[]
        )
    expected = is_rewrite if choice is None else choice
    evaluated = (
        anonymizer.evaluate(original, config=EvaluateConfig(compute_privacy_inference=choice))
        if choice is not None
        else anonymizer.evaluate(original)
    )
    assert evaluated.privacy_inference_enabled is expected
    document = evaluated._evaluation_report_html()
    assert ("Privacy Inference Summary" in document) is expected
    assert ("Privacy Inference Issues" in document) is expected
    assert "Privacy &amp; Quality Judge Summary" in document
    assert "Privacy &amp; Quality Judge Issues" in document
    if is_rewrite:
        assert "compute_privacy_inference" not in rewrite_runner.evaluate.call_args.kwargs
    else:
        assert replace_runner.evaluate.call_args.kwargs["compute_privacy_inference"] is expected


@pytest.mark.parametrize("strict", [False, True])
def test_strict_entity_protection_is_saved_for_report(stub_input: AnonymizerInput, strict: bool) -> None:
    anonymizer, _, _, rewrite_runner = _make_anonymizer()
    config = AnonymizerConfig(rewrite=Rewrite(strict_entity_protection=strict))
    original = anonymizer.preview(config=config, data=stub_input)
    assert original.execution_settings["strict_entity_protection"] is strict
    assert config.rewrite is not None
    config.rewrite.strict_entity_protection = not strict
    rewrite_runner.evaluate.return_value = RewriteResult(
        dataframe=rewrite_runner.run.return_value.dataframe, failed_records=[]
    )
    evaluated = anonymizer.evaluate(original)
    assert evaluated.execution_settings["strict_entity_protection"] is strict


def test_run_warning_metadata_survives_preview_and_repeated_evaluation(stub_input: AnonymizerInput) -> None:
    from anonymizer.engine import constants as cols

    anonymizer, detector, runner, _ = _make_anonymizer()
    detector.run.return_value.dataframe[cols.COL_AUGMENTATION_ATTEMPTS] = [
        {
            "attempts": [
                {"attempt_index": 0, "failures": [{"category": "non_verbatim_context"}]},
            ]
        }
    ]
    runner.run.return_value.dataframe[cols.COL_REPLACEMENT_APPLICATION] = [
        {"skipped_span_count": 2, "skipped_span_label_counts": {"age": 2}}
    ]
    original = anonymizer.preview(config=AnonymizerConfig(replace=Redact()), data=stub_input)
    assert [event["code"] for event in original.warning_metadata["run"]] == ["augmentation_grounding", "skipped_spans"]
    frame = runner.run.return_value.dataframe.copy()
    frame[cols.COL_ENTITY_COVERAGE] = [None]
    runner.evaluate.return_value = ReplacementResult(dataframe=frame, failed_records=[])
    evaluated = anonymizer.evaluate(original)
    assert evaluated.warning_metadata["run"] == original.warning_metadata["run"]
    assert evaluated.warning_metadata["evaluate"][0]["code"] == "judge_unavailable:Entity coverage"
    repeated = anonymizer.evaluate(evaluated)
    assert repeated.warning_metadata == evaluated.warning_metadata
    assert "evaluate" not in original.warning_metadata


@pytest.mark.parametrize("preview", [True, False])
def test_execution_timings_survive_evaluation_and_are_refreshed(stub_input: AnonymizerInput, preview: bool) -> None:
    anonymizer, _, runner, _ = _make_anonymizer()
    config = AnonymizerConfig(replace=Redact())
    original = (
        anonymizer.preview(config=config, data=stub_input)
        if preview
        else anonymizer.run(config=config, data=stub_input)
    )
    assert original.execution_timings["run"]["Total detection"] is not None
    assert original.execution_timings["run"]["Redact replacement"] is not None
    assert original.execution_timings["run"]["Total elapsed"] is not None
    runner.evaluate.return_value = ReplacementResult(dataframe=original.trace_dataframe.copy(), failed_records=[])
    evaluated = anonymizer.evaluate(original)
    assert evaluated.execution_timings["run"] == original.execution_timings["run"]
    assert evaluated.execution_timings["evaluate"]["Total elapsed"] is not None
    evaluated.execution_timings["evaluate"]["Stale task"] = 10.0
    repeated = anonymizer.evaluate(evaluated)
    assert "Stale task" not in repeated.execution_timings["evaluate"]
    assert "evaluate" not in original.execution_timings


@pytest.mark.parametrize("preview", [False, True])
def test_leave_as_is_display_choice_defaults_off_and_refreshes_on_evaluation(
    stub_input: AnonymizerInput, preview: bool
) -> None:
    anonymizer, _, _, runner = _make_anonymizer()
    config = AnonymizerConfig(rewrite=Rewrite())
    original = (
        anonymizer.preview(config=config, data=stub_input)
        if preview
        else anonymizer.run(config=config, data=stub_input)
    )
    runner.evaluate.return_value = RewriteResult(dataframe=runner.run.return_value.dataframe, failed_records=[])
    assert original.show_leave_as_is is False
    default = anonymizer.evaluate(original)
    assert default.show_leave_as_is is False
    enabled = anonymizer.evaluate(original, config=EvaluateConfig(show_leave_as_is=True))
    assert enabled.show_leave_as_is is True
    assert original.show_leave_as_is is False
    assert "show_leave_as_is" not in runner.evaluate.call_args.kwargs
    disabled = anonymizer.evaluate(enabled)
    assert disabled.show_leave_as_is is False
    assert enabled.show_leave_as_is is True
