# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import logging
import sys
from collections.abc import Callable, Generator
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pandas as pd
import pytest
from data_designer.config.models import ModelConfig

from anonymizer.config.anonymizer_config import AnonymizerConfig
from anonymizer.config.models import (
    DetectionModelSelection,
    EvaluateModelSelection,
    ModelSelection,
    ReplaceModelSelection,
    RewriteModelSelection,
)
from anonymizer.config.options import RunContext
from anonymizer.config.replace_strategies import Redact
from anonymizer.engine.constants import COL_FINAL_ENTITIES, COL_TEXT
from anonymizer.engine.detection.decision.client import SystemOneClient
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.ndd.adapter import WorkflowRunResult
from anonymizer.engine.ndd.model_loader import load_default_model_selection
from anonymizer.engine.replace.replace_runner import ReplacementResult
from anonymizer.engine.rewrite.rewrite_workflow import RewriteResult


def positional_run_result(dataframe: pd.DataFrame, failed_records: list) -> WorkflowRunResult:
    """An adapter result that reports one source position per returned row, in input order."""
    return WorkflowRunResult(
        dataframe=dataframe, failed_records=failed_records, source_positions=tuple(range(len(dataframe)))
    )


async def _keep_every_candidate(self: SystemOneClient, http: object, *, state: dict, questions: dict) -> dict:
    """Keep every candidate with its proposed label (what an empty LLM validator reply used to mean)."""
    answers: dict = {}
    for name, question in questions.items():
        if question.get("type") == "noul":
            answers[name] = {"type": "noul", "noul": 1.0}
        else:
            answers[name] = {"type": "choice", "probabilities": {state["detector_label"]: 1.0}}
    return answers


@pytest.fixture(autouse=True)
def _fake_decision_model(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """No test reaches a real decision-model endpoint; tests that script one pass their own client or opt out."""
    if request.node.get_closest_marker("real_decision_client") is None:
        monkeypatch.setattr(SystemOneClient, "decide", _keep_every_candidate)


def stub_run_with_detection(runner: Mock) -> None:
    """Make ``run_with_detection`` call the detector it is given, then return ``runner.run.return_value``.

    The returned result carries the detection's failures before the stub's own, as the real method's do.
    """

    def run_with_detection(
        dataframe: pd.DataFrame, *, detect: Callable[[pd.DataFrame], DetectionFrame], **_: object
    ) -> ReplacementResult | RewriteResult:
        detection = detect(dataframe)
        result = runner.run.return_value
        return replace(result, failed_records=[*detection.failed_records, *result.failed_records], detection=detection)

    runner.run_with_detection.side_effect = run_with_detection


@pytest.fixture
def load_tool() -> Callable[..., ModuleType]:
    """Load a Python tool module with isolated module state."""

    def loader(
        module_name: str,
        path: Path,
        *,
        additional_paths: tuple[Path, ...] = (),
    ) -> ModuleType:
        spec = importlib.util.spec_from_file_location(module_name, path)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        for import_path in (*additional_paths, path.parent):
            sys.path.insert(0, str(import_path))
        spec.loader.exec_module(module)
        return module

    return loader


@pytest.fixture(autouse=True)
def _caplog_for_anonymizer(caplog: pytest.LogCaptureFixture) -> Generator[None]:
    """Ensure caplog captures from the anonymizer logger (propagate=False)."""
    anon_logger = logging.getLogger("anonymizer")
    anon_logger.addHandler(caplog.handler)
    yield
    anon_logger.removeHandler(caplog.handler)


@pytest.fixture(autouse=True)
def _isolate_telemetry_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep telemetry quiet and deterministic in unit tests.

    - Disable emission by default. Tests that exercise the emit path can opt in
      by setting NEMO_TELEMETRY_ENABLED=true via their own monkeypatch.
    - Clear NEMO_DEPLOYMENT_TYPE, NEMO_SESSION_PREFIX, and NEMO_TELEMETRY_ENDPOINT
      so tests don't inherit values from the developer's shell.
    """
    monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "false")
    monkeypatch.delenv("NEMO_DEPLOYMENT_TYPE", raising=False)
    monkeypatch.delenv("NEMO_SESSION_PREFIX", raising=False)
    monkeypatch.delenv("NEMO_TELEMETRY_ENDPOINT", raising=False)


@pytest.fixture
def stub_detector_model_configs() -> list[ModelConfig]:
    """Model configs with the GLiNER PII detector alias and the default decision-model alias."""
    return [
        ModelConfig(alias="gliner-pii-detector", model="nvidia/nemotron-pii", provider="stub"),
        ModelConfig(alias="pplx-decider", model="perplexity/pplx-decider-v1.2", provider="stub"),
    ]


@pytest.fixture
def stub_model_configs() -> list[ModelConfig]:
    """Generic model configs for workflows that don't care about the alias."""
    return [ModelConfig(alias="stub-model", model="stub-model", provider="stub")]


@pytest.fixture
def stub_known_model_configs() -> list[ModelConfig]:
    """Minimal model pool for alias validation tests."""
    return [ModelConfig(alias="known", model="some/model", provider="stub")]


@pytest.fixture
def stub_detection_model_selection() -> DetectionModelSelection:
    return load_default_model_selection().detection


@pytest.fixture
def stub_replace_model_selection() -> ReplaceModelSelection:
    return load_default_model_selection().replace


@pytest.fixture
def stub_rewrite_model_selection() -> RewriteModelSelection:
    return load_default_model_selection().rewrite


@pytest.fixture
def stub_evaluate_model_selection() -> EvaluateModelSelection:
    return load_default_model_selection().evaluate


@pytest.fixture
def stub_slim_model_selection() -> ModelSelection:
    """Selection model where every role points to the same known alias."""
    return ModelSelection(
        detection=DetectionModelSelection(
            entity_detector="known",
            entity_decider="known",
            entity_augmenter="known",
            latent_detector="known",
        ),
        replace=ReplaceModelSelection(replacement_generator="known"),
        rewrite=RewriteModelSelection(
            domain_classifier="known",
            entity_classifier="known",
            disposition_analyzer="known",
            meaning_extractor="known",
            qa_generator="known",
            rewriter="known",
            evaluator="known",
            repairer="known",
        ),
        evaluate=EvaluateModelSelection(
            entity_coverage_judge="known",
            detection_validity_judge="known",
            replace_type_fidelity_judge="known",
            replace_relational_consistency_judge="known",
            replace_attribute_fidelity_judge="known",
            rewrite_judge="known",
        ),
    )


def detection_context(
    model_configs: list[ModelConfig],
    detection: DetectionModelSelection,
    *,
    data_summary: str | None = None,
    preview_num_records: int | None = None,
) -> RunContext:
    """A RunContext for calling a detection workflow directly, with `detection` as the detection models."""
    models = load_default_model_selection().model_copy(update={"detection": detection})
    return RunContext(
        model_configs=tuple(model_configs),
        models=models,
        data_summary=data_summary,
        preview_num_records=preview_num_records,
    )


@pytest.fixture
def stub_anonymizer_config() -> AnonymizerConfig:
    """Minimal valid config using Redact (no LLM needed)."""
    return AnonymizerConfig(replace=Redact())


@pytest.fixture
def stub_dataframe() -> pd.DataFrame:
    """Single-row text DataFrame matching stub_entities positions."""
    return pd.DataFrame({COL_TEXT: ["Alice works at Acme"]})


@pytest.fixture
def stub_entities() -> list[dict]:
    """Detected entity dicts — the common shape after detection."""
    return [
        {"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5},
        {"value": "Acme", "label": "organization", "start_position": 15, "end_position": 19},
    ]


@pytest.fixture
def stub_dataframe_with_entities(stub_dataframe: pd.DataFrame, stub_entities: list[dict]) -> pd.DataFrame:
    """DataFrame with text + detected entities — canonical dict-wrapped shape from detection."""
    df = stub_dataframe.copy()
    df[COL_FINAL_ENTITIES] = [{"entities": stub_entities}]
    return df
