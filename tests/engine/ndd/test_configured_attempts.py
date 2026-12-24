# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real DD columns and workflow scheduling. Only the provider client is scripted."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import pytest
from data_designer.config.column_configs import CustomColumnConfig, LLMTextColumnConfig
from data_designer.config.custom_column import custom_column_generator
from data_designer.config.models import ModelConfig, ModelProvider
from data_designer.engine.column_generators.utils.errors import CustomColumnGenerationError
from data_designer.engine.models.clients import factory
from data_designer.engine.models.clients.types import ChatCompletionRequest, ChatCompletionResponse
from data_designer.engine.models.errors import ModelAuthenticationError, ModelRateLimitError, ModelTimeoutError

from anonymizer.config.models import EvaluateModelSelection
from anonymizer.config.replace_strategies import Substitute
from anonymizer.engine.constants import (
    COL_ENTITIES_BY_VALUE,
    COL_QUALITY_QA,
    COL_RAW_DETECTED,
    COL_RELATIONAL_CONSISTENCY_VALID,
    COL_REWRITTEN_TEXT,
    COL_TEXT,
    COL_TYPE_FIDELITY_VALID,
    RECORD_ID_COLUMN,
    _jinja,
)
from anonymizer.engine.detection.augmentation import reply_char_limit
from anonymizer.engine.errors import AnonymizerWorkflowError
from anonymizer.engine.evaluation.replace.attribute_fidelity_judge import AttributeFidelityJudgeWorkflow
from anonymizer.engine.evaluation.replace.relational_consistency_judge import RelationalConsistencyJudgeWorkflow
from anonymizer.engine.evaluation.replace.type_fidelity_judge import TypeFidelityJudgeWorkflow
from anonymizer.engine.ndd import adapter
from anonymizer.engine.ndd.adapter import configured_max_tokens, effective_max_tokens
from anonymizer.engine.ndd.context_budget import DeploymentBudget, RequestSize, deployment_budgets
from anonymizer.engine.ndd.model_loader import load_default_model_selection
from anonymizer.engine.replace.replace_runner import ReplacementWorkflow
from anonymizer.engine.rewrite.entity_classification import EntityClassificationWorkflow
from anonymizer.engine.rewrite.rewrite_workflow import RewriteWorkflow
from anonymizer.measurement import MeasurementConfig, configured_measurement_session
from tests.engine import test_malformed_model_reply as rewrite
from tests.engine import test_replace_judge_failure as judge
from tests.scripted_models import OTHER_TEXT, PROVIDER, ScriptedClient, model


@contextmanager
def _trace(path: Path, enabled: bool, sent: Counter[str]) -> Generator[None]:
    if not enabled:
        yield
        return
    traces = path / "messages.jsonl"
    config = MeasurementConfig(output_path=path / "metrics.jsonl", dd_trace="all_messages", dd_trace_path=traces)
    with configured_measurement_session(config):
        yield
    events = [json.loads(line) for line in traces.read_text().splitlines()] if traces.exists() else []
    assert Counter(row["model_alias"] for row in events) == sent
    recorded = Counter()
    for line in Path(config.output_path).read_text().splitlines():
        for alias, stats in (json.loads(line).get("model_usage") or {}).items():
            recorded[alias] += stats["request_usage"]["total_requests"]
    assert recorded == sent


@pytest.mark.parametrize("trace", [False, True])
@pytest.mark.parametrize("workflow", [rewrite._StagedLoop, rewrite._CombinedLoop])
@pytest.mark.parametrize("block_repair", [False, True])
def test_evaluation_and_repair_each_check_their_own_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workflow: type[RewriteWorkflow], trace: bool, block_repair: bool
) -> None:
    sent: Counter[str] = Counter()
    observed: list[RequestSize] = []
    script = {
        "privacy": [rewrite._LEAK],
        "repair": ["malformed", json.dumps({"rewritten_text": rewrite._REPAIRED_TEXT})],
    }
    calls: dict[str, int] = defaultdict(int)

    class Client(rewrite._RepairClient):
        def _response(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
            sent[self._alias] += 1
            return super()._response(request)

    monkeypatch.setattr(factory, "create_model_client", lambda config, *a, **kw: Client(config.alias, script, calls))
    contract = DeploymentBudget(window=15, reply_tokens=5, count_payload=lambda body: 10, observe=observed.append)
    budgets = {rewrite._EVALUATOR: contract, rewrite._REPAIRER: contract}
    if block_repair:
        budgets[rewrite._REPAIRER] = DeploymentBudget(14, lambda r: 10, 5, observe=observed.append)
    with _trace(tmp_path, trace, sent), deployment_budgets(budgets):
        result = rewrite._anonymizer_run(tmp_path, workflow, max_repair_iterations=1)
    if block_repair:
        assert len(result.failed_records) == 1 and "context width" in result.failed_records[0].reason
        assert len(result.dataframe) == 1 and result.outcome(0).qualification == "met"
        assert result.dataframe.iloc[0]["text_rewritten"] == OTHER_TEXT
        assert [event.alias for event in observed if not event.fits] == [rewrite._REPAIRER]
        assert rewrite._REPAIRER not in sent
        assert Counter(event.alias for event in observed if event.fits) == sent
        return
    assert not result.failed_records and result.outcome(0).qualification == "not_met"
    assert result.outcome(1).qualification == "met"
    assert sent[rewrite._REPAIRER] == 2 and sent[rewrite._EVALUATOR] > 0
    assert all(event.fits for event in observed)
    assert Counter(event.alias for event in observed) == sent


@pytest.mark.parametrize("trace", [False, True])
@pytest.mark.parametrize("block_all", [False, True])
def test_refused_rewrite_preserves_only_the_rows_that_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trace: bool, block_all: bool
) -> None:
    sent: Counter[str] = Counter()
    observed: list[RequestSize] = []

    class Client(ScriptedClient):
        def _response(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
            sent[self._alias] += 1
            return super()._response(request)

    monkeypatch.setattr(
        factory, "create_model_client", lambda config, *a, **kw: Client(config.alias, {}, defaultdict(int))
    )
    contract = DeploymentBudget(
        15, lambda r: 10 if not block_all and OTHER_TEXT in str(r.messages) else 11, 5, observe=observed.append
    )
    with _trace(tmp_path, trace, sent), deployment_budgets({rewrite._REWRITER: contract}):
        result = rewrite._rewrite(tmp_path)
    if block_all:
        assert result.dataframe.empty and len(result.failed_records) == 2
        assert all("context width" in failure.reason for failure in result.failed_records)
        assert not sent and [s.fits for s in observed] == [False, False]
        return
    assert result.dataframe[COL_REWRITTEN_TEXT].tolist() == [OTHER_TEXT]
    assert len(result.failed_records) == 1 and "context width" in result.failed_records[0].reason
    assert sent == {rewrite._REWRITER: 1}
    assert Counter(s.fits for s in observed) == {True: 1, False: 1}


@pytest.mark.parametrize("trace", [False, True])
def test_sync_label_classifier_refusal_uses_no_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trace: bool
) -> None:
    selection = load_default_model_selection().rewrite
    alias = selection.entity_classifier
    observed: list[RequestSize] = []
    sent: Counter[str] = Counter()

    class Client(ScriptedClient):
        def _response(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
            sent[self._alias] += 1
            raise AssertionError

    monkeypatch.setattr(
        factory, "create_model_client", lambda config, *a, **kw: Client(config.alias, {}, defaultdict(int))
    )
    cells = {"entities_by_value": [{"value": "A", "labels": ["custom_id"]}]}
    contract = DeploymentBudget(15, lambda r: 11, 5, observe=observed.append)
    with _trace(tmp_path, trace, sent), deployment_budgets({alias: contract}), pytest.raises(AnonymizerWorkflowError):
        EntityClassificationWorkflow().classify_dataset(
            pd.DataFrame({COL_ENTITIES_BY_VALUE: [cells]}),
            adapter=rewrite._adapter(tmp_path),
            model_configs=[model(alias)],
            selected_models=selection,
        )
    assert not sent
    assert [(s.alias, s.fits) for s in observed] == [(alias, False)]


@pytest.mark.parametrize("trace", [False, True])
def test_judge_alias_limits_are_independent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trace: bool) -> None:
    sent: Counter[str] = Counter()
    observed: list[RequestSize] = []

    class Client(judge._ScriptedClient):
        def _response(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
            sent[self._alias] += 1
            return super()._response(request)

    monkeypatch.setattr(factory, "create_model_client", lambda config, *a, **kw: Client(config.alias))
    adapter = rewrite._adapter(tmp_path)
    runner = ReplacementWorkflow(
        type_fidelity_judge=TypeFidelityJudgeWorkflow(adapter=adapter),
        relational_consistency_judge=RelationalConsistencyJudgeWorkflow(adapter=adapter),
        attribute_fidelity_judge=AttributeFidelityJudgeWorkflow(adapter=adapter),
        adapter=adapter,
    )
    rows = pd.DataFrame(
        [judge._row("Alice", "Northwind", "Maya", "NovaCorp"), judge._row("Bob", "Contoso", "Liam", "Globex")]
    )
    aliases = list(judge._ROLES.values())
    contracts = {a: DeploymentBudget(15, lambda r: 10, 5, observe=observed.append) for a in aliases}
    contracts["s-relational"] = DeploymentBudget(
        15, lambda r: 11 if "Northwind" in str(r.messages) else 10, 5, observe=observed.append
    )
    with _trace(tmp_path, trace, sent), deployment_budgets(contracts):
        result = runner.evaluate(
            rows,
            replace_method=Substitute(),
            model_configs=[model(a) for a in aliases],
            selected_models=EvaluateModelSelection(**judge._ROLES),
        )
    assert len(result.failed_records) == 1
    assert result.dataframe.iloc[0][COL_RELATIONAL_CONSISTENCY_VALID] is None
    assert result.dataframe.iloc[0][COL_TYPE_FIDELITY_VALID]
    assert result.dataframe.iloc[1][COL_RELATIONAL_CONSISTENCY_VALID]
    assert Counter(s.alias for s in observed if s.fits) == sent
    assert [s.alias for s in observed if not s.fits] == ["s-relational"]


@pytest.mark.parametrize(
    ("provider", "api", "limit"),
    [
        (PROVIDER, "chat-completions", None),
        (PROVIDER.model_copy(update={"provider_type": "anthropic"}), "chat-completions", 4096),
        (
            PROVIDER.model_copy(
                update={"endpoint": "https://api.openai.com/v1", "extra_body": {"max_completion_tokens": 8}}
            ),
            "chat-completions",
            8,
        ),
        (PROVIDER.model_copy(update={"extra_body": {"max_tokens": 27}}), "responses", 27),
    ],
)
def test_diagnostic_limit_uses_static_adapter_fields_only(
    monkeypatch: pytest.MonkeyPatch,
    provider: ModelProvider,
    api: Literal["chat-completions", "responses"],
    limit: int | None,
) -> None:
    config = ModelConfig(alias="test", model="test", provider=provider.name, api=api)
    monkeypatch.setattr(
        type(config.inference_parameters), "generate_kwargs", property(lambda _: pytest.fail("sampled"))
    )
    assert effective_max_tokens(config, provider) == limit
    expected = 27 if api == "responses" else None
    assert configured_max_tokens(config, provider) == expected
    assert reply_char_limit(configured_max_tokens(config, provider)) == reply_char_limit(expected)


def test_default_success_does_no_guard_or_diagnostic_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alias = rewrite._REWRITER
    script = {alias: [json.dumps({"rewritten_text": "A purchase happened."})]}
    monkeypatch.setattr(
        factory, "create_model_client", lambda cfg, *a, **kw: ScriptedClient(cfg.alias, script, defaultdict(int))
    )
    monkeypatch.setattr(adapter, "install_guard", lambda *args: pytest.fail("registered a guard"))
    monkeypatch.setattr(adapter, "resolve_payload", lambda *args: pytest.fail("prepared a diagnostic payload"))
    result = rewrite._rewrite(tmp_path)
    assert result.dataframe[COL_REWRITTEN_TEXT].tolist() == ["A purchase happened.", OTHER_TEXT]


@pytest.mark.parametrize("configured", [True, False])
def test_shared_alias_private_and_native_trace_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configured: bool
) -> None:
    @custom_column_generator(required_columns=[COL_TEXT], model_aliases=["alias"])
    def private(row: dict[str, Any], generator_params: Any, models: dict[str, Any]) -> dict[str, str]:
        models["alias"].generate("private prompt")
        return {**row, COL_QUALITY_QA: "ok"}

    sent: Counter[str] = Counter()
    observed: list[RequestSize] = []
    monkeypatch.setattr(
        factory, "create_model_client", lambda cfg, *a, **kw: ScriptedClient(cfg.alias, {"alias": ["ok"]}, sent)
    )
    contract = DeploymentBudget(15, lambda r: 10, 5, observe=observed.append)
    with _trace(tmp_path, True, sent), deployment_budgets({"alias": contract} if configured else {}):
        result = rewrite._adapter(tmp_path).run_workflow(
            pd.DataFrame({COL_TEXT: ["input"], RECORD_ID_COLUMN: ["0"]}),
            columns=[
                CustomColumnConfig(name=COL_QUALITY_QA, generator_function=private),
                LLMTextColumnConfig(name=COL_RAW_DETECTED, prompt=_jinja(COL_TEXT), model_alias="alias"),
            ],
            model_configs=[model("alias")],
            workflow_name="mixed",
            preview_num_records=1,
        )
    assert not result.failed_records and sent == {"alias": 2}
    assert len(observed) == (2 if configured else 0)
    events = [json.loads(line) for line in (tmp_path / "messages.jsonl").read_text().splitlines()]
    assert {event["column_name"]: event["trace_source"] for event in events} == {
        COL_QUALITY_QA: "anonymizer_private_model_facade",
        COL_RAW_DETECTED: "data_designer_column",
    }


@pytest.mark.parametrize("cause", [ModelAuthenticationError, ModelRateLimitError, ModelTimeoutError, ValueError])
def test_custom_column_provider_errors_keep_the_workflow_failure(cause: type[Exception]) -> None:
    from tests.engine.ndd.test_failed_record_reasons import _WIDTH_TRACE_ERROR, _all_rows_dropped

    error, builder = _all_rows_dropped([_WIDTH_TRACE_ERROR])
    wrapper = CustomColumnGenerationError("repair")
    wrapper.__cause__ = cause(_WIDTH_TRACE_ERROR)
    error.__cause__ = builder.first_non_retryable_error = wrapper
    assert adapter._every_row_dropped(error, builder, record_count=1, buffer_size=1) is None
