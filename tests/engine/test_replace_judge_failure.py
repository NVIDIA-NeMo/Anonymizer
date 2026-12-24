# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One replace judge's unparseable response through the real DataDesigner run and model facade.

Only the HTTP client is scripted. The failing judge must not blank the other judges' scores for that row.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from data_designer.config.models import ModelConfig, ModelProvider
from data_designer.engine.models.clients import factory as client_factory
from data_designer.engine.models.clients.types import AssistantMessage, ChatCompletionRequest, ChatCompletionResponse
from data_designer.interface.data_designer import DataDesigner

from anonymizer.config.models import EvaluateModelSelection
from anonymizer.config.replace_strategies import Substitute
from anonymizer.engine.constants import (
    COL_ATTRIBUTE_FIDELITY_VALID,
    COL_ENTITIES_BY_VALUE,
    COL_ENTITY_COVERAGE,
    COL_FINAL_ENTITIES,
    COL_RELATIONAL_CONSISTENCY_VALID,
    COL_REPLACED_TEXT,
    COL_REPLACEMENT_MAP,
    COL_TEXT,
    COL_TYPE_FIDELITY_VALID,
)
from anonymizer.engine.evaluation.replace.attribute_fidelity_judge import AttributeFidelityJudgeWorkflow
from anonymizer.engine.evaluation.replace.relational_consistency_judge import RelationalConsistencyJudgeWorkflow
from anonymizer.engine.evaluation.replace.type_fidelity_judge import TypeFidelityJudgeWorkflow
from anonymizer.engine.graph_core.span import Span
from anonymizer.engine.ndd.adapter import NddAdapter
from anonymizer.engine.replace.replace_runner import ReplacementWorkflow

_PROVIDER = ModelProvider(name="scripted", endpoint="http://scripted.invalid/v1", api_key="unused")
_ROLES = {
    "entity_coverage_judge": "s-coverage",
    "detection_validity_judge": "s-detection",
    "replace_type_fidelity_judge": "s-type",
    "replace_relational_consistency_judge": "s-relational",
    "replace_attribute_fidelity_judge": "s-attribute",
    "rewrite_judge": "s-rewrite",
}
_GOOD = {
    "s-coverage": {"candidate_entities": []},
    "s-type": {"all_valid": True, "invalid_replacements": []},
    "s-relational": {"all_consistent": True, "relations": []},
    "s-attribute": {"all_valid": True, "entities": []},
}
_BAD_ROW_MARK = "Northwind"  # only row 0 contains it


class _ScriptedClient:
    """Well-formed judge responses, except prose from the relational judge for row 0 on every attempt."""

    def __init__(self, alias: str) -> None:
        self._alias = alias

    def _response(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        if self._alias == "s-relational" and _BAD_ROW_MARK in json.dumps(request.messages, default=str):
            content = "I think the relations look fine overall."
        else:
            content = "```json\n" + json.dumps(_GOOD[self._alias]) + "\n```"
        return ChatCompletionResponse(message=AssistantMessage(content=content))

    def completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        return self._response(request)

    async def acompletion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        return self._response(request)

    def supports_chat_completion(self) -> bool:
        return True

    def close(self) -> None:
        return None

    async def aclose(self) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(name)


def _row(person: str, org: str, sub_person: str, sub_org: str) -> dict[str, Any]:
    return {
        COL_TEXT: f"{person} works at {org}.",
        COL_FINAL_ENTITIES: {
            "entities": [
                {"value": person, "label": "first_name", "start_position": 0, "end_position": len(person)},
                {
                    "value": org,
                    "label": "organization",
                    "start_position": len(person) + 10,
                    "end_position": len(person) + 10 + len(org),
                },
            ]
        },
        COL_REPLACED_TEXT: f"{sub_person} works at {sub_org}.",
        COL_REPLACEMENT_MAP: {
            "replacements": [
                {"original": person, "label": "first_name", "synthetic": sub_person},
                {"original": org, "label": "organization", "synthetic": sub_org},
            ]
        },
        COL_ENTITIES_BY_VALUE: {
            "entities_by_value": [
                {"value": person, "labels": ["first_name"]},
                {"value": org, "labels": ["organization"]},
            ]
        },
    }


def test_one_unparseable_judge_keeps_the_other_judges_scores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        client_factory, "create_model_client", lambda model_config, *a, **k: _ScriptedClient(model_config.alias)
    )
    adapter = NddAdapter(data_designer=DataDesigner(artifact_path=tmp_path, model_providers=[_PROVIDER]))
    runner = ReplacementWorkflow(
        type_fidelity_judge=TypeFidelityJudgeWorkflow(adapter=adapter),
        relational_consistency_judge=RelationalConsistencyJudgeWorkflow(adapter=adapter),
        attribute_fidelity_judge=AttributeFidelityJudgeWorkflow(adapter=adapter),
        adapter=adapter,
    )
    trace = pd.DataFrame([_row("Alice", "Northwind", "Maya", "NovaCorp"), _row("Bob", "Contoso", "Liam", "Globex")])

    result = runner.evaluate(
        trace,
        replace_method=Substitute(),
        model_configs=[
            ModelConfig(alias=a, model=a, provider=_PROVIDER.name, skip_health_check=True) for a in _ROLES.values()
        ],
        selected_models=EvaluateModelSelection(**_ROLES),
    )

    row0, row1 = result.dataframe.iloc[0], result.dataframe.iloc[1]
    assert row0[COL_ENTITY_COVERAGE] == 1.0
    assert bool(row0[COL_TYPE_FIDELITY_VALID]) is True
    assert bool(row0[COL_ATTRIBUTE_FIDELITY_VALID]) is True
    assert row0[COL_RELATIONAL_CONSISTENCY_VALID] is None
    for column in (COL_TYPE_FIDELITY_VALID, COL_RELATIONAL_CONSISTENCY_VALID, COL_ATTRIBUTE_FIDELITY_VALID):
        assert bool(row1[column]) is True
    assert row1[COL_ENTITY_COVERAGE] == 1.0
    assert len(result.failed_records) == 1
    assert "_relational_consistency_judge" in result.failed_records[0].reason


def test_evaluate_scores_both_bound_homonyms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Observe actual judge prompts. A failed verdict must not be replaced by the no-pairs default."""
    from anonymizer import Anonymizer, AnonymizerConfig, TextRecord, TextRecordsInput
    from anonymizer.engine.io.reader import read_input
    from anonymizer.engine.ndd.model_loader import load_default_model_selection
    from anonymizer.graph import GraphScope, Identity, ProtectionGraph, SubjectKey
    from tests.detector_results import as_detector_result
    from tests.engine.test_substitute_record_route import _answers, _BoundModel, _frame

    prompts: dict[str, list[str]] = {}

    class Client(_ScriptedClient):
        def _response(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
            prompts.setdefault(self._alias, []).append(json.dumps(request.messages, default=str))
            if self._alias == "s-type":
                verdict = {
                    "all_valid": False,
                    "invalid_replacements": [
                        {
                            "original": "Alice Chen",
                            "label": "full_name",
                            "synthetic": "Nora Gray",
                            "reasoning": "Scripted failure.",
                        }
                    ],
                }
                return ChatCompletionResponse(message=AssistantMessage(content=json.dumps(verdict)))
            return super()._response(request)

    monkeypatch.setattr(client_factory, "create_model_client", lambda model_config, *a, **k: Client(model_config.alias))
    name = "Alice Chen"
    text = f"{name} met {name}"
    scope = GraphScope()
    target = scope.datum(text)
    graph = ProtectionGraph(
        scope,
        (target,),
        identities=(
            Identity(target, Span(0, 10), SubjectKey("private-first")),
            Identity(target, Span(15, 25), SubjectKey("private-second")),
        ),
    )
    detected = _frame((text, [(name, "full_name"), (name, "full_name")]))

    class Detector:
        def run(self, dataframe: pd.DataFrame, **_: Any) -> Any:
            return as_detector_result(dataframe, detected)

    data = TextRecordsInput(records=[TextRecord(id="r0", text=text)])
    model = _BoundModel({("r0", 0): _answers("Maya Lee", "Nora Gray")})
    sdk = Anonymizer(artifact_path=tmp_path, detection_workflow=Detector(), replace_runner=model.runner())
    run = sdk._run_internal(
        config=AnonymizerConfig(replace=Substitute()),
        data=data,
        resolved=read_input(data),
        preview_num_records=None,
        binding_graph=graph,
    )
    selection = load_default_model_selection().model_dump()
    selection["evaluate"] = _ROLES
    selection["detection"] = dict.fromkeys(
        ("entity_detector", "entity_validator", "entity_augmenter", "latent_detector"), "stub"
    )
    selection["replace"] = {"replacement_generator": "stub"}
    settings = {
        "selected_models": selection,
        "model_configs": [
            dict(alias=a, model=a, provider=_PROVIDER.name, skip_health_check=True) for a in [*_ROLES.values(), "stub"]
        ],
    }
    evaluator = Anonymizer(artifact_path=tmp_path, model_configs=json.dumps(settings), model_providers=[_PROVIDER])
    result = evaluator.evaluate(run)
    assert not result.failed_records
    for role in ("s-type", "s-relational", "s-attribute"):
        (message,) = prompts[role]
        assert "Maya Lee" in message and "Nora Gray" in message and "private-" not in message
    assert not result.trace_dataframe[COL_TYPE_FIDELITY_VALID].iloc[0]
    assert any(a.check == "type-fidelity" and a.status == "failed" for a in result.outcome(0).advisories)

    # A declaration without any detected pair must add no provider traffic to the existing empty-row path.
    detected = _frame((text, []))
    baseline: dict[str, int] | None = None
    for declarations in (None, graph):
        empty = sdk._run_internal(
            config=AnonymizerConfig(replace=Substitute()),
            data=data,
            resolved=read_input(data),
            preview_num_records=None,
            binding_graph=declarations,
        )
        prompts.clear()
        judged = evaluator.evaluate(empty)
        assert not judged.failed_records and judged.trace_dataframe[COL_TYPE_FIDELITY_VALID].iloc[0]
        traffic = {role: len(calls) for role, calls in prompts.items()}
        if declarations is None:
            baseline = traffic
        else:
            assert traffic == baseline
