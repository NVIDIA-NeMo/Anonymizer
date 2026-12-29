# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Carry a planned initial check to DD without sharing it with another payload or attempt."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import pytest
from data_designer.config.models import ModelConfig
from data_designer.engine.model_provider import ModelProviderRegistry
from data_designer.engine.models.clients.types import ChatCompletionRequest
from data_designer.engine.models.facade import ModelFacade

from anonymizer.engine.constants import (
    COL_SLOT_REQUEST_ATTEMPT,
    COL_SLOT_REQUEST_ID,
    COL_TAGGED_TEXT,
    COL_TEXT,
    RECORD_ID_COLUMN,
    _jinja,
)
from anonymizer.engine.detection.augmentation import augment_row_async
from anonymizer.engine.detection.chunked_validation import _dispatch_chunk_async, prepare_validation_requests
from anonymizer.engine.ndd.context_budget import DeploymentBudget, deployment_budgets
from anonymizer.engine.ndd.prompt_size import PROMPT_CHAR_LIMIT
from anonymizer.engine.ndd.request_size import RequestSize
from anonymizer.engine.ndd.slot_column import SlotColumn
from tests.engine import test_chunked_validation as validator
from tests.engine import test_context_budget as aug
from tests.engine.ndd import test_slot_transport as slot
from tests.engine.ndd.test_slot_transport import calls as calls
from tests.scripted_models import PROVIDER, ScriptedClient


@pytest.mark.parametrize("api", ["chat-completions", "responses"])
def test_augmentation_prepares_once_and_checks_each_correction(api: Literal["chat-completions", "responses"]) -> None:
    facade, sent = aug._model(api=api, malformed=True)
    checked: list[ChatCompletionRequest] = []

    def count(request: ChatCompletionRequest) -> int:
        checked.append(request)
        return 10

    with deployment_budgets({aug._ALIAS: DeploymentBudget(100, count)}):
        asyncio.run(
            augment_row_async(
                row={COL_TEXT: "123", RECORD_ID_COLUMN: "sample"},
                prompt_template=_jinja(COL_TEXT),
                model_alias=aug._ALIAS,
                facade=facade,
                allowed_entity_labels=["first_name"],
                excluded_entity_labels=[],
                max_correction_steps=1,
            )
        )
    assert checked == sent and len(sent) == 2
    assert len(sent[1].messages) > len(sent[0].messages)


@pytest.mark.parametrize("api", ["chat-completions", "responses"])
@pytest.mark.parametrize("drift", [None, "payload", "branch", "attempt", "unknown_window"])
def test_slot_admission_follows_one_initial_attempt_through_dd(
    calls: slot._Calls, tmp_path: Path, api: Literal["chat-completions", "responses"], drift: str | None
) -> None:
    adapter = slot._adapter(tmp_path)
    column = slot._COLUMN.model_copy(deep=True)
    models = [slot._model(api)]
    row = {**slot._ROW, COL_SLOT_REQUEST_ID: "part:private-branch", COL_SLOT_REQUEST_ATTEMPT: 1}
    calls.replies.insert(0, "invalid")
    window = None if drift == "unknown_window" else 100_000
    with deployment_budgets({slot._ALIAS: DeploymentBudget(window, calls.count)}):
        with adapter.slot_budget(column, models, PROMPT_CHAR_LIMIT) as fits:
            assert fits(row) is (None if window is None else True)
        assert len(calls.checked) == 1 and not calls.sent
        if drift == "payload":
            row[COL_TAGGED_TEXT] = "changed"
        elif drift == "branch":
            row[COL_SLOT_REQUEST_ID] = "part:another-branch"
        elif drift == "attempt":
            row[COL_SLOT_REQUEST_ATTEMPT] = 2
        result = adapter.run_workflow(
            pd.DataFrame([row]), columns=[column], model_configs=models, workflow_name="slots"
        )
    assert len(result.dataframe) == 1 and not result.failed_records
    assert not column._initial
    assert len(calls.sent) == 2
    assert all("private-branch" not in str(request.messages) for request in calls.sent)
    assert calls.checked[int(drift in ("payload", "branch", "attempt")) :] == calls.sent


def test_clipped_validation_margin_checks_each_alias_once_and_only_sends_to_fitting_alias() -> None:
    aliases = ("primary", "spare")
    calls = dict.fromkeys(aliases, 0)
    checked: list[ChatCompletionRequest] = []
    observed: list[RequestSize] = []

    def count(request: ChatCompletionRequest) -> int:
        checked.append(request)
        return 10

    def model(alias: str) -> ModelFacade:
        config = ModelConfig(
            alias=alias, model="synthetic", provider=PROVIDER.name, inference_parameters={"max_tokens": 20}
        )
        client: Any = ScriptedClient(alias, {alias: ['```json\n{"decisions": []}\n```']}, calls)
        return ModelFacade(config, ModelProviderRegistry(providers=[PROVIDER]), client=client)

    pool = [(alias, model(alias)) for alias in aliases]
    text = "Alice"
    with deployment_budgets(
        {
            "primary": DeploymentBudget(29, count, observe=observed.append),
            "spare": DeploymentBudget(30, count, observe=observed.append),
        }
    ):
        (request,) = prepare_validation_requests(
            detection_result=validator._detection_result(text, validator._spread_observations(text, [text])),
            canonical_text=text,
            max_entities_per_call=100,
            excerpt_window_chars=500,
            single_chunk_full_text=True,
            notation=validator.TagNotation.xml,
            prompt_template=validator._MINIMAL_TEMPLATE,
            effective_label_policy=validator.EffectiveLabelPolicy(),
            facades=[facade for _, facade in pool],
        )
        assert len(checked) == 2 and not observed
        asyncio.run(_dispatch_chunk_async(facades=pool, chunk_index=0, prompt=request))

    assert len(checked) == 2
    assert [(size.alias, size.fits) for size in observed] == [("primary", False), ("spare", True)]
    assert calls == {"primary": 0, "spare": 1}
    assert [facade.usage_stats.request_usage.total_requests for _, facade in pool] == [0, 1]


@pytest.mark.parametrize("mode", ["known", "unknown_counter", "unknown_window", "other_alias"])
def test_whole_map_needs_a_positive_decision_for_this_deployment(calls: slot._Calls, tmp_path: Path, mode: str) -> None:
    from anonymizer.config.models import ReplaceModelSelection
    from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow
    from anonymizer.engine.replace.occurrence_plan import bind, build_request
    from anonymizer.engine.replace.slot_batch import SlotInput
    from tests.engine import test_occurrence_plan as cases
    from tests.engine.test_substitute_record_route import _frame

    names = ["Ada", "Ana", "Bob", "Cal"]
    text = (" " + "filler " * 1_300).join(names)
    marks = [(name, cases.FN) for name in names]
    graph = cases.build((text, marks, []))
    request = build_request("q", 0, graph.targets[0], graph.mentions, bind(graph.mentions, (), "record"))

    def count(row: ChatCompletionRequest) -> int | None:
        tokens = calls.count(row)
        return None if mode == "unknown_counter" else tokens

    alias = "other" if mode == "other_alias" else slot._ALIAS
    contract = DeploymentBudget(window=None if mode == "unknown_window" else 100_000, count_prompt=count)
    with deployment_budgets({alias: contract}):
        batch = LlmReplaceWorkflow(slot._adapter(tmp_path))._slot_batch(
            _frame((text, marks)),
            [SlotInput(0, request)],
            [slot._model()],
            ReplaceModelSelection(replacement_generator=slot._ALIAS),
            None,
            0,
        )
    assert not calls.sent and not batch.refusals
    assert isinstance(batch.column, SlotColumn)
    expected = set(zip(batch.frame[COL_SLOT_REQUEST_ID], batch.frame[COL_SLOT_REQUEST_ATTEMPT]))
    assert set(batch.column._initial) == (set() if mode == "other_alias" else expected)
    if mode == "known":
        assert len(calls.checked) == 1 and batch.frame[COL_TEXT].tolist() == [text]
    else:
        assert len(batch.frame) == 3 and all(len(t) <= 12_000 for t in batch.frame[COL_TEXT])
        assert len(calls.checked) == {"unknown_counter": 4, "unknown_window": 3, "other_alias": 0}[mode]
