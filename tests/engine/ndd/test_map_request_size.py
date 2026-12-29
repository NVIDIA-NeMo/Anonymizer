# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A Record whose map request renders past the 512,000-character prompt limit, through a real DataDesigner and a
loopback provider: the Record is a failed record at ``replace-map-generation`` that names its size, never a raise,
and the other Records of the call are released as if it were not there."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

import pandas as pd
import pytest
from data_designer.config.models import ModelConfig, ModelProvider
from data_designer.config.run_config import JinjaRenderingEngine, RunConfig
from data_designer.interface.data_designer import DataDesigner

from anonymizer.config.models import ReplaceModelSelection
from anonymizer.config.replace_strategies import Substitute
from anonymizer.engine.constants import (
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_REPLACED_TEXT,
    COL_REPLACEMENT_MAP,
    COL_TAGGED_TEXT,
    COL_TEXT,
)
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.ndd.adapter import RECORD_ID_COLUMN, NddAdapter
from anonymizer.engine.ndd.prompt_size import PROMPT_CHAR_LIMIT
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceResult, LlmReplaceWorkflow
from anonymizer.engine.replace.replace_runner import ReplacementResult, ReplacementWorkflow
from tests.engine.ndd.stub_provider import stub_provider

_LONG_TEXT = "Alice sees Bob. " + "Nothing to see here. " * 25_000  # 525,016 characters
_MODEL = ModelConfig(alias="m", model="stub-model", provider="stub", skip_health_check=True)
_SELECTION = ReplaceModelSelection(replacement_generator="m")


def _row(record_id: str, text: str, values: list[str]) -> dict[str, object]:
    entities = []
    cursor = 0
    for value in values:
        start = text.index(value, cursor)
        entities.append(
            {"value": value, "label": "first_name", "start_position": start, "end_position": start + len(value)}
        )
        cursor = start + len(value)
    return {
        RECORD_ID_COLUMN: record_id,
        COL_TEXT: text,
        COL_TAGGED_TEXT: text,
        COL_FINAL_ENTITIES: {"entities": entities},
        COL_ENTITIES_BY_VALUE: {"entities_by_value": [{"value": v, "labels": ["first_name"]} for v in values]},
    }


LONG = _row("long", _LONG_TEXT, ["Alice"])
SHORT = _row("short", "Carol met Dan.", ["Carol", "Dan"])
Consistency = Literal["record", "session"]
_NAMES = {"Alice": "Maya", "Carol": "Iris", "Dan": "Omar"}


def _reply(requests: list[str]):
    """Answer every listed value, by id in a per-slot request and by original in a pair request."""

    def reply(_model: str, prompt: str, _earlier: int) -> tuple[int, str, str]:
        requests.append(prompt)
        text = "\n".join(
            message["content"]
            if isinstance(message["content"], str)
            else "\n".join(part.get("text", "") for part in message["content"])
            for message in json.loads(prompt)
        )
        entries = []
        for line in text.split("Examples:", 1)[0].splitlines():
            for value, synthetic in _NAMES.items():
                if f'"{value}"' not in line:
                    continue
                first = line.split()[1]
                if first.startswith('"'):
                    entries.append({"original": value, "label": "first_name", "synthetic": synthetic})
                else:
                    entries.append({"id": first, "synthetic": synthetic})
        return 200, json.dumps({"replacements": entries}), "stop"

    return reply


def _designer(tmp_path: Path, provider: ModelProvider, **run_config: object) -> DataDesigner:
    designer = DataDesigner(
        artifact_path=tmp_path / "artifacts", model_providers=[provider], auto_configure_logging=False
    )
    designer.set_run_config(
        RunConfig.model_validate(
            {
                "max_conversation_restarts": 0,
                "max_conversation_correction_steps": 0,
                "otel_metrics_port": None,
                **run_config,
            }
        )
    )
    return designer


def _substitute(
    tmp_path: Path, rows: list[dict[str, object]], consistency: Consistency, **run_config: object
) -> tuple[ReplacementResult, int]:
    requests: list[str] = []
    with stub_provider(_reply(requests)) as provider:
        workflow = ReplacementWorkflow(
            llm_workflow=LlmReplaceWorkflow(adapter=NddAdapter(_designer(tmp_path, provider, **run_config)))
        )
        result = workflow.run(
            pd.DataFrame(rows),
            replace_method=Substitute(consistency=consistency),
            session=Session(stable_replacements=True) if consistency == "session" else None,
            model_configs=[_MODEL],
            selected_models=_SELECTION,
        )
    return result, len(requests)


def test_the_long_text_renders_past_the_prompt_limit() -> None:
    assert len(_LONG_TEXT) == 525_016 > PROMPT_CHAR_LIMIT == 512_000


@pytest.mark.parametrize("consistency", ["record", "session"])
def test_a_lone_record_over_the_prompt_limit_is_a_failed_record_and_sends_nothing(
    tmp_path: Path, consistency: Consistency
) -> None:
    result, requests = _substitute(tmp_path, [LONG], consistency)

    assert requests == 0
    assert result.dataframe.empty
    assert [(f.record_id, f.step) for f in result.failed_records] == [("long", "replace-map-generation")]
    reason = result.failed_records[0].reason
    assert reason.startswith("Replacement map request too long: the record has 525,016 characters and its prompt ")
    assert reason.endswith(" over the 512,000-character prompt limit; the record is too long for one map request")
    assert "Alice" not in reason


@pytest.mark.parametrize("consistency", ["record", "session"])
def test_a_record_over_the_prompt_limit_leaves_the_other_record_of_the_call_unchanged(
    tmp_path: Path, consistency: Consistency
) -> None:
    alone, alone_requests = _substitute(tmp_path / "alone", [SHORT], consistency)
    result, requests = _substitute(tmp_path / "both", [LONG, SHORT], consistency)

    assert [(f.record_id, f.step) for f in result.failed_records] == [("long", "replace-map-generation")]
    assert result.failed_records[0].reason.startswith("Replacement map request too long: the record has 525,016 ")
    assert alone.failed_records == []
    assert requests == alone_requests == 1
    assert result.dataframe[RECORD_ID_COLUMN].tolist() == ["short"]
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == alone.dataframe[COL_REPLACED_TEXT].tolist()
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Iris met Omar."]


def _map_only(tmp_path: Path, rows: list[dict[str, object]]) -> tuple[LlmReplaceResult, int]:
    requests: list[str] = []
    with stub_provider(_reply(requests)) as provider:
        result = LlmReplaceWorkflow(adapter=NddAdapter(_designer(tmp_path, provider))).generate_map_only(
            pd.DataFrame(rows), model_configs=[_MODEL], selected_models=_SELECTION
        )
    return result, len(requests)


def test_rewrite_map_of_a_lone_record_over_the_prompt_limit_is_a_failed_record(tmp_path: Path) -> None:
    result, requests = _map_only(tmp_path, [LONG])

    assert requests == 0
    assert result.dataframe.empty
    assert result.source_positions == ()
    assert [(f.record_id, f.step) for f in result.failed_records] == [("long", "replace-map-generation")]
    assert result.failed_records[0].reason.startswith("Replacement map request too long: the record has 525,016 ")


def test_rewrite_map_keeps_the_other_record_when_one_is_over_the_prompt_limit(tmp_path: Path) -> None:
    result, requests = _map_only(tmp_path, [LONG, SHORT])

    assert requests == 1
    assert [f.record_id for f in result.failed_records] == ["long"]
    assert result.source_positions == (1,)
    assert result.dataframe[RECORD_ID_COLUMN].tolist() == ["short"]
    synthetic = {e["original"]: e["synthetic"] for e in result.dataframe[COL_REPLACEMENT_MAP].iloc[0]["replacements"]}
    assert synthetic == {"Carol": "Iris", "Dan": "Omar"}


@pytest.mark.parametrize("consistency", ["record", "session"])
def test_under_the_native_rendering_engine_a_record_over_512000_characters_is_sent(
    tmp_path: Path, consistency: Consistency
) -> None:
    # The native engine has no prompt length limit, so the Record goes out as it did before the check.
    result, requests = _substitute(tmp_path, [LONG], consistency, jinja_rendering_engine=JinjaRenderingEngine.NATIVE)

    assert requests == 1
    assert result.failed_records == []
    assert result.dataframe[RECORD_ID_COLUMN].tolist() == ["long"]
    assert result.dataframe[COL_REPLACED_TEXT].iloc[0].startswith("Maya sees Bob. ")


def test_rewrite_map_of_a_lone_failed_record_logs_no_warning_and_keeps_an_object_map_column(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="anonymizer"):
        result, _ = _map_only(tmp_path, [LONG])

    assert "unexpected type" not in caplog.text
    assert result.dataframe[COL_REPLACEMENT_MAP].dtype == object
