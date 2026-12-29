# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the secure prompt limit through real DataDesigner requests to a loopback provider.

Substitute can read a long source in parts. A single oversized prompt still fails before dispatch.
The Rewrite map continues to request the whole text.
"""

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


def _row(record_id: str, text: str, values: list[str], *, label: str = "first_name") -> dict[str, object]:
    entities = []
    cursor = 0
    for value in values:
        start = text.index(value, cursor)
        entities.append({"value": value, "label": label, "start_position": start, "end_position": start + len(value)})
        cursor = start + len(value)
    return {
        RECORD_ID_COLUMN: record_id,
        COL_TEXT: text,
        COL_TAGGED_TEXT: text,
        COL_FINAL_ENTITIES: {"entities": entities},
        COL_ENTITIES_BY_VALUE: {"entities_by_value": [{"value": v, "labels": [label]} for v in values]},
    }


LONG = _row("long", _LONG_TEXT, ["Alice"])
# A label appears in the alias line and the label examples. No smaller read can shorten either.
_WIDE_LABEL = "oversized_" * (PROMPT_CHAR_LIMIT // len("oversized_") + 1)
INDIVISIBLE = _row("wide", "Alice sees Bob.", ["Alice"], label=_WIDE_LABEL)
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
) -> tuple[ReplacementResult, list[str]]:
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
    return result, requests


def test_the_long_text_renders_past_the_prompt_limit() -> None:
    assert len(_LONG_TEXT) == 525_016 > PROMPT_CHAR_LIMIT == 512_000


@pytest.mark.parametrize("consistency", ["record", "session"])
def test_one_indivisible_prompt_over_the_limit_fails_without_sending(tmp_path: Path, consistency: Consistency) -> None:
    result, requests = _substitute(tmp_path, [INDIVISIBLE], consistency)

    assert not requests
    assert result.dataframe.empty
    assert [(f.record_id, f.step) for f in result.failed_records] == [("wide", "replace-map-generation")]
    reason = result.failed_records[0].reason
    assert reason.startswith("Replacement map request too long: the record has 15 characters and its prompt ")
    assert reason.endswith(" over the 512,000-character prompt limit; the record is too long for one map request")
    assert "Alice" not in reason and "oversized_" not in reason


@pytest.mark.parametrize("consistency", ["record", "session"])
def test_an_indivisible_request_over_the_limit_leaves_its_sibling_unchanged(
    tmp_path: Path, consistency: Consistency
) -> None:
    alone, alone_requests = _substitute(tmp_path / "alone", [SHORT], consistency)
    result, requests = _substitute(tmp_path / "both", [INDIVISIBLE, SHORT], consistency)

    assert [(f.record_id, f.step) for f in result.failed_records] == [("wide", "replace-map-generation")]
    assert result.failed_records[0].reason.startswith("Replacement map request too long: the record has 15 ")
    assert alone.failed_records == []
    assert requests == alone_requests and len(requests) == 1
    assert result.dataframe[RECORD_ID_COLUMN].tolist() == ["short"]
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == alone.dataframe[COL_REPLACED_TEXT].tolist()
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Iris met Omar."]


@pytest.mark.parametrize("consistency", ["record", "session"])
@pytest.mark.parametrize(
    ("mixed", "engine"),
    [
        (False, JinjaRenderingEngine.SECURE),
        (True, JinjaRenderingEngine.SECURE),
        (False, JinjaRenderingEngine.NATIVE),
    ],
)
def test_long_source_sends_only_the_occupied_read_and_preserves_all_other_text(
    tmp_path: Path, consistency: Consistency, mixed: bool, engine: JinjaRenderingEngine
) -> None:
    rows = [LONG, SHORT] if mixed else [LONG]
    result, requests = _substitute(tmp_path, rows, consistency, jinja_rendering_engine=engine)

    assert result.failed_records == []
    assert len(requests) == len(rows)
    assert all(len(prompt) < PROMPT_CHAR_LIMIT for prompt in requests)
    assert sum("Alice" in prompt for prompt in requests) == 1
    assert result.dataframe[RECORD_ID_COLUMN].tolist() == [row[RECORD_ID_COLUMN] for row in rows]
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [_LONG_TEXT.replace("Alice", "Maya")] + (
        ["Iris met Omar."] if mixed else []
    )


@pytest.mark.parametrize("consistency", ["record", "session"])
def test_distant_aliases_of_one_record_are_answered_in_separate_reads(tmp_path: Path, consistency: Consistency) -> None:
    text = _LONG_TEXT + "Carol arrives."
    result, requests = _substitute(tmp_path, [_row("two", text, ["Alice", "Carol"])], consistency)
    assert result.failed_records == []
    assert len(requests) == 2
    assert all(len(prompt) < PROMPT_CHAR_LIMIT for prompt in requests)
    assert sorted(("Alice" in prompt, "Carol" in prompt) for prompt in requests) == [(False, True), (True, False)]
    assert result.dataframe[RECORD_ID_COLUMN].tolist() == ["two"]
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [text.replace("Alice", "Maya").replace("Carol", "Iris")]


@pytest.mark.parametrize("consistency", ["record", "session"])
def test_a_span_larger_than_every_read_is_never_truncated(tmp_path: Path, consistency: Consistency) -> None:
    value = "Alice" * 5_000
    result, requests = _substitute(tmp_path, [_row("uncut", value, [value]), SHORT], consistency)
    assert len(requests) == 1 and "Alice" not in requests[0]
    assert [(f.record_id, f.step) for f in result.failed_records] == [("uncut", "replace-map-generation")]
    assert "no_complete_view" in result.failed_records[0].reason
    assert result.dataframe[RECORD_ID_COLUMN].tolist() == ["short"]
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
def test_native_rendering_sends_an_indivisible_prompt_over_the_secure_limit(
    tmp_path: Path, consistency: Consistency
) -> None:
    result, requests = _substitute(
        tmp_path, [INDIVISIBLE], consistency, jinja_rendering_engine=JinjaRenderingEngine.NATIVE
    )

    assert len(requests) == 1
    assert _WIDE_LABEL in requests[0] and len(requests[0]) > PROMPT_CHAR_LIMIT
    assert result.failed_records == []
    assert result.dataframe[RECORD_ID_COLUMN].tolist() == ["wide"]
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Maya sees Bob."]


def test_rewrite_map_of_a_lone_failed_record_logs_no_warning_and_keeps_an_object_map_column(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="anonymizer"):
        result, _ = _map_only(tmp_path, [LONG])

    assert "unexpected type" not in caplog.text
    assert result.dataframe[COL_REPLACEMENT_MAP].dtype == object
