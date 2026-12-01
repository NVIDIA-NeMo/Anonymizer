# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runaway augmenter replies: oversized replies are not parsed, and cut-off replies stop the restarts."""

from __future__ import annotations

import json
import signal
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest
from data_designer.config.column_types import ColumnConfigT
from data_designer.config.models import ChatCompletionInferenceParams, ModelConfig
from data_designer.config.run_config import RunConfig
from data_designer.engine.models.parsers.errors import ParserException
from data_designer.interface.data_designer import DataDesigner

from anonymizer.engine.constants import COL_ADMITTED_CANDIDATES, COL_AUGMENTED_ENTITIES, COL_TEXT, RECORD_ID_COLUMN
from anonymizer.engine.detection.augmentation import augment_row
from anonymizer.engine.ndd.adapter import NddAdapter, WorkflowRunResult
from anonymizer.engine.workflow_columns.detection.config import AugmentationConfig
from tests.engine.ndd.stub_provider import Reply, stub_provider

_ALIAS = "augmenter-alias"
_TEXT = "Ask Alice now"
_ALICE = {"value": "Alice", "label": "first_name", "context_before": "Ask ", "context_after": " now"}
_GOOD = json.dumps({"entities": [_ALICE]})
_UNGROUNDED = json.dumps({"entities": [{**_ALICE, "value": "ALICE"}]})
# A second row that grounds on the first reply, so the run keeps a record when the first row fails.
_BOB_TEXT = "Ask Bob now"
_BOB = json.dumps({"entities": [{**_ALICE, "value": "Bob"}]})
# The start of the K r4 repair reply in s-308cdd07 (remote Gemma, max_tokens 16,384), before its whitespace run.
_RUNAWAY_PREFIX = (
    '{"entities":[{"value":"credit_card_8853416","context_before":"\\"payment_method_id\\": \\"",'
    '"context_after":"\\"}]}```json\\n{"'
)


class _ScriptedFacade:
    """Applies the caller's parser to each scripted reply, as the facade does with the stripped reply."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)

    def generate(self, **kwargs: Any) -> tuple[Any, list[Any]]:
        return kwargs["parser"](self.replies.pop(0)), []


@contextmanager
def _time_limit(seconds: float) -> Generator[list[float]]:
    """Interrupt the block once ``seconds`` pass, and record that it did; the parser runs in this thread.

    DataDesigner's parser turns any exception into a ``ParserException``, so the test checks the record rather than
    expecting the ``TimeoutError`` to escape.
    """
    expired: list[float] = []

    def expire(_signum: int, _frame: Any) -> None:
        expired.append(seconds)
        raise TimeoutError(f"still running after {seconds}s")

    previous = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield expired
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _augment(facade: _ScriptedFacade, *, text: str = _TEXT, **kwargs: Any) -> dict[str, Any]:
    return augment_row(
        row={RECORD_ID_COLUMN: "record-1", COL_TEXT: text},
        prompt_template="Source: {{ " + COL_TEXT + " }}",
        model_alias=_ALIAS,
        facade=facade,
        allowed_entity_labels=["first_name"],
        excluded_entity_labels=[],
        **kwargs,
    )


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs SIGALRM")
def test_runaway_whitespace_reply_fails_as_unparseable_without_being_parsed() -> None:
    # DataDesigner strips the reply, so the run of spaces must sit inside it; the Markdown parse of such a run is
    # quadratic (64k spaces take about 17s), and this 140k-character reply took minutes before the bound.
    facade = _ScriptedFacade([_RUNAWAY_PREFIX + " " * 140_000 + "}"])

    with _time_limit(5) as expired, pytest.raises(ParserException) as raised:
        _augment(facade)  # the default limit is the one for max_tokens 16,384

    assert expired == [], "the reply was still being parsed after 5s"
    assert "not parsed" in str(raised.value)


def test_long_legitimate_reply_is_parsed() -> None:
    # About the size of the 221-item reply (30k characters) at max_tokens 8,192.
    item = {**_ALICE, "reason": "a first name in the request " * 3}
    reply = json.dumps({"entities": [item] * 221})
    assert 30_000 < len(reply) < 8 * 8_192

    row = _augment(_ScriptedFacade([reply]), max_reply_chars=8 * 8_192)

    assert len(row[COL_AUGMENTED_ENTITIES]["entities"]) == 221


def _degenerate(_body: dict[str, Any]) -> Reply:
    """A repair reply that runs into max_tokens, like the K repairs: a started item, then closing brackets."""
    return 200, _RUNAWAY_PREFIX + "]}" * 2_000, "length"


def _run(tmp_path: Path, repair_replies: Any, bodies: list[dict[str, Any]], restarts: int = 5) -> WorkflowRunResult:
    """Alice's first reply needs a repair, and ``repair_replies`` answers each repair request; Bob's row succeeds."""

    def body_script(body: dict[str, Any]) -> Reply:
        prompt = str(body["messages"][-1]["content"])
        if "Correction required" in prompt:
            return repair_replies(body)
        return 200, _BOB if _BOB_TEXT in prompt else _UNGROUNDED, "stop"

    df = pd.DataFrame({COL_TEXT: [_TEXT, _BOB_TEXT], COL_ADMITTED_CANDIDATES: [{"candidates": []}] * 2})
    with stub_provider(lambda *_: (200, _GOOD, "stop"), bodies=bodies, body_script=body_script) as provider:
        designer = DataDesigner(
            artifact_path=tmp_path / "artifacts", model_providers=[provider], auto_configure_logging=False
        )
        designer.set_run_config(RunConfig(max_conversation_restarts=restarts))
        return NddAdapter(designer).run_workflow(
            df,
            model_configs=[
                ModelConfig(
                    alias=_ALIAS,
                    model="stub-model",
                    provider="stub",
                    skip_health_check=True,
                    inference_parameters=ChatCompletionInferenceParams(max_tokens=16_384),
                )
            ],
            columns=[
                cast(
                    ColumnConfigT,
                    AugmentationConfig(
                        name=COL_AUGMENTED_ENTITIES,
                        model_alias=_ALIAS,
                        prompt_template="Source: {{ " + COL_TEXT + " }}",
                        allowed_entity_labels=["first_name"],
                    ),
                )
            ],
            workflow_name="augmentation-runaway",
        )


def _repairs(bodies: list[dict[str, Any]]) -> int:
    return sum("Correction required" in str(body["messages"][-1]["content"]) for body in bodies)


def test_repeated_cut_off_repairs_stop_restarting_and_fail_the_row(tmp_path: Path) -> None:
    bodies: list[dict[str, Any]] = []

    result = _run(tmp_path, _degenerate, bodies)

    assert _repairs(bodies) == 2  # five restarts allowed; DataDesigner alone sent all six
    assert len(result.failed_records) == 1
    reason = result.failed_records[0].reason
    assert "could not be parsed" in reason
    assert "max_tokens" in reason


def test_a_restart_after_one_cut_off_repair_can_still_recover(tmp_path: Path) -> None:
    bodies: list[dict[str, Any]] = []
    replies = iter([_degenerate({})])

    result = _run(tmp_path, lambda body: next(replies, (200, _GOOD, "stop")), bodies)

    assert result.failed_records == []
    assert _repairs(bodies) == 2
    assert result.dataframe[COL_AUGMENTED_ENTITIES].iloc[0]["entities"][0]["value"] == "Alice"


def test_unparseable_replies_that_were_not_cut_off_use_every_restart(tmp_path: Path) -> None:
    bodies: list[dict[str, Any]] = []

    result = _run(tmp_path, lambda _body: (200, "not json", "stop"), bodies, restarts=3)

    assert _repairs(bodies) == 4
    assert len(result.failed_records) == 1
