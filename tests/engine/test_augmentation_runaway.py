# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runaway augmenter replies: oversized replies are not parsed, and cut-off replies stop the restarts."""

from __future__ import annotations

import asyncio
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

from anonymizer.engine.constants import COL_AUGMENTED_ENTITIES, COL_SEED_DETECTION_RESULT, COL_TEXT, RECORD_ID_COLUMN
from anonymizer.engine.detection.augmentation import augment_row_async
from anonymizer.engine.ndd.adapter import NddAdapter, WorkflowRunResult
from anonymizer.engine.workflow_columns.detection.config import AugmentationConfig
from tests.engine.ndd.stub_provider import Reply, stub_provider

_EMPTY_SEED = {
    "detection_result_id": "seed",
    "source_view": {"source_text_ref": {"record_id": "r", "field_id": "t"}, "start_position": 0, "end_position": 0},
    "source_kind": "initial_detector",
    "source_instance": "gliner",
}
_ALIAS = "augmenter-alias"
_TEXT = "Ask Alice now"
_ALICE = {"value": "Alice", "label": "first_name", "context_before": "Ask ", "context_after": " now"}
_GOOD = json.dumps({"entities": [_ALICE]})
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

    async def agenerate(self, **kwargs: Any) -> tuple[Any, list[Any]]:
        return self.generate(**kwargs)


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
    request: dict[str, Any] = {
        "row": {RECORD_ID_COLUMN: "record-1", COL_TEXT: text},
        "prompt_template": "Source: {{ " + COL_TEXT + " }}",
        "model_alias": _ALIAS,
        "facade": facade,
        "allowed_entity_labels": ["first_name"],
        "excluded_entity_labels": [],
        **kwargs,
    }
    return asyncio.run(augment_row_async(**request))


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs SIGALRM")
@pytest.mark.parametrize(
    "reply",
    [
        # Over the length limit: 140k characters, after DataDesigner's strip left the spaces inside the reply.
        _RUNAWAY_PREFIX + " " * 140_000 + "}",
        # Under the length limit, but its run of spaces makes the Markdown parse quadratic (64k take about 17s).
        _RUNAWAY_PREFIX + " " * 100_000 + "}",
        # Short enough to parse in a fraction of a second, but still a run no augmenter reply needs.
        _RUNAWAY_PREFIX + " " * 8_000 + "}",
    ],
    ids=["over-length", "space-run-slow", "space-run-short"],
)
def test_runaway_whitespace_reply_fails_as_unparseable_without_being_parsed(
    reply: str,
) -> None:
    with _time_limit(5) as expired, pytest.raises(ParserException) as raised:
        _augment(_ScriptedFacade([reply]))  # the default limit, for max_tokens 16,384

    assert expired == [], "the reply was still being parsed after 5s"
    assert "not parsed" in str(raised.value)


def test_a_reply_with_a_run_of_4096_spaces_is_parsed() -> None:
    reply = json.dumps({"entities": [{**_ALICE, "reason": "a" + " " * 4_096 + "b"}]})

    row = _augment(_ScriptedFacade([reply]))

    assert row[COL_AUGMENTED_ENTITIES]["entities"][0]["value"] == "Alice"


def test_long_legitimate_reply_is_parsed() -> None:
    # About the size of the 221-item reply (30k characters) at max_tokens 8,192.
    item = {**_ALICE, "reason": "a first name in the request " * 3}
    reply = json.dumps({"entities": [item] * 221})
    assert 30_000 < len(reply) < 8 * 8_192

    row = _augment(_ScriptedFacade([reply]), max_reply_chars=8 * 8_192)

    assert len(row[COL_AUGMENTED_ENTITIES]["entities"]) == 1  # each distinct pair once
    assert row[COL_AUGMENTED_ENTITIES]["items"] == 221


def _degenerate(_body: dict[str, Any]) -> Reply:
    """A reply that runs into max_tokens, like the K repairs: a started item, then closing brackets."""
    return 200, _RUNAWAY_PREFIX + "]}" * 2_000, "length"


def _run(
    tmp_path: Path,
    repair_replies: Any,
    bodies: list[dict[str, Any]],
    restarts: int = 5,
    *,
    max_tokens: int = 16_384,
    alice_reply: str | None = None,
    model_extra_body: dict[str, Any] | None = None,
    provider_extra_body: dict[str, Any] | None = None,
) -> WorkflowRunResult:
    """Alice's replies: ``alice_reply`` when given, else ``repair_replies`` for each of her requests; Bob's row
    succeeds."""

    def body_script(body: dict[str, Any]) -> Reply:
        prompt = str(body["messages"][-1]["content"])
        if _BOB_TEXT in prompt:
            return 200, _BOB, "stop"
        return (200, alice_reply, "stop") if alice_reply is not None else repair_replies(body)

    df = pd.DataFrame({COL_TEXT: [_TEXT, _BOB_TEXT], COL_SEED_DETECTION_RESULT: [_EMPTY_SEED] * 2})
    with stub_provider(lambda *_: (200, _GOOD, "stop"), bodies=bodies, body_script=body_script) as provider:
        if provider_extra_body is not None:
            provider = provider.model_copy(update={"extra_body": provider_extra_body})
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
                    inference_parameters=ChatCompletionInferenceParams(
                        max_tokens=max_tokens, extra_body=model_extra_body
                    ),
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
    """Alice's requests (conversations and restarts)."""
    return sum(_TEXT in str(body["messages"][-1]["content"]) for body in bodies)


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


@pytest.mark.parametrize(("max_tokens", "parsed"), [(1_000, False), (2_000, True)])
def test_the_reply_limit_follows_the_model_max_tokens(tmp_path: Path, max_tokens: int, parsed: bool) -> None:
    # A grounded 9,000-character reply: over 8 x 1,000 and under 8 x 2,000; the 131,072 default would parse both.
    reply = json.dumps({"entities": [{**_ALICE, "reason": "x" * 8_900}]})
    assert 8_000 < len(reply) < 16_000
    bodies: list[dict[str, Any]] = []

    result = _run(tmp_path, _degenerate, bodies, restarts=0, max_tokens=max_tokens, alice_reply=reply)

    assert len(bodies) == 2
    assert len(result.failed_records) == (0 if parsed else 1)
    if not parsed:
        assert "could not be parsed" in result.failed_records[0].reason


@pytest.mark.parametrize("where", ["model", "provider"])
def test_the_response_limit_follows_max_tokens_set_in_extra_body(tmp_path: Path, where: str) -> None:
    # The request carries extra_body's max_tokens (2,000) over the top-level one (1,000): the 9,000-character response
    # fits the limit the model actually had.
    response = json.dumps({"entities": [{**_ALICE, "reason": "x" * 8_900}]})
    extra = {f"{where}_extra_body": {"max_tokens": 2_000}}
    bodies: list[dict[str, Any]] = []

    result = _run(tmp_path, _degenerate, bodies, restarts=0, max_tokens=1_000, alice_reply=response, **extra)

    assert all(body["max_tokens"] == 2_000 for body in bodies)
    assert result.failed_records == []


def test_the_cut_off_reason_names_the_max_tokens_set_in_extra_body(tmp_path: Path) -> None:
    result = _run(tmp_path, _degenerate, [], max_tokens=1_000, model_extra_body={"max_tokens": 2_000})

    assert len(result.failed_records) == 1
    assert "max_tokens 2000" in result.failed_records[0].reason


@pytest.mark.parametrize("label", ["", "   "], ids=["empty", "spaces"])
def test_a_blank_label_makes_the_whole_reply_malformed(label: str) -> None:
    """A reply with a good item and a blank-label item fails as unparseable; the good item is not kept."""
    reply = json.dumps({"entities": [_ALICE, {"value": "Bob", "label": label}]})

    with pytest.raises(ParserException) as raised:
        _augment(_ScriptedFacade([reply]))

    assert "blank label" in str(raised.value)
