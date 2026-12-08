# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A Rewrite record whose entities overlap, through ``Anonymizer.run()`` with a runner override or the stock runner.

A runner whose ``run()`` forwards to ``super().run()`` takes the detection frame as it is, so it can hand Rewrite a
replaced entity nested in another one; the stock runner folds the spans at its detect step. DataDesigner runs for real; only the HTTP model client is scripted, answering
by the step its prompt belongs to. The rewriter copies its tagged input with the tags stripped.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pandas as pd
import pytest
from data_designer.config.models import ModelConfig, ModelProvider
from data_designer.engine.models.clients import factory as client_factory
from data_designer.engine.models.clients.types import AssistantMessage, ChatCompletionRequest, ChatCompletionResponse

from anonymizer import Anonymizer
from anonymizer.config.anonymizer_config import AnonymizerConfig, AnonymizerInput, Rewrite
from anonymizer.config.rewrite import PrivacyGoal
from anonymizer.engine.constants import (
    COL_ENTITIES_BY_VALUE,
    COL_FINAL_ENTITIES,
    COL_FULL_REWRITE,
    COL_LATENT_ENTITIES,
    COL_REWRITE_REPLACEMENT_READY,
    COL_TAG_NOTATION,
    COL_TAGGED_TEXT,
    COL_TEXT,
)
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.detection.postprocess import EntitySpan, build_tagged_text, get_tag_notation
from anonymizer.engine.detection.result import DetectionFrame, _build_entities_by_value
from anonymizer.engine.rewrite.combined_rewrite_workflow import CombinedRewriteWorkflow
from anonymizer.engine.rewrite.rewrite_workflow import RewriteWorkflow
from tests.detector_results import as_detector_result

_TEXT = "Alice Smith met a colleague."
# (value, label, start, end): the first name lies inside the city.
_ENTITIES = [("Alice Smith", "first_name", 0, 11), ("Alice Smith met", "city", 0, 15)]
_FIELDS = ("value", "label", "start_position", "end_position")
_SYNTHETIC = {"first_name": "Syn8ae10d", "city": "Syn1f4223"}
_METHOD = {"first_name": "replace", "city": "generalize"}
_GOAL = PrivacyGoal(protect="Names and places", preserve="That a meeting happened")

# The step a request belongs to, by a phrase of its prompt; the first match wins.
_KINDS = (
    ("LATENT ENTITY & INFERENCE ANALYSIS", "latent"),
    ("Classify the text into ONE primary domain", "domain"),
    ("Create a sensitivity disposition", "disposition"),
    ("IMPORTANT MEANING UNITS", "meaning"),
    ("QUALITY-CHECK QUESTIONS", "quality_qa"),
    ("You are an expert writer", "rewriter"),
    ("privacy auditor", "privacy"),
    ("A student took", "compare"),
    ("reading comprehension exam", "quality"),
    ("helping to rewrite text for privacy", "repair"),
    ("Generate synthetic replacements", "replacement"),
    ("Hello!", "health"),
)


def _supplied(prompt: str) -> list[tuple[str, str]]:
    """The (id, label) of each entity the disposition prompt supplies."""
    return re.findall(
        r"""\{["']id["']: (\d+), ["']label["']: ["']([a-z_]+)["']""", "\n".join(_strings(json.loads(prompt)))
    )


def _disposition(prompt: str) -> str:
    """Each supplied entity's method from ``_METHOD``, by the id the prompt gives it."""
    entries = [
        {
            "id": int(i),
            "sensitivity": "high",
            "protection_method_suggestion": _METHOD[label],
            "low_sensitivity_reason": None,
        }
        for i, label in _supplied(prompt)
    ]
    return json.dumps({"sensitivity_disposition": entries})


def _strings(value: object) -> list[str]:
    """Every line of every string in a decoded request."""
    if isinstance(value, str):
        return value.splitlines()
    items = value.values() if isinstance(value, dict) else value if isinstance(value, list) else []
    return [line for item in items for line in _strings(item)]


def _copy_tagged_input(prompt: str) -> str:
    """The rewriter's reply: the line of its prompt that holds the record, with every tag stripped."""
    line = next(line for line in _strings(json.loads(prompt)) if "a colleague." in line and "</" in line)
    return json.dumps({"rewritten_text": re.sub(r"</?[a-z_]+>", "", line).strip()})


_REPLIES: dict[str, Any] = {
    "latent": json.dumps({"latent_entities": []}),
    "domain": '{"domain": "META_TEXT", "domain_confidence": 0.5}',
    "disposition": _disposition,
    "meaning": '{"units": [{"id": 1, "aspect": "Meeting", "unit": "Someone met a colleague.", "importance": "important"}]}',
    "quality_qa": json.dumps(
        {
            "items": [
                {
                    "id": 1,
                    "aspect": "Meeting",
                    "importance": "important",
                    "question": "Who was met?",
                    "reference_answer": "A colleague.",
                }
            ]
        }
    ),
    "rewriter": _copy_tagged_input,
    "privacy": lambda prompt: json.dumps(
        {
            "answers": [
                {"id": i, "answer": "no", "confidence": 0.9, "reason": "Read the text.", "evidence": []}
                for i in range(1, 3)
            ]
        }
    ),
    "compare": '{"per_item": [{"id": 1, "score": 0.9, "reason": "Close."}]}',
    "quality": '{"answers": [{"id": 1, "answer": "A colleague."}]}',
    "replacement": json.dumps(
        {
            "replacements": [
                {"original": value, "label": label, "synthetic": _SYNTHETIC[label]} for value, label, _, _ in _ENTITIES
            ]
        }
    ),
    "health": "{}",
}


class _Client:
    def __init__(self, prompts: dict[str, list[str]]) -> None:
        self._prompts = prompts

    def completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        prompt = json.dumps(request.messages, default=str)
        kind = next((k for marker, k in _KINDS if marker in prompt), "unknown")
        self._prompts.setdefault(kind, []).append(prompt)
        reply = _REPLIES[kind]
        return ChatCompletionResponse(message=AssistantMessage(content=reply(prompt) if callable(reply) else reply))

    async def acompletion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        return self.completion(request)

    def supports_chat_completion(self) -> bool:
        return True

    def close(self) -> None:
        return None

    async def aclose(self) -> None:
        return None


@pytest.fixture
def prompts(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    seen: dict[str, list[str]] = {}

    def create_model_client(model_config: ModelConfig, *args: Any, **kwargs: Any) -> _Client:
        return _Client(seen)

    monkeypatch.setattr(client_factory, "create_model_client", create_model_client)
    return seen


def _detect(frame: pd.DataFrame, **_: object) -> DetectionFrame:
    out = frame.copy()
    out[COL_FINAL_ENTITIES] = [
        {"entities": [dict(zip(_FIELDS, e, strict=True)) for e in _ENTITIES]} for _ in range(len(out))
    ]
    out[COL_ENTITIES_BY_VALUE] = [_build_entities_by_value(e) for e in out[COL_FINAL_ENTITIES]]
    out[COL_LATENT_ENTITIES] = [{"latent_entities": []} for _ in range(len(out))]
    out[COL_TAG_NOTATION] = [get_tag_notation(text) for text in out[COL_TEXT]]
    spans = [EntitySpan("", value, label, start, end, 1.0, "") for value, label, start, end in _ENTITIES]
    out[COL_TAGGED_TEXT] = [
        build_tagged_text(text, spans, notation=notation)
        for text, notation in zip(out[COL_TEXT], out[COL_TAG_NOTATION])
    ]
    return DetectionFrame(out, [], tuple(range(len(out))))


class _Staged(RewriteWorkflow):
    def run(self, dataframe: pd.DataFrame, **kwargs: Any) -> Any:
        return super().run(dataframe, **kwargs)


class _Combined(CombinedRewriteWorkflow):
    def run(self, dataframe: pd.DataFrame, **kwargs: Any) -> Any:
        return super().run(dataframe, **kwargs)


_PROVIDERS = [
    ModelProvider(name=n, endpoint="http://scripted.invalid/v1", api_key="k") for n in ("openrouter", "local-gliner2")
]


class _Custom:
    """A custom detector returning ``_detect``'s spans: it adds no span at a missed repeat, as the built-in does."""

    def run(self, dataframe: pd.DataFrame, **_: object) -> Any:
        return as_detector_result(dataframe, _detect(dataframe))


def _run(tmp_path: Path, mode: str, override: bool = True, builtin: bool = True) -> Any:
    """Run ``_TEXT`` in ``mode``, through a forwarding ``run()`` override or, with ``override`` False, the stock
    runner (``run_with_detection``); with ``builtin`` False, through a custom detector."""
    detector: Any = EntityDetectionWorkflow(adapter=Mock()) if builtin else _Custom()
    if builtin:
        detector.detect_frame = Mock(side_effect=_detect)
    anonymizer = Anonymizer(
        model_providers=_PROVIDERS, artifact_path=tmp_path / "artifacts", detection_workflow=detector
    )
    adapter = anonymizer._adapter
    if override and mode == "combined":
        anonymizer._combined_rewrite_runner = _Combined(adapter=adapter)
    elif override:
        anonymizer._rewrite_runner = _Staged(adapter=adapter)
    path = tmp_path / "input.csv"
    pd.DataFrame({"text": [_TEXT]}).to_csv(path, index=False)
    config = AnonymizerConfig(
        rewrite=Rewrite(privacy_goal=_GOAL, use_combined_graph=mode == "combined", max_repair_iterations=0),
        emit_telemetry=False,
    )
    return anonymizer.run(config=config, data=AnonymizerInput(source=str(path), text_column="text"))


@pytest.mark.parametrize("mode", ["staged", "combined"])
def test_a_replaced_entity_nested_in_another_gives_way_to_the_outer_one(
    tmp_path: Path, prompts: dict[str, list[str]], monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """The run folds the spans as the detect step does: of the first name inside the city, the city stays, and its
    substitute replaces the whole span, with no tail of the inner one left."""
    monkeypatch.setitem(_METHOD, "city", "replace")

    result = _run(tmp_path, mode)

    assert result.failed_records == []
    row = result.dataframe.iloc[0]
    assert row["text_rewritten"] == "Syn1f4223 a colleague."
    assert not row["needs_human_review"]


@pytest.mark.parametrize("override", [True, False], ids=["override", "stock"])
@pytest.mark.parametrize("mode", ["staged", "combined"])
def test_a_folded_value_to_replace_that_the_rewrite_keeps_is_withheld(
    tmp_path: Path, prompts: dict[str, list[str]], mode: str, override: bool
) -> None:
    """The fold drops the first name's span, but its value stays in the view the disposition and the replacement
    check read. The disposition replaces it, but the city around it is only generalized, so no substitute covers it
    and the row is not ready. The rewriter copies the original and the judge sees no leak: the replacement check finds
    "Alice Smith" in the output, so the rewritten text is withheld and the record flagged; the trace keeps the
    candidate."""
    result = _run(tmp_path, mode, override)

    assert result.failed_records == []
    (disposition,) = prompts["disposition"]
    assert sorted(label for _, label in _supplied(disposition)) == ["city", "first_name"]
    row = result.dataframe.iloc[0]
    assert row["text_rewritten"] is None
    assert row["needs_human_review"]
    trace = result.trace_dataframe.iloc[0]
    assert not trace[COL_REWRITE_REPLACEMENT_READY]
    assert trace[COL_FULL_REWRITE]["rewritten_text"] == "Alice Smith met a colleague."


@pytest.mark.parametrize("mode", ["staged", "combined"])
def test_the_stock_runner_withholds_a_folded_value_the_rewrite_keeps_as_not_met(
    tmp_path: Path, prompts: dict[str, list[str]], mode: str
) -> None:
    """Through ``run_with_detection`` the nested spans fold at the detect step; the kept inner value fails
    ``replacements_applied``, so the outcome is ``not_met`` and unavailable, and ``leftovers`` has no output to
    count."""
    result = _run(tmp_path, mode, override=False)

    outcome = result.outcome(0)
    assert outcome.qualification == "not_met"
    assert not outcome.available
    assert [(r.code, r.check) for r in outcome.reasons] == [("failed", "replacements_applied")]
    assert result.dataframe.iloc[0]["text_rewritten"] is None
    assert result.dataframe.iloc[0]["needs_human_review"]
    with pytest.raises(ValueError, match="no rewritten text"):
        result.leftovers(0)


@pytest.mark.parametrize("mode", ["staged", "combined"])
def test_a_value_kept_only_within_the_bound_stays_released_and_met(
    tmp_path: Path, prompts: dict[str, list[str]], monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """The source holds "Alice" twice and a custom detector spans only the first (the built-in would span the
    repeat). The rewrite replaces the detected one and keeps the other: within the bound, so ``replacements_applied``
    holds, the text is released and the outcome is ``met``; only ``undetected_value_kept`` flags it."""
    entities = [("Alice", "first_name", 0, 5)]
    monkeypatch.setattr(sys.modules[__name__], "_TEXT", "Alice met a colleague. Alice left.")
    monkeypatch.setattr(sys.modules[__name__], "_ENTITIES", entities)
    replacements = [{"original": "Alice", "label": "first_name", "synthetic": _SYNTHETIC["first_name"]}]
    monkeypatch.setitem(_REPLIES, "replacement", json.dumps({"replacements": replacements}))

    result = _run(tmp_path, mode, override=False, builtin=False)

    assert result.failed_records == []
    outcome = result.outcome(0)
    assert outcome.qualification == "met"
    assert outcome.available
    row = result.dataframe.iloc[0]
    assert row["text_rewritten"] == "Syn8ae10d met a colleague. Alice left."
    assert row["needs_human_review"]
    assert [(x.value, x.undetected_kept, x.over_bound) for x in result.leftovers(0)] == [("Alice", True, False)]
