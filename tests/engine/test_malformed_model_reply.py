# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A malformed model reply through the real DataDesigner run and model facade.

Only the HTTP client is scripted: DataDesigner builds the facades, runs the columns and records failed rows.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import logging
from collections import defaultdict
from collections.abc import Generator
from pathlib import Path
from typing import Any, TypedDict
from unittest.mock import Mock

import pandas as pd
import pytest
from data_designer.config.column_configs import LLMStructuredColumnConfig
from data_designer.config.models import ModelConfig
from data_designer.config.run_config import RunConfig
from data_designer.engine.models.clients import factory as client_factory
from data_designer.engine.models.clients.types import AssistantMessage, ChatCompletionRequest, ChatCompletionResponse
from data_designer.interface.data_designer import DataDesigner

from anonymizer.config.anonymizer_config import AnonymizerConfig, AnonymizerInput, Detect, Rewrite
from anonymizer.config.models import DetectionModelSelection, RewriteModelSelection
from anonymizer.config.rewrite import PrivacyGoal
from anonymizer.config.rewrite_review import RewriteFinding, RewriteReview
from anonymizer.engine.constants import (
    COL_ANY_HIGH_LEAKED,
    COL_AUGMENTED_ENTITIES,
    COL_DETECTED_ENTITIES,
    COL_DOMAIN,
    COL_DOMAIN_SUPPLEMENT,
    COL_DOMAIN_UNAVAILABLE,
    COL_ENTITIES_BY_VALUE,
    COL_ENTITY_CLASSIFICATION,
    COL_FINAL_ENTITIES,
    COL_FULL_REWRITE,
    COL_LATENT_ENTITIES,
    COL_LEAKAGE_MASS,
    COL_MEANING_UNITS,
    COL_MEANING_UNITS_SERIALIZED,
    COL_NEEDS_HUMAN_REVIEW,
    COL_NEEDS_REPAIR,
    COL_PRIVACY_QA,
    COL_PRIVACY_QA_REANSWER,
    COL_QUALITY_QA,
    COL_QUALITY_QA_COMPARE,
    COL_QUALITY_QA_REANSWER,
    COL_RAW_SENSITIVITY_DISPOSITION,
    COL_REPAIR_ITERATIONS,
    COL_REPLACEMENT_MAP_FOR_PROMPT,
    COL_REWRITE_BASELINE_TEXT,
    COL_REWRITE_DISPOSITION_BLOCK,
    COL_REWRITE_REPLACEMENT_READY,
    COL_REWRITE_TAGGED_TEXT,
    COL_REWRITTEN_TEXT,
    COL_REWRITTEN_TEXT_INITIAL,
    COL_REWRITTEN_TEXT_NEXT,
    COL_SENSITIVITY_DISPOSITION,
    COL_TAG_NOTATION,
    COL_TAGGED_TEXT,
    COL_TEXT,
    COL_UTILITY_SCORE,
    COL_WEIGHTED_LEAKAGE_RATE,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.detection_workflow import EntityDetectionWorkflow
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.graph_core.authoring import GraphScope, ProtectionGraph
from anonymizer.engine.graph_core.span import Span
from anonymizer.engine.ndd.adapter import NddAdapter
from anonymizer.engine.ndd.model_loader import load_default_model_selection
from anonymizer.engine.rewrite import combined_rewrite_workflow as combined
from anonymizer.engine.rewrite.combined_rewrite_workflow import CombinedRewriteWorkflow
from anonymizer.engine.rewrite.domain_classification import _DOMAIN_BY_ENUM, DomainClassificationWorkflow
from anonymizer.engine.rewrite.evaluate import EvaluateWorkflow
from anonymizer.engine.rewrite.parsers import normalize_payload
from anonymizer.engine.rewrite.qa_generation import QAGenerationWorkflow
from anonymizer.engine.rewrite.rewrite_generation import RewriteGenerationWorkflow
from anonymizer.engine.rewrite.rewrite_workflow import RewriteWorkflow
from anonymizer.engine.rewrite.sensitivity_disposition import SensitivityDispositionWorkflow
from anonymizer.engine.schemas import Domain
from anonymizer.interface.anonymizer import Anonymizer
from tests.conftest import detection_context
from tests.scripted_models import GOOD_QA, MESSAGE_COUNTS, OTHER_REPLIES, OTHER_TEXT, PROVIDER, ScriptedClient, model

_DETECTOR = "scripted-detector"
_VALIDATOR = "scripted-validator"
_AUGMENTER = "scripted-augmenter"
_TEXT = "Card ending in 7312 will be charged."

# A reply with no entities list at all. (The 11-14 shape, an item the parser's repair leaves without a label, now
# parses: the blank item is dropped and the reply kept.)
_MALFORMED_AUGMENTER = '```json\n{"entities": "7312 will be charged"}\n```'
_GOOD_AUGMENTER = '```json\n{"entities": [{"value": "7312", "label": "card_last_four"}]}\n```'
_KEEP_C1 = '```json\n{"decisions": [{"id": "c1", "decision": "keep", "proposed_label": "", "reason": ""}]}\n```'
_MALFORMED_QA = (
    '```json\n{"items": [{"id": 1, "aspect": "Charge", "importance": "important", "question": "What?"}]}\n```'
)


def _ids(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` with the record id column the ``Anonymizer`` seam attaches before the detect step."""
    return frame.assign(**{RECORD_ID_COLUMN: [f"r{i}" for i in range(len(frame))]})


_Replies = tuple[dict[str, list[str]], dict[str, int]]


def _script_client(
    monkeypatch: pytest.MonkeyPatch, client: type[ScriptedClient], script: dict[str, list[str]]
) -> _Replies:
    calls: dict[str, int] = defaultdict(int)
    MESSAGE_COUNTS.clear()

    def create_model_client(model_config: ModelConfig, *args: Any, **kwargs: Any) -> ScriptedClient:
        return client(model_config.alias, script, calls)

    monkeypatch.setattr(client_factory, "create_model_client", create_model_client)
    return script, calls


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> _Replies:
    return _script_client(monkeypatch, ScriptedClient, {})


def _retry_config() -> RunConfig:
    return RunConfig(max_conversation_restarts=1, max_conversation_correction_steps=2, otel_metrics_port=None)


def _adapter(tmp_path: Path, run_config: RunConfig | None = None) -> NddAdapter:
    data_designer = DataDesigner(artifact_path=tmp_path, model_providers=[PROVIDER])
    if run_config is not None:
        data_designer.set_run_config(run_config)
    return NddAdapter(data_designer=data_designer)


def _detect(tmp_path: Path, run_config: RunConfig | None = None):
    selection = DetectionModelSelection(
        entity_detector=_DETECTOR,
        entity_validator=[_VALIDATOR],
        entity_augmenter=_AUGMENTER,
        latent_detector=_AUGMENTER,
    )
    return EntityDetectionWorkflow(adapter=_adapter(tmp_path, run_config)).detect_and_validate_entities(
        pd.DataFrame({COL_TEXT: [_TEXT, OTHER_TEXT]}),
        options=Detect(gliner_threshold=0.3).resolve(),
        context=detection_context([model(_DETECTOR), model(_VALIDATOR), model(_AUGMENTER)], selection),
    )


def test_augmenter_retries_a_malformed_reply_instead_of_dropping_the_record(tmp_path: Path, scripted: _Replies) -> None:
    script, calls = scripted
    script[_DETECTOR] = [json.dumps({"entities": []})]
    script[_AUGMENTER] = [_MALFORMED_AUGMENTER, _GOOD_AUGMENTER]
    script[_VALIDATOR] = [_KEEP_C1]  # the augmenter's value is validated with the detector's

    result = _detect(tmp_path)

    assert result.failed_records == []
    assert calls[_AUGMENTER] == 2
    assert len(result.dataframe) == 2
    entities = result.dataframe[COL_DETECTED_ENTITIES].iloc[0]["entities"]
    assert [(e["value"], e["label"]) for e in entities] == [("7312", "card_last_four")]
    assert COL_AUGMENTED_ENTITIES in result.dataframe.columns


def test_augmenter_reply_malformed_on_every_attempt_still_fails_the_record(tmp_path: Path, scripted: _Replies) -> None:
    script, calls = scripted
    script[_DETECTOR] = [json.dumps({"entities": []})]
    script[_AUGMENTER] = [_MALFORMED_AUGMENTER]

    result = _detect(tmp_path)

    assert len(result.dataframe) == 1
    assert [record.step for record in result.failed_records] == ["entity-detection"]
    # One grounding attempt, given the run config's restarts (DataDesigner default 5).
    assert calls[_AUGMENTER] == 6


def test_augmenter_uses_the_run_config_restarts_and_corrections(tmp_path: Path, scripted: _Replies) -> None:
    script, calls = scripted
    script[_DETECTOR] = [json.dumps({"entities": []})]
    script[_AUGMENTER] = [_MALFORMED_AUGMENTER]

    result = _detect(tmp_path, _retry_config())

    assert [record.step for record in result.failed_records] == ["entity-detection"]
    # Two conversations (1 restart), each a first request plus 2 corrections that grow the conversation.
    first = MESSAGE_COUNTS[_AUGMENTER][0]
    assert MESSAGE_COUNTS[_AUGMENTER] == [first, first + 2, first + 4] * 2
    assert calls[_AUGMENTER] == 6


def _quality_qa(tmp_path: Path):
    alias = "scripted-qa"
    selection = RewriteModelSelection.model_validate(
        {**load_default_model_selection().rewrite.model_dump(), "qa_generator": alias}
    )
    (column,) = [
        c
        for c in QAGenerationWorkflow().columns(selected_models=selection)
        if isinstance(c, LLMStructuredColumnConfig) and c.name == COL_QUALITY_QA
    ]
    return _adapter(tmp_path).run_workflow(
        pd.DataFrame(
            {COL_TEXT: [_TEXT, OTHER_TEXT], COL_MEANING_UNITS_SERIALIZED: ["1. A card is charged.", OTHER_TEXT]}
        ),
        model_configs=[model(alias)],
        columns=[column],
        workflow_name="rewrite-pipeline",
    ), alias


def test_quality_qa_already_retries_a_malformed_reply(tmp_path: Path, scripted: _Replies) -> None:
    script, calls = scripted
    script["scripted-qa"] = [_MALFORMED_QA, GOOD_QA]

    result, alias = _quality_qa(tmp_path)

    assert result.failed_records == []
    assert len(result.dataframe) == 2
    assert calls[alias] == 2


def test_quality_qa_response_malformed_on_every_attempt_keeps_the_row_without_quality_questions(
    tmp_path: Path, scripted: _Replies
) -> None:
    script, calls = scripted
    script["scripted-qa"] = [_MALFORMED_QA]

    result, alias = _quality_qa(tmp_path)

    assert result.failed_records == []
    assert len(result.dataframe) == 2
    assert pd.isna(result.dataframe.iloc[0][COL_QUALITY_QA])
    assert calls[alias] == 6


# --- Rewrite evaluation: a response that never parses keeps the row with its evaluation unavailable ---

_EVALUATOR = "scripted-evaluator"
_EVAL_TEXT = "A card will be charged."
_EVAL_QUALITY_QA = {
    "items": [
        {"id": 1, "aspect": "Charge", "importance": "important", "question": "What?", "reference_answer": "Card."}
    ]
}
_EVAL_PRIVACY_QA = {
    "items": [
        {
            "id": 1,
            "question": "Is the card number 7312?",
            "sensitivity": "high",
            "entity_label": "card_last_four",
            "entity_value": "7312",
            "category": "direct_identifier",
        }
    ]
}
_PRIVACY_GOAL = PrivacyGoal(protect="Card numbers and other direct identifiers", preserve="That a charge happens")
_QUALITY_RESPONSE = '{"answers": [{"id": 1, "answer": "A card."}]}'
_COMPARE_RESPONSE = '{"per_item": [{"id": 1, "score": 0.8, "reason": "Close."}]}'


def _privacy_response(reason: str) -> str:
    return json.dumps({"answers": [{"id": 1, "answer": "no", "confidence": 0.9, "reason": reason, "evidence": []}]})


def _ask_kind(request: ChatCompletionRequest) -> str:
    prompt = json.dumps(request.messages, default=str)
    if "privacy auditor" in prompt:
        return "privacy"
    return "compare" if "A student took" in prompt else "quality"


class _EvaluatorClient(ScriptedClient):
    """Responses per evaluate call (``quality``, ``privacy``, ``compare``) for the record under test, else well formed."""

    def _response(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        kind = _ask_kind(request)
        if OTHER_TEXT in json.dumps(request.messages, default=str):
            good = {"quality": _QUALITY_RESPONSE, "privacy": _privacy_response("Absent."), "compare": _COMPARE_RESPONSE}
            return ChatCompletionResponse(message=AssistantMessage(content=good[kind]))
        responses = self._script.get(kind) or [_QUALITY_RESPONSE if kind == "quality" else _COMPARE_RESPONSE]
        index = self._calls[kind]
        self._calls[kind] += 1
        MESSAGE_COUNTS[kind].append(len(request.messages))
        return ChatCompletionResponse(message=AssistantMessage(content=responses[min(index, len(responses) - 1)]))


@pytest.fixture
def evaluator(monkeypatch: pytest.MonkeyPatch) -> _Replies:
    return _script_client(monkeypatch, _EvaluatorClient, {"privacy": [_privacy_response("Absent.")]})


def _evaluate_rows(tmp_path: Path, quality_qa: Any, rewritten_text: Any = _EVAL_TEXT) -> Any:
    selection = RewriteModelSelection.model_validate(
        {**load_default_model_selection().rewrite.model_dump(), "evaluator": _EVALUATOR}
    )
    evaluation = Rewrite(privacy_goal=_PRIVACY_GOAL).evaluation
    other_quality = {"items": [{**_EVAL_QUALITY_QA["items"][0], "reference_answer": OTHER_TEXT}]}
    return _adapter(tmp_path).run_workflow(
        pd.DataFrame(
            {
                COL_REWRITTEN_TEXT: [rewritten_text, OTHER_TEXT],
                COL_QUALITY_QA: [quality_qa, other_quality],
                COL_PRIVACY_QA: [_EVAL_PRIVACY_QA, _EVAL_PRIVACY_QA],
            }
        ),
        model_configs=[model(_EVALUATOR)],
        columns=EvaluateWorkflow(adapter=Mock()).columns(selected_models=selection, evaluation=evaluation),
        workflow_name="rewrite-evaluate-0",
    )


def test_privacy_response_unparsed_on_every_attempt_keeps_the_row_without_a_privacy_verdict(
    tmp_path: Path, evaluator: _Replies
) -> None:
    script, calls = evaluator
    script["privacy"] = ["I cannot answer that."]

    result = _evaluate_rows(tmp_path, _EVAL_QUALITY_QA)

    assert result.failed_records == []
    row = result.dataframe.iloc[0]
    assert pd.isna(row[COL_PRIVACY_QA_REANSWER])
    assert all(pd.isna(row[c]) for c in (COL_LEAKAGE_MASS, COL_WEIGHTED_LEAKAGE_RATE, COL_ANY_HIGH_LEAKED))
    assert row[COL_UTILITY_SCORE] == pytest.approx(0.8)
    assert not row[COL_NEEDS_REPAIR]  # unavailable evidence goes to review, not repair


def test_evaluate_calls_restart_once_after_their_corrections(tmp_path: Path, evaluator: _Replies) -> None:
    script, calls = evaluator
    script["privacy"] = ["I cannot answer that."]

    _evaluate_rows(tmp_path, _EVAL_QUALITY_QA)

    # Two conversations, each a first request plus 3 corrections that grow the conversation.
    first = MESSAGE_COUNTS["privacy"][0]
    assert MESSAGE_COUNTS["privacy"] == [first, first + 2, first + 4, first + 6] * 2
    assert calls["privacy"] == 8


def test_quality_response_unparsed_skips_the_comparison_and_leaves_utility_unavailable(
    tmp_path: Path, evaluator: _Replies
) -> None:
    script, calls = evaluator
    script["quality"] = ["I cannot answer that."]

    result = _evaluate_rows(tmp_path, _EVAL_QUALITY_QA)

    assert result.failed_records == []
    row = result.dataframe.iloc[0]
    assert pd.isna(row[COL_QUALITY_QA_REANSWER])
    assert pd.isna(row[COL_QUALITY_QA_COMPARE])
    assert pd.isna(row[COL_UTILITY_SCORE])
    assert row[COL_LEAKAGE_MASS] == 0.0
    assert calls["compare"] == 0


@pytest.mark.parametrize(
    ("reason", "kept"),
    [("x" * 201, "x" * 200), ("", "Model returned an empty reason.")],
    ids=["too-long", "empty"],
)
def test_privacy_reason_outside_its_limits_does_not_reject_the_response(
    tmp_path: Path, evaluator: _Replies, reason: str, kept: str
) -> None:
    script, calls = evaluator
    script["privacy"] = [_privacy_response(reason)]

    result = _evaluate_rows(tmp_path, _EVAL_QUALITY_QA)

    assert result.failed_records == []
    assert calls["privacy"] == 1
    assert result.dataframe.iloc[0][COL_PRIVACY_QA_REANSWER]["answers"][0]["reason"] == kept


# --- Rewrite pipeline: a response that never parses keeps the row with the site's unavailable value ---

_DOMAIN = "scripted-domain"


def _domain(tmp_path: Path, run_config: RunConfig | None = None):
    selection = RewriteModelSelection.model_validate(
        {**load_default_model_selection().rewrite.model_dump(), "domain_classifier": _DOMAIN}
    )
    return _adapter(tmp_path, run_config).run_workflow(
        pd.DataFrame({COL_TEXT: [_TEXT, OTHER_TEXT]}),
        model_configs=[model(_DOMAIN)],
        columns=DomainClassificationWorkflow().columns(selected_models=selection),
        workflow_name="rewrite-pipeline",
    )


def test_domain_response_unparsed_on_every_attempt_keeps_the_row_as_other(tmp_path: Path, scripted: _Replies) -> None:
    script, calls = scripted
    script[_DOMAIN] = ["I cannot answer that."]

    result = _domain(tmp_path)

    assert result.failed_records == []
    assert len(result.dataframe) == 2
    row = result.dataframe.iloc[0]
    assert row[COL_DOMAIN]["domain"] == "OTHER"
    assert row[COL_DOMAIN_UNAVAILABLE]
    assert row[COL_DOMAIN_SUPPLEMENT] == _DOMAIN_BY_ENUM[Domain.OTHER].quality_supplement
    assert calls[_DOMAIN] == 6  # the run config's budget (DataDesigner default: 5 restarts)


def test_domain_response_uses_the_run_config_restarts_and_corrections(tmp_path: Path, scripted: _Replies) -> None:
    script, calls = scripted
    script[_DOMAIN] = ["I cannot answer that."]

    result = _domain(tmp_path, _retry_config())

    assert result.failed_records == []
    first = MESSAGE_COUNTS[_DOMAIN][0]
    assert MESSAGE_COUNTS[_DOMAIN] == [first, first + 2, first + 4] * 2
    assert calls[_DOMAIN] == 6


def test_domain_response_that_parses_is_kept_as_returned(tmp_path: Path, scripted: _Replies) -> None:
    script, calls = scripted
    script[_DOMAIN] = ["I cannot answer that.", '{"domain": "FINANCIAL", "domain_confidence": 0.9}']

    result = _domain(tmp_path)

    assert result.failed_records == []
    assert result.dataframe.iloc[0][COL_DOMAIN] == {"domain": "FINANCIAL", "domain_confidence": 0.9}
    assert not result.dataframe.iloc[0][COL_DOMAIN_UNAVAILABLE]
    assert calls[_DOMAIN] == 2


def test_domain_response_of_other_at_zero_confidence_is_a_response_not_the_fallback(
    tmp_path: Path, scripted: _Replies
) -> None:
    script, calls = scripted
    script[_DOMAIN] = ['{"domain": "OTHER", "domain_confidence": 0.0}']

    result = _domain(tmp_path)

    row = result.dataframe.iloc[0]
    assert row[COL_DOMAIN] == {"domain": "OTHER", "domain_confidence": 0.0}
    assert not row[COL_DOMAIN_UNAVAILABLE]


_MEANING = "scripted-meaning"
_DISPOSITION = {
    "sensitivity_disposition": [
        {
            "id": 1,
            "source": "tagged",
            "category": "direct_identifier",
            "sensitivity": "high",
            "entity_label": "card_last_four",
            "entity_value": "7312",
            "protection_method_suggestion": "replace",
        }
    ]
}


def _qa_pipeline(tmp_path: Path):
    selection = RewriteModelSelection.model_validate(
        {
            **load_default_model_selection().rewrite.model_dump(),
            "meaning_extractor": _MEANING,
            "qa_generator": "scripted-qa",
        }
    )
    domain = {"domain": "OTHER", "domain_confidence": 0.5}
    return _adapter(tmp_path).run_workflow(
        pd.DataFrame(
            {
                COL_TEXT: [_TEXT, OTHER_TEXT],
                COL_DOMAIN: [domain, domain],
                COL_DOMAIN_SUPPLEMENT: ["Keep the charge.", "Keep it."],
                COL_SENSITIVITY_DISPOSITION: [_DISPOSITION, _DISPOSITION],
            }
        ),
        model_configs=[model(_MEANING), model("scripted-qa")],
        columns=QAGenerationWorkflow().columns(selected_models=selection),
        workflow_name="rewrite-pipeline",
    )


def test_meaning_units_response_unparsed_keeps_the_row_and_skips_the_quality_questions(
    tmp_path: Path, scripted: _Replies
) -> None:
    script, calls = scripted
    script[_MEANING] = ["I cannot answer that."]
    script["scripted-qa"] = [GOOD_QA]

    result = _qa_pipeline(tmp_path)

    assert result.failed_records == []
    row = result.dataframe.iloc[0]
    assert pd.isna(row[COL_MEANING_UNITS])
    assert pd.isna(row[COL_QUALITY_QA])
    assert calls[_MEANING] == 6
    assert calls["scripted-qa"] == 0  # not asked about missing meaning units
    assert row[COL_PRIVACY_QA]["items"][0]["entity_value"] == "7312"  # privacy questions do not depend on them
    assert result.dataframe.iloc[1][COL_QUALITY_QA]["items"]


def test_evaluation_without_quality_questions_leaves_utility_unavailable_and_still_scores_privacy(
    tmp_path: Path, evaluator: _Replies
) -> None:
    script, calls = evaluator

    result = _evaluate_rows(tmp_path, quality_qa=None)

    assert result.failed_records == []
    row = result.dataframe.iloc[0]
    assert pd.isna(row[COL_QUALITY_QA_REANSWER])
    assert pd.isna(row[COL_UTILITY_SCORE])
    assert row[COL_LEAKAGE_MASS] == 0.0
    assert calls["quality"] == 0
    assert calls["compare"] == 0
    assert calls["privacy"] == 1
    assert result.dataframe.iloc[1][COL_UTILITY_SCORE] == pytest.approx(0.8)


def _combined(tmp_path: Path, quality_qa: Any, rewritten_text: Any = _EVAL_TEXT) -> pd.DataFrame:
    """Combined mode's evaluation and finalize columns in one real DataDesigner graph, as CombinedRewriteWorkflow runs them."""
    selection = RewriteModelSelection.model_validate(
        {**load_default_model_selection().rewrite.model_dump(), "evaluator": _EVALUATOR, "repairer": _EVALUATOR}
    )
    evaluation = Rewrite(privacy_goal=_PRIVACY_GOAL, max_repair_iterations=0).evaluation
    state = combined._evaluation_state(0, COL_REWRITTEN_TEXT_INITIAL)
    columns = [
        *combined._evaluation_columns(Mock(), selected_models=selection, evaluation=evaluation, state=state),
        combined._finalization_column([state]),
    ]
    other_quality = {"items": [{**_EVAL_QUALITY_QA["items"][0], "reference_answer": OTHER_TEXT}]}
    result = _adapter(tmp_path).run_workflow(
        pd.DataFrame(
            {
                COL_TEXT: [_TEXT, OTHER_TEXT],
                COL_REWRITTEN_TEXT_INITIAL: [rewritten_text, OTHER_TEXT],
                COL_REWRITE_BASELINE_TEXT: [_EVAL_TEXT, OTHER_TEXT],
                COL_QUALITY_QA: [quality_qa, other_quality],
                COL_PRIVACY_QA: [_EVAL_PRIVACY_QA, _EVAL_PRIVACY_QA],
                COL_REWRITE_REPLACEMENT_READY: [True, True],
            }
        ),
        model_configs=[model(_EVALUATOR)],
        columns=columns,
        workflow_name="rewrite-combined",
    )
    assert result.failed_records == []
    return result.dataframe


def test_combined_evaluation_without_quality_questions_keeps_the_privacy_metrics(
    tmp_path: Path, evaluator: _Replies
) -> None:
    script, calls = evaluator

    frame = _combined(tmp_path, quality_qa=None)

    row = frame.iloc[0]
    assert row[COL_REWRITTEN_TEXT] == _EVAL_TEXT
    assert pd.isna(row[COL_UTILITY_SCORE])
    assert row[COL_LEAKAGE_MASS] == 0.0
    assert calls["quality"] == 0


_REWRITER = "scripted-rewriter"


def _rewrite(tmp_path: Path, disposition_block: Any = "[]"):
    selection = RewriteModelSelection.model_validate(
        {**load_default_model_selection().rewrite.model_dump(), "rewriter": _REWRITER}
    )
    columns = [
        column
        for column in RewriteGenerationWorkflow().columns(selected_models=selection, privacy_goal=_PRIVACY_GOAL)
        if column.name in (COL_FULL_REWRITE, COL_REWRITTEN_TEXT)
    ]
    return _adapter(tmp_path).run_workflow(
        pd.DataFrame(
            {
                COL_TAG_NOTATION: ["xml", "xml"],
                COL_REWRITE_TAGGED_TEXT: [_TEXT, OTHER_TEXT],
                COL_REPLACEMENT_MAP_FOR_PROMPT: ['{"replacements": []}', '{"replacements": []}'],
                COL_REWRITE_DISPOSITION_BLOCK: [disposition_block, "[]"],
                COL_REWRITE_REPLACEMENT_READY: [True, True],
            }
        ),
        model_configs=[model(_REWRITER)],
        columns=columns,
        workflow_name="rewrite-pipeline",
    )


def test_rewrite_response_unparsed_on_every_attempt_keeps_the_row_without_a_rewrite(
    tmp_path: Path, scripted: _Replies
) -> None:
    script, calls = scripted
    script[_REWRITER] = ["Here is your rewrite: a card is charged."]

    result = _rewrite(tmp_path)

    assert result.failed_records == []
    row = result.dataframe.iloc[0]
    assert pd.isna(row[COL_FULL_REWRITE])
    assert pd.isna(row[COL_REWRITTEN_TEXT])
    assert calls[_REWRITER] == 6
    assert result.dataframe.iloc[1][COL_REWRITTEN_TEXT] == OTHER_TEXT


def test_evaluation_of_a_missing_rewrite_asks_nothing_and_leaves_every_metric_unavailable(
    tmp_path: Path, evaluator: _Replies
) -> None:
    script, calls = evaluator

    result = _evaluate_rows(tmp_path, quality_qa=_EVAL_QUALITY_QA, rewritten_text=None)

    assert result.failed_records == []
    row = result.dataframe.iloc[0]
    assert all(pd.isna(row[c]) for c in (COL_QUALITY_QA_REANSWER, COL_PRIVACY_QA_REANSWER, COL_QUALITY_QA_COMPARE))
    assert all(pd.isna(row[c]) for c in (COL_UTILITY_SCORE, COL_LEAKAGE_MASS, COL_ANY_HIGH_LEAKED))
    assert not row[COL_NEEDS_REPAIR]
    assert dict(calls) == {}  # no request renders a missing text as "None"
    assert result.dataframe.iloc[1][COL_UTILITY_SCORE] == pytest.approx(0.8)


def test_combined_evaluation_of_a_missing_rewrite_keeps_the_row_withheld(tmp_path: Path, evaluator: _Replies) -> None:
    script, calls = evaluator

    frame = _combined(tmp_path, quality_qa=_EVAL_QUALITY_QA, rewritten_text=None)

    row = frame.iloc[0]
    assert pd.isna(row[COL_REWRITTEN_TEXT])
    assert pd.isna(row[COL_LEAKAGE_MASS])
    assert dict(calls) == {}
    assert frame.iloc[1][COL_REWRITTEN_TEXT] == OTHER_TEXT


# --- Repair: a response that never parses keeps the row, withholds its rewrite and flags it ---

_REPAIRER = "scripted-repairer"
_REPAIRED_TEXT = "A charge will happen."
_LEAK = json.dumps(
    {"answers": [{"id": 1, "answer": "yes", "confidence": 0.9, "reason": "Stated.", "evidence": ["7312"]}]}
)


class _RepairClient(_EvaluatorClient):
    """The repairer answers from ``script["repair"]``; every other alias answers as the evaluator does."""

    def _response(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        if self._alias != _REPAIRER:
            return super()._response(request)
        responses = self._script["repair"]
        parts = [m["content"] if isinstance(m["content"], list) else [{"text": m["content"]}] for m in request.messages]
        self._script.setdefault("repair-prompts", []).append("\n".join(p["text"] for ps in parts for p in ps))
        index = self._calls["repair"]
        self._calls["repair"] += 1
        return ChatCompletionResponse(message=AssistantMessage(content=responses[min(index, len(responses) - 1)]))


@pytest.fixture
def repairer(monkeypatch: pytest.MonkeyPatch) -> _Replies:
    return _script_client(monkeypatch, _RepairClient, {"privacy": [_LEAK]})


class _StagedLoop(RewriteWorkflow):
    """Staged mode with only its evaluate-repair loop, over rows that already hold a rewrite."""

    def _produce(self, rows: Any, **options: Any) -> Any:
        options = {**options, **_scripted_models()}
        return self._evaluate_repair_stages(
            rows,
            model_configs=options["model_configs"],
            selected_models=options["selected_models"],
            privacy_goal=options["privacy_goal"],
            evaluation=options["evaluation"],
            preview_num_records=None,
        )


class _CombinedLoop(CombinedRewriteWorkflow):
    """Combined mode's evaluation, repair and finalize columns in one graph, over rows that already hold a rewrite."""

    def _produce(self, rows: Any, **options: Any) -> Any:
        options = {**options, **_scripted_models()}
        graph = self._evaluation_graph(
            options["selected_models"], options["privacy_goal"], options["evaluation"], None, rows.review
        )

        def generate() -> None:
            seed = rows.frame.rename(columns={COL_REWRITTEN_TEXT: COL_REWRITTEN_TEXT_INITIAL})
            result = self._adapter.run_workflow(
                seed, model_configs=options["model_configs"], columns=graph.columns, workflow_name="rewrite-combined"
            )
            rows.failed.extend(result.failed_records)
            rows.frame = result.dataframe.drop(columns=graph.internal_columns, errors="ignore")

        return generate


def _scripted_models() -> dict[str, Any]:
    """The evaluator and repairer models the loops run with, whatever models their caller passes."""
    selection = RewriteModelSelection.model_validate(
        {**load_default_model_selection().rewrite.model_dump(), "evaluator": _EVALUATOR, "repairer": _REPAIRER}
    )
    return {"model_configs": [model(_EVALUATOR), model(_REPAIRER)], "selected_models": selection}


_EMPTY_DISPOSITION = {"sensitivity_disposition": []}


def _seeded_rows(
    rewritten_text: str | None = _EVAL_TEXT, privacy_qa: dict | None = None, disposition: object = _EMPTY_DISPOSITION
) -> pd.DataFrame:
    """The record under test and a clean record, each with a rewrite and the columns its evaluation reads.

    ``privacy_qa`` and ``disposition`` replace the record under test's privacy questions and disposition; the clean
    record keeps the ones it answers."""
    other_quality = {"items": [{**_EVAL_QUALITY_QA["items"][0], "reference_answer": OTHER_TEXT}]}
    entities = {"entities_by_value": [{"value": "7312", "labels": ["card_last_four"]}]}
    return pd.DataFrame(
        {
            COL_TEXT: [_TEXT, OTHER_TEXT],
            COL_ENTITIES_BY_VALUE: [entities, entities],
            COL_REWRITTEN_TEXT: [rewritten_text, OTHER_TEXT],
            COL_REWRITE_BASELINE_TEXT: [_EVAL_TEXT, OTHER_TEXT],
            COL_QUALITY_QA: [_EVAL_QUALITY_QA, other_quality],
            COL_PRIVACY_QA: [privacy_qa or _EVAL_PRIVACY_QA, _EVAL_PRIVACY_QA],
            COL_SENSITIVITY_DISPOSITION: [disposition, _EMPTY_DISPOSITION],
            COL_REWRITE_REPLACEMENT_READY: [True, True],
        }
    )


def _repair_run(
    tmp_path: Path, workflow: type[RewriteWorkflow], max_repair_iterations: int, frame: pd.DataFrame | None = None
) -> Any:
    frame = _seeded_rows() if frame is None else frame
    detected = DetectionFrame(dataframe=frame, failed_records=[], source_positions=(0, 1))
    return workflow(adapter=_adapter(tmp_path)).run_with_detection(
        _ids(frame[[COL_TEXT]]),
        detect=lambda _: detected,
        replace_model_selection=load_default_model_selection().replace,
        privacy_goal=_PRIVACY_GOAL,
        evaluation=Rewrite(privacy_goal=_PRIVACY_GOAL, max_repair_iterations=max_repair_iterations).evaluation,
        **_scripted_models(),
    )


class _RewriteOverrides(TypedDict, total=False):
    risk_tolerance: str


def _anonymizer_run(
    tmp_path: Path,
    workflow: type[RewriteWorkflow],
    max_repair_iterations: int,
    rewritten_text: str | None = _EVAL_TEXT,
    risk_tolerance: str | None = None,
    privacy_qa: dict | None = None,
    disposition: object = _EMPTY_DISPOSITION,
) -> Any:
    """Run both records through ``Anonymizer.run()``: detection returns the seeded rows, and the loop evaluates."""
    seeded = _seeded_rows(rewritten_text, privacy_qa, disposition).drop(columns=[COL_TEXT])
    # The built-in detector, stubbed: its frame carries the seeded stage columns into the rewrite.
    detector = EntityDetectionWorkflow(adapter=Mock())
    detector.detect_frame = Mock(
        side_effect=lambda frame, **_: DetectionFrame(
            dataframe=frame.assign(**{column: seeded[column].tolist() for column in seeded.columns}),
            failed_records=[],
            source_positions=tuple(range(len(frame))),
        )
    )
    csv_path = tmp_path / "input.csv"
    pd.DataFrame({"text": [_TEXT, OTHER_TEXT]}).to_csv(csv_path, index=False)
    runner = workflow(adapter=_adapter(tmp_path))
    combined_graph = isinstance(runner, CombinedRewriteWorkflow)
    anonymizer = (
        Anonymizer(detection_workflow=detector, combined_rewrite_runner=runner)
        if combined_graph
        else Anonymizer(detection_workflow=detector, rewrite_runner=runner)
    )
    overrides: _RewriteOverrides = {} if risk_tolerance is None else {"risk_tolerance": risk_tolerance}
    rewrite = Rewrite(
        privacy_goal=_PRIVACY_GOAL,
        max_repair_iterations=max_repair_iterations,
        use_combined_graph=combined_graph,
        **overrides,
    )
    return anonymizer.run(
        config=AnonymizerConfig(rewrite=rewrite, emit_telemetry=False),
        data=AnonymizerInput(source=str(csv_path), text_column="text"),
    )


_both_loops = pytest.mark.parametrize("workflow", [_StagedLoop, _CombinedLoop], ids=["staged", "combined"])


@_both_loops
def test_repair_prompt_gives_the_source_text_when_replacement_was_not_ready(
    tmp_path: Path, repairer: _Replies, workflow: type[RewriteWorkflow]
) -> None:
    """A record whose replacement was not ready has no baseline: the repair prompt's original text is the source
    text in both modes, never ``nan``. Staged mode reaches repair with a frame missing value, combined with None."""
    script, calls = repairer
    script["repair"] = [json.dumps({"rewritten_text": _REPAIRED_TEXT})]
    frame = _seeded_rows().assign(
        **{COL_REWRITE_BASELINE_TEXT: [None, OTHER_TEXT], COL_REWRITE_REPLACEMENT_READY: [False, True]}
    )

    _repair_run(tmp_path, workflow, max_repair_iterations=1, frame=frame)

    assert calls["repair"] == 1
    assert len(script["repair-prompts"]) == 1
    assert f"<original_text>\n{_TEXT}\n</original_text>" in script["repair-prompts"][0]


@_both_loops
@pytest.mark.parametrize(
    ("responses", "repair_calls"),
    [
        (["I cannot rewrite that."], 4),  # the first repair never parses
        ([json.dumps({"rewritten_text": _REPAIRED_TEXT}), "I cannot rewrite that."], 5),  # the second one
    ],
    ids=["first-repair", "later-repair"],
)
def test_repair_response_unparsed_keeps_the_row_withheld_and_flagged(
    tmp_path: Path,
    repairer: _Replies,
    caplog: pytest.LogCaptureFixture,
    workflow: type[RewriteWorkflow],
    responses: list[str],
    repair_calls: int,
) -> None:
    script, calls = repairer
    script["repair"] = responses

    with caplog.at_level(logging.WARNING, logger="anonymizer.rewrite.responses"):
        result = _repair_run(tmp_path, workflow, max_repair_iterations=3)

    assert result.failed_records == []
    assert len(result.dataframe) == 2
    row, clean = result.dataframe.iloc[0], result.dataframe.iloc[1]
    assert pd.isna(row[COL_REWRITTEN_TEXT])  # neither the failing candidate nor the repaired one is released
    assert pd.isna(row[COL_LEAKAGE_MASS])
    assert row[COL_NEEDS_HUMAN_REVIEW]
    outcome = result.outcomes[0]
    assert (outcome.terminal, outcome.reason, outcome.qualification) == ("failed", "repair_unavailable", "not_met")
    assert not outcome.available
    assert not outcome.protected
    assert calls["repair"] == repair_calls  # a first request and 3 corrections, then no further round
    assert clean[COL_REWRITTEN_TEXT] == OTHER_TEXT
    assert not clean[COL_NEEDS_HUMAN_REVIEW]
    assert result.outcomes[1].qualification == "met"
    # One record, which caplog can list twice once DataDesigner has reconfigured logging in an earlier test.
    summaries = dict.fromkeys(r for r in caplog.records if r.name == "anonymizer.rewrite.responses")
    assert [record.getMessage() for record in summaries] == [
        "Rows kept without a usable model response after their retries, by step: repair=1. "
        "If most rows are listed, check that step's model."
    ]


def test_rewrite_of_a_row_without_a_disposition_asks_nothing_and_keeps_the_row(
    tmp_path: Path, scripted: _Replies
) -> None:
    script, calls = scripted
    script[_REWRITER] = ['{"rewritten_text": "A card is charged."}']

    result = _rewrite(tmp_path, disposition_block=None)

    assert result.failed_records == []
    assert pd.isna(result.dataframe.iloc[0][COL_REWRITTEN_TEXT])
    assert calls[_REWRITER] == 0


_DISPOSER = "scripted-disposition"


def _disposition_response(count: int) -> str:
    entry = {"sensitivity": "high", "protection_method_suggestion": "replace", "low_sensitivity_reason": None}
    return json.dumps({"sensitivity_disposition": [{"id": i, **entry} for i in range(1, count + 1)]})


def _disposition(tmp_path: Path):
    """Two supplied entities for the record under test; the clean record has none and the latent list only."""
    selection = RewriteModelSelection.model_validate(
        {**load_default_model_selection().rewrite.model_dump(), "disposition_analyzer": _DISPOSER}
    )
    OTHER_REPLIES[_DISPOSER] = _disposition_response(1)
    rows = [
        (_TEXT, [{"value": "7312", "labels": ["card_last_four"]}, {"value": "charged", "labels": ["event"]}]),
        (OTHER_TEXT, [{"value": "Nothing", "labels": ["event"]}]),
    ]
    return _adapter(tmp_path).run_workflow(
        pd.DataFrame(
            {
                COL_TAGGED_TEXT: [text for text, _ in rows],
                COL_ENTITIES_BY_VALUE: [{"entities_by_value": entities} for _, entities in rows],
                COL_LATENT_ENTITIES: [{"latent_entities": []}] * 2,
                COL_ENTITY_CLASSIFICATION: [{"card_last_four": "direct_identifier", "event": "quasi_identifier"}] * 2,
            }
        ),
        model_configs=[model(_DISPOSER)],
        columns=SensitivityDispositionWorkflow().columns(selected_models=selection, privacy_goal=_PRIVACY_GOAL),
        workflow_name="rewrite-pipeline",
    )


def test_disposition_response_with_surplus_entries_is_asked_again(tmp_path: Path, scripted: _Replies) -> None:
    script, calls = scripted
    script[_DISPOSER] = [
        _disposition_response(4),
        _disposition_response(2),
    ]  # one entry per occurrence, then per entity

    result = _disposition(tmp_path)

    assert result.failed_records == []
    entries = result.dataframe.iloc[0][COL_SENSITIVITY_DISPOSITION]["sensitivity_disposition"]
    assert [(e["id"], e["entity_value"]) for e in entries] == [(1, "7312"), (2, "charged")]
    assert calls[_DISPOSER] == 2


def test_disposition_response_with_surplus_entries_on_every_attempt_keeps_the_row_without_a_disposition(
    tmp_path: Path, scripted: _Replies
) -> None:
    script, calls = scripted
    script[_DISPOSER] = [_disposition_response(4)]

    result = _disposition(tmp_path)

    assert result.failed_records == []
    row = result.dataframe.iloc[0]
    assert pd.isna(row[COL_RAW_SENSITIVITY_DISPOSITION])
    assert pd.isna(row[COL_SENSITIVITY_DISPOSITION])
    assert calls[_DISPOSER] == 6
    assert len(result.dataframe.iloc[1][COL_SENSITIVITY_DISPOSITION]["sensitivity_disposition"]) == 1


# --- Evaluation: a step that never responds in a round the repair loop replaces is still counted ---

_UNPARSED = "I cannot answer that."
_RETRIES = 8  # a first request and its corrections and restarts, as the default run config allows


def _per_row_warnings(caplog: pytest.LogCaptureFixture, *columns: str) -> int:
    """The per-row "unavailable after" warnings logged for ``columns`` (in either mode's column names)."""
    messages = [r.getMessage() for r in dict.fromkeys(caplog.records)]
    return sum(1 for m in messages if m.startswith(columns) and " unavailable after " in m)


@contextlib.contextmanager
def _captured(caplog: pytest.LogCaptureFixture) -> Generator[None]:
    """Capture warnings during ``Anonymizer.run()``, which stops the package's records from propagating."""
    package = logging.getLogger("anonymizer")
    package.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING):
            yield
    finally:
        package.removeHandler(caplog.handler)


def _summaries(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage() for r in dict.fromkeys(r for r in caplog.records if r.name == "anonymizer.rewrite.responses")
    ]


@_both_loops
@pytest.mark.parametrize("middle", [False, True], ids=["round-0", "middle-round"])
@pytest.mark.parametrize("step", ["quality", "compare"])
def test_quality_evaluation_without_a_response_in_an_earlier_round_is_counted(
    tmp_path: Path,
    repairer: _Replies,
    caplog: pytest.LogCaptureFixture,
    workflow: type[RewriteWorkflow],
    step: str,
    middle: bool,
) -> None:
    """The round without a response leaks, so the row is repaired and a later round passes: not the last round.

    In the middle-round case the first evaluation is complete and leaks too.
    """
    script, calls = repairer
    good = _QUALITY_RESPONSE if step == "quality" else _COMPARE_RESPONSE
    script[step] = [*[good] * middle, *[_UNPARSED] * _RETRIES, good]
    script["privacy"] = [*[_LEAK] * (1 + middle), _privacy_response("Absent.")]
    script["repair"] = [json.dumps({"rewritten_text": _REPAIRED_TEXT})]

    with _captured(caplog):
        result = _anonymizer_run(tmp_path, workflow, max_repair_iterations=3)

    assert calls[step] >= _RETRIES + 1  # every attempt of that round was spent
    assert result.outcome(0).qualification == "met"  # the last round passed, so the summary must not rely on it
    per_row = _per_row_warnings(caplog, COL_QUALITY_QA_REANSWER, COL_QUALITY_QA_COMPARE)
    assert per_row == 1
    assert _summaries(caplog) == [
        f"Rows kept without a usable model response after their retries, by step: quality evaluation={per_row}. "
        "If most rows are listed, check that step's model."
    ]


@_both_loops
def test_trace_of_a_repair_withheld_for_its_privacy_response(
    tmp_path: Path, repairer: _Replies, workflow: type[RewriteWorkflow]
) -> None:
    """Both modes keep the latest repair candidate in ``_rewritten_text__next``, though its text is withheld."""
    script, _ = repairer
    script["privacy"] = [_LEAK, *[_UNPARSED] * _RETRIES]
    script["repair"] = [json.dumps({"rewritten_text": _REPAIRED_TEXT})]

    frame = _anonymizer_run(tmp_path, workflow, max_repair_iterations=3).trace_dataframe

    assert pd.isna(frame.iloc[0]["text_rewritten"])
    assert frame.iloc[0][COL_REWRITTEN_TEXT_NEXT] == _REPAIRED_TEXT
    assert pd.isna(frame.iloc[1][COL_REWRITTEN_TEXT_NEXT])  # never repaired


@_both_loops
def test_trace_keeps_the_candidate_of_an_exhausted_repair(
    tmp_path: Path, repairer: _Replies, workflow: type[RewriteWorkflow]
) -> None:
    script, _ = repairer
    script["privacy"] = [_LEAK]
    script["repair"] = [json.dumps({"rewritten_text": _REPAIRED_TEXT})]

    frame = _anonymizer_run(tmp_path, workflow, max_repair_iterations=2).trace_dataframe

    assert pd.isna(frame.iloc[0]["text_rewritten"])
    assert frame.iloc[0][COL_REWRITTEN_TEXT_NEXT] == _REPAIRED_TEXT


@_both_loops
def test_trace_keeps_no_candidate_after_a_later_repair_cannot_be_parsed(
    tmp_path: Path, repairer: _Replies, workflow: type[RewriteWorkflow]
) -> None:
    """An earlier round's candidate is not the latest one: both modes leave the column null."""
    script, _ = repairer
    script["privacy"] = [_LEAK]
    script["repair"] = [json.dumps({"rewritten_text": _REPAIRED_TEXT}), "I cannot rewrite that."]

    frame = _anonymizer_run(tmp_path, workflow, max_repair_iterations=3).trace_dataframe

    assert pd.isna(frame.iloc[0]["text_rewritten"])
    assert pd.isna(frame.iloc[0][COL_REWRITTEN_TEXT_NEXT])


# --- Repair: a repair that still fails privacy after its last round is withheld, as an unparsed one is ---


@_both_loops
@pytest.mark.parametrize("rounds", [1, 3])
def test_repair_that_still_leaks_after_its_last_round_is_withheld_and_flagged(
    tmp_path: Path,
    repairer: _Replies,
    caplog: pytest.LogCaptureFixture,
    workflow: type[RewriteWorkflow],
    rounds: int,
) -> None:
    script, calls = repairer
    script["privacy"] = [_LEAK]  # every evaluation of the record leaks
    script["repair"] = [json.dumps({"rewritten_text": _REPAIRED_TEXT})]

    with _captured(caplog):
        result = _anonymizer_run(tmp_path, workflow, max_repair_iterations=rounds)

    assert calls["repair"] == rounds  # every repair parsed; the loop ran out of rounds
    assert result.failed_records == []
    row, clean = result.dataframe.iloc[0], result.dataframe.iloc[1]
    assert row["text_rewritten"] is None  # the failing repair candidate is not released, as None in both modes
    assert row[COL_NEEDS_HUMAN_REVIEW]
    outcome = result.outcome(0)
    assert outcome.qualification == "not_met"
    assert ("failed", "high_leak") in [(r.code, r.check) for r in outcome.reasons]
    assert not outcome.available
    assert clean["text_rewritten"] == OTHER_TEXT
    assert result.outcome(1).qualification == "met"
    assert result.outcome(1).available
    assert _summaries(caplog) == []  # every response parsed, so no step is counted


@_both_loops
@pytest.mark.parametrize(
    ("risk_tolerance", "rounds"),
    [
        ("high", 2),  # a high leak at or under the preset's repair threshold is final, not sent to repair
        ("low", 0),  # no repair round at all: the first rewrite is the final candidate
    ],
    ids=["high-not-sent-to-repair", "zero-rounds"],
)
def test_never_repaired_row_that_fails_privacy_is_withheld_and_flagged(
    tmp_path: Path,
    repairer: _Replies,
    workflow: type[RewriteWorkflow],
    risk_tolerance: str,
    rounds: int,
) -> None:
    script, calls = repairer
    script["privacy"] = [_LEAK]
    script["repair"] = [json.dumps({"rewritten_text": _REPAIRED_TEXT})]

    result = _anonymizer_run(tmp_path, workflow, max_repair_iterations=rounds, risk_tolerance=risk_tolerance)

    assert calls["repair"] == 0  # the row was never repaired
    assert result.failed_records == []
    row, clean = result.dataframe.iloc[0], result.dataframe.iloc[1]
    assert row["text_rewritten"] is None  # the failing first rewrite is not released
    assert row[COL_NEEDS_HUMAN_REVIEW]
    outcome = result.outcome(0)
    assert outcome.qualification == "not_met"
    assert ("failed", "high_leak") in [(r.code, r.check) for r in outcome.reasons]
    assert not outcome.available
    assert not outcome.protected
    assert clean["text_rewritten"] == OTHER_TEXT
    assert result.outcome(1).qualification == "met"
    assert result.outcome(1).available


@_both_loops
def test_missing_rewrite_is_withheld_and_flagged_through_run(
    tmp_path: Path, repairer: _Replies, workflow: type[RewriteWorkflow]
) -> None:
    """The review flag is assigned after the final checks, so it is asserted on the run's output."""
    result = _anonymizer_run(tmp_path, workflow, max_repair_iterations=0, rewritten_text=None)

    row = result.dataframe.iloc[0]
    assert pd.isna(row["text_rewritten"])
    assert row[COL_NEEDS_HUMAN_REVIEW]
    assert result.outcome(0).qualification == "not_met"
    assert not result.dataframe.iloc[1][COL_NEEDS_HUMAN_REVIEW]


@_both_loops
@pytest.mark.parametrize(
    ("disposition", "reason"),
    [
        (_EMPTY_DISPOSITION, "rewrite_unavailable"),
        (None, "disposition_unavailable"),
        (float("nan"), "disposition_unavailable"),  # how a frame stores a missing disposition
    ],
    ids=["rewrite", "disposition", "disposition-nan"],
)
def test_a_row_kept_without_text_names_its_failed_step_through_run(
    tmp_path: Path,
    repairer: _Replies,
    workflow: type[RewriteWorkflow],
    disposition: object,
    reason: str,
) -> None:
    result = _anonymizer_run(tmp_path, workflow, max_repair_iterations=0, rewritten_text=None, disposition=disposition)

    outcome = result.outcome(0)
    assert (outcome.terminal, outcome.reason, outcome.qualification) == ("failed", reason, "not_met")
    assert result.outcome(1).qualification == "met"


# --- Privacy coverage: a privacy response that leaves a question unanswered leaves its candidate not met ---

_COVERAGE_REASON = ("could_not_assess", "privacy_coverage", "assess-privacy_coverage", "privacy_items_omitted")
_COVERAGE_WARNING = (
    "Rows whose privacy evaluation omitted questions, each scored as leaked: 1. "
    "A row whose final evaluation omitted one is not met."
)


def _coverage_qa(*sensitivities: str) -> dict:
    """Privacy questions 1..n about the card, with the given sensitivities."""
    item = _EVAL_PRIVACY_QA["items"][0]
    return {"items": [{**item, "id": i, "sensitivity": s} for i, s in enumerate(sensitivities, start=1)]}


def _privacy_answers(answers: dict[int, str | None]) -> str:
    """A privacy response answering each id in ``answers``; an id left out is omitted, ``None`` is an explicit null."""
    return json.dumps(
        {
            "answers": [
                {"id": item_id, "answer": answer, "confidence": 0.9, "reason": "R.", "evidence": []}
                for item_id, answer in answers.items()
            ]
        }
    )


def _reasons(outcome: Any) -> list[tuple[str, str, str, str]]:
    return [(r.code, r.check, r.verifier, r.cause) for r in outcome.reasons]


def _trace_answers(result: Any) -> list[tuple[str, float]]:
    payload = normalize_payload(result.trace_dataframe.iloc[0][COL_PRIVACY_QA_REANSWER])
    return [(a["answer"], a["confidence"]) for a in payload["answers"]]


def _assert_clean_row_met(result: Any) -> None:
    assert result.dataframe.iloc[1]["text_rewritten"] == OTHER_TEXT
    assert result.outcome(1).qualification == "met"
    assert result.outcome(1).available


@_both_loops
@pytest.mark.parametrize(
    "response",
    [_privacy_answers({1: "no"}), _privacy_answers({1: "no", 2: None})],
    ids=["omitted", "null-answer"],
)
def test_privacy_item_omitted_in_the_only_round_is_withheld_and_flagged(
    tmp_path: Path,
    repairer: _Replies,
    caplog: pytest.LogCaptureFixture,
    workflow: type[RewriteWorkflow],
    response: str,
) -> None:
    """C1: the imputed medium leak (0.6) is under the threshold, so the row used to be released."""
    script, calls = repairer
    script["privacy"] = [response]

    with _captured(caplog):
        result = _anonymizer_run(
            tmp_path, workflow, 0, risk_tolerance="moderate", privacy_qa=_coverage_qa("high", "medium")
        )

    row = result.dataframe.iloc[0]
    outcome = result.outcome(0)
    assert calls["privacy"] == 2  # asked again once; still unanswered, the item is imputed
    assert outcome.qualification == "not_met"
    assert _reasons(outcome) == [_COVERAGE_REASON]
    assert row["text_rewritten"] is None
    assert not outcome.available
    assert row[COL_NEEDS_HUMAN_REVIEW]
    assert row[COL_LEAKAGE_MASS] == pytest.approx(0.6)  # the worst-case default still scores the item as leaked
    assert _trace_answers(result)[1] == ("yes", 1.0)
    assert _summaries(caplog) == [_COVERAGE_WARNING]
    _assert_clean_row_met(result)


@_both_loops
def test_privacy_item_omitted_after_a_repair_leaves_the_repaired_candidate_not_met(
    tmp_path: Path,
    repairer: _Replies,
    caplog: pytest.LogCaptureFixture,
    workflow: type[RewriteWorkflow],
) -> None:
    """C2: the first candidate leaks item 1 and is repaired; the repair's evaluation omits item 2."""
    script, calls = repairer
    script["privacy"] = [_privacy_answers({1: "yes", 2: "no"}), _privacy_answers({1: "no"})]
    script["repair"] = [json.dumps({"rewritten_text": _REPAIRED_TEXT})]

    with _captured(caplog):
        result = _anonymizer_run(
            tmp_path, workflow, 1, risk_tolerance="moderate", privacy_qa=_coverage_qa("high", "medium")
        )

    row, trace = result.dataframe.iloc[0], result.trace_dataframe.iloc[0]
    outcome = result.outcome(0)
    assert calls["repair"] == 1
    assert outcome.qualification == "not_met"
    assert _reasons(outcome) == [_COVERAGE_REASON]
    assert row["text_rewritten"] is None
    assert not outcome.available
    assert row[COL_NEEDS_HUMAN_REVIEW]
    assert row[COL_LEAKAGE_MASS] == pytest.approx(0.6)
    assert trace[COL_REPAIR_ITERATIONS] == 1
    assert trace[COL_REWRITTEN_TEXT_NEXT] == _REPAIRED_TEXT
    assert _summaries(caplog) == [_COVERAGE_WARNING]
    _assert_clean_row_met(result)


@_both_loops
def test_privacy_item_omitted_before_a_complete_repair_does_not_count_against_it(
    tmp_path: Path,
    repairer: _Replies,
    caplog: pytest.LogCaptureFixture,
    workflow: type[RewriteWorkflow],
) -> None:
    """C3: the first candidate leaks and omits; the repaired one answers every question cleanly, so it is met.

    In combined mode this pins that ``finalize`` takes the chosen round's omission marker: reading an earlier round's
    would carry the first round's omission onto the repaired candidate."""
    script, _ = repairer
    # The first evaluation omits item 2 and omits it again when asked once more.
    script["privacy"] = [_privacy_answers({1: "yes"}), _privacy_answers({}), _privacy_answers({1: "no", 2: "no"})]
    script["repair"] = [json.dumps({"rewritten_text": _REPAIRED_TEXT})]

    with _captured(caplog):
        result = _anonymizer_run(
            tmp_path, workflow, 1, risk_tolerance="moderate", privacy_qa=_coverage_qa("high", "medium")
        )

    row = result.dataframe.iloc[0]
    outcome = result.outcome(0)
    assert outcome.qualification == "met"
    assert outcome.reasons == ()
    assert outcome.available
    assert row["text_rewritten"] == _REPAIRED_TEXT
    assert not row[COL_NEEDS_HUMAN_REVIEW]
    assert _summaries(caplog) == [_COVERAGE_WARNING]  # the earlier omission is still counted
    _assert_clean_row_met(result)


@_both_loops
def test_privacy_items_omitted_under_the_minimal_preset_also_fail_the_threshold(
    tmp_path: Path,
    repairer: _Replies,
    workflow: type[RewriteWorkflow],
) -> None:
    """C4: two omitted medium items score 1.2, over the minimal preset's 1.0: both reasons are listed."""
    script, _ = repairer
    script["privacy"] = [_privacy_answers({1: "no"})]

    result = _anonymizer_run(
        tmp_path, workflow, 0, risk_tolerance="minimal", privacy_qa=_coverage_qa("high", "medium", "medium")
    )

    outcome = result.outcome(0)
    assert outcome.qualification == "not_met"
    reasons = _reasons(outcome)
    assert _COVERAGE_REASON in reasons
    assert ("failed", "leakage_within_threshold") in [(code, check) for code, check, _, _ in reasons]
    assert result.dataframe.iloc[0]["text_rewritten"] is None
    assert not outcome.available
    _assert_clean_row_met(result)


_ANSWER = {"confidence": 0.9, "reason": "R.", "evidence": []}


@_both_loops
@pytest.mark.parametrize(
    "extra",
    [{"id": 3, "answer": None}],
    ids=["null-for-an-id-not-asked"],
)
def test_null_answer_outside_the_questions_asked_does_not_withhold_the_row(
    tmp_path: Path,
    repairer: _Replies,
    workflow: type[RewriteWorkflow],
    extra: dict[str, Any],
) -> None:
    """Every question asked was answered: a null for an id nobody asked about is dropped with that item and leaves
    the row met. (A null in a copy of an asked id leaves it unanswered; see the permutation controls.)"""
    script, _ = repairer
    answers = [{"id": 1, "answer": "no", **_ANSWER}, {"id": 2, "answer": "no", **_ANSWER}, {**_ANSWER, **extra}]
    script["privacy"] = [json.dumps({"answers": answers})]

    result = _anonymizer_run(
        tmp_path, workflow, 0, risk_tolerance="moderate", privacy_qa=_coverage_qa("high", "medium")
    )

    outcome = result.outcome(0)
    assert outcome.qualification == "met"
    assert outcome.reasons == ()
    assert result.dataframe.iloc[0]["text_rewritten"] == _EVAL_TEXT
    _assert_clean_row_met(result)


def _answers_reply(*answers: tuple[int, str | None, float]) -> str:
    return json.dumps({"answers": [{**_ANSWER, "id": i, "answer": a, "confidence": c} for i, a, c in answers]})


def _qualification(result: Any) -> tuple[Any, ...]:
    """Everything the release decision of row 0 shows: qualification, reasons, text, flag and leakage."""
    outcome = result.outcome(0)
    row = result.dataframe.iloc[0]
    return (
        outcome.qualification,
        tuple(_reasons(outcome)),
        row["text_rewritten"],
        bool(row[COL_NEEDS_HUMAN_REVIEW]),
        row[COL_LEAKAGE_MASS],
    )


# The order-independence controls: each case is one reply's answers to question 1 (and 2), given in both orders.
# "first" are the answers of the first privacy request; "retry" those of a second request after one that omitted
# every question. Confidence cases use the minimal preset and two medium questions, as in the evidence report.
_PERMUTATION_CASES = {
    "no": ("moderate", ("high",), [(1, "no", 0.9)]),
    "yes": ("moderate", ("high",), [(1, "yes", 0.9)]),
    "no-yes": ("moderate", ("high",), [(1, "no", 0.9), (1, "yes", 0.9)]),
    "no-no": ("moderate", ("high",), [(1, "no", 0.9), (1, "no", 0.9)]),
    "yes-yes": ("moderate", ("high",), [(1, "yes", 0.9), (1, "yes", 0.9)]),
    "omitted": ("moderate", ("high",), []),
    "confidence-fixed-0.5": ("minimal", ("medium", "medium"), [(1, "yes", 0.1), (1, "yes", 0.9), (2, "yes", 0.5)]),
    "confidence-fixed-0.9": ("minimal", ("medium", "medium"), [(1, "yes", 0.1), (1, "yes", 0.9), (2, "yes", 0.9)]),
    "null-no": ("moderate", ("high",), [(1, None, 0.9), (1, "no", 0.9)]),
    "null-yes": ("moderate", ("high",), [(1, None, 0.9), (1, "yes", 0.9)]),
    "null-no-no": ("moderate", ("high",), [(1, None, 0.9), (1, "no", 0.9), (1, "no", 0.9)]),
    "null-no-yes": ("moderate", ("high",), [(1, None, 0.9), (1, "no", 0.9), (1, "yes", 0.9)]),
    "null-null-no": ("moderate", ("high",), [(1, None, 0.9), (1, None, 0.9), (1, "no", 0.9)]),
}


@_both_loops
@pytest.mark.parametrize("request_", ["first", "retry"])
@pytest.mark.parametrize("case", list(_PERMUTATION_CASES))
def test_permuting_a_privacy_reply_cannot_change_qualification(
    tmp_path: Path,
    repairer: _Replies,
    workflow: type[RewriteWorkflow],
    request_: str,
    case: str,
) -> None:
    """The same answers in every order give the same qualification, text, flag and leakage, in both modes, on the
    first request and on the request that follows an omission; the clean second record stays met."""
    preset, sensitivities, answers = _PERMUTATION_CASES[case]
    script, calls = repairer
    decisions = []
    for order in dict.fromkeys(itertools.permutations(answers)):
        calls.clear()
        (tmp_path / str(len(decisions))).mkdir()
        reply = _answers_reply(*order)
        script["privacy"] = [reply, reply] if request_ == "first" else [_privacy_answers({}), reply, reply]
        result = _anonymizer_run(
            tmp_path / str(len(decisions)),
            workflow,
            0,
            risk_tolerance=preset,
            privacy_qa=_coverage_qa(*sensitivities),
        )
        _assert_clean_row_met(result)
        decisions.append(_qualification(result))
    assert len(set(decisions)) == 1


@_both_loops
@pytest.mark.parametrize("order", [("no", "yes"), ("yes", "no")], ids=["no-yes", "yes-no"])
def test_contradictory_privacy_answers_are_asked_again(
    tmp_path: Path,
    repairer: _Replies,
    workflow: type[RewriteWorkflow],
    order: tuple[str, str],
) -> None:
    """Two answers to one question that disagree leave it unanswered: one more request asks it, and its clean
    answer is what the row is scored on."""
    script, calls = repairer
    script["privacy"] = [_answers_reply(*[(1, a, 0.9) for a in order]), _privacy_answers({1: "no"})]

    result = _anonymizer_run(tmp_path, workflow, 0, risk_tolerance="moderate", privacy_qa=_coverage_qa("high"))

    assert calls["privacy"] == 2
    outcome = result.outcome(0)
    assert outcome.qualification == "met"
    assert outcome.reasons == ()
    assert result.dataframe.iloc[0]["text_rewritten"] == _EVAL_TEXT
    assert _trace_answers(result) == [("no", 0.9)]
    _assert_clean_row_met(result)


@_both_loops
@pytest.mark.parametrize("repairs", [0, 1], ids=["withheld", "repaired"])
def test_contradictory_privacy_answers_that_remain_count_as_missing(
    tmp_path: Path,
    repairer: _Replies,
    workflow: type[RewriteWorkflow],
    repairs: int,
) -> None:
    """A conflict that the second request repeats is scored and reported exactly as a question still omitted: leaked
    with full confidence, sent to repair when repair is allowed, and the final candidate withheld for coverage."""
    script, calls = repairer
    conflict = _answers_reply((1, "no", 0.9), (1, "yes", 0.9))
    script["privacy"] = [conflict] * (2 * (repairs + 1))
    script["repair"] = [json.dumps({"rewritten_text": _REPAIRED_TEXT})]

    result = _anonymizer_run(tmp_path, workflow, repairs, risk_tolerance="moderate", privacy_qa=_coverage_qa("high"))

    outcome = result.outcome(0)
    row = result.dataframe.iloc[0]
    assert calls["privacy"] == 2 * (repairs + 1)
    assert calls["repair"] == repairs
    assert outcome.qualification == "not_met"
    assert _COVERAGE_REASON in _reasons(outcome)
    assert row["text_rewritten"] is None
    assert not outcome.available
    assert row[COL_NEEDS_HUMAN_REVIEW]
    assert row[COL_LEAKAGE_MASS] == pytest.approx(1.0)
    assert _trace_answers(result) == [("yes", 1.0)]
    _assert_clean_row_met(result)


@_both_loops
@pytest.mark.parametrize("order", [("no", None), (None, "no")], ids=["no-null", "null-no"])
def test_a_null_copy_is_asked_again_and_withholds_when_it_remains(
    tmp_path: Path,
    repairer: _Replies,
    workflow: type[RewriteWorkflow],
    order: tuple[str | None, str | None],
) -> None:
    """A null in any copy of an asked question leaves it unanswered: it is asked again and, when the null remains,
    the row is withheld for coverage, whichever copy came first."""
    script, calls = repairer
    script["privacy"] = [_answers_reply(*[(1, a, 0.9) for a in order])]

    result = _anonymizer_run(tmp_path, workflow, 0, risk_tolerance="moderate", privacy_qa=_coverage_qa("high"))

    outcome = result.outcome(0)
    assert calls["privacy"] == 2
    assert outcome.qualification == "not_met"
    assert _COVERAGE_REASON in _reasons(outcome)
    assert result.dataframe.iloc[0]["text_rewritten"] is None
    _assert_clean_row_met(result)


@_both_loops
@pytest.mark.parametrize("order", [("no", "yes"), ("yes", "no")])
@pytest.mark.parametrize("retry", ["same", "reverse", "empty", "clean", "leak"])
def test_rewrite_retains_the_conflict_and_only_scores_a_fresh_valid_answer(
    tmp_path: Path,
    repairer: _Replies,
    workflow: type[RewriteWorkflow],
    order: tuple[str, str],
    retry: str,
) -> None:
    script, calls = repairer
    followup = {"same": order, "reverse": order[::-1], "empty": (), "clean": ("no",), "leak": ("yes",)}[retry]
    script["privacy"] = [_answers_reply(*[(1, v, 0.9) for v in batch]) for batch in (order, followup)]
    result = _repair_run(tmp_path, workflow, 0)
    assert calls["privacy"] == 2 and not calls["repair"]
    record, sibling = result.receipts
    assert sibling.outcome.protected
    assert record.outcome.protected is (retry == "clean")
    (review,) = record.rounds
    first, second = review.privacy
    assert review.revision == 0
    assert (first.question, first.request, first.attempt) == (1, 0, 0)
    assert first.entries == tuple((i, v, 0.9) for i, v in enumerate(order))
    assert first.status == "conflicting" and first.scoring_ordinal is None
    assert (second.question, second.request, second.attempt) == (1, 1, 0)
    assert second.entries == tuple((i, v, 0.9) for i, v in enumerate(followup))
    if retry in ("clean", "leak"):
        assert second.status == "valid" and second.scoring_ordinal == 0
        assert dict(review.checks)["privacy_coverage"] is True
    else:
        assert second.status == ("missing" if retry == "empty" else "conflicting")
        assert second.scoring_ordinal is None
        assert dict(review.checks)["privacy_coverage"] is None


@_both_loops
@pytest.mark.parametrize(
    "case", ["local", "model", "stale", "exhausted", "unavailable", "repair_error", "zero", "stock_failure"]
)
def test_preservation_is_required_inside_the_bound_rewrite_loop(
    tmp_path: Path,
    repairer: _Replies,
    workflow: type[RewriteWorkflow],
    case: str,
) -> None:
    script, calls = repairer
    script["privacy"] = [_LEAK if case == "stock_failure" else _privacy_response("Absent.")]
    script["repair"] = [json.dumps({"rewritten_text": _EVAL_TEXT})]
    frame = _ids(_seeded_rows(_EVAL_TEXT if case == "stock_failure" else _REPAIRED_TEXT))
    source = Span(_TEXT.index("charged"), _TEXT.index("charged") + 7)
    frame[COL_FINAL_ENTITIES] = [
        {
            "entities": [
                dict(value="7312", label="card_last_four", start_position=15, end_position=19),
                dict(value="charged", label="status", start_position=source.start, end_position=source.end),
            ]
        },
        {"entities": []},
    ]
    graph_scope = GraphScope()
    targets = (graph_scope.datum(_TEXT), graph_scope.datum(OTHER_TEXT))
    graph = ProtectionGraph(graph_scope, targets, records=(graph_scope.record(targets),))
    seen: list[RewriteReview] = []
    judgments: list[RewriteFinding] = []
    repairs: list[int] = []

    def assess(view: RewriteReview) -> RewriteFinding:
        seen.append(view)
        if case == "unavailable":
            raise RuntimeError("check failed")
        ok = "charged" in view.candidate
        judgments.append(view.finding(ok, repair=not ok, source_span=source))
        return judgments[0] if case == "stale" else judgments[-1]

    def repair(candidate: str, finding: RewriteFinding, remaining: int) -> str:
        repairs.append(remaining)
        if case == "repair_error":
            raise RuntimeError("could not repair")
        return candidate if remaining or case == "exhausted" else _EVAL_TEXT

    config = Rewrite(
        preserve=("status",),
        evaluator=assess,
        repair=None if case == "model" else repair,
        max_repair_iterations=0 if case in ("zero", "stock_failure") else 2,
        use_combined_graph=workflow is _CombinedLoop,
        privacy_goal=_PRIVACY_GOAL,
    )
    result = workflow(adapter=_adapter(tmp_path)).run_with_detection(
        frame[[COL_TEXT, RECORD_ID_COLUMN]],
        detect=lambda _: DetectionFrame(
            frame.iloc[::-1].reset_index(drop=True), [], (1, 0), ("card_last_four", "status")
        ),
        binding_graph=graph,
        rewrite_config=config,
        replace_model_selection=load_default_model_selection().replace,
        privacy_goal=config.privacy_goal,
        evaluation=config.evaluation,
        **_scripted_models(),
    )
    record, sibling = result.receipts
    assert (record.target, sibling.target) == targets
    ok = case in ("model", "local")
    assert sibling.outcome.protected is record.outcome.protected is ok
    if not ok:
        assert sibling.outcome.withheld_by == (targets[0],)
        assert result.dataframe[COL_REWRITTEN_TEXT].isna().all()
    assert [v.revision for v in seen] == list(range(len(record.rounds)))
    assert all(v.target == targets[0] and v.preserved == (source,) and v.selected == (Span(15, 19),) for v in seen)
    assert calls["privacy"] == len(seen) > 0
    assert calls["repair"] == int(case == "model")
    if case == "model":
        assert "Restore the preserved" in script["repair-prompts"][0]
    if case in ("local", "exhausted"):
        assert repairs == [1, 0] and len(record.rounds) == 3
    if case == "stale":
        assert record.rounds[-1].finding_status == "stale"
    if case == "repair_error":
        assert len(record.rounds) == 1 and record.outcome.reason == "repair_unavailable"
        # History retains the attempted candidate for diagnosis. There is no current repair to deliver.
        assert record.rounds[0].candidate == _REPAIRED_TEXT
        assert not record.outcome.available and sibling.outcome.available
