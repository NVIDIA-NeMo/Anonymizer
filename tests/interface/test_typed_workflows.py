# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the shipped consumer with scripted model traffic and no application-side joins."""

from __future__ import annotations

import json
from pathlib import Path
from typing import assert_type

import pytest
from data_designer.config.models import ModelConfig
from data_designer.engine.models.clients import factory
from data_designer.engine.models.clients.types import AssistantMessage, ChatCompletionRequest, ChatCompletionResponse

import anonymizer as a
from anonymizer import graph as g
from examples.graph_sdk import typed_workflows as app
from tests.interface import test_rewrite_overlap_route as backend
from tests.scripted_models import PROVIDER

_BODY = "Alice Smith met a colleague. Reference T-17."
_REWRITE = "A colleague met Maya Reed. Reference T-17."


def test_reuse_and_session_restore() -> None:
    sdk = a.Anonymizer()
    data = a.bind([{"id": 1, "subject": "Alice Smith", "body": _BODY}], fields=["subject", "body"])
    session = g.Session(stable_replacements=True)
    reads: list[a.FieldSource] = []
    requested: list[a.ProposalEntry] = []

    def detect(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        reads.append(field.source)
        return app.custom_detector(field)

    def propose(request: a.Proposal) -> dict[str, str]:
        requested.extend(request.entries)
        return app.custom_proposer(request)

    analysis = data.detect(app.names(), detector=detect)
    recipe = app.checked_substitute(sdk, analysis, propose)
    inspection = assert_type(recipe.inspect(session=session), g.StockInspection)
    assert "name_absent" in inspection.requires
    assert not reads and not requested
    report, result = app.branch(sdk, data, session, detector=detect, proposer=propose)
    assert len(reads) == 2 and len(requested) == 1
    assert requested[0].spans == (g.Span(0, 11),)
    assert not report.released and report.field(1, "body").assessment == 1
    body = assert_type(result.field(1, "body"), a.FieldResult)
    assert body.observation == report.field(1, "body").observation
    assert body.outcome.protected
    (occurrence,) = assert_type(body.occurrences, tuple[a.FieldOccurrence, ...])
    assert occurrence.mention.span == g.Span(0, 11)
    assert occurrence.detected == body.observation.detected
    assert occurrence.substitution and occurrence.edit and occurrence.edit.replacement == "Maya Reed"
    assert result.released == {1: {"subject": "Maya Reed", "body": _BODY.replace("Alice Smith", "Maya Reed")}}
    restored = g.Session.restore(g.SessionSnapshot.from_bytes(session.snapshot().to_bytes()))
    assert sdk.execute(recipe, session=restored).released == result.released
    assert len(requested) == 1
    assert app.local_graph("See T-17.") == "See [ticket]."


def test_undetected_name_withholds_whole_ticket() -> None:
    def miss_body(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        return () if field.source.name == "body" else app.custom_detector(field)

    data = a.bind([{"id": 1, "subject": "Alice Smith", "body": _BODY}], fields=["subject", "body"])
    history = g.Session(stable_replacements=True)
    report, result = app.branch(a.Anonymizer(), data, history, detector=miss_body)
    assert report.field(1, "body").assessment == 0
    assert not result.released and not result.field(1, "body").outcome.protected
    assert history.size == 0


@pytest.mark.parametrize("case", ["redact", "substitute", "rewrite", "review", "withhold"])
def test_configured_application(case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the actual stock detector, proposer and Rewrite loop. Script only the model client."""
    prompts: dict[str, list[str]] = {}
    candidate = _REWRITE if case != "withhold" else "A colleague met Maya Reed."
    monkeypatch.setitem(backend._REPLIES, "rewriter", json.dumps({"rewritten_text": candidate}))
    monkeypatch.setitem(
        backend._REPLIES,
        "privacy",
        json.dumps({"answers": [{"id": 1, "answer": "no", "confidence": 0.9, "reason": "Absent.", "evidence": []}]}),
    )
    responses = {
        "detector": {
            "entities": [{"text": "Alice Smith", "label": "first_name", "start": 0, "end": 11, "score": 0.95}]
        },
        "validator": {"decisions": [{"id": "c1", "decision": "keep", "proposed_label": None, "reason": "A name."}]},
        "augmenter": {"entities": []},
        "proposal": {"replacements": [{"id": "c1", "synthetic": "Maya Reed"}]},
    }

    class Client(backend._Client):
        def __init__(self, alias: str) -> None:
            super().__init__(prompts)
            self.alias = alias

        def completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
            role = self.alias
            if role == "proposal" and case != "substitute":
                return super().completion(request)
            if role not in responses:
                return super().completion(request)
            prompts.setdefault(role, []).append(str(request.messages))
            return ChatCompletionResponse(message=AssistantMessage(content=json.dumps(responses[role])))

    def client(model_config: ModelConfig, *args: object, **kwargs: object) -> Client:
        return Client(model_config.alias)

    monkeypatch.setattr(factory, "create_model_client", client)
    selection = {
        "detection": dict(
            entity_detector="detector",
            entity_augmenter="augmenter",
            entity_validator=["validator"],
            latent_detector="judge",
        ),
        "replace": dict(replacement_generator="proposal"),
        "rewrite": dict.fromkeys(
            "domain_classifier entity_classifier disposition_analyzer meaning_extractor qa_generator rewriter evaluator repairer".split(),
            "judge",
        ),
    }
    models = [dict(alias=k, model=k, provider=PROVIDER.name, skip_health_check=True) for k in [*responses, "judge"]]
    sdk = a.Anonymizer(
        model_configs=json.dumps(dict(model_configs=models, selected_models=selection)),
        model_providers=[PROVIDER],
        artifact_path=tmp_path,
        data_designer_run_config=a.RunConfig(
            otel_metrics_port=None, max_conversation_correction_steps=0, max_conversation_restarts=0
        ),
    )
    data = a.bind([{"id": "t", "body": _BODY}], fields=["body"])
    if case == "redact":
        result = app.stock_redact(sdk, data)
        assert result.released["t"]["body"] == _BODY.replace("Alice Smith", "[REDACTED_FIRST_NAME]")
    elif case == "substitute":
        result = app.stock_substitute(sdk, data)
        assert result.released["t"]["body"] == _BODY.replace("Alice Smith", "Maya Reed")
    else:
        result = app.stock_rewrite(sdk, data) if case == "rewrite" else app.reviewed_rewrite(sdk, data)
        final = assert_type(result.field("t", "body").rounds[-1], a.RewriteRound)
        assert final.finding_status == {"rewrite": None, "review": "pass", "withhold": "fail"}[case]
        assert result.released == ({} if case == "withhold" else {"t": {"body": _REWRITE}})
        assert prompts["privacy"] and prompts["rewriter"]
    if case in {"review", "withhold"}:
        assert "detector" not in prompts
    else:
        assert prompts["detector"] and prompts["augmenter"]
        field = result.field("t", "body")
        assert field.observation.coverage == "complete"
