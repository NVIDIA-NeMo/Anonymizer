# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Size the unresolved Session work using real DD rendering and a local scripted client."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pytest
from data_designer.config.models import ModelConfig
from data_designer.config.run_config import RunConfig
from data_designer.engine.models.clients.types import ChatCompletionRequest

import anonymizer as a
from anonymizer import graph as g
from tests.engine import test_detector_views as views
from tests.engine.slot_answers import wire_answers
from tests.scripted_models import PROVIDER

_INDIVISIBLE = "Z" * 12_001
_NAMES = {_INDIVISIBLE: "Lana", "Alice": "Nina", "Bob": "Omar", "Carol": "Iris", "Dan": "Jack", "Eve": "Nora"}
_WORD = re.compile(r"\b(Alice|Bob|Carol|Dan|Eve|Z{12001})\b")


def _restore(session: g.Session) -> g.Session:
    return g.Session.restore(g.SessionSnapshot.from_bytes(session.snapshot().to_bytes()))


def _long(*, gap: bool) -> str:
    # Bob is visible on both sides of the first cut. The last read covers the entire trailing edge.
    text = "LEFT Alice near Maya. " + "x " * 5100 + "Bob " + "x " * 2200
    text += "CENTRE " if gap else "CENTRE Carol "
    return text + "x " * 6400 + "Dan RIGHT"


@pytest.mark.parametrize("case", ["whole", "split", "gap", "refused", "unknown", "rescue", "too_wide"])
def test_admit_only_covered_long_reads_and_keep_independent_short_siblings(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    planned: list[str] = []
    sent: list[str] = []
    asks: list[str] = []

    def prompt(messages: list[Any]) -> str:
        return "\n".join(
            m["content"] if isinstance(m["content"], str) else "".join(p["text"] for p in m["content"])
            for m in messages
            if m["role"] == "user"
        )

    def count(body: dict[str, Any]) -> int | None:
        text = prompt(body["messages"])
        planned.append(text)
        if case == "unknown":
            return None
        if case == "refused" and '"Bob" (' in text:
            return 101
        return 100 if "LEFT" in text and "RIGHT" in text else 10

    class Client(views._Client):
        def _reply(self, request: ChatCompletionRequest) -> str:
            text = prompt(request.messages)
            sent.append(text)

            def answer(value: str) -> str:
                asks.append(value)
                return _NAMES[value]

            response = wire_answers(text, answer)
            assert response
            return json.dumps(response)

    def client(model: ModelConfig, *args: object, **kwargs: object) -> Client:
        return Client(model.alias, defaultdict(list), {})

    monkeypatch.setattr(views.client_factory, "create_model_client", client)
    model = dict(
        alias="local",
        model="local",
        provider=PROVIDER.name,
        skip_health_check=True,
        inference_parameters={"max_tokens": 64},
    )
    cfg = dict(
        model_configs=[model],
        selected_models=dict(
            detection=dict(
                entity_detector="local", entity_augmenter="local", entity_validator=["local"], latent_detector="local"
            ),
            replace=dict(replacement_generator="local"),
        ),
    )
    sdk = a.Anonymizer(
        model_configs=json.dumps(cfg),
        model_providers=[PROVIDER],
        artifact_path=tmp_path,
        data_designer_run_config=RunConfig(
            otel_metrics_port=None, max_conversation_correction_steps=0, max_conversation_restarts=0
        ),
    )
    policy = a.AnonymizerConfig(
        detect=a.Detect(entity_labels=["first_name"], builtin_regexes=False),
        replace=a.Substitute(consistency="session"),
        emit_telemetry=False,
    )

    def detector(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        return tuple(a.DetectedSpan(m.start(), m.end(), "first_name", m.group()) for m in _WORD.finditer(view.text))

    def bind(*texts: str) -> a.BoundInput:
        return a.bind([{"id": i, "body": value} for i, value in enumerate(texts)], fields=["body"])

    original = g.Session(stable_replacements=True)
    sdk.run(
        config=policy,
        data=bind("Alice"),
        session=original,
        detector=detector,
        proposer=lambda req: {entry.alias: "Maya" for entry in req.entries},
    )
    history = _restore(original)
    text = _long(gap=case == "gap")
    if case in {"rescue", "too_wide"}:
        text = "LEFT " + _INDIVISIBLE + " " + "x " * 8000 + "RIGHT"
    budget = a.DeploymentBudget(window=74 if case in {"split", "too_wide"} else 164, count_payload=count)
    with a.deployment_budgets({"local": budget}):
        result = sdk.run(config=policy, data=bind(text, "Alice", "Eve"), session=history, detector=detector)
    assert result.released[1] == {"body": "Maya"}
    assert result.released[2] == {"body": "Nora"}
    assert all(s in planned for s in sent)
    if case in {"refused", "too_wide"}:
        assert 0 not in result.released
        assert "Bob" not in asks and _INDIVISIBLE not in asks and history.size == 2
    else:
        assert result.released[0] == {"body": _WORD.sub(lambda m: _NAMES[m.group()], text)}
        assert Counter(asks) == Counter([*_WORD.findall(text), "Eve"])
        assert len(sent) == {"whole": 2, "split": 4, "gap": 3, "unknown": 4, "rescue": 2}[case]
    if case == "gap":
        assert all("CENTRE" not in p for p in planned)
    if case in {"whole", "rescue"}:
        assert any("LEFT" in p and "RIGHT" in p for p in sent)
    else:
        assert not any("LEFT" in p and "RIGHT" in p for p in sent)
    restored = _restore(history)
    planned.clear()
    sent.clear()
    with a.deployment_budgets({"local": budget}):
        warm = sdk.run(config=policy, data=bind("Alice", "Eve"), session=restored, detector=detector)
    assert warm.released == {0: {"body": "Maya"}, 1: {"body": "Nora"}}
    assert not planned and not sent and restored.snapshot().to_bytes() == history.snapshot().to_bytes()
