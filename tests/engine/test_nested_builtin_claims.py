# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""On the built-in detector, an identifier nested inside a longer span still restricts the call's substitutes.

Record A's detector reports an address with an account number nested in it; both are admitted, and reconciling the
overlap keeps the address and discards the account number. Record B's model reply equals A's account number, so B gets
a placeholder, in record mode and under a stable Session, for a short and a long A. A nested discard under an attribute
label does not restrict, a candidate the validator drops is not a claim, and nothing reaches the Session snapshot.
Runs ``Anonymizer.run()`` on the built-in route offline; only DataDesigner's model client is scripted."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from data_designer.config.models import ModelConfig
from data_designer.engine.models.clients import factory as client_factory
from data_designer.engine.models.clients.types import AssistantMessage, ChatCompletionRequest, ChatCompletionResponse

from anonymizer.config.anonymizer_config import AnonymizerConfig, AnonymizerInput
from anonymizer.config.replace_strategies import Substitute
from anonymizer.engine.graph_core.session import Session
from anonymizer.interface.anonymizer import Anonymizer

FILLER = "The committee reviewed the schedule and noted no change to the plan today. " * 400
SHORT_A = "Apt ZX9917"
LONG_A = FILLER + "Apt ZX9917. " + FILLER
CITY_A = "12 Paris Road"
B_TEXT = "Ref QR3344 in Lyon"

# value -> label the scripted detector reports wherever the value occurs
_DETECTED: dict[str, list[tuple[str, str]]] = {
    SHORT_A: [("Apt ZX9917", "street_address"), ("ZX9917", "account_number")],
    LONG_A: [("Apt ZX9917", "street_address"), ("ZX9917", "account_number")],
    CITY_A: [("12 Paris Road", "street_address"), ("Paris", "city")],
    B_TEXT: [("QR3344", "account_number"), ("Lyon", "city")],
}
_SYNTHETIC = {
    "QR3344": "ZX9917",
    "Lyon": "Paris",
    "Apt ZX9917": "Unit 4410",
    "ZX9917": "AB0001",
    "12 Paris Road": "9 Elm Lane",
    "Paris": "Turin",
}
_SCRIPT: dict[str, frozenset[str]] = {"validator_drops": frozenset()}


def _text_of(messages: str) -> str | None:
    found = [text for text in _DETECTED if json.dumps(text)[1:-1] in messages or text in messages]
    return max(found, key=len) if found else None


def _reply(alias: str, request: ChatCompletionRequest) -> str:
    messages = json.dumps(request.messages, default=str, ensure_ascii=False)
    text = _text_of(messages)
    if alias == "gliner-pii-detector":
        # Spans are offsets into the text the detector is sent: a long Record's view, or the whole Record.
        sent = request.messages[-1]["content"]
        if isinstance(sent, list):
            sent = "".join(part.get("text", "") for part in sent if isinstance(part, dict))
        found = [
            {"text": value, "label": label, "start": m.start(), "end": m.end(), "score": 0.9}
            for value, label in _DETECTED.get(text or "", [])
            for m in re.finditer(re.escape(value), str(sent))
        ]
        return json.dumps({"entities": found})
    if "decision" in messages and "keep" in messages:
        request_template = messages.rsplit("Template:", 1)[-1]
        pairs = re.findall(r"'id': '([^']+)', [^{}]*?'value': '([^']*)'", request_template)
        decisions = [
            {
                "id": i,
                "decision": "drop" if value in _SCRIPT["validator_drops"] else "keep",
                "proposed_label": "",
                "reason": "",
            }
            for i, value in pairs
        ]
        return json.dumps({"decisions": decisions})
    if "context_before" in messages:
        return '{"entities": []}'
    bodies = []  # the messages' raw text: the per-slot request is read line by line, unescaped
    for message in request.messages:
        body = message.get("content") if isinstance(message, dict) else getattr(message, "content", "")
        if isinstance(body, list):
            body = "".join(part.get("text", "") for part in body if isinstance(part, dict))
        bodies.append(str(body or ""))
    content = "\n".join(bodies)
    if "answer each one by its id" in content:  # record mode's per-slot request (#513)
        block = content[content.find("answer each one by its id") :]
        parts = re.split(r'\n- (c\d+) "', block)
        answers = []
        for i in range(1, len(parts), 2):
            line = parts[i + 1].split("\n", 1)[0]
            value = line[: line.rfind('" (')]
            answers.append({"id": parts[i], "synthetic": _SYNTHETIC.get(value, "Q" + value)})
        return json.dumps({"replacements": answers}, ensure_ascii=False)
    replacements = [
        {"original": value, "label": label, "synthetic": _SYNTHETIC[value]}
        for spans in _DETECTED.values()
        for value, label in spans
    ]
    return json.dumps({"replacements": replacements}, ensure_ascii=False)


class _Client:
    def __init__(self, alias: str) -> None:
        self._alias = alias

    def _response(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        return ChatCompletionResponse(message=AssistantMessage(content=_reply(self._alias, request)))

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


@pytest.fixture(autouse=True)
def _scripted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused")
    _SCRIPT["validator_drops"] = frozenset()

    def create_model_client(model_config: ModelConfig, *args: Any, **kwargs: Any) -> _Client:
        return _Client(model_config.alias)

    monkeypatch.setattr(client_factory, "create_model_client", create_model_client)


def _run(tmp_path: Path, a_text: str, session: Session | None) -> dict[str, str]:
    source = tmp_path / "in.csv"
    pd.DataFrame({"id": ["A", "B"], "text": [a_text, B_TEXT]}).to_csv(source, index=False)
    result = Anonymizer(artifact_path=tmp_path / "artifacts").run(
        config=AnonymizerConfig(replace=Substitute()),
        data=AnonymizerInput(source=str(source), text_column="text", id_column="id"),
        session=session,
    )
    assert result.failed_records == []
    return dict(zip(result.dataframe["id"], result.dataframe["text_replaced"]))


@pytest.mark.parametrize("a_text", [SHORT_A, LONG_A], ids=["short", "long"])
@pytest.mark.parametrize("stable", [False, True], ids=["record", "stable"])
def test_a_nested_built_in_identifier_is_refused_to_another_record(tmp_path: Path, a_text: str, stable: bool) -> None:
    out = _run(tmp_path, a_text, Session(stable_replacements=True) if stable else None)
    assert "Unit 4410" in out["A"]
    assert "ZX9917" not in out["B"]
    assert out["B"].startswith("Ref [SUBSTITUTE_ACCOUNT_NUMBER")


@pytest.mark.parametrize("stable", [False, True], ids=["record", "stable"])
def test_a_nested_attribute_discard_does_not_restrict(tmp_path: Path, stable: bool) -> None:
    out = _run(tmp_path, CITY_A, Session(stable_replacements=True) if stable else None)
    assert out["B"] == "Ref ZX9917 in Paris"  # A's discarded city is an attribute; nothing here is A's identifier


def test_a_candidate_the_validator_drops_is_not_a_claim(tmp_path: Path) -> None:
    _SCRIPT["validator_drops"] = frozenset({"ZX9917"})
    out = _run(tmp_path, SHORT_A, None)
    assert out["B"] == "Ref ZX9917 in Paris"


def test_a_nested_built_in_identifier_reaches_no_session_snapshot(tmp_path: Path) -> None:
    session = Session(stable_replacements=True)
    out = _run(tmp_path, SHORT_A, session)
    assert "ZX9917" not in out["B"]
    assert b"ZX9917" not in session.snapshot().to_bytes()


@pytest.mark.parametrize("encoded", [False, True], ids=["dict cell", "JSON string cell"])
def test_a_claims_cell_is_read_whole_as_a_dict_or_a_json_string(encoded: bool) -> None:
    """Every key of a ``_detected_claims`` cell counts whether the cell is a dict or its JSON text."""
    from anonymizer.engine.constants import COL_DETECTED_CLAIMS, COL_TEXT
    from anonymizer.engine.replace.llm_replace_workflow import _call_identifiers

    cell: dict[str, object] = {
        "entities": [{"value": "Apt ZX9917", "label": "street_address", "start_position": 0, "end_position": 10}],
        "entities_by_value": [],
        "discarded": [{"value": "ZX9917", "labels": ["account_number"]}],
    }
    frame = pd.DataFrame({COL_TEXT: [SHORT_A], COL_DETECTED_CLAIMS: [json.dumps(cell) if encoded else cell]})
    assert _call_identifiers(frame, []) == ("Apt ZX9917", "ZX9917")
