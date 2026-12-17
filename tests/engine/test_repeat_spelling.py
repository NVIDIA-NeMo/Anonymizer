# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Built-in Replace adds a repeat span only where the detected spelling recurs exactly: a common word that folds to
a detected name ("may" for ``May``) is not edited. Runs ``Anonymizer.run()`` on the built-in route offline; only
DataDesigner's model client is scripted."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from data_designer.config.models import ModelConfig
from data_designer.engine.models.clients import factory as client_factory
from data_designer.engine.models.clients.types import AssistantMessage, ChatCompletionRequest, ChatCompletionResponse

from anonymizer.config.anonymizer_config import AnonymizerConfig, AnonymizerInput
from anonymizer.config.replace_strategies import Redact, Substitute
from anonymizer.engine.detection.repeat_spans import repeat_spans
from anonymizer.engine.protection_policy import ReviewFinding
from anonymizer.engine.schemas import EntitiesSchema, EntitySchema
from anonymizer.engine.value_matching import normalized
from anonymizer.interface.anonymizer import Anonymizer

# text -> the detector's (value, label, start) spans
_DETECTED: dict[str, list[tuple[str, str, int]]] = {
    "May said she may come back in May.": [("May", "first_name", 0), ("May", "first_name", 30)],
    "Will said he will call tomorrow.": [("Will", "first_name", 0)],
    "Mark wants to mark the page.": [("Mark", "first_name", 0)],
    "Bill paid the bill.": [("Bill", "first_name", 0)],
    "We moved to Nice; it is nice there.": [("Nice", "city", 12)],
    "Ông Hàn nói thẻ đã hết hạn.": [("Hàn", "last_name", 4)],
    "Alice met Alice.": [("Alice", "first_name", 0)],
    "Alice met alice.": [("Alice", "first_name", 0)],
    "Alice Smith met Alice.": [("Alice Smith", "full_name", 0), ("Alice", "first_name", 16)],
    # The detector reports only the first "May": nobody judges the lower-case "may".
    "Ask May if she may stay.": [("May", "first_name", 4)],
    # The detector reports both, and the validator drops the lower-case "may": that copy is judged and released.
    "Ask May if she may stay!": [("May", "first_name", 4), ("may", "first_name", 15)],
}
# The values the scripted validator drops (every other candidate is kept); a test sets it. The validator's request
# holds a tagged excerpt, not the row's text, so it cannot be keyed by text as the detector is.
_SCRIPT: dict[str, frozenset[str]] = {"validator_drops": frozenset()}
# Each value's substitute, and one for its folded variant: the map offers both, so only spans decide what is edited.
_SYNTHETIC = {
    "May": ("first_name", "Ruth"),
    "Will": ("first_name", "Owen"),
    "Mark": ("first_name", "Paul"),
    "Bill": ("first_name", "Hugo"),
    "Nice": ("city", "Lyon"),
    "Hàn": ("last_name", "Trần"),
    "Alice": ("first_name", "Carol"),
    "Alice Smith": ("full_name", "Carol Jones"),
}


def _text_of(messages: str) -> str | None:
    return next((text for text in _DETECTED if json.dumps(text)[1:-1] in messages or text in messages), None)


def _reply(alias: str, request: ChatCompletionRequest) -> str:
    messages = json.dumps(request.messages, default=str, ensure_ascii=False)
    text = _text_of(messages)
    if alias == "gliner-pii-detector":
        spans = _DETECTED.get(text or "", [])
        return json.dumps(
            {
                "entities": [
                    {"text": v, "label": lab, "start": s, "end": s + len(v), "score": 0.9} for v, lab, s in spans
                ]
            }
        )
    if "decision" in messages and "keep" in messages:
        # Only the request's own template, never the worked example's ids.
        request_template = messages.rsplit("Template:", 1)[-1]
        # The request template is a Python repr: one entry per candidate, in the order the validator was asked.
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
    # The per-slot request lists each slot as  - c1 "value" (labels) ; json.dumps escaped its quotes.
    aliases = re.findall(r'- (c\d+) \\"(.*?)\\" \(', messages)
    if aliases:
        by_spelling = {
            **{v: s for v, (_, s) in _SYNTHETIC.items()},
            **{v.lower(): s.lower() for v, (_, s) in _SYNTHETIC.items()},
        }
        answers = [{"id": alias, "synthetic": by_spelling[value]} for alias, value in aliases]
        return json.dumps({"replacements": answers}, ensure_ascii=False)
    replacements = []
    for value, (label, synthetic) in _SYNTHETIC.items():
        replacements.append({"original": value, "label": label, "synthetic": synthetic})
        replacements.append({"original": value.lower(), "label": label, "synthetic": synthetic.lower()})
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

    def create_model_client(model_config: ModelConfig, *args: Any, **kwargs: Any) -> _Client:
        return _Client(model_config.alias)

    monkeypatch.setattr(client_factory, "create_model_client", create_model_client)


def _run(tmp_path: Path, text: str, strategy: str) -> Any:
    source = tmp_path / "in.csv"
    pd.DataFrame({"text": [text]}).to_csv(source, index=False)
    replace = Redact() if strategy == "redact" else Substitute()
    result = Anonymizer(artifact_path=tmp_path / "artifacts").run(
        config=AnonymizerConfig(replace=replace), data=AnonymizerInput(source=str(source), text_column="text")
    )
    assert result.failed_records == []
    return result


@pytest.mark.parametrize(
    ("text", "strategy", "expected"),
    [
        (
            "May said she may come back in May.",
            "redact",
            "[REDACTED_FIRST_NAME] said she may come back in [REDACTED_FIRST_NAME].",
        ),
        ("May said she may come back in May.", "substitute", "Ruth said she may come back in Ruth."),
        ("Will said he will call tomorrow.", "redact", "[REDACTED_FIRST_NAME] said he will call tomorrow."),
        ("Mark wants to mark the page.", "redact", "[REDACTED_FIRST_NAME] wants to mark the page."),
        ("Bill paid the bill.", "substitute", "Hugo paid the bill."),
        ("We moved to Nice; it is nice there.", "redact", "We moved to [REDACTED_CITY]; it is nice there."),
        ("Ông Hàn nói thẻ đã hết hạn.", "redact", "Ông [REDACTED_LAST_NAME] nói thẻ đã hết hạn."),
        ("Alice met Alice.", "redact", "[REDACTED_FIRST_NAME] met [REDACTED_FIRST_NAME]."),
        ("Alice met Alice.", "substitute", "Carol met Carol."),
    ],
)
def test_a_repeat_span_needs_the_detected_spelling(tmp_path: Path, text: str, strategy: str, expected: str) -> None:
    """A folded variant of a detected value (a common word, or a word that differs only by accent) gains no repeat
    span and keeps its text; an exact repeat still does."""
    result = _run(tmp_path, text, strategy)

    assert result.dataframe["text_replaced"].iloc[0] == expected
    assert all(
        e["value"] in {v for v, _, _ in _DETECTED[text]} for e in result.dataframe["final_entities"].iloc[0]["entities"]
    )
    assert result.outcome(0).qualification == "met"


def _advisories(result: Any) -> dict[str, str]:
    return {a.check: a.status for a in result.outcome(0).advisories}


def _minted(strategy: str) -> dict[str, str]:
    """Substitute's extra advisory: no placeholder was minted for these rows."""
    return {"placeholder_in_text": "passed"} if strategy == "substitute" else {}


@pytest.mark.parametrize("strategy", ["redact", "substitute"])
def test_a_kept_common_word_raises_the_undetected_value_kept_advisory(tmp_path: Path, strategy: str) -> None:
    """ "may" after a detected ``May`` is kept, the row stays met, and the folded count flags it as an advisory."""
    result = _run(tmp_path, "May said she may come back in May.", strategy)

    assert " said she may come back in " in result.dataframe["text_replaced"].iloc[0]
    assert result.outcome(0).qualification == "met"
    assert _advisories(result)["undetected_value_kept"] == "failed"


@pytest.mark.parametrize("strategy", ["redact", "substitute"])
def test_exact_repeats_pass_the_undetected_value_kept_advisory(tmp_path: Path, strategy: str) -> None:
    result = _run(tmp_path, "Alice Smith met Alice.", strategy)

    assert "Alice" not in result.dataframe["text_replaced"].iloc[0]
    assert _advisories(result) == {
        "no_detected_value_added": "passed",
        "undetected_value_kept": "passed",
        **_minted(strategy),
    }
    assert result.findings(0) == ()
    assert result.dataframe["review_findings"].tolist() == [[]]


@pytest.mark.parametrize("strategy", ["redact", "substitute"])
def test_a_case_variant_is_kept_and_raises_the_advisory(tmp_path: Path, strategy: str) -> None:
    """ "alice" after a detected "Alice" is not edited; the folded count flags it with ``undetected_value_kept``."""
    result = _run(tmp_path, "Alice met alice.", strategy)

    replaced = result.dataframe["text_replaced"].iloc[0]
    assert replaced.endswith(" met alice.")
    assert "Alice" not in replaced
    assert result.outcome(0).qualification == "met"
    assert _advisories(result) == {
        "no_detected_value_added": "passed",
        "undetected_value_kept": "failed",
        **_minted(strategy),
    }
    assert result.findings(0) == (ReviewFinding.VARIANT_KEPT,)
    assert result.dataframe["review_findings"].tolist() == [["variant_kept"]]
    [leftover] = result.leftovers(0)
    assert (leftover.value, leftover.in_source, leftover.detected, leftover.in_output) == ("Alice", 2, 1, 1)
    assert leftover.undetected_kept


def test_a_kept_copy_nobody_judged_is_reported_as_kept(tmp_path: Path) -> None:
    """Pins today's meaning of ``undetected_value_kept``: a copy of a detected value that no detector span or validator
    decision covers, so nobody judged it, is kept and reported. The row stays met."""
    result = _run(tmp_path, "Ask May if she may stay.", "redact")

    assert result.dataframe["text_replaced"].iloc[0] == "Ask [REDACTED_FIRST_NAME] if she may stay."
    assert result.outcome(0).qualification == "met"
    assert _advisories(result)["undetected_value_kept"] == "failed"
    assert result.findings(0) == (ReviewFinding.VARIANT_KEPT,)
    assert result.dataframe["review_findings"].tolist() == [["variant_kept"]]


def _run_with_a_dropped_lower_case_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The detector reports "May" and the lower-case "may"; the scripted validator drops "may"."""
    monkeypatch.setitem(_SCRIPT, "validator_drops", frozenset({"may"}))
    return _run(tmp_path, "Ask May if she may stay!", "redact")


def test_a_validator_drop_of_a_lower_case_copy_leaves_it_in_the_text_and_out_of_the_final_entities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The setup of the released-copy control below, held outside its expected failure: a scripted validator that
    never drops, or answers nothing, accepts "may" and replaces it, so this fails instead of the control going vacuous."""
    result = _run_with_a_dropped_lower_case_copy(tmp_path, monkeypatch)

    assert result.dataframe["text_replaced"].iloc[0] == "Ask [REDACTED_FIRST_NAME] if she may stay!"
    assert [e["value"] for e in result.dataframe["final_entities"].iloc[0]["entities"]] == ["May"]
    assert result.outcome(0).qualification == "met"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "this branch has no way to mark a copy as deliberately released: the validator's drop is not carried to the "
        "check, which counts every copy outside the accepted mentions as unjudged, so a copy the validator dropped is "
        "reported like one nobody judged. Flips when the finding excludes released copies."
    ),
)
def test_a_deliberately_released_copy_is_not_reported_as_kept__pending_release_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The control for ``test_a_kept_copy_nobody_judged_is_reported_as_kept``: same row, but the validator drops the
    lower-case "may", so the copy is released on purpose and must not be reported. Its setup is held by
    ``test_a_validator_drop_of_a_lower_case_copy_leaves_it_in_the_text_and_out_of_the_final_entities``."""
    result = _run_with_a_dropped_lower_case_copy(tmp_path, monkeypatch)

    assert result.findings(0) == ()
    assert result.dataframe["review_findings"].tolist() == [[]]


def test_a_repeat_span_never_splits_a_letter_from_its_mark() -> None:
    """In NFD text "Le" is not a repeat inside "Lê": the word goes on through U+0302. An NFD "Lê" still repeats."""
    text = unicodedata.normalize("NFD", "Ông Le nói về Lê.")
    start = text.index("Le")
    kept = EntitiesSchema(
        entities=[EntitySchema(value="Le", label="last_name", start_position=start, end_position=start + 2)]
    )
    assert repeat_spans(text, kept, ["Le"], {"Le": "last_name"}) == []

    text = unicodedata.normalize("NFD", "Ông Lê nói về Lê.")
    value = unicodedata.normalize("NFD", "Lê")
    start = text.index(value)
    kept = EntitiesSchema(
        entities=[EntitySchema(value=value, label="last_name", start_position=start, end_position=start + len(value))]
    )
    added = repeat_spans(text, kept, [value], {normalized(value): "last_name"})
    assert [(a.start_position, a.end_position) for a in added] == [
        (text.rindex(value), text.rindex(value) + len(value))
    ]


@pytest.mark.parametrize(
    ("text", "value", "label"),
    [
        ("สมชายบอกให้สมชายมา", "สมชาย", "first_name"),
        ("สมชายไปที่สมชาย", "สมชาย", "first_name"),
        ("सीता और राम सीता से मिले", "सीता", "first_name"),
        ("राम ने राम को देखा", "राम", "first_name"),
    ],
)
def test_an_unspaced_or_marked_script_repeat_keeps_its_span(text: str, value: str, label: str) -> None:
    """A Thai name ends in a combining mark and a Devanagari name may too: its exact repeat still gets a span."""
    kept = EntitiesSchema(entities=[EntitySchema(value=value, label=label, start_position=0, end_position=len(value))])
    added = repeat_spans(text, kept, [value], {normalized(value): label})
    assert [(a.start_position, a.end_position) for a in added] == [
        (text.rindex(value), text.rindex(value) + len(value))
    ]


def test_a_repeat_inside_an_added_repeat_span_is_spanned_too() -> None:
    """Containment is symmetric: a repeat inside an earlier added span does not straddle it, as one containing a kept
    span does not, so the inner repeat is spanned too and the collapse keeps the outer one."""
    text = "Ana Lee met Bo. Ana Lee left."
    kept = EntitiesSchema(entities=[EntitySchema(value="Ana Lee", label="full_name", start_position=0, end_position=7)])
    labels = {normalized("Ana Lee"): "full_name", normalized("Lee"): "last_name"}
    added = repeat_spans(text, kept, ["Ana Lee", "Lee"], labels)
    assert [(e.start_position, e.end_position, e.label) for e in added] == [
        (16, 23, "full_name"),
        (20, 23, "last_name"),
    ]
