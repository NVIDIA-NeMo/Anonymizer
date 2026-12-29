# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The repeat step's upper-case copy: a kept ``first_name`` or ``last_name`` value spelled in title case, with at least
three letters, also spreads to its all-upper-case copy (``LedgerEntry.upper_spellings``), with the entry's label, but
only at an extent a detector proposed and the validator dropped (``spread``'s ``copies_at``). Nothing else is
case-folded: no other label, no other case, and never from upper case to another case."""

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
from anonymizer.config.replace_strategies import Redact, Substitute
from anonymizer.engine.constants import (
    COL_ADMISSION_RESULTS,
    COL_ENTITIES_FOR_REPLACE,
    COL_REPEAT_CASE_COPIES,
    COL_SEED_DETECTION_RESULT,
    COL_SLOTS_FOR_REPLACE,
)
from anonymizer.engine.detection.detection_workflow import _case_copy_evidence, _validator_drops
from anonymizer.engine.detection.ledger import build_ledger
from anonymizer.engine.detection.repeat_spans import repeat_spans, spread
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow, _case_copies
from anonymizer.engine.schemas import (
    AdmissionReason,
    AdmissionResults,
    EntitiesByValueSchema,
    EntitiesSchema,
    EntitySchema,
)
from anonymizer.engine.spans import Span, Spans
from anonymizer.graph import SessionSnapshot
from anonymizer.interface.anonymizer import Anonymizer


def _dropped_everywhere(text: str, values: list[str]) -> frozenset[Span]:
    """Every whole-word extent of each value's upper-case spelling, as if a detector proposed each and the validator
    dropped it."""
    return frozenset(
        Span(m.start(), m.end()) for v in values for m in re.finditer(rf"(?<!\w){re.escape(v.upper())}(?!\w)", text)
    )


def _spanned(text: str, *kept: tuple[str, str], proposed: bool = True) -> list[tuple[str, str]]:
    """The (value, label) of each span the repeat step adds, for kept spans given as (value, label) at their first
    occurrence; with ``proposed``, every upper-case copy was proposed and dropped by the validator."""
    entities = []
    for value, label in kept:
        at = text.index(value)
        entities.append(EntitySchema(value=value, label=label, start_position=at, end_position=at + len(value)))
    copies_at = _dropped_everywhere(text, [v for v, _ in kept]) if proposed else frozenset()
    found = spread(text, EntitiesSchema(entities=entities), build_ledger(entities, []), copies_at=copies_at)
    return [(a.value, a.label) for a in found.added]


# (text, kept spans as (value, label), the (value, label) of each added span)
_CASES = [
    pytest.param("Dana met DANA.", [("Dana", "first_name")], [("DANA", "first_name")], id="title-name-upper-copy"),
    pytest.param("Lee met LEE.", [("Lee", "last_name")], [("LEE", "last_name")], id="title-surname-upper-copy"),
    pytest.param(
        "Dana Lee met DANA LEE.", [("Dana Lee", "first_name")], [("DANA LEE", "first_name")], id="two-word-title"
    ),
    pytest.param("the apple and the APPLE", [("apple", "company")], [], id="lower-ordinary-word-other-label"),
    pytest.param("Apple sold an APPLE.", [("Apple", "company")], [], id="title-word-other-label"),
    pytest.param("NASA and nasa and Nasa", [("NASA", "organization")], [], id="upper-acronym-no-other-case"),
    pytest.param("DANA met Dana and dana.", [("DANA", "first_name")], [], id="upper-name-forward-only"),
    pytest.param(
        "Lee spoke. Then DANA LEE left.",
        [("Lee", "last_name")],
        [("LEE", "last_name")],
        id="upper-full-name-surname-only-kept",
    ),
    pytest.param("dana met DANA.", [("dana", "first_name")], [], id="lower-name-not-title"),
    pytest.param("McDonald met MCDONALD.", [("McDonald", "last_name")], [], id="inner-capital-not-title"),
    pytest.param("Dana met DaNA and dANA.", [("Dana", "first_name")], [], id="mixed-case-copy"),
    pytest.param("Al met AL.", [("Al", "first_name")], [], id="two-letter-name"),
    pytest.param(
        "Will signed. THE WILL OF THE PEOPLE.",
        [("Will", "first_name")],
        [("WILL", "first_name")],
        id="common-word-proposed-and-dropped",
    ),
]


@pytest.mark.parametrize(("text", "kept", "expected"), _CASES)
def test_the_upper_case_copy_table(text: str, kept: list[tuple[str, str]], expected: list[tuple[str, str]]) -> None:
    assert _spanned(text, *kept) == expected


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        pytest.param("Dana met DANA.", ("Dana", "first_name"), id="unproposed-name"),
        pytest.param("Will signed. THE WILL OF THE PEOPLE.", ("Will", "first_name"), id="unproposed-common-word"),
    ],
)
def test_a_copy_nobody_proposed_is_not_spanned(text: str, kept: tuple[str, str]) -> None:
    """With no proposed-and-dropped extent, the copy keeps its text (the advisory flags it)."""
    assert _spanned(text, kept, proposed=False) == []


def test_a_proposed_extent_other_than_the_copy_does_not_count() -> None:
    """A drop of "DANA LEE" is not a drop at the copy "DANA": the extent must match exactly."""
    text = "Dana met DANA LEE."
    kept = [EntitySchema(value="Dana", label="first_name", start_position=0, end_position=4)]
    found = spread(text, EntitiesSchema(entities=kept), build_ledger(kept, []), copies_at=frozenset({Span(9, 17)}))
    assert found.added == []
    assert found.case_copies == ()


def test_repeat_spans_adds_no_case_copy() -> None:
    """``repeat_spans`` passes no ``copies_at``, so only exact repeats are added."""
    text = "Dana met DANA and Dana."
    kept = [EntitySchema(value="Dana", label="first_name", start_position=0, end_position=4)]
    added = repeat_spans(text, EntitiesSchema(entities=kept), build_ledger(kept, []))
    assert [(a.value, a.start_position) for a in added] == [("Dana", 18)]


def test_an_upper_case_full_name_is_not_spanned_whole_when_only_its_surname_is_kept() -> None:
    """The rule spans the kept value's own copy ("LEE"), never the full name around it: "DANA" stays."""
    text = "Lee spoke. Then DANA LEE left."
    kept = [EntitySchema(value="Lee", label="last_name", start_position=0, end_position=3)]
    [added] = spread(
        text, EntitiesSchema(entities=kept), build_ledger(kept, []), copies_at=_dropped_everywhere(text, ["Lee"])
    ).added
    assert (added.start_position, added.end_position) == (text.index("LEE"), text.index("LEE") + 3)


# Probes of the class: what "title case" and "upper case" mean beyond ASCII. Python's ``str.istitle`` decides title
# case (a script without case has no cased letter, so it is never title case) and ``str.upper`` the copy, with no
# locale: a copy spelled any other way is not matched.
_PROBES = [
    pytest.param("Éva met ÉVA.", "Éva", ["ÉVA"], id="latin-accent-kept"),
    pytest.param("Éva met EVA.", "Éva", [], id="latin-accent-dropped"),
    pytest.param("Νίκος met ΝΊΚΟΣ.", "Νίκος", ["ΝΊΚΟΣ"], id="greek-with-tonos"),
    pytest.param("Νίκος met ΝΙΚΟΣ.", "Νίκος", [], id="greek-without-tonos"),
    pytest.param("İsmail met İSMAIL.", "İsmail", ["İSMAIL"], id="turkish-dotted-capital"),
    pytest.param("Işık met IŞIK.", "Işık", ["IŞIK"], id="turkish-dotless"),
    pytest.param("Çiğdem met ÇİĞDEM.", "Çiğdem", [], id="turkish-locale-upper"),
    pytest.param("Strauß met STRAUSS.", "Strauß", ["STRAUSS"], id="sharp-s-as-ss"),
    pytest.param("Strauß met STRAUẞ.", "Strauß", [], id="capital-sharp-s"),
    pytest.param("Al met AL.", "Al", [], id="two-letters"),
    pytest.param("Al met ALBERT and ALSO.", "Al", [], id="two-letters-word-edges"),
    pytest.param("Ann met ANN.", "Ann", ["ANN"], id="three-letters"),
    pytest.param("Ann met ANNE and ANNA.", "Ann", [], id="three-letters-word-edges"),
    pytest.param("Jo\u0301 met JO\u0301.", "Jo\u0301", [], id="combining-mark-not-a-letter"),
    pytest.param("O'Brien met O'BRIEN.", "O'Brien", ["O'BRIEN"], id="apostrophe"),
    pytest.param("Smith-Jones met SMITH-JONES.", "Smith-Jones", ["SMITH-JONES"], id="hyphen"),
    pytest.param("李 met 李.", "李", [], id="han-exact-repeat-only"),
    pytest.param("محمد met محمد.", "محمد", [], id="arabic-exact-repeat-only"),
    pytest.param("דוד met דוד.", "דוד", [], id="hebrew-exact-repeat-only"),
]


@pytest.mark.parametrize(("text", "value", "copies"), _PROBES)
def test_the_class_probes(text: str, value: str, copies: list[str]) -> None:
    """Only copies found through the upper-case spelling are counted; a caseless script's exact repeat is the
    ordinary repeat rule's, and the upper-case rule adds no spelling for it."""
    kept = [EntitySchema(value=value, label="first_name", start_position=0, end_position=len(value))]
    ledger = build_ledger(kept, [])
    found = spread(text, EntitiesSchema(entities=kept), ledger, copies_at=_dropped_everywhere(text, [value]))
    assert [text[c.start : c.end] for c in found.case_copies] == copies
    (entry,) = ledger.values()
    if not any(ch.isupper() or ch.islower() for ch in value):
        assert entry.upper_spellings == ()


def test_the_copy_takes_the_entry_label() -> None:
    """The copy is a second spelling of the kept value's entry, so it is written with the entry's label."""
    text = "Dana Smith met DANA."
    kept = [
        EntitySchema(value="Dana", label="first_name", start_position=0, end_position=4),
    ]
    ledger = build_ledger(kept, [])
    assert ledger["dana"].upper_spellings == ("DANA",)
    assert (
        build_ledger([EntitySchema(value="Al", label="first_name", start_position=0, end_position=2)], [])[
            "al"
        ].upper_spellings
        == ()
    )
    assert _spanned(text, ("Dana", "first_name")) == [("DANA", "first_name")]


# An end-to-end run on the built-in route, offline: only DataDesigner's model client is scripted. The detector
# proposes the kept name and its upper-case copy; the validator keeps the name and drops the copy.
_TEXT = "Dana Lee signed the lease. Witness: DANA LEE."
_E2E_DETECTED = [("Dana", "first_name", 0), ("Lee", "last_name", 5), ("DANA", "first_name", 36)]
# Upper-case values the scripted validator keeps; it drops every other upper-case value.
_E2E_KEPT_UPPER: frozenset[str] = frozenset()
# Originals the scripted map step leaves out of its reply.
_E2E_OMITTED: frozenset[str] = frozenset()


def _e2e_reply(alias: str, request: ChatCompletionRequest) -> str:
    messages = json.dumps(request.messages, default=str, ensure_ascii=False)
    if alias == "gliner-pii-detector":
        return json.dumps(
            {
                "entities": [
                    {"text": v, "label": lab, "start": s, "end": s + len(v), "score": 0.9}
                    for v, lab, s in _E2E_DETECTED
                ]
            }
        )
    if "decision" in messages and "keep" in messages:
        template = messages.rsplit("Template:", 1)[-1]
        entries = re.findall(r"'id': '([^']+)'.*?'value': '([^']*)'", template)
        decisions = [
            {
                "id": i,
                "decision": "drop" if value.isupper() and value not in _E2E_KEPT_UPPER else "keep",
                "proposed_label": "",
                "reason": "",
            }
            for i, value in dict(entries).items()
        ]
        return json.dumps({"decisions": decisions})
    if "context_before" in messages:
        return '{"entities": []}'
    replacements = [
        {"original": "Dana", "label": "first_name", "synthetic": "Carol"},
        {"original": "Lee", "label": "last_name", "synthetic": "Moss"},
        # The model's own answer for each copy; the copy shares its entry's key, so it gets the kept value's instead.
        {"original": "DANA", "label": "first_name", "synthetic": "ERIN"},
        {"original": "LEE", "label": "last_name", "synthetic": "HALL"},
        {"original": "Işık", "label": "first_name", "synthetic": "Ayla"},
        {"original": "IŞIK", "label": "first_name", "synthetic": "EMRE"},
        {"original": "Anna Lee", "label": "first_name", "synthetic": "Rosa Diaz"},
        {"original": "ANNA LEE", "label": "first_name", "synthetic": "ROSA DIAZ"},
        {"original": "LEE HOSPITAL", "label": "organization", "synthetic": "OAK CLINIC"},
        {"original": "ANNA LEE HOSPITAL", "label": "organization", "synthetic": "PINE CLINIC"},
    ]
    return json.dumps({"replacements": [r for r in replacements if r["original"] not in _E2E_OMITTED]})


class _Client:
    def __init__(self, alias: str) -> None:
        self._alias = alias

    def _response(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        answer = _e2e_reply(self._alias, request)
        # Record mode asks by slot id, stable mode by pair. Answer only the actual spelling shown for each slot.
        messages = json.dumps(request.messages, default=str, ensure_ascii=False)
        aliases = re.findall(r'- (c\d+) \\"(.*?)\\" \(', messages)
        if aliases:
            names = {r["original"]: r["synthetic"] for r in json.loads(answer)["replacements"]}
            answer = json.dumps(
                {"replacements": [{"id": a, "synthetic": names[value]} for a, value in aliases if value in names]}
            )
        return ChatCompletionResponse(message=AssistantMessage(content=answer))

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


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused")

    def create_model_client(model_config: ModelConfig, *args: Any, **kwargs: Any) -> _Client:
        return _Client(model_config.alias)

    monkeypatch.setattr(client_factory, "create_model_client", create_model_client)


@pytest.mark.usefixtures("scripted")
def test_a_dropped_upper_case_copy_is_spanned_substituted_and_recorded(tmp_path: Path) -> None:
    """The validator drops "DANA"; the repeat step spans it with the kept name's label and Substitute writes the
    same replacement there, and the trace's ``_repeat_case_copies`` records it. "LEE" was never proposed, so it gets
    no span, keeps its text and the advisory flags it."""
    source = tmp_path / "in.csv"
    pd.DataFrame({"text": [_TEXT]}).to_csv(source, index=False)
    result = Anonymizer(artifact_path=tmp_path / "artifacts").run(
        config=AnonymizerConfig(replace=Substitute()), data=AnonymizerInput(source=str(source), text_column="text")
    )

    assert result.failed_records == []
    assert result.dataframe["text_replaced"].iloc[0] == "Carol Moss signed the lease. Witness: CAROL LEE."
    copies = result.trace_dataframe[COL_REPEAT_CASE_COPIES].iloc[0]["case_copies"]
    assert [(c["value"], c["label"], c["start_position"]) for c in copies] == [("DANA", "first_name", 36)]
    spans = {(e["value"], e["label"], e["source"]) for e in result.dataframe["final_entities"].iloc[0]["entities"]}
    assert ("DANA", "first_name", "repeat") in spans
    assert not any(value == "LEE" for value, _, _ in spans)
    assert result.outcome(0).qualification == "met"
    assert {a.check: a.status for a in result.outcome(0).advisories}["undetected_value_kept"] == "failed"
    leftovers = {x.value: x for x in result.leftovers(0)}
    assert leftovers["DANA"].in_output == 0 and not leftovers["DANA"].undetected_kept
    assert leftovers["Lee"].undetected_kept
    assert leftovers["Lee"].undetected_spans == Spans([Span(41, 44)])


@pytest.mark.usefixtures("scripted")
@pytest.mark.parametrize("stable", [False, True], ids=["record", "stable-session"])
def test_the_copy_is_not_requested_and_takes_the_kept_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stable: bool
) -> None:
    """The map step asks for "Dana" and "Lee" only, not the copy "DANA", so a reply without a pair for the copy still
    releases the row, and the copy gets the kept value's replacement re-cased."""
    module = __import__(__name__, fromlist=["_"])
    monkeypatch.setattr(module, "_E2E_OMITTED", frozenset({"DANA"}))
    requested: list[list[str]] = []
    method = "_run_generation" if stable else "_run_slot_generation"
    column = COL_ENTITIES_FOR_REPLACE if stable else COL_SLOTS_FOR_REPLACE
    run_generation = getattr(LlmReplaceWorkflow, method)

    def spy(self: LlmReplaceWorkflow, dataframe: pd.DataFrame, **kwargs: Any) -> Any:
        requested.extend([e["value"] for e in cell] for cell in dataframe[column])
        return run_generation(self, dataframe, **kwargs)

    monkeypatch.setattr(LlmReplaceWorkflow, method, spy)
    source = tmp_path / "in.csv"
    pd.DataFrame({"text": [_TEXT]}).to_csv(source, index=False)
    session: dict[str, Any] = {"session": Session(stable_replacements=True)} if stable else {}
    result = Anonymizer(artifact_path=tmp_path / "artifacts").run(
        config=AnonymizerConfig(replace=Substitute()),
        data=AnonymizerInput(source=str(source), text_column="text"),
        **session,
    )

    assert result.failed_records == []
    assert requested == [["Dana", "Lee"]]
    assert result.dataframe["text_replaced"].iloc[0] == "Carol Moss signed the lease. Witness: CAROL LEE."
    assert {(r.original, r.synthetic) for r in result.replacement_map(0)} == {
        ("Dana", "Carol"),
        ("Lee", "Moss"),
        ("DANA", "CAROL"),
    }


@pytest.mark.usefixtures("scripted")
@pytest.mark.parametrize("stable", [False, True], ids=["record", "stable-session"])
def test_a_copy_with_a_dotless_i_also_takes_the_kept_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stable: bool
) -> None:
    """ "IŞIK" is the copy of "Işık" and the same value under the value key (the dotless ı folds to "i"): it is not
    requested and gets "Işık"'s replacement re-cased, not the model's answer for "IŞIK"."""
    module = __import__(__name__, fromlist=["_"])
    monkeypatch.setattr(module, "_E2E_DETECTED", [("Işık", "first_name", 0), ("IŞIK", "first_name", 25)])
    source = tmp_path / "in.csv"
    pd.DataFrame({"text": ["Işık signed. Witness: Mr IŞIK."]}).to_csv(source, index=False)
    session: dict[str, Any] = {"session": Session(stable_replacements=True)} if stable else {}
    result = Anonymizer(artifact_path=tmp_path / "artifacts").run(
        config=AnonymizerConfig(replace=Substitute()),
        data=AnonymizerInput(source=str(source), text_column="text"),
        **session,
    )

    assert result.failed_records == []
    assert result.dataframe["text_replaced"].iloc[0] == "Ayla signed. Witness: Mr AYLA."
    assert {(r.original, r.synthetic) for r in result.replacement_map(0)} == {("Işık", "Ayla"), ("IŞIK", "AYLA")}


def test_a_detected_upper_case_value_is_still_requested() -> None:
    """Only a copy the repeat step spanned is left out of the request: a value the detector reported in upper case,
    or one with no title-case value under its label, is requested as before."""
    by_value = EntitiesByValueSchema.model_validate(
        {
            "entities_by_value": [
                {"value": "Dana", "labels": ["first_name"]},
                {"value": "DANA", "labels": ["first_name"]},
                {"value": "LEE", "labels": ["last_name"]},
            ]
        }
    )

    def spans(*rows: tuple[str, int, str]) -> dict[str, Any]:
        return {
            "entities": [
                {
                    "value": v,
                    "label": "first_name" if v.lower() == "dana" else "last_name",
                    "start_position": at,
                    "end_position": at + len(v),
                    "source": src,
                }
                for v, at, src in rows
            ]
        }

    assert _case_copies(by_value, spans(("Dana", 0, "detector"), ("DANA", 9, "repeat"), ("LEE", 14, "repeat"))) == {
        ("DANA", "first_name"): "Dana"
    }
    assert _case_copies(by_value, spans(("Dana", 0, "detector"), ("DANA", 9, "detector"))) == {}
    assert _case_copies(by_value, spans(("Dana", 0, "detector"), ("DANA", 9, "detector"), ("DANA", 20, "repeat"))) == {}


def test_an_upper_case_spelling_the_entry_already_holds_is_not_a_case_copy() -> None:
    """With "Dana" and "DANA" both kept, a further "DANA" is an exact repeat of a kept spelling, not a case copy."""
    text = "Dana met DANA. DANA left."
    kept = [
        EntitySchema(value="Dana", label="first_name", start_position=0, end_position=4),
        EntitySchema(value="DANA", label="first_name", start_position=9, end_position=13),
    ]
    found = spread(text, EntitiesSchema(entities=kept), build_ledger(kept, []))
    assert [(a.start_position, a.end_position) for a in found.added] == [(15, 19)]
    assert found.case_copies == ()


@pytest.mark.parametrize(
    "cells",
    [
        {},
        {COL_SEED_DETECTION_RESULT: None, COL_ADMISSION_RESULTS: None},
        {COL_SEED_DETECTION_RESULT: float("nan"), COL_ADMISSION_RESULTS: float("nan")},
        {COL_SEED_DETECTION_RESULT: "not json", COL_ADMISSION_RESULTS: "{"},
        {COL_SEED_DETECTION_RESULT: {"unexpected": 1}, COL_ADMISSION_RESULTS: {"results": "x"}},
    ],
    ids=["missing", "none", "nan", "unparseable", "wrong-shape"],
)
def test_validator_drops_degrade_to_none(cells: dict[str, object]) -> None:
    assert _validator_drops(pd.Series(cells, dtype=object)) == frozenset()


@pytest.mark.usefixtures("scripted")
def test_only_a_validator_drop_at_the_copy_counts(tmp_path: Path) -> None:
    """The run's own admission cells give the dropped copy's extent; another rejection reason at that extent (an
    ineligible label) is not a validator drop, so the copy is not spanned."""
    source = tmp_path / "in.csv"
    pd.DataFrame({"text": [_TEXT]}).to_csv(source, index=False)
    result = Anonymizer(artifact_path=tmp_path / "artifacts").run(
        config=AnonymizerConfig(replace=Redact()), data=AnonymizerInput(source=str(source), text_column="text")
    )
    row = result.trace_dataframe.iloc[0]
    assert _validator_drops(row) == frozenset({Span(36, 40)})

    admissions = AdmissionResults.model_validate(_cell(row[COL_ADMISSION_RESULTS]))
    relabelled = AdmissionResults(
        results=tuple(
            a.model_copy(update={"reason": AdmissionReason.ineligible_label})
            if a.reason is AdmissionReason.validator_drop
            else a
            for a in admissions.results
        )
    )
    other = row.copy()
    other[COL_ADMISSION_RESULTS] = relabelled.model_dump(mode="json")
    drops = _validator_drops(other)
    assert drops == frozenset()
    kept = [
        EntitySchema(value="Dana", label="first_name", start_position=0, end_position=4),
        EntitySchema(value="Lee", label="last_name", start_position=5, end_position=8),
    ]
    found = spread(_TEXT, EntitiesSchema(entities=kept), build_ledger(kept, []), copies_at=drops)
    assert found.case_copies == ()
    assert _case_copy_evidence(_TEXT, found.case_copies, found.added) == []


def _cell(cell: object) -> object:
    return json.loads(cell) if isinstance(cell, str) else cell


# A copy that ends inside a larger span: the dropped copy "ANNA LEE" of the kept "Anna Lee" is spanned first, then the
# exact repeat of the kept "LEE HOSPITAL" straddles it, and their union "ANNA LEE HOSPITAL" takes the longer part's label.
_UNION_TEXT = "Anna Lee works at LEE HOSPITAL. Visit ANNA LEE HOSPITAL."
_UNION_DETECTED = [("Anna Lee", "first_name", 0), ("LEE HOSPITAL", "organization", 18), ("ANNA LEE", "first_name", 38)]


@pytest.mark.usefixtures("scripted")
@pytest.mark.parametrize(
    ("strategy", "replaced"),
    [
        pytest.param(Substitute(), "Rosa Diaz works at OAK CLINIC. Visit PINE CLINIC.", id="substitute"),
        pytest.param(
            Redact(),
            "[REDACTED_FIRST_NAME] works at [REDACTED_ORGANIZATION]. Visit [REDACTED_ORGANIZATION].",
            id="redact",
        ),
    ],
)
def test_a_copy_inside_a_union_is_recorded_with_the_union_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strategy: Substitute | Redact, replaced: str
) -> None:
    """The output keeps one span, the union, labelled organization, and replaces it whole; the trace records the copy
    with the label of the outermost span that covers it, the one the output kept."""
    module = __import__(__name__, fromlist=["_"])
    monkeypatch.setattr(module, "_E2E_DETECTED", _UNION_DETECTED)
    monkeypatch.setattr(module, "_E2E_KEPT_UPPER", frozenset({"LEE HOSPITAL"}))
    source = tmp_path / "in.csv"
    pd.DataFrame({"text": [_UNION_TEXT]}).to_csv(source, index=False)
    result = Anonymizer(artifact_path=tmp_path / "artifacts").run(
        config=AnonymizerConfig(replace=strategy), data=AnonymizerInput(source=str(source), text_column="text")
    )

    assert result.failed_records == []
    assert result.dataframe["text_replaced"].iloc[0] == replaced
    spans = {
        (e["value"], e["label"], e["start_position"]) for e in result.dataframe["final_entities"].iloc[0]["entities"]
    }
    assert ("ANNA LEE HOSPITAL", "organization", 38) in spans
    assert not any(value == "ANNA LEE" for value, _, _ in spans)
    copies = result.trace_dataframe[COL_REPEAT_CASE_COPIES].iloc[0]["case_copies"]
    assert [(c["value"], c["label"], c["start_position"], c["end_position"]) for c in copies] == [
        ("ANNA LEE", "organization", 38, 46)
    ]


def _evidence(text: str, kept: list[tuple[str, str]], dropped: list[str]) -> list[tuple[object, ...]]:
    """The (value, label, start) of each copy the trace records, for kept spans given as (value, label) at their first
    occurrence and the upper-case values a detector proposed and the validator dropped at every occurrence."""
    entities = []
    for value, label in kept:
        at = text.index(value)
        entities.append(EntitySchema(value=value, label=label, start_position=at, end_position=at + len(value)))
    copies_at = frozenset(
        Span(m.start(), m.end()) for v in dropped for m in re.finditer(rf"(?<!\w){re.escape(v)}(?!\w)", text)
    )
    found = spread(text, EntitiesSchema(entities=entities), build_ledger(entities, []), copies_at=copies_at)
    return [
        (c["value"], c["label"], c["start_position"]) for c in _case_copy_evidence(text, found.case_copies, found.added)
    ]


# Probes of the class: a copy that ends inside a larger added span is recorded with the label of the outermost span that
# covers it, the span the collapse keeps.
_COVERED = [
    pytest.param(
        _UNION_TEXT,
        [("Anna Lee", "first_name"), ("LEE HOSPITAL", "organization")],
        ["ANNA LEE"],
        [("ANNA LEE", "organization", 38)],
        id="union-of-another-label",
    ),
    pytest.param(
        "Dana Smith met. DANA SMITH and DANA.",
        [("Dana Smith", "first_name"), ("Dana", "first_name")],
        ["DANA", "DANA SMITH"],
        [("DANA", "first_name", 16), ("DANA SMITH", "first_name", 16), ("DANA", "first_name", 31)],
        id="nested-in-a-longer-copy-of-the-same-label",
    ),
    pytest.param(
        "Anna and Lee at ANNA LEE HOSPITAL. Go to ANNA LEE HOSPITAL.",
        [("Anna", "first_name"), ("Lee", "last_name"), ("ANNA LEE HOSPITAL", "organization")],
        ["ANNA", "LEE"],
        [("ANNA", "organization", 41), ("LEE", "organization", 46)],
        id="two-copies-under-one-span",
    ),
    pytest.param(
        "Anna Lee at LEE HOSPITAL; ST ANNA LEE HOSPITAL WING. ST ANNA LEE HOSPITAL WING",
        [("Anna Lee", "first_name"), ("LEE HOSPITAL", "organization"), ("ST ANNA LEE HOSPITAL WING", "organization")],
        ["ANNA LEE"],
        [("ANNA LEE", "organization", 56)],
        id="union-inside-a-larger-span",
    ),
]


@pytest.mark.parametrize(("text", "kept", "dropped", "expected"), _COVERED)
def test_a_covered_copy_is_recorded_with_the_outermost_label(
    text: str, kept: list[tuple[str, str]], dropped: list[str], expected: list[tuple[object, ...]]
) -> None:
    assert _evidence(text, kept, dropped) == expected


@pytest.mark.usefixtures("scripted")
@pytest.mark.parametrize(
    ("substitute", "replaced"),
    [
        pytest.param("Carol", "Carol met EMRE. Later CAROL.", id="safe-recase"),
        pytest.param(
            "Işık",
            "[SUBSTITUTE_FIRST_NAME_1] met EMRE. Later [SUBSTITUTE_FIRST_NAME_1].",
            id="substitute-is-a-value-of-the-record",
        ),
    ],
)
def test_a_copy_never_writes_a_value_of_the_record_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, substitute: str, replaced: str
) -> None:
    """A substitute for "Dana" is re-cased for the copy "DANA". "Işık" as that substitute is the record's value
    "IŞIK" under the value key (the dotless ı folds to "i"), so the fold refuses it for "Dana" and the copy takes the
    same placeholder; the upper case of an accepted substitute is never another value."""
    module = __import__(__name__, fromlist=["_"])
    monkeypatch.setattr(
        module, "_E2E_DETECTED", [("Dana", "first_name", 0), ("IŞIK", "first_name", 9), ("DANA", "first_name", 21)]
    )
    monkeypatch.setattr(module, "_E2E_KEPT_UPPER", frozenset({"IŞIK"}))
    reply = module._e2e_reply

    def scripted_map(alias: str, request: ChatCompletionRequest) -> str:
        out = json.loads(reply(alias, request))
        for entry in out.get("replacements", []):
            entry["synthetic"] = {"Dana": substitute, "IŞIK": "EMRE"}.get(entry["original"], entry["synthetic"])
        return json.dumps(out)

    monkeypatch.setattr(module, "_e2e_reply", scripted_map)
    source = tmp_path / "in.csv"
    pd.DataFrame({"text": ["Dana met IŞIK. Later DANA."]}).to_csv(source, index=False)
    result = Anonymizer(artifact_path=tmp_path / "artifacts").run(
        config=AnonymizerConfig(replace=Substitute()), data=AnonymizerInput(source=str(source), text_column="text")
    )

    assert result.failed_records == []
    assert result.dataframe["text_replaced"].iloc[0] == replaced
    assert result.outcome(0).qualification == "met"
    assert {a.check: a.status for a in result.outcome(0).advisories}["no_detected_value_added"] == "passed"


@pytest.mark.usefixtures("scripted")
@pytest.mark.parametrize("stable", [False, True], ids=["record", "stable-session"])
@pytest.mark.parametrize(
    ("substitute", "copy_substitute"),
    [
        pytest.param("Dr Işık Yılmaz", "Dr Işık Yılmaz", id="recase-holds-another-records-name"),
        pytest.param("Dr Ayla Keskin", "DR AYLA KESKIN", id="safe-recase"),
    ],
)
@pytest.mark.parametrize("first", [False, True], ids=["source-first", "copy-first"])
def test_a_copy_cannot_add_another_records_identifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stable: bool, substitute: str, copy_substitute: str, first: bool
) -> None:
    module = __import__(__name__, fromlist=["_"])
    before, after = ("DANA", "Dana") if first else ("Dana", "DANA")
    monkeypatch.setattr(module, "_E2E_DETECTED", [(before, "first_name", 0), (after, "first_name", 19)])
    monkeypatch.setattr(module, "_E2E_KEPT_UPPER", frozenset({"IŞIK YILMAZ"}))
    reply = module._e2e_reply

    def scripted_map(alias: str, request: ChatCompletionRequest) -> str:
        messages = json.dumps(request.messages, default=str, ensure_ascii=False)
        if alias == "gliner-pii-detector" and "IŞIK YILMAZ" in messages:
            return json.dumps(
                {"entities": [{"text": "IŞIK YILMAZ", "label": "full_name", "start": 0, "end": 11, "score": 0.9}]}
            )
        out = json.loads(reply(alias, request))
        if "replacements" in out:
            out["replacements"] = [
                {"original": "Dana", "label": "first_name", "synthetic": substitute},
                {"original": "IŞIK YILMAZ", "label": "full_name", "synthetic": "Erin Novak"},
            ]
        return json.dumps(out)

    monkeypatch.setattr(module, "_e2e_reply", scripted_map)
    source = tmp_path / "in.csv"
    pd.DataFrame({"text": [f"{before} spoke. Later: {after}.", "IŞIK YILMAZ arrived."]}).to_csv(source, index=False)
    session: dict[str, Any] = {"session": Session(stable_replacements=True)} if stable else {}
    result = Anonymizer(artifact_path=tmp_path / "artifacts").run(
        config=AnonymizerConfig(replace=Substitute()),
        data=AnonymizerInput(source=str(source), text_column="text"),
        **session,
    )

    assert result.failed_records == []
    expected = {"Dana": substitute, "DANA": copy_substitute}
    assert result.dataframe["text_replaced"].tolist() == [
        f"{expected[before]} spoke. Later: {expected[after]}.",
        "Erin Novak arrived.",
    ]
    assert result.outcome(0).qualification == "met"
    assert {a.check: a.status for a in result.outcome(0).advisories}["no_detected_value_added"] == "passed"


_DOTLESS_BOTH = ("Işık signed. Witness: Mr IŞIK.", [("Işık", "first_name", 0), ("IŞIK", "first_name", 25)], frozenset())
_DOTLESS_UPPER = ("Mr IŞIK attended.", [("IŞIK", "first_name", 3)], frozenset({"IŞIK"}))
_DOTLESS_TITLE = ("Işık attended.", [("Işık", "first_name", 0)], frozenset())
_PLAIN_BOTH = ("Dana signed. Witness: Mr DANA.", [("Dana", "first_name", 0), ("DANA", "first_name", 25)], frozenset())
_PLAIN_UPPER = ("Mr DANA attended.", [("DANA", "first_name", 3)], frozenset({"DANA"}))


@pytest.mark.usefixtures("scripted")
@pytest.mark.parametrize("restore", [False, True], ids=["live", "restored"])
@pytest.mark.parametrize(
    ("calls", "texts"),
    [
        pytest.param(
            [_DOTLESS_BOTH, _DOTLESS_UPPER],
            ["Ayla signed. Witness: Mr AYLA.", "Mr Ayla attended."],
            id="copy-then-detected",
        ),
        pytest.param(
            [_DOTLESS_UPPER, _DOTLESS_BOTH],
            ["Mr EMRE attended.", "EMRE signed. Witness: Mr EMRE."],
            id="detected-then-copy",
        ),
        pytest.param(
            [_DOTLESS_TITLE, _DOTLESS_UPPER, _DOTLESS_BOTH],
            ["Ayla attended.", "Mr Ayla attended.", "Ayla signed. Witness: Mr AYLA."],
            id="each-alone-then-copy",
        ),
        pytest.param(
            [_PLAIN_BOTH, _PLAIN_UPPER],
            ["Carol signed. Witness: Mr CAROL.", "Mr Carol attended."],
            id="plain-copy-then-detected",
        ),
        pytest.param(
            [_PLAIN_UPPER, _PLAIN_BOTH],
            ["Mr ERIN attended.", "ERIN signed. Witness: Mr ERIN."],
            id="plain-detected-then-copy",
        ),
    ],
)
def test_a_value_and_its_upper_case_copy_keep_one_session_assignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore: bool, calls: list[Any], texts: list[str]
) -> None:
    """Under one stable Session a value keeps one substitute across calls whether a call sees its upper-case spelling
    as a copy the validator dropped or as a detected value, in either order, live or after a snapshot restore, with
    or without a dotless ı. The Session holds one assignment; a held substitute keeps the letter case it was stored
    in, as for any value."""
    module = __import__(__name__, fromlist=["_"])
    session = Session(stable_replacements=True)
    replaced = []
    for number, (text, detected, kept_upper) in enumerate(calls):
        monkeypatch.setattr(module, "_E2E_DETECTED", detected)
        monkeypatch.setattr(module, "_E2E_KEPT_UPPER", kept_upper)
        source = tmp_path / f"in{number}.csv"
        pd.DataFrame({"text": [text]}).to_csv(source, index=False)
        result = Anonymizer(artifact_path=tmp_path / f"artifacts{number}").run(
            config=AnonymizerConfig(replace=Substitute()),
            data=AnonymizerInput(source=str(source), text_column="text"),
            session=session,
        )
        assert result.failed_records == []
        replaced.append(result.dataframe["text_replaced"].iloc[0])
        assert session.size == 1
        if restore:
            session = Session.restore(SessionSnapshot.from_bytes(session.snapshot().to_bytes()))
    assert replaced == texts


@pytest.mark.usefixtures("scripted")
@pytest.mark.parametrize("stable", [False, True], ids=["record", "stable-session"])
def test_two_detected_spellings_with_a_dotless_i_get_one_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stable: bool
) -> None:
    """With "Işık" and "IŞIK" both kept by the validator, the two spellings are one value: one replacement, re-cased,
    not the model's separate answer for each."""
    module = __import__(__name__, fromlist=["_"])
    text, detected, _ = _DOTLESS_BOTH
    monkeypatch.setattr(module, "_E2E_DETECTED", detected)
    monkeypatch.setattr(module, "_E2E_KEPT_UPPER", frozenset({"IŞIK"}))
    source = tmp_path / "in.csv"
    pd.DataFrame({"text": [text]}).to_csv(source, index=False)
    session: dict[str, Any] = {"session": Session(stable_replacements=True)} if stable else {}
    result = Anonymizer(artifact_path=tmp_path / "artifacts").run(
        config=AnonymizerConfig(replace=Substitute()),
        data=AnonymizerInput(source=str(source), text_column="text"),
        **session,
    )

    assert result.failed_records == []
    assert result.dataframe["text_replaced"].iloc[0] == "Ayla signed. Witness: Mr AYLA."


@pytest.mark.usefixtures("scripted")
@pytest.mark.parametrize("name", ["Dana", "Işık"])
def test_a_copy_keeps_its_source_when_a_longer_repeat_covers_the_kept_span(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """The detector keeps the first "Dana" and the last "Dana Lee". The repeat step spans "Dana Lee" over the kept
    "Dana", so every remaining "Dana" span is a repeat; "DANA" is still its copy: it is not requested, and a reply
    without it still releases the row."""
    module = __import__(__name__, fromlist=["_"])
    upper, full = name.upper(), f"{name} Lee"
    text = f"{full} left. {name} stayed. {upper} spoke. {full} returned."
    detected = [
        (name, "first_name", 0),
        (upper, "first_name", text.index(upper)),
        (full, "first_name", text.rindex(full)),
    ]
    monkeypatch.setattr(module, "_E2E_DETECTED", detected)
    reply = module._e2e_reply

    def scripted_map(alias: str, request: ChatCompletionRequest) -> str:
        out = json.loads(reply(alias, request))
        if "replacements" in out:
            answers = {name: "Carol", full: "Rosa Diaz"}
            out = {"replacements": [{"original": o, "label": "first_name", "synthetic": s} for o, s in answers.items()]}
        return json.dumps(out)

    monkeypatch.setattr(module, "_e2e_reply", scripted_map)
    source = tmp_path / "in.csv"
    pd.DataFrame({"text": [text]}).to_csv(source, index=False)
    result = Anonymizer(artifact_path=tmp_path / "artifacts").run(
        config=AnonymizerConfig(replace=Substitute()), data=AnonymizerInput(source=str(source), text_column="text")
    )

    assert result.failed_records == []
    assert result.dataframe["text_replaced"].iloc[0] == "Rosa Diaz left. Carol stayed. CAROL spoke. Rosa Diaz returned."


def test_a_one_letter_value_is_not_its_own_case_copy() -> None:
    """ "A" is both title case and upper case; it is never a copy of itself, so it stays requested."""
    entities = EntitiesByValueSchema.model_validate({"entities_by_value": [{"value": "A", "labels": ["first_name"]}]})
    span = {"value": "A", "label": "first_name", "start_position": 0, "end_position": 1, "source": "repeat"}
    assert _case_copies(entities, {"entities": [span]}) == {}
