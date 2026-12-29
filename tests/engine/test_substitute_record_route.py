# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Substitute's record mode on the per-slot route.

The map step asks once per slot by alias, plans each mention's use and emits the uses with their projection as the
row's replacement map; ``replace`` applies the uses per mention and ``verify-patches`` checks them. The scripted model
answers by alias when the request lists aliases, and by ``(original, label)`` echo otherwise, so each fixture also runs
against the pair path it replaces.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

import pandas as pd
import pytest
from data_designer.config.models import ModelConfig

import anonymizer.graph as sdk
from anonymizer.config.replace_strategies import Substitute
from anonymizer.engine.constants import (
    COL_ENTITIES_BY_VALUE,
    COL_ENTITIES_FOR_REPLACE,
    COL_FINAL_ENTITIES,
    COL_PLACEHOLDER_IN_TEXT,
    COL_REPLACED_TEXT,
    COL_REPLACEMENT_APPLICATION,
    COL_REPLACEMENT_MAP,
    COL_SLOT_REQUEST_ATTEMPT,
    COL_SLOTS_FOR_REPLACE,
    COL_TAGGED_TEXT,
    COL_TEXT,
    RECORD_ID_COLUMN,
)
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.graph_core.authoring import (
    Assessment,
    Assessor,
    GraphScope,
    Identity,
    Limits,
    Mention,
    Operation,
    ProtectionGraph,
    Requests,
    Workflow,
)
from anonymizer.engine.graph_core.session import Session, SubjectKey
from anonymizer.engine.graph_core.span import Span
from anonymizer.engine.ndd.adapter import NddAdapter, WorkflowRunResult
from anonymizer.engine.ndd.backend import register_plain_kind, run_invocation
from anonymizer.engine.ndd.model_loader import load_default_model_selection
from anonymizer.engine.replace import occurrence_plan, route
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow
from anonymizer.engine.replace.replace_runner import ReplacementResult, ReplacementWorkflow
from anonymizer.engine.replace.route import _verify_slot_uses
from anonymizer.measurement import MeasurementCollector, measurement_session

FN = "first_name"
CONFIGS = [ModelConfig(alias="stub-model", model="stub-model", provider="stub")]
Mark = tuple[str, str] | tuple[str, str, int]  # (word, label), found after the previous mark, or at a given start


class _Model:
    """A scripted replacement model: a request line is answered by id with ``names[shown spelling]``; an echo request
    pair by ``names[(value, label)]``, else ``names[value]``. Every request line it is shown is kept."""

    def __init__(self, names: Mapping[Any, str]) -> None:
        self.names = names
        self.lines: list[list[dict[str, Any]]] = []
        self.calls = 0

    def run_workflow(self, frame: pd.DataFrame, *, columns: list[Any], **_: Any) -> WorkflowRunResult:
        self.calls += 1
        out = frame.copy().reset_index(drop=True)
        cells = []
        for _position, row in out.iterrows():
            if COL_SLOTS_FOR_REPLACE in out.columns:
                self.lines.append([dict(line) for line in row[COL_SLOTS_FOR_REPLACE]])
                items = [
                    {"id": line["id"], "synthetic": self.names[line["value"]]} for line in row[COL_SLOTS_FOR_REPLACE]
                ]
            else:
                items = [
                    {
                        "original": e["value"],
                        "label": label,
                        "synthetic": self.names.get((e["value"], label), self.names[e["value"]]),
                    }
                    for e in row[COL_ENTITIES_FOR_REPLACE]
                    for label in e["labels"]
                ]
            cells.append({"replacements": items})
        out[COL_REPLACEMENT_MAP] = pd.Series(cells, dtype=object)
        return WorkflowRunResult(dataframe=out, failed_records=[])


def _frame(*records: tuple[str, Sequence[Mark]]) -> pd.DataFrame:
    rows = []
    for i, (text, marks) in enumerate(records):
        at, entities, by_value = 0, [], {}
        for mark in marks:
            word, label = mark[0], mark[1]
            start = mark[2] if len(mark) == 3 else text.index(word, at)
            at = max(at, start + len(word))
            entities.append({"value": word, "label": label, "start_position": start, "end_position": start + len(word)})
            by_value.setdefault(word, []).append(label)
        rows.append(
            {
                RECORD_ID_COLUMN: f"r{i}",
                COL_TEXT: text,
                COL_TAGGED_TEXT: text,
                COL_FINAL_ENTITIES: {"entities": entities},
                COL_ENTITIES_BY_VALUE: {
                    "entities_by_value": [{"value": v, "labels": ls} for v, ls in by_value.items()]
                },
            }
        )
    return pd.DataFrame(rows)


def _run(
    frame: pd.DataFrame, names: Mapping[Any, str], *, pipeline: bool = True, method: Substitute | None = None
) -> tuple[ReplacementResult, _Model]:
    model = _Model(names)
    runner = ReplacementWorkflow(llm_workflow=LlmReplaceWorkflow(adapter=cast(NddAdapter, model)))
    kwargs: dict[str, Any] = {
        "replace_method": method or Substitute(),
        "model_configs": CONFIGS,
        "selected_models": load_default_model_selection().replace,
    }
    if method is not None and method.consistency == "session":
        kwargs["session"] = Session(stable_replacements=True)
    if pipeline:
        detected = DetectionFrame(frame, [], tuple(range(len(frame))))
        return runner.run_with_detection(frame, detect=lambda _: detected, **kwargs), model
    return runner.run(frame, **kwargs), model


def _maps(result: ReplacementResult) -> list[list[tuple[str, str, str]]]:
    return [
        [(e["original"], e["label"], e["synthetic"]) for e in m["replacements"]]
        for m in result.dataframe[COL_REPLACEMENT_MAP]
    ]


def test_kernel_delivers_detected_mentions_to_a_phase_scoped_step() -> None:
    """A phase-scoped step after a phase-scoped ``detect`` that outputs ``mentions`` reads them, per target, through
    its ``MENTIONS`` input: the record-mode map step depends on this."""
    probe = register_plain_kind("test-mention-probe")
    scope = GraphScope()
    graph = ProtectionGraph(scope, tuple(scope.datum(t) for t in ("Alice met Bob.", "No names.", "Carol left.")))
    seen: dict[str, list[tuple[int, int, str]]] = {}

    def detect(target: tuple[Any, ...]) -> list[tuple[Mention, ...]]:
        found = []
        for datum in target:
            hits = [(datum.text.find(n), n) for n in ("Alice", "Bob", "Carol") if n in datum.text]
            found.append(tuple(Mention(datum, Span(i, i + len(n)), FN, n) for i, n in hits))
        return found

    def read(target: tuple[Any, ...], mentions: tuple[tuple[Mention, ...], ...]) -> list[dict[str, int]]:
        seen.update({d.text: [(m.span.start, m.span.end, m.label) for m in ms] for d, ms in zip(target, mentions)})
        return [{"n": len(ms)} for ms in mentions]

    operations = (
        Operation.phase_scoped("detect", detect, (sdk.TARGET,), (sdk.MENTIONS,), Requests.opaque()),
        Operation.phase_scoped(
            "read", read, (sdk.TARGET, sdk.MENTIONS), (sdk.OperationIO("n", probe),), Requests.opaque()
        ),
        Operation("keep", lambda text, n: text, (sdk.TEXT, sdk.OperationIO("n", probe)), (sdk.TEXT,)),
        Operation.verifier(
            "ok",
            lambda text, assess: assess(True, ""),
            (sdk.TEXT,),
            checks=("ok",),
            subject=(sdk.TEXT,),
        ),
    )
    limits = Limits(max_operations=4, max_targets=3, max_mentions=100, max_context_items=0)
    result = run_invocation(graph, Workflow("probe", operations, requires=("ok",)), limits)
    assert seen == {"Alice met Bob.": [(0, 5, FN), (10, 13, FN)], "No names.": [], "Carol left.": [(0, 5, FN)]}
    assert [result.outcome(d).qualification for d in graph.targets] == ["met"] * 3


@pytest.mark.parametrize("pipeline", [True, False], ids=["run_with_detection", "run"])
def test_a_value_under_two_labels_gets_one_substitute(pipeline: bool) -> None:
    """Keyed by value: one request line lists both labels, and both mentions take its one answer."""
    frame = _frame(("Jordan flew to Jordan.", [("Jordan", FN), ("Jordan", "country")]))
    result, model = _run(frame, {"Jordan": "Casey", ("Jordan", "country"): "Peru"}, pipeline=pipeline)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Casey flew to Casey."]
    assert model.lines == [[{"id": "c1", "value": "Jordan", "labels_str": "first_name, country"}]]
    assert _maps(result) == [[("Jordan", FN, "Casey"), ("Jordan", "country", "Casey")]]
    if pipeline:
        _met(result)


def test_spelling_variants_no_longer_split() -> None:
    """The variant-split case: a value and its upper-case spelling are one slot, so the later spelling takes the
    shared substitute, recased, even when another value of the Record was answered the same (two values may share a substitute in a Record)."""
    frame = _frame(("Jordan met Taylor. JORDAN left.", [("Jordan", FN), ("Taylor", FN), ("JORDAN", FN)]))
    result, model = _run(frame, {"Jordan": "Casey", "JORDAN": "Riley", "Taylor": "Casey"})
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Casey met Casey. CASEY left."]
    assert [line["value"] for line in model.lines[0]] == ["Jordan", "Taylor"]
    assert result.dataframe[COL_PLACEHOLDER_IN_TEXT].tolist() == [False]
    _met(result)


def test_a_value_only_inside_a_covered_span_leaves_the_map() -> None:
    """``May`` occurs only inside the longer ``May Day``, which ``replace`` applies; it is neither requested nor in
    the map."""
    frame = _frame(("May Day parade", [("May Day", "event"), ("May", "date", 0)]))
    result, model = _run(frame, {"May Day": "Harvest Fair", "May": "June"})
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Harvest Fair parade"]
    assert [line["value"] for line in model.lines[0]] == ["May Day"]
    assert _maps(result) == [[("May Day", "event", "Harvest Fair")]]
    _met(result)


def test_a_refused_answer_gets_one_placeholder_with_the_first_label() -> None:
    """An answer equal to a value of its Record is refused; its slot gets one placeholder, labelled by the slot's first
    mention, for every mention; the row is flagged and still met."""
    frame = _frame(("Jordan visited Amman; Jordan stayed.", [("Jordan", "country"), ("Amman", "city"), ("Jordan", FN)]))
    result, _ = _run(frame, {"Jordan": "Amman", "Amman": "Paris"})
    token = "[SUBSTITUTE_COUNTRY_1]"
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [f"{token} visited Paris; {token} stayed."]
    assert _maps(result) == [[("Jordan", "country", token), ("Amman", "city", "Paris"), ("Jordan", FN, token)]]
    assert result.dataframe[COL_PLACEHOLDER_IN_TEXT].tolist() == [True]
    assert result.placeholder_counts == {"protected": 1}
    assert [(o.qualification, o.reasons) for o in result.outcomes or ()] == [("met", ())]


def test_the_fold_stage_is_recorded_for_record_mode() -> None:
    """Record mode records the stage the pair fold recorded, with its fields, so measurement readers are unchanged."""
    frame = _frame(("Jordan visited Amman.", [("Jordan", "country"), ("Amman", "city")]))
    collector = MeasurementCollector()
    with measurement_session(collector):
        _run(frame, {"Jordan": "Amman", "Amman": "Paris"})
    folds = [r for r in collector.records if r.get("stage") == "LlmReplaceWorkflow.fold"]
    fields = ("consistency", "entry_count", "records_with_placeholder", "fallback_counts")
    assert [tuple(r[f] for f in fields) for r in folds] == [("record", 2, 1, {"country": {"placeholder_protected": 1}})]


def test_record_share_rule_reaches_the_route(monkeypatch: pytest.MonkeyPatch) -> None:
    """With ``RECORD_VALUES_MAY_SHARE`` off, the later of two values answered alike gets a placeholder, not an
    Unresolved mention, and the row is flagged; on (the default), both keep the answer."""
    frame = _frame(("Jordan met Taylor.", [("Jordan", FN), ("Taylor", FN)]))
    names = {"Jordan": "Casey", "Taylor": "Casey"}
    shared, _ = _run(frame, names)
    assert shared.dataframe[COL_REPLACED_TEXT].tolist() == ["Casey met Casey."]
    monkeypatch.setattr(occurrence_plan, "RECORD_VALUES_MAY_SHARE", False)
    distinct, _ = _run(frame, names)
    assert distinct.dataframe[COL_REPLACED_TEXT].tolist() == ["Casey met [SUBSTITUTE_FIRST_NAME_1]."]
    assert distinct.dataframe[COL_PLACEHOLDER_IN_TEXT].tolist() == [True]
    assert distinct.placeholder_counts == {"taken": 1}
    assert [o.qualification for o in distinct.outcomes or ()] == ["met"]


def test_session_consistency_requests_one_slot_for_both_labels() -> None:
    frame = _frame(("Jordan flew to Jordan.", [("Jordan", FN), ("Jordan", "country")]))
    result, model = _run(
        frame, {"Jordan": "Casey", ("Jordan", "country"): "Peru"}, method=Substitute(consistency="session")
    )
    assert model.lines == [[{"id": "c1", "value": "Jordan", "labels_str": "first_name, country"}]]
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Casey flew to Casey."]


# ---------------------------------------------------------------------------
# The sibling verifier, on forged map-step outputs
# ---------------------------------------------------------------------------


def _verified(uses: dict[str, Any], text: str, replacement_map: dict | None = None, skipped: int = 0) -> Assessment:
    scope = GraphScope()
    source = "Jordan met Amman."
    datum = scope.datum(source)
    mentions = (Mention(datum, Span(0, 6), FN, "Jordan"), Mention(datum, Span(11, 16), "city", "Amman"))
    projection = {
        "replacements": [
            {"original": source[u["start"] : u["end"]], "label": u["label"], "synthetic": u["value"]}
            for u in uses["uses"]
        ]
    }
    return _verify_slot_uses(
        text,
        source,
        mentions,
        projection if replacement_map is None else replacement_map,
        uses,
        {"skipped_span_count": skipped},
        cast(Assessor, lambda satisfied, reason: Assessment(satisfied, reason=reason)),
    )


def _payload(jordan: tuple[str, str], amman: tuple[str, str] = ("Paris", "proposal")) -> dict[str, Any]:
    return {
        "uses": [
            {"start": 0, "end": 6, "label": FN, "slot": "jordan", "value": jordan[0], "basis": jordan[1]},
            {"start": 11, "end": 16, "label": "city", "slot": "amman", "value": amman[0], "basis": amman[1]},
        ],
        "answers": [
            {"id": "c1", "slot": "jordan", "shown": "Jordan", "answer": "Casey"},
            {"id": "c2", "slot": "amman", "shown": "Amman", "answer": "Paris"},
        ],
    }


def _reason(assessment: Assessment) -> tuple[bool | None, str]:
    return assessment.satisfied, assessment.reason


@pytest.mark.parametrize(
    ("payload", "text", "expected"),
    [
        (_payload(("Casey", "proposal")), "Casey met Paris.", (True, "")),
        (_payload(("Riley", "proposal")), "Riley met Paris.", (False, "answer_mismatch")),
        (
            _payload(("[SUBSTITUTE_FIRST_NAME_1]", "placeholder")),
            "[SUBSTITUTE_FIRST_NAME_1] met Paris.",
            (False, "placeholder_unwarranted"),
        ),
        (_payload(("Casey", "held")), "Casey met Paris.", (False, "unpatched_mention")),
        (_payload(("Casey", "proposal")), "Casey met Lyon.", (False, "reconstruction_mismatch")),
        (_payload(("Paris", "proposal")), "Paris met Paris.", (False, "answer_mismatch")),
    ],
    ids=["honest", "other-answer", "unwarranted-placeholder", "foreign-basis", "edited-text", "shared-wrongly"],
)
def test_slot_verifier_findings(payload: dict[str, Any], text: str, expected: tuple[bool, str]) -> None:
    assert _reason(_verified(payload, text)) == expected


def test_slot_verifier_placeholder_label_and_projection() -> None:
    """A warranted placeholder must carry the slot's first label, and the map must be the uses' projection."""
    payload = _payload(("Casey", "proposal"))
    payload["answers"][0]["answer"] = "Amman"  # the answer is a value of the Record, so a placeholder is warranted
    ok = _payload(("[SUBSTITUTE_FIRST_NAME_1]", "placeholder"))
    ok["answers"] = payload["answers"]
    assert _reason(_verified(ok, "[SUBSTITUTE_FIRST_NAME_1] met Paris.")) == (True, "")
    wrong = _payload(("[SUBSTITUTE_CITY_1]", "placeholder"))
    wrong["answers"] = payload["answers"]
    assert _reason(_verified(wrong, "[SUBSTITUTE_CITY_1] met Paris.")) == (False, "placeholder_label")
    longer = _payload(("[SUBSTITUTE_FIRST_NAME_EXTRA_1]", "placeholder"))  # a token for a longer label
    longer["answers"] = payload["answers"]
    assert _reason(_verified(longer, "[SUBSTITUTE_FIRST_NAME_EXTRA_1] met Paris.")) == (False, "placeholder_label")
    forged_map = {"replacements": [{"original": "Jordan", "label": FN, "synthetic": "Casey"}]}
    assert _reason(_verified(_payload(("Casey", "proposal")), "Casey met Paris.", forged_map)) == (
        False,
        "projection_mismatch",
    )
    assert _reason(_verified(_payload(("Casey", "proposal")), "Casey met Paris.", skipped=1)) == (
        False,
        "reconstruction_mismatch",
    )


def test_replacement_placeholder_reads_across_a_values_labels() -> None:
    """A value detected under two labels has one placeholder, named for its first label; every entry of the value
    reads it as a placeholder, case variants included, while a token for a label the value was not detected under
    does not."""
    from anonymizer.interface.results import _DisplayMixin

    class Result(_DisplayMixin):
        pass

    result = Result()
    result.trace_dataframe = pd.DataFrame(
        {
            COL_REPLACEMENT_MAP: [
                {
                    "replacements": [
                        {"original": "Jordan", "label": "country", "synthetic": "[SUBSTITUTE_COUNTRY_1]"},
                        {"original": "JORDAN", "label": FN, "synthetic": "[SUBSTITUTE_COUNTRY_1]"},
                        {"original": "Amman", "label": FN, "synthetic": "[SUBSTITUTE_COUNTRY_2]"},
                    ]
                }
            ]
        }
    )
    assert [r.placeholder for r in result.replacement_map(0)] == [True, True, False]


def test_two_refused_values_get_numbered_placeholders() -> None:
    """Each refused slot gets its own placeholder, numbered per label within the Record and never equal to a value or
    another use of the Record (here Cy's answer takes the first number)."""
    frame = _frame(("Ann met Bea and Cy.", [("Ann", FN), ("Bea", FN), ("Cy", FN)]))
    result, _ = _run(frame, {"Ann": "Bea", "Bea": "Ann", "Cy": "[SUBSTITUTE_FIRST_NAME_1]"})
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [
        "[SUBSTITUTE_FIRST_NAME_2] met [SUBSTITUTE_FIRST_NAME_3] and [SUBSTITUTE_FIRST_NAME_1]."
    ]
    assert result.placeholder_counts == {"protected": 2}


def test_a_mention_left_without_a_use_is_counted_skipped_and_fails_the_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """A forged map step that leaves a mention without a use: ``replace`` counts it skipped under its label, and the
    verifier fails the row with ``unpatched_mention``."""
    planned = route._record_outputs

    def dropping(mentions: Any, *args: Any) -> Any:
        out = planned(mentions, *args)
        assert isinstance(out, dict)
        out["uses"]["uses"] = [u for u in out["uses"]["uses"] if u["label"] != "city"]
        return out

    monkeypatch.setattr(route, "_record_outputs", dropping)
    frame = _frame(("Jordan visited Amman.", [("Jordan", FN), ("Amman", "city")]))
    result, _ = _run(frame, {"Jordan": "Casey", "Amman": "Paris"})
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Casey visited Amman."]
    assert result.dataframe[COL_REPLACEMENT_APPLICATION].tolist() == [
        {
            "targeted_span_count": 2,
            "applied_span_count": 1,
            "skipped_span_count": 1,
            "skipped_span_label_counts": '{"city": 1}',
        }
    ]
    assert result.outcomes is not None
    (outcome,) = result.outcomes
    assert outcome.qualification == "not_met"
    assert [(r.check, r.cause) for r in outcome.reasons] == [("replacements_applied", "unpatched_mention")]


def _met(result: ReplacementResult) -> None:
    """Every row released and met: ``check``, ``check_answers`` and ``_verify_slot_uses`` pass the route's own
    output."""
    assert result.failed_records == []
    assert [(o.qualification, o.reasons) for o in result.outcomes or ()] == [("met", ())] * len(result.dataframe)


def test_dotless_i_collision_gives_the_whole_slot_one_placeholder() -> None:
    """Both spellings collide with irmak. The placeholder uses the first label and keeps its casing."""
    frame = _frame(("kim met irmak. KIM left.", [("kim", FN), ("irmak", FN), ("KIM", "last_name")]))
    result, model = _run(frame, {"kim": "ırmak", "irmak": "Deniz"})
    token = "[SUBSTITUTE_FIRST_NAME_1]"
    assert [line["labels_str"] for line in model.lines[0]] == ["first_name, last_name", FN]
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [f"{token} met Deniz. {token} left."]
    assert result.dataframe[COL_PLACEHOLDER_IN_TEXT].tolist() == [True]
    _met(result)


def test_a_call_identifier_held_by_one_spelling_only_is_refused_and_verified() -> None:
    """``Kırk Smith`` (dotless i) holds no call identifier as answered for ``kim``, but recased for ``KIM`` it is
    ``KIRK SMITH``, which holds the other Record's ``Kirk Smith``. The slot gets a placeholder, and the identifiers the
    map step records for the verifier come from every rendered form, so the Record is met."""
    frame = _frame(("kim met KIM.", [("kim", FN), ("KIM", FN)]), ("Kirk Smith left.", [("Kirk Smith", FN)]))
    result, _ = _run(frame, {"kim": "Kırk Smith", "Kirk Smith": "Lee"})
    token = "[SUBSTITUTE_FIRST_NAME_1]"
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [f"{token} met {token}.", "Lee left."]
    _met(result)


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("consistency", ["record", "session"])
def test_a_copy_cannot_reintroduce_protected_text(pipeline: bool, consistency: Literal["record", "session"]) -> None:
    """The upper-case rendering occurs outside a detected span. Keep the safe answer, even at an earlier copy."""
    frame = _frame(("DANA met Dana. IŞIK left.", [("DANA", FN), ("Dana", FN)]))
    frame[COL_FINAL_ENTITIES].iloc[0]["entities"][0]["source"] = "repeat"
    result, model = _run(frame, {"Dana": "Işık"}, pipeline=pipeline, method=Substitute(consistency=consistency))
    assert model.calls == 1
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Işık met Işık. IŞIK left."]
    assert result.failed_records == []
    if pipeline:
        _met(result)


def test_placeholders_are_numbered_per_label_and_minted_clear_of_uses() -> None:
    """Two refused first names and a refused city (both its spellings): first names count 1, 2 and the city counts on
    its own; the city's first number is a use of the Record (Cy's answer), so it takes the next."""
    frame = _frame(
        (
            "Ann met Bea and Cy in Paris; PARIS is far.",
            [("Ann", FN), ("Bea", FN), ("Cy", FN), ("Paris", "city"), ("PARIS", "city")],
        )
    )
    result, _ = _run(frame, {"Ann": "Bea", "Bea": "Ann", "Cy": "[SUBSTITUTE_CITY_1]", "Paris": "ann"})
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [
        "[SUBSTITUTE_FIRST_NAME_1] met [SUBSTITUTE_FIRST_NAME_2] and [SUBSTITUTE_CITY_1] in [SUBSTITUTE_CITY_2]; "
        "[SUBSTITUTE_CITY_2] is far."
    ]
    assert result.placeholder_counts == {"protected": 3}
    _met(result)


@pytest.mark.parametrize("share", [True, False], ids=["sharing-on", "sharing-off"])
def test_a_distinct_substitute_refusal_of_one_spelling_under_the_record_share_rule(
    share: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both forms of the answer for jo now share the key for Lee's answer. The sharing rule still applies."""
    monkeypatch.setattr(occurrence_plan, "RECORD_VALUES_MAY_SHARE", share)
    frame = _frame(("Lee met jo. JO left.", [("Lee", FN), ("jo", FN), ("JO", FN)]))
    result, _ = _run(frame, {"Lee": "Irmak", "jo": "ırmak"})
    token = "[SUBSTITUTE_FIRST_NAME_1]"
    expected = "Irmak met ırmak. IRMAK left." if share else f"Irmak met {token}. {token} left."
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [expected]
    assert result.placeholder_counts == ({} if share else {"taken": 1})
    _met(result)


def test_the_shared_id_stubs_fail_loudly_without_a_request() -> None:
    """``by_id`` and ``wire_answers`` read the request from its structure; when they cannot find it they raise
    instead of falling back to a pair-shaped answer the response schema would reject."""
    from tests.engine.slot_answers import by_id, wire_answers

    with pytest.raises(AssertionError, match="neither"):
        by_id(pd.DataFrame({COL_REPLACEMENT_MAP: [{"replacements": []}]}))
    with pytest.raises(AssertionError, match="no id line"):
        by_id(pd.DataFrame({COL_REPLACEMENT_MAP: [{"replacements": []}], COL_SLOTS_FOR_REPLACE: [[]]}))
    pair = pd.DataFrame({COL_REPLACEMENT_MAP: [{"replacements": []}], COL_ENTITIES_FOR_REPLACE: [[]]})
    assert by_id(pair) is pair
    slot_schema = '<response_schema>{"$defs": {"SlotReplacement": {"properties": {"id": {}}}}}</response_schema>'
    with pytest.raises(AssertionError, match="no id line"):
        wire_answers(slot_schema, str)
    assert (
        wire_answers('<response_schema>{"$defs": {"E": {"properties": {"original": {}}}}}</response_schema>', str)
        is None
    )


def test_the_holder_of_a_refused_substitute_repeats_after_the_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sharing off, Cy and Ann are answered alike. Ann's use is refused because Cy took the substitute, and Cy repeats
    after that refusal: the refused use takes nothing, so Cy's second mention keeps the substitute, Ann gets the
    placeholder, and the verifiers accept the route's output."""
    monkeypatch.setattr(occurrence_plan, "RECORD_VALUES_MAY_SHARE", False)
    frame = _frame(("Cy met Ann. Cy left.", [("Cy", FN), ("Ann", FN), ("Cy", FN)]))
    result, _ = _run(frame, {"Cy": "Bo", "Ann": "Bo"})
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Bo met [SUBSTITUTE_FIRST_NAME_1]. Bo left."]
    assert result.placeholder_counts == {"taken": 1}
    _met(result)


def test_a_mention_without_a_slot_fails_its_target_instead_of_asserting() -> None:
    """The map step binds every mention unbound, so the route cannot give ``_record_outputs`` a mention without a
    slot; called with one (an unresolved binding) it returns the error that fails the target, as for a mention left
    without a use, rather than raising ``AssertionError``."""
    from collections import Counter

    from anonymizer.engine.errors import AnonymizerWorkflowError
    from anonymizer.engine.replace.occurrence_plan import Binding, ProposalRequest

    scope = GraphScope()
    datum = scope.datum("Cy left.")
    cy = Mention(datum, Span(0, 2), FN, "Cy")
    unresolved_binding = {cy: Binding("unresolved", reason="straddles_declaration")}
    from anonymizer.engine.value_matching import FoldedValues

    out = route._record_outputs(
        (cy,), unresolved_binding, {}, {}, (ProposalRequest("0", 0, datum, {}), {}), Counter(), FoldedValues(()), ()
    )
    assert isinstance(out, AnonymizerWorkflowError)


def test_a_duplicate_that_survives_the_retry_takes_its_first_answer() -> None:
    """The model answers Jordan's id twice, differently, on both attempts: the record is kept with the first answer
    in response order, and the route's verifiers accept it."""

    class Twice(_Model):
        """Answers each request's first id a second time, differently, on every call."""

        def run_workflow(self, frame: pd.DataFrame, *, columns: list[Any], **kwargs: Any) -> WorkflowRunResult:
            out = super().run_workflow(frame, columns=columns, **kwargs).dataframe
            cells = [
                {"replacements": [*c["replacements"], {"id": c["replacements"][0]["id"], "synthetic": "Riley"}]}
                for c in out[COL_REPLACEMENT_MAP]
            ]
            out = out.assign(**{COL_REPLACEMENT_MAP: pd.Series(cells, index=out.index, dtype=object)})
            return WorkflowRunResult(dataframe=out, failed_records=[])

    model = Twice({"Jordan": "Casey", "Paris": "Lyon"})
    runner = ReplacementWorkflow(llm_workflow=LlmReplaceWorkflow(adapter=cast(NddAdapter, model)))
    frame = _frame(("Jordan flew to Paris.", [("Jordan", FN), ("Paris", "city")]))
    detected = DetectionFrame(frame, [], (0,))
    result = runner.run_with_detection(
        frame,
        detect=lambda _: detected,
        replace_method=Substitute(),
        model_configs=CONFIGS,
        selected_models=load_default_model_selection().replace,
    )
    assert model.calls == 2  # the duplicate went to the retry first
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Casey flew to Lyon."]
    _met(result)


def test_a_records_outputs_name_only_the_call_identifiers_its_answers_spell() -> None:
    """``uses["identifiers"]`` carries the call identifiers some answer of the Record holds, for the verifier's
    re-check of the call-identifier rule, and no other Record's identifier."""
    from collections import Counter

    from anonymizer.engine.replace.occurrence_plan import ProposalRequest, bind, slot_of
    from anonymizer.engine.value_matching import FoldedValues

    scope = GraphScope()
    datum = scope.datum("Cy left.")
    cy = Mention(datum, Span(0, 2), FN, "Cy")
    bindings = bind((cy,), (), "record")
    slot = slot_of(cy, bindings[cy])
    assert slot is not None
    request = ProposalRequest("0", 0, datum, {"c1": (slot, (cy,), "Cy")})
    ids = FoldedValues(["Erin Quill", "carol@example.com"])
    out = route._record_outputs(
        (cy,), bindings, {}, {cy: "foreign_identifier"}, (request, {"c1": "Erin Quill"}), Counter(), ids, ()
    )
    assert isinstance(out, dict)
    assert "case_copies" not in out["uses"]
    assert out["uses"]["identifiers"] == ["Erin Quill"]
    assert out["uses"]["uses"][0]["basis"] == "placeholder"


# ---------------------------------------------------------------- values listed by value only

LISTED_TEXT = "May Day with June; may come."
LISTED_MARKS: tuple[Mark, ...] = (("May Day", "event", 0), ("May", FN, 0), ("June", FN))


def _listed_names(answer: str) -> dict[str, str]:
    return {"May Day": "Harvest Fest", "June": answer, "May": "Spring", "may": "Spring"}


@pytest.mark.parametrize("consistency", ["record", "session"])
def test_a_value_listed_only_by_value_is_an_original_of_its_record(consistency: Literal["record", "session"]) -> None:
    """``May`` is detected but collapsed into ``May Day``, so it has no mention of its own; it is still a value of the
    Record (``_requested_values``, the pair fold's originals), so June's answer ``May`` is refused in both modes."""
    frame = _frame((LISTED_TEXT, LISTED_MARKS))
    result, _ = _run(frame, _listed_names("May"), method=Substitute(consistency=consistency))
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Harvest Fest with [SUBSTITUTE_FIRST_NAME_1]; may come."]
    _met(result)


@pytest.mark.parametrize("consistency", ["record", "session"])
@pytest.mark.parametrize("answer", ["MAY", "Máy"], ids=["case", "accent"])
def test_a_listed_value_is_matched_under_the_pair_folds_fold(
    consistency: Literal["record", "session"], answer: str
) -> None:
    """The listed values are refused under the Session fold (``graph_core.session.normalize``), the one the pair fold
    uses: case folds, so ``MAY`` is refused. Accents do not fold there, but ``Máy`` is refused by the text rule: the
    Record holds "may" undetected, and the text rule folds accents (``FOLDED``). Both modes agree."""
    frame = _frame((LISTED_TEXT, LISTED_MARKS))
    result, _ = _run(frame, _listed_names(answer), method=Substitute(consistency=consistency))
    kept = "[SUBSTITUTE_FIRST_NAME_1]"
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [f"Harvest Fest with {kept}; may come."]
    _met(result)


def test_a_collapsed_unlisted_placeholder_shaped_value_matches_the_pair_fold() -> None:
    """A value spelled like a placeholder (``[SUBSTITUTE_FIRST_NAME_1]``) collapsed into an event span and occurring
    nowhere else is not listed (the by-value view holds ``June`` and the event span only). Record and session modes
    still give the same text, placeholder number included, and the same outcome. The collapsed span is a detector claim
    (``COL_DETECTED_CLAIMS``), so it is one of the call's identifiers: June's placeholder spells it, and both modes
    fail ``replacements_applied`` with ``identifier_in_output`` rather than release it."""
    text = "[SUBSTITUTE_FIRST_NAME_1] Day with June."
    marks: tuple[Mark, ...] = (
        ("[SUBSTITUTE_FIRST_NAME_1] Day", "event", 0),
        ("[SUBSTITUTE_FIRST_NAME_1]", FN, 0),
        ("June", FN),
    )
    names = {"[SUBSTITUTE_FIRST_NAME_1] Day": "Harvest Fest", "June": "[SUBSTITUTE_FIRST_NAME_1] Day"}
    names["[SUBSTITUTE_FIRST_NAME_1]"] = "Zed"
    texts, outcomes = [], []
    for consistency in ("record", "session"):
        result, _ = _run(_frame((text, marks)), names, method=Substitute(consistency=consistency))
        texts.append(result.dataframe[COL_REPLACED_TEXT].tolist())
        outcomes.append([(o.qualification, [r.cause for r in o.reasons]) for o in result.outcomes or ()])
    assert texts[0] == texts[1]
    assert outcomes[0] == outcomes[1] == [("not_met", ["identifier_in_output"])]


@pytest.mark.parametrize("pipeline", [True, False])
def test_a_record_without_a_by_value_column_gets_the_view_from_its_entities(pipeline: bool) -> None:
    """Record mode does not fail open without ``COL_ENTITIES_BY_VALUE``: the detection frame rebuilds the by-value
    view from ``COL_FINAL_ENTITIES`` before the map step, and without that rebuild (``pipeline=False``) the map step
    derives the same view itself, so the listed-only ``May`` is still refused either way."""
    frame = _frame((LISTED_TEXT, LISTED_MARKS)).drop(columns=[COL_ENTITIES_BY_VALUE])
    result, _ = _run(frame, _listed_names("May"), pipeline=pipeline)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Harvest Fest with [SUBSTITUTE_FIRST_NAME_1]; may come."]
    if pipeline:
        _met(result)
    else:  # the runner without the detect step reports no outcomes; it still fails nothing
        assert result.failed_records == []


def test_a_value_both_mentioned_and_listed_is_refused_once() -> None:
    """``Ann`` is a mention and a listed value: Bo's answer ``Ann`` is refused once, and placeholders still number 1, 2
    per label as without the listing."""
    frame = _frame(("Ann met Bo and Cy.", [("Ann", FN), ("Bo", FN), ("Cy", FN)]))
    result, _ = _run(frame, {"Ann": "Dee", "Bo": "Ann", "Cy": "Bo"})
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [
        "Dee met [SUBSTITUTE_FIRST_NAME_1] and [SUBSTITUTE_FIRST_NAME_2]."
    ]
    assert result.placeholder_counts == {"protected": 2}
    _met(result)


def test_the_payload_holds_the_answers_spelling_not_the_inventorys() -> None:
    """The answer differs from the call identifier in case and an accent, and from the listed value in case: the
    payload records the answer's own spelling for both rules, and the verifier's fold still matches it."""
    from collections import Counter

    from anonymizer.engine.replace.occurrence_plan import ProposalRequest, bind, slot_of
    from anonymizer.engine.value_matching import FoldedValues

    scope = GraphScope()
    datum = scope.datum("Cy and Di left.")
    cy, di = Mention(datum, Span(0, 2), FN, "Cy"), Mention(datum, Span(7, 9), FN, "Di")
    bindings = bind((cy, di), (), "record")
    s_cy, s_di = slot_of(cy, bindings[cy]), slot_of(di, bindings[di])
    assert s_cy is not None and s_di is not None
    request = ProposalRequest("0", 0, datum, {"c1": (s_cy, (cy,), "Cy"), "c2": (s_di, (di,), "Di")})
    answers = {"c1": "met ÉRIN quill", "c2": "MAY"}
    unresolved = {cy: "foreign_identifier", di: "original_value"}
    out = route._record_outputs(
        (cy, di), bindings, {}, unresolved, (request, answers), Counter(), FoldedValues(["Erin Quill"]), ["May"]
    )
    assert isinstance(out, dict)
    assert out["uses"]["identifiers"] == ["ÉRIN quill"]
    assert out["uses"]["listed"] == ["MAY"]
    assert "Erin Quill" not in str(out) and "'May'" not in str(out)


class _BoundModel:
    """Reply in reverse order. An alias belongs only to its request and attempt."""

    def __init__(self, scripts: dict[tuple[str, int], list[dict[str, str]]]) -> None:
        self.scripts = scripts
        self.asked: list[tuple[str, int, list[str]]] = []

    def run_workflow(self, frame: pd.DataFrame, **_: Any) -> WorkflowRunResult:
        out = frame.copy().reset_index(drop=True)
        cells = []
        for _index, row in out.iterrows():
            key = (str(row[RECORD_ID_COLUMN]), int(row[COL_SLOT_REQUEST_ATTEMPT]))
            self.asked.append((*key, [line["id"] for line in row[COL_SLOTS_FOR_REPLACE]]))
            cells.append({"replacements": self.scripts[key][::-1]})
        out[COL_REPLACEMENT_MAP] = pd.Series(cells, dtype=object)
        return WorkflowRunResult(dataframe=out.iloc[::-1].reset_index(drop=True), failed_records=[])

    def runner(self) -> ReplacementWorkflow:
        return ReplacementWorkflow(llm_workflow=LlmReplaceWorkflow(adapter=cast(NddAdapter, self)))


def _bound_run(
    frame: pd.DataFrame, graph: ProtectionGraph, model: _BoundModel, session: Session | None = None
) -> ReplacementResult:
    order = tuple(reversed(range(len(frame))))
    return model.runner().run_with_detection(
        frame[[RECORD_ID_COLUMN, COL_TEXT]],
        detect=lambda _: DetectionFrame(frame.iloc[list(order)], [], order),
        replace_method=Substitute(),
        model_configs=CONFIGS,
        selected_models=load_default_model_selection().replace,
        binding_graph=graph,
        session=session,
    )


def _answers(*values: str) -> list[dict[str, str]]:
    return [{"id": f"c{i}", "synthetic": v} for i, v in enumerate(values, 1)]


def test_facade_binds_two_homonyms_before_grouping_and_verifies_each_answer() -> None:
    from anonymizer import Anonymizer, AnonymizerConfig, TextRecord, TextRecordsInput
    from anonymizer.engine.io.reader import read_input
    from tests.detector_results import as_detector_result

    name = "Alice Chen"
    text = f"{name} met {name}"
    scope = GraphScope()
    target = scope.datum(text)
    graph = ProtectionGraph(
        scope,
        (target,),
        identities=(
            Identity(target, Span(0, 10), SubjectKey("first")),
            Identity(target, Span(15, 25), SubjectKey("second")),
        ),
    )
    detected = _frame((text, [(name, "full_name"), (name, "full_name")]))

    class Detector:
        def run(self, dataframe: pd.DataFrame, **_: Any) -> Any:
            return as_detector_result(dataframe, detected)

    data = TextRecordsInput(records=[TextRecord(id="r0", text=text)])
    model = _BoundModel({("r0", 0): _answers("Maya Lee", "Nora Gray")})
    sdk = Anonymizer(detection_workflow=Detector(), replace_runner=model.runner())
    result = sdk._run_internal(
        config=AnonymizerConfig(replace=Substitute()),
        data=data,
        resolved=read_input(data),
        preview_num_records=None,
        binding_graph=graph,
    )
    assert model.asked == [("r0", 0, ["c1", "c2"])]
    assert result.outcome(0).protected
    assert result.dataframe.text_replaced.tolist() == ["Maya Lee met Nora Gray"]
    assert [pair.synthetic for pair in result.replacement_map(0)] == ["Maya Lee", "Nora Gray"]


@pytest.mark.parametrize("group", [False, True])
def test_record_membership_survives_reversed_detection_and_replies(group: bool) -> None:
    frame = _frame(("Alice", [("Alice", FN)]), ("ALICE", [("ALICE", FN)]))
    scope = GraphScope()
    targets = tuple(scope.datum(t) for t in frame[COL_TEXT])
    graph = ProtectionGraph(scope, targets, records=(scope.record(targets[::-1]),) if group else ())
    model = _BoundModel({("r0", 0): _answers("Maya"), ("r1", 0): _answers("NORA")})
    result = _bound_run(frame, graph, model)
    _met(result)
    assert [r for r, _, _ in model.asked] == (["r0"] if group else ["r0", "r1"])
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Maya", "MAYA" if group else "NORA"]


@pytest.mark.parametrize(
    "redraw,expected",
    [
        ("Nora", ["Nora", "Nora likes Maya"]),
        ("Maya", ["Maya", "[SUBSTITUTE_FIRST_NAME_1] likes Maya"]),
    ],
)
def test_only_the_winner_is_redrawn_for_a_sibling_refusal(redraw: str, expected: list[str]) -> None:
    frame = _frame(("Alice", [("Alice", FN)]), ("Alice likes Maya", [("Alice", FN)]))
    scope = GraphScope()
    targets = tuple(scope.datum(t) for t in frame[COL_TEXT])
    graph = ProtectionGraph(
        scope, targets, identities=tuple(Identity(t, Span(0, 5), SubjectKey("same")) for t in targets)
    )
    model = _BoundModel({("r0", 0): _answers("Maya"), ("r1", 0): _answers("Dana"), ("r0", 2): _answers(redraw)})
    result = _bound_run(frame, graph, model)
    _met(result)
    assert model.asked == [("r0", 0, ["c1"]), ("r0", 2, ["c1"])]
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == expected


def test_a_distinct_subject_cannot_take_an_earlier_targets_answer() -> None:
    frame = _frame(("Alice", [("Alice", FN)]), ("Alice", [("Alice", FN)]))
    scope = GraphScope()
    targets = tuple(scope.datum(t) for t in frame[COL_TEXT])
    graph = ProtectionGraph(
        scope, targets, identities=tuple(Identity(t, Span(0, 5), SubjectKey(str(i))) for i, t in enumerate(targets))
    )
    model = _BoundModel({k: _answers("Maya") for k in [("r0", 0), ("r1", 0), ("r1", 2)]})
    result = _bound_run(frame, graph, model)
    _met(result)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Maya", "[SUBSTITUTE_FIRST_NAME_1]"]


def test_straddles_fail_before_dispatch_and_overlapping_subjects_are_rejected() -> None:
    from anonymizer.engine.graph_core.public_kernel import GraphRejection

    frame = _frame(("Alice Chen", [("Alice Chen", "full_name")]))
    scope = GraphScope()
    target = scope.datum("Alice Chen")
    left = Identity(target, Span(0, 6), SubjectKey("one"))
    graph = ProtectionGraph(scope, (target,), identities=(left, Identity(target, Span(5, 10), left.subject)))
    model = _BoundModel({})
    result = _bound_run(frame, graph, model)
    assert result.dataframe.empty and model.asked == []
    assert [f.reason for f in result.failed_records] == ["straddles_declaration"]
    with pytest.raises(GraphRejection) as exc:
        ProtectionGraph(scope, (target,), identities=(left, Identity(target, Span(5, 10), SubjectKey("two"))))
    assert exc.value.code == "identity_conflict"


def test_explicit_bindings_reject_a_different_input_before_effects() -> None:
    from anonymizer.engine.errors import InvalidInputError

    frame = _frame(("Alice", [("Alice", FN)]))
    scope = GraphScope()
    model = _BoundModel({})
    with pytest.raises(InvalidInputError):
        _bound_run(frame, ProtectionGraph(scope, (scope.datum("Other"),)), model)
    with pytest.raises(InvalidInputError):
        _bound_run(frame, ProtectionGraph(scope, (scope.datum("Other"),)), model, Session(stable_replacements=True))
    assert not model.asked


@pytest.mark.parametrize("masked", [0, 1])
def test_advisories_count_only_the_homonym_that_received_a_placeholder(masked: int) -> None:
    frame = _frame(("Court met Court", [("Court", "court_name"), ("Court", "court_name")]))
    scope = GraphScope()
    target = scope.datum("Court met Court")
    graph = ProtectionGraph(
        scope,
        (target,),
        identities=(Identity(target, Span(0, 5), SubjectKey("a")), Identity(target, Span(10, 15), SubjectKey("b"))),
    )
    proposals = ["Maya", "Nora"]
    proposals[masked] = "Court"
    model = _BoundModel({("r0", 0): _answers(*proposals), ("r0", 2): [_answers(*proposals)[masked]]})
    result = _bound_run(frame, graph, model)
    _met(result)
    assert result.outcomes
    advisories = {a.check: (a.status, a.cause) for a in result.outcomes[0].advisories}
    assert advisories["placeholder_in_text"] == ("failed", "placeholders:1")
    assert advisories["no_detected_value_added"] == ("passed", "")


@pytest.mark.parametrize("occurrences", [2, 3, 4])
def test_leftovers_skip_only_the_labels_of_the_placed_homonym_edits(occurrences: int) -> None:
    from anonymizer import Anonymizer, AnonymizerConfig, TextRecord, TextRecordsInput
    from anonymizer.engine.io.reader import read_input
    from tests.detector_results import as_detector_result

    text = " met ".join(["Court"] * occurrences)
    detected = _frame((text, [("Court", "court_name")] * occurrences))
    scope = GraphScope()
    target = scope.datum(text)
    identities = tuple(
        Identity(target, Span(i * 10, i * 10 + 5), SubjectKey(f"private-subject-{i % 2}")) for i in range(occurrences)
    )
    graph = ProtectionGraph(scope, (target,), identities=identities)

    class Detector:
        def run(self, dataframe: pd.DataFrame, **_: Any) -> Any:
            return as_detector_result(dataframe, detected)

    data = TextRecordsInput(records=[TextRecord(id="r0", text=text)])
    scripts = {("r0", 0): _answers("Maya", "Maya"), ("r0", 2): [{"id": "c2", "synthetic": "Maya"}]}
    model = _BoundModel(scripts)
    sdk = Anonymizer(detection_workflow=Detector(), replace_runner=model.runner())
    result = sdk._run_internal(
        config=AnonymizerConfig(replace=Substitute()),
        data=data,
        resolved=read_input(data),
        preview_num_records=None,
        binding_graph=graph,
    )
    assert result.outcome(0).protected
    assert result.dataframe.text_replaced.iloc[0].count("[SUBSTITUTE_COURT_NAME_1]") == occurrences // 2
    assert [(item.value, len(item.output_spans)) for item in result.leftovers(0)] == [("Court", 0)]
    assert "private-subject" not in repr(result._occurrence_edits)
    assert "private-subject" not in str(result.trace_dataframe.to_json())


@pytest.mark.parametrize("grouped", [True, False])
@pytest.mark.parametrize("redraw", [True, False])
def test_a_partial_owner_result_can_serve_an_independently_complete_sibling(redraw: bool, grouped: bool) -> None:
    frame = _frame(
        ("Alice met Bob", [("Alice", FN), ("Bob", FN)]),
        ("Alice likes Maya", [("Alice", FN)]),
        ("Carol", [("Carol", FN)]),
    )
    scope = GraphScope()
    targets = tuple(scope.datum(t) for t in frame[COL_TEXT])
    graph = ProtectionGraph(
        scope,
        targets,
        records=(scope.record(targets[:2]),) if grouped else (),
        identities=() if grouped else tuple(Identity(t, Span(0, 5), SubjectKey("same")) for t in targets[:2]),
    )
    model = _BoundModel(
        {
            ("r0", 0): _answers("Maya" if redraw else "Erin"),
            ("r2", 0): _answers("Dale"),
            ("r0", 1): [],
            ("r0", 2): _answers("Nora"),
        }
    )
    result = _bound_run(frame, graph, model)
    initial = [("r0", 0, ["c1", "c2"]), ("r2", 0, ["c1"]), ("r0", 1, ["c2"])]
    assert model.asked == initial + ([("r0", 2, ["c1"])] if redraw else [])
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Nora likes Maya" if redraw else "Erin likes Maya", "Dale"]
    assert [f.record_id for f in result.failed_records] == ["r0"]
    # An otherwise complete member remains available for diagnostics when
    # its Record is withheld. A separate Record sharing only identity releases.
    assert [(o.qualification, o.available, o.protected) for o in result.outcomes or ()] == [
        ("met", True, not grouped),
        ("met", True, True),
    ]


@pytest.mark.parametrize("dropped", [False, True])
def test_a_missing_shared_alias_fails_exactly_its_dependents(dropped: bool) -> None:
    frame = _frame(("Alice", [("Alice", FN)]), ("Alice", [("Alice", FN)]), ("Alice", [("Alice", FN)]))
    scope = GraphScope()
    targets = tuple(scope.datum(t) for t in frame[COL_TEXT])
    graph = ProtectionGraph(scope, targets, records=(scope.record(targets[:2]),))

    class Missing(_BoundModel):
        def run_workflow(self, frame: pd.DataFrame, **kwargs: Any) -> WorkflowRunResult:
            result = super().run_workflow(frame, **kwargs)
            if dropped:
                rows = result.dataframe
                return WorkflowRunResult(dataframe=rows[rows[RECORD_ID_COLUMN] != "r0"].copy(), failed_records=[])
            return result

    model = Missing({("r0", 0): [], ("r0", 1): [], ("r2", 0): _answers("Maya")})
    result = _bound_run(frame, graph, model)
    assert model.asked == [("r0", 0, ["c1"]), ("r2", 0, ["c1"])] + ([] if dropped else [("r0", 1, ["c1"])])
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Maya"]
    assert [failure.record_id for failure in result.failed_records] == ["r0", "r1"]


def test_an_owner_in_another_record_does_not_make_a_homonym_echo_unique() -> None:
    frame = _frame(("Alice", [("Alice", FN)]), ("Alice met Alice", [("Alice", FN), ("Alice", FN)]))
    scope = GraphScope()
    first, second = (scope.datum(t) for t in frame[COL_TEXT])
    same = SubjectKey("shared")
    graph = ProtectionGraph(
        scope,
        (first, second),
        identities=(
            Identity(first, Span(0, 5), same),
            Identity(second, Span(0, 5), same),
            Identity(second, Span(10, 15), SubjectKey("other")),
        ),
    )
    model = _BoundModel(
        {
            ("r0", 0): _answers("Maya"),
            ("r1", 0): [{"original": "Alice", "label": FN, "synthetic": "Wrong"}],
            ("r1", 1): [{"id": "c2", "synthetic": "Erin"}],
        }
    )
    result = _bound_run(frame, graph, model)
    assert model.asked == [("r0", 0, ["c1"]), ("r1", 0, ["c2"]), ("r1", 1, ["c2"])]
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Maya", "Maya met Erin"]
    _met(result)


@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize(
    "owner,later,expected",
    [
        ("ANDREW", ("Andrew", "ANDREW"), "McDonald McDonald"),
        ("Andrew", ("ANDREW", "Andrew"), "MCDONALD McDonald"),
    ],
)
def test_cross_target_verification_preserves_the_unrecased_winning_answer(
    stable: bool, copy: bool, owner: str, later: tuple[str, str], expected: str
) -> None:
    frame = _frame(
        (owner, [(owner, FN)]),
        (" ".join(later), [(name, FN) for name in later]),
        ("Carol", [("Carol", FN)]),
    )
    if copy:
        frame[COL_FINAL_ENTITIES].iloc[1]["entities"][later.index("ANDREW")]["source"] = "repeat"
    scope = GraphScope()
    targets = tuple(scope.datum(t) for t in frame[COL_TEXT])
    graph = ProtectionGraph(scope, targets, records=() if stable else (scope.record(targets[:2]),))
    model = _BoundModel({("r0", 0): _answers("McDonald"), ("r2", 0): _answers("Erin")})
    result = _bound_run(frame, graph, model, Session(stable_replacements=True) if stable else None)
    assert model.asked == [("r0", 0, ["c1"]), ("r2", 0, ["c1"])]
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["McDonald", expected, "Erin"]
    _met(result)


@pytest.mark.parametrize("stable", [False, True])
def test_verifier_rejects_a_forged_later_render_even_with_a_trusted_winner(
    stable: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _frame(("Andrew", [("Andrew", FN)]), ("ANDREW Andrew", [("ANDREW", FN), ("Andrew", FN)]))
    scope = GraphScope()
    targets = tuple(scope.datum(t) for t in frame[COL_TEXT])
    graph = ProtectionGraph(scope, targets, records=() if stable else (scope.record(targets),))
    model = _BoundModel({("r0", 0): _answers("McDonald")})
    real = route._use_output

    def forge(ordered: Sequence[Mention], record: Mapping[Mention, occurrence_plan.Use], *args: Any) -> dict[str, Any]:
        if len(ordered) == 2:
            m = ordered[-1]
            slot, _, basis = record[m]
            record = {**record, m: (slot, "Mcdonald", basis)}
        return real(ordered, record, *args)

    monkeypatch.setattr(route, "_use_output", forge)
    result = _bound_run(frame, graph, model, Session(stable_replacements=True) if stable else None)
    assert result.outcomes is not None
    assert "slot_split" in {r.cause for r in result.outcomes[1].reasons}


@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize("answer,shown", [("Dr Işık Yılmaz", "Dr Işık Yılmaz"), ("Dr Ayla Keskin", "DR AYLA KESKIN")])
def test_cross_target_copy_still_checks_a_partial_identifier_in_the_complete_call(
    stable: bool, answer: str, shown: str
) -> None:
    frame = _frame(
        ("Dana", [("Dana", FN)]),
        ("DANA met Dana", [("DANA", FN), ("Dana", FN)]),
        ("IŞIK YILMAZ", [("IŞIK YILMAZ", FN)]),
    )
    frame[COL_FINAL_ENTITIES].iloc[1]["entities"][0]["source"] = "repeat"
    scope = GraphScope()
    targets = tuple(scope.datum(t) for t in frame[COL_TEXT])
    graph = ProtectionGraph(scope, targets, records=() if stable else (scope.record(targets[:2]),))
    model = _BoundModel({("r0", 0): _answers(answer), ("r2", 0): _answers("Pavel Stoyan")})
    result = _bound_run(frame, graph, model, Session(stable_replacements=True) if stable else None)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [answer, f"{shown} met {answer}", "Pavel Stoyan"]
    _met(result)


def test_fallback_uses_the_winning_spelling_when_multiple_fields_refuse_a_held_value() -> None:
    session = Session(stable_replacements=True)
    scope = GraphScope()
    frame = _frame(("Andrew", [("Andrew", FN)]))
    graph = ProtectionGraph(scope, (scope.datum("Andrew"),))
    _met(_bound_run(frame, graph, _BoundModel({("r0", 0): _answers("Omar")}), session))
    frame = _frame(
        ("ANDREW near Omar", [("ANDREW", FN)]),
        ("Andrew ANDREW near Omar", [("Andrew", FN), ("ANDREW", FN)]),
    )
    scope = GraphScope()
    graph = ProtectionGraph(scope, tuple(scope.datum(t) for t in frame[COL_TEXT]))
    model = _BoundModel({("r0", 0): _answers("McDonald")})
    result = _bound_run(frame, graph, model, session)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["McDonald near Omar", "McDonald McDonald near Omar"]
    _met(result)
