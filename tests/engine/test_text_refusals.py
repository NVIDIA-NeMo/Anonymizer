# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Substitute refuses a substitute that its own Record's text already holds outside every detected span.

The rule is ``value_matching.occurs_outside``: the ``FOLDED`` whole-word rule the ``undetected_value_kept`` advisory
counts with, with no raw-substring fallback and no minimum length. Record mode refuses such a proposal in
``occurrence_plan`` (and ``check``/``check_answers`` re-check it, so ``verify-patches`` agrees); a stable Session's pair
fold refuses it as a shared substitute and as a fallback. A refused slot takes a placeholder and the Record is met.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, cast

import pandas as pd
import pytest

from anonymizer.config.replace_strategies import Substitute
from anonymizer.engine.constants import COL_REPLACED_TEXT, COL_REPLACEMENT_MAP
from anonymizer.engine.detection.result import DetectionFrame
from anonymizer.engine.graph_core.authoring import Assessment, Assessor, GraphScope, Mention
from anonymizer.engine.graph_core.session import Session
from anonymizer.engine.ndd.adapter import FailedRecord, NddAdapter
from anonymizer.engine.ndd.model_loader import load_default_model_selection
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow
from anonymizer.engine.replace.occurrence_plan import missing_texts
from anonymizer.engine.replace.replace_runner import ReplacementResult, ReplacementWorkflow
from anonymizer.engine.replace.route import _verify_slot_uses
from anonymizer.engine.spans import Span
from anonymizer.engine.value_matching import TextOccurrences, occurs_outside
from tests.engine.test_substitute_record_route import CONFIGS, FN, _frame, _maps, _Model, _run

# --- the shared rule --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("candidate", "text", "excluded", "expected"),
    [
        ("Carol", "Alice met Carol.", [], True),
        ("carol", "Alice met CAROL.", [], True),  # case folded
        ("Zoe", "Alice met Zoë.", [], True),  # accents folded
        ("Mary Ann", "Alice met Mary   Ann.", [], True),  # whitespace collapsed
        ("Ann", "Alice met Annabel.", [], False),  # whole words only, never a raw substring
        ("Li", "Li came.", [], True),  # no minimum length
        ("Carol", "Alice met Carol.", [Span(10, 15)], False),  # inside an excluded span
        ("Smith", "Bob Smith met Alice.", [Span(0, 9)], False),  # inside a longer excluded span
        ("Carol", "Carol met Carol.", [Span(0, 5)], True),  # one copy outside
        ("", "Alice met Carol.", [], False),  # a blank key occurs nowhere
    ],
)
def test_occurs_outside(candidate: str, text: str, excluded: list[Span], expected: bool) -> None:
    assert occurs_outside(candidate, [(text, excluded)]) is expected


def test_occurs_outside_reads_every_text_with_its_own_spans() -> None:
    texts = [("Carol met Alice.", [Span(0, 5)]), ("Nobody here.", [])]
    occurrences = TextOccurrences(texts)
    assert not occurrences.outside("Carol")
    assert TextOccurrences([*texts, ("Then Carol left.", [])]).outside("Carol")
    assert not TextOccurrences([])


# --- record mode ------------------------------------------------------------------------------------------------------


def test_record_mode_refuses_a_substitute_its_record_holds_outside_every_span() -> None:
    """Carol is in the Record but undetected; the model offers it for Alice. The slot takes a placeholder; Bob keeps
    his substitute and the Record is met."""
    frame = _frame(("Alice met Bob near Carol's house.", [("Alice", FN), ("Bob", FN)]))
    result, _ = _run(frame, {"Alice": "carol", "Bob": "Dan"})
    token = "[SUBSTITUTE_FIRST_NAME_1]"
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [f"{token} met Dan near Carol's house."]
    assert result.placeholder_counts == {"protected": 1}
    assert [(o.qualification, o.reasons) for o in result.outcomes or ()] == [("met", ())]


def test_record_mode_keeps_a_substitute_found_only_inside_a_detected_span() -> None:
    frame = _frame(("Bob Smith met Alice.", [("Bob Smith", "full_name"), ("Alice", FN)]))
    result, _ = _run(frame, {"Bob Smith": "Dan Reyes", "Alice": "Smith"})
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Dan Reyes met Smith."]
    assert result.placeholder_counts == {}


def test_record_mode_keeps_a_substitute_that_is_only_part_of_a_word_in_the_text() -> None:
    frame = _frame(("Alice met Annabel.", [("Alice", FN)]))
    result, _ = _run(frame, {"Alice": "Ann"})
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Ann met Annabel."]


def test_another_records_text_is_not_its_own_text() -> None:
    frame = _frame(("Alice met Bob.", [("Alice", FN), ("Bob", FN)]), ("Carol stayed home.", []))
    result, _ = _run(frame, {"Alice": "Carol", "Bob": "Dan"})
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Carol met Dan.", "Carol stayed home."]


# --- the slot verifier agrees -----------------------------------------------------------------------------------------


def _verified(alice: tuple[str, str]) -> tuple[bool | None, str]:
    source = "Alice met Carol."
    datum = GraphScope().datum(source)
    mentions = (Mention(datum, Span(0, 5), FN, "Alice"),)
    uses = {
        "uses": [{"start": 0, "end": 5, "label": FN, "slot": "alice", "value": alice[0], "basis": alice[1]}],
        "answers": [{"id": "c1", "slot": "alice", "shown": "Alice", "answer": "Carol"}],
    }
    rmap = {"replacements": [{"original": "Alice", "label": FN, "synthetic": alice[0]}]}
    text = alice[0] + source[5:]
    assessment = _verify_slot_uses(
        text,
        source,
        mentions,
        rmap,
        uses,
        {"skipped_span_count": 0},
        cast(Assessor, lambda satisfied, reason: Assessment(satisfied, reason=reason)),
    )
    return assessment.satisfied, assessment.reason


def test_the_slot_verifier_requires_the_own_text_placeholder() -> None:
    assert _verified(("[SUBSTITUTE_FIRST_NAME_1]", "placeholder")) == (True, "")
    assert _verified(("Carol", "proposal")) == (False, "own_text")


# --- stable Session: the pair fold ------------------------------------------------------------------------------------


def test_the_session_fold_refuses_a_substitute_its_record_holds_outside_every_span() -> None:
    frame = _frame(("Alice met Bob near Carol's house.", [("Alice", FN), ("Bob", FN)]))
    result, _ = _run(frame, {"Alice": "Carol", "Bob": "Dan"}, method=Substitute(consistency="session"))
    token = "[SUBSTITUTE_FIRST_NAME_1]"
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [f"{token} met Dan near Carol's house."]
    assert _maps(result) == [[("Alice", FN, token), ("Bob", FN, "Dan")]]
    assert result.placeholder_counts == {"protected": 1}


def test_the_session_fold_keeps_a_substitute_found_only_inside_a_detected_span() -> None:
    frame = _frame(("Bob Smith met Alice.", [("Bob Smith", "full_name"), ("Alice", FN)]))
    result, _ = _run(frame, {"Bob Smith": "Dan Reyes", "Alice": "Smith"}, method=Substitute(consistency="session"))
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Dan Reyes met Smith."]
    maps: Any = result.dataframe[COL_REPLACEMENT_MAP].tolist()
    assert all("SUBSTITUTE" not in e["synthetic"] for m in maps for e in m["replacements"])


# --- (b) a Record missing from detector output: its input text, nothing excluded, for every other Record --------------


def _run_missing(
    frame: pd.DataFrame,
    missing: Sequence[int],
    names: dict[str, str],
    method: Substitute | None = None,
    *,
    named: bool = True,
    preview_num_records: int | None = None,
) -> ReplacementResult:
    """Run the pipeline with the rows at ``missing`` absent from the detector's output; with ``named``, a detection
    failure names each of them."""
    model = _Model(names)
    runner = ReplacementWorkflow(llm_workflow=LlmReplaceWorkflow(adapter=cast(NddAdapter, model)))
    kept = [i for i in range(len(frame)) if i not in missing]
    failed = [FailedRecord(f"r{i}", "entity-detection", "other") for i in missing] if named else []
    detected = DetectionFrame(frame.iloc[kept].reset_index(drop=True), failed, tuple(kept))
    kwargs: dict[str, Any] = {
        "replace_method": method or Substitute(),
        "model_configs": CONFIGS,
        "selected_models": load_default_model_selection().replace,
    }
    if method is not None and method.consistency == "session":
        kwargs["session"] = Session(stable_replacements=True)
    if preview_num_records is not None:
        kwargs["preview_num_records"] = preview_num_records
    return runner.run_with_detection(frame, detect=lambda _: detected, **kwargs)


MISSING_TEXT = "Account ZQ48213 belongs to the tenant of the flat."


@pytest.mark.parametrize("consistency", ["record", "session"])
def test_a_substitute_held_by_a_missing_records_text_is_refused(consistency: Literal["record", "session"]) -> None:
    """r0 failed detection, so it restricts nothing through its claims; its input text still refuses ZQ48213 as r1's
    substitute, and r1 is released with a placeholder."""
    frame = _frame((MISSING_TEXT, []), ("Please file it under QR3344 today.", [("QR3344", "account_number")]))
    result = _run_missing(frame, [0], {"QR3344": "zq48213"}, Substitute(consistency=consistency))
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Please file it under [SUBSTITUTE_ACCOUNT_NUMBER_1] today."]
    assert result.placeholder_counts == {"protected": 1}
    assert [(o.qualification, o.reasons) for o in result.outcomes or ()] == [("met", ())]


@pytest.mark.parametrize("consistency", ["record", "session"])
def test_a_present_records_text_refuses_nothing_for_another_record(consistency: Literal["record", "session"]) -> None:
    """The same two Records with both detected: r0 is present, so its text adds no refusal for r1."""
    frame = _frame((MISSING_TEXT, []), ("Please file it under QR3344 today.", [("QR3344", "account_number")]))
    result = _run_missing(frame, [], {"QR3344": "ZQ48213"}, Substitute(consistency=consistency))
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == [MISSING_TEXT, "Please file it under ZQ48213 today."]
    assert result.placeholder_counts == {}


def test_a_missing_records_text_is_matched_whole_word_only() -> None:
    frame = _frame((MISSING_TEXT, []), ("Please file it under QR3344 today.", [("QR3344", "account_number")]))
    result = _run_missing(frame, [0], {"QR3344": "ZQ48"})
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Please file it under ZQ48 today."]


def test_the_slot_verifier_requires_the_missing_row_placeholder() -> None:
    source = "Alice met Dan."
    datum = GraphScope().datum(source)
    mentions = (Mention(datum, Span(0, 5), FN, "Alice"),)

    def verified(value: str, basis: str) -> tuple[bool | None, str]:
        uses = {
            "uses": [{"start": 0, "end": 5, "label": FN, "slot": "alice", "value": value, "basis": basis}],
            "answers": [{"id": "c1", "slot": "alice", "shown": "Alice", "answer": "Zelda"}],
        }
        rmap = {"replacements": [{"original": "Alice", "label": FN, "synthetic": value}]}
        assessment = _verify_slot_uses(
            value + source[5:],
            source,
            mentions,
            rmap,
            uses,
            {"skipped_span_count": 0},
            cast(Assessor, lambda satisfied, reason: Assessment(satisfied, reason=reason)),
            missing=missing_texts(["Zelda signed the lease."]),
        )
        return assessment.satisfied, assessment.reason

    assert verified("[SUBSTITUTE_FIRST_NAME_1]", "placeholder") == (True, "")
    assert verified("Zelda", "proposal") == (False, "missing_row")


@pytest.mark.parametrize("consistency", ["record", "session"])
def test_a_record_missing_from_detection_without_a_named_failure_still_refuses(
    consistency: Literal["record", "session"],
) -> None:
    """Fail closed: the detection frame lacks r0 and names no failure for it; r0's text still refuses ZQ48213."""
    frame = _frame((MISSING_TEXT, []), ("Please file it under QR3344 today.", [("QR3344", "account_number")]))
    result = _run_missing(frame, [0], {"QR3344": "ZQ48213"}, Substitute(consistency=consistency), named=False)
    assert (
        result.dataframe[COL_REPLACED_TEXT].tolist()[-1] == "Please file it under [SUBSTITUTE_ACCOUNT_NUMBER_1] today."
    )


def test_a_row_a_preview_did_not_reach_is_not_missing() -> None:
    """A preview of one Record: r1 is never detected, and its text refuses nothing for r0."""
    frame = _frame(("Please file it under QR3344 today.", [("QR3344", "account_number")]), (MISSING_TEXT, []))
    result = _run_missing(frame, [1], {"QR3344": "ZQ48213"}, named=False, preview_num_records=1)
    assert result.dataframe[COL_REPLACED_TEXT].tolist() == ["Please file it under ZQ48213 today."]
