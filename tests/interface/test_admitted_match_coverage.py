# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A field is released only when every admitted regex match lies under the edits it applied.

When two validated regex matches cross, detection keeps one and sets the other aside. Before this check the
characters only the other one covered were released as they were. Local synthetic rules, no model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import anonymizer as a
from anonymizer import graph as g
from anonymizer.engine.replace.route import ADMITTED_MATCHES_COVERED, ReplacementRoute

_HASH = a.Hash(key="synthetic-test-only-00000000000000000000")
_FAILED = [(ADMITTED_MATCHES_COVERED, "failed", "uncovered_admitted_match")]


def _rules(*patterns: str, reject: tuple[str, ...] = ()) -> list[a.RegexRule]:
    return [
        a.RegexRule(
            label=f"k{index}",
            pattern=pattern,
            validator=lambda candidate, refused=pattern in reject: not refused,
            validate_matches_with_llm=False,
            detect_additional_matches=False,
        )
        for index, pattern in enumerate(patterns)
    ]


def _policy(*patterns: str, **options: Any) -> a.Detect:
    reject = options.pop("reject", ())
    labels = [f"k{index}" for index in range(len(patterns))]
    return a.Detect(
        entity_labels=labels, builtin_regexes=False, regex_rules=_rules(*patterns, reject=reject), **options
    )


def _propose(request: a.Proposal) -> dict[str, str]:
    return {entry.alias: "9" * len(entry.value) for entry in request.entries}


def _methods() -> list[Any]:
    return [
        pytest.param(a.Redact(), {}, id="redact"),
        pytest.param(_HASH, {}, id="hash"),
        pytest.param(a.Substitute(), {"proposer": _propose}, id="substitute"),
    ]


def _not_passed(field: a.FieldResult) -> list[tuple[str, str, str]]:
    return [(c.check, c.status, c.cause) for c in field.checks if c.status != "passed"]


@pytest.fixture
def sdk(tmp_path: Path) -> a.Anonymizer:
    return a.Anonymizer(artifact_path=tmp_path, data_designer_run_config=a.RunConfig(otel_metrics_port=None))


def _field(sdk: a.Anonymizer, text: str, policy: a.Detect, method: Any, options: dict[str, Any]) -> a.FieldResult:
    data = a.bind([{"id": "r", "note": text}], fields=["note"])
    result = sdk.execute(data.detect(policy).replace(method, **options))
    field = result.field("r", "note")
    assert (result.released == {}) is (not field.outcome.protected)
    return field


@pytest.mark.parametrize(("method", "options"), _methods())
@pytest.mark.parametrize(
    ("text", "patterns", "kept"),
    [
        pytest.param("123456789", ("12345", "456789"), [(3, 9)], id="longer-right-leaves-prefix"),
        pytest.param("123456789", ("123456", "56789"), [(0, 6)], id="longer-left-leaves-suffix"),
        pytest.param("12345678901", ("12345", "456789", "678901"), [(3, 9)], id="middle-wins-both-ends-open"),
        pytest.param("12345678901", ("1234", "678901", "4567"), [(0, 4), (5, 11)], id="one-character-gap"),
        pytest.param("né 🙂 123456789 ü", ("12345", "456789"), [(8, 14)], id="unicode-before-and-after"),
        pytest.param("ｱｲｳｴｵｶｷｸｹ", ("ｱｲｳｴｵ", "ｴｵｶｷｸｹ"), [(3, 9)], id="unicode-match-text"),
    ],
)
def test_a_field_with_an_uncovered_admitted_match_is_withheld(
    sdk: a.Anonymizer, method: Any, options: dict[str, Any], text: str, patterns: tuple[str, ...], kept: list[Any]
) -> None:
    field = _field(sdk, text, _policy(*patterns), method, options)
    assert not field.outcome.protected and field.reason == "failed"
    assert _not_passed(field) == _FAILED
    # Detection answered, and it selected the same mentions as before. Only the release decision changed.
    assert field.coverage == "complete"
    assert [(m.span.start, m.span.end) for m in field.mentions] == kept
    # The reason names the check. It holds no source text.
    assert not [reason for reason in field.outcome.reasons if any(part in str(reason) for part in (text, *patterns))]


@pytest.mark.parametrize(("method", "options"), _methods())
@pytest.mark.parametrize(
    ("text", "policy", "kept"),
    [
        pytest.param("123456789", _policy("123456789", "456"), [(0, 9)], id="nested"),
        pytest.param("123456789", _policy("1234", "56789"), [(0, 4), (4, 9)], id="adjacent"),
        pytest.param("123 x 789", _policy("123", "789"), [(0, 3), (6, 9)], id="disjoint"),
        pytest.param(
            "12345678901", _policy("12345", "678901", "4567"), [(0, 5), (5, 11)], id="bridge-covered-by-two-neighbours"
        ),
        pytest.param(
            "12345678901", _policy("678901", "12345", "4567"), [(0, 5), (5, 11)], id="bridge-rules-in-another-order"
        ),
        pytest.param("né 🙂 12345678901", _policy("12345", "678901", "4567"), [(5, 10), (10, 16)], id="unicode-bridge"),
        pytest.param(
            "123456789", _policy("12345", "456789", reject=("12345",)), [(3, 9)], id="rejected-match-owes-nothing"
        ),
        pytest.param(
            "123456789",
            _policy("12345", "456789", excluded_entity_labels=["k0"]),
            [(3, 9)],
            id="excluded-label-owes-nothing",
        ),
        pytest.param("no match here", _policy("12345", "456789"), [], id="no-match"),
    ],
)
def test_covered_matches_and_matches_outside_the_policy_release(
    sdk: a.Anonymizer, method: Any, options: dict[str, Any], text: str, policy: a.Detect, kept: list[Any]
) -> None:
    field = _field(sdk, text, policy, method, options)
    assert field.outcome.protected and not _not_passed(field)
    assert [(m.span.start, m.span.end) for m in field.mentions] == kept
    assert [(edit.span.start, edit.span.end) for edit in field.edits] == kept


def test_builtin_card_and_email_sharing_digits_are_withheld(sdk: a.Anonymizer) -> None:
    labels = ["credit_debit_card", "email"]
    rules = [a.BuiltinRegex(label=k, validate_matches_with_llm=False, detect_additional_matches=False) for k in labels]
    policy = a.Detect(entity_labels=labels, regex_rules=rules)
    field = _field(sdk, "pay 4111 1111 1111 1111@billing.example.com now", policy, a.Redact(), {})
    assert _not_passed(field) == _FAILED and [m.label for m in field.mentions] == ["email"]
    alone = _field(sdk, "pay 4111 1111 1111 1111 or write billing@billing.example.com", policy, a.Redact(), {})
    assert alone.outcome.protected and sorted(m.label for m in alone.mentions) == labels


def test_fresh_and_reused_detection_agree(sdk: a.Anonymizer) -> None:
    policy = _policy("12345", "456789")
    data = a.bind([{"id": "r", "note": "id 123456789 end"}, {"id": "s", "note": "id 456789 end"}], fields=["note"])
    observed = sdk.observe(data=data, detect=policy)
    # The observation is the detector's answer: complete, with the kept mention only.
    assert observed.field("r", "note").coverage == "complete"
    fresh = sdk.execute(data.detect(policy).replace(a.Redact()))
    reused = sdk.execute(data.detect(policy).replace(a.Redact()), observation=observed)
    for result in (fresh, reused):
        assert result.released == {"s": {"note": "id [REDACTED_K1] end"}}
        assert _not_passed(result.field("r", "note")) == _FAILED


def test_trace_route_withholds_the_trace_and_releases_its_sibling(sdk: a.Anonymizer) -> None:
    policy = _policy("12345", "456789")
    events = [
        {"id": "t", "tool": {"name": "lookup", "result": "id 123456789 end"}},
        {"id": "u", "tool": {"name": "lookup", "result": "id 456789 end"}},
    ]
    traces = a.bind_traces(events, select=[("tool", "result")])
    evidence = sdk.execute(traces.detect(policy))
    kept = {"id": "u", "tool": {"name": "lookup", "result": "id [REDACTED_K1] end"}}
    assert sdk.execute(traces.detect(policy).replace(a.Redact())).traces == [None, kept]
    assert sdk.execute(traces.detect(policy).replace(a.Redact()), observation=evidence).traces == [None, kept]


def test_file_route_marks_the_row_not_protected(sdk: a.Anonymizer, tmp_path: Path) -> None:
    source = tmp_path / "rows.csv"
    pd.DataFrame({"id": ["x", "y"], "text": ["id 123456789 end", "id 456789 end"]}).to_csv(source, index=False)
    config = a.AnonymizerConfig(detect=_policy("12345", "456789"), replace=a.Redact(), emit_telemetry=False)
    result = sdk.run(config=config, data=a.AnonymizerInput(source=str(source), text_column="text", id_column="id"))
    first, second = result.outcome(0), result.outcome(1)
    assert not first.protected and [(r.code, r.check, r.cause) for r in first.reasons] == [
        ("failed", ADMITTED_MATCHES_COVERED, "uncovered_admitted_match")
    ]
    assert second.protected and not second.reasons
    # The table withholds the failed candidate; the trace keeps it for diagnosis.
    assert list(result.dataframe["text_replaced"]) == [None, "id [REDACTED_K1] end"]
    assert list(result.trace_dataframe["text_replaced"]) == ["id 123[REDACTED_K1] end", "id [REDACTED_K1] end"]


def _session_run(
    sdk: a.Anonymizer, rows: list[dict[str, str]], session: g.Session, asked: list[list[str]]
) -> a.BoundResult:
    synthetic = {"12345": "90817", "456789": "665544", "777777": "313131"}

    def propose(request: a.Proposal) -> dict[str, str]:
        asked.append(sorted(entry.value for entry in request.entries))
        return {entry.alias: synthetic[entry.value] for entry in request.entries}

    data = a.bind(rows, fields=["note", "extra"])
    policy = _policy("12345", "456789|777777")
    plan = data.detect(policy).replace(a.Substitute(consistency="session"), proposer=propose)
    return sdk.execute(plan, session=session)


def test_stable_session_releases_the_sibling_and_commits_nothing_for_the_withheld_record(sdk: a.Anonymizer) -> None:
    session = g.Session(stable_replacements=True)
    asked: list[list[str]] = []
    rows = [
        {"id": "r1", "note": "id 123456789 end", "extra": "t 777777"},  # crossing, and a ticket only r1 holds
        {"id": "r2", "note": "t 456789", "extra": "acct 12345"},  # each value alone
    ]
    result = _session_run(sdk, rows, session, asked)
    assert result.released == {"r2": {"note": "t 665544", "extra": "acct 90817"}}
    assert _not_passed(result.field("r1", "note")) == _FAILED
    assert result.field("r1", "extra").reason == "withheld"
    # Only the delivered Record's assignments were accepted. The shared ticket keeps its identity.
    assert session.size == 2
    restored = g.Session.restore(g.SessionSnapshot.from_bytes(session.snapshot().to_bytes()))
    assert restored.size == 2

    # Retry on the restored Session once the caller has corrected the field: only r1's own ticket is proposed.
    asked.clear()
    retry = _session_run(sdk, [{"id": "r1", "note": "id 456789 end", "extra": "t 777777"}], restored, asked)
    assert retry.released == {"r1": {"note": "id 665544 end", "extra": "t 313131"}}
    assert asked == [["777777"]] and restored.size == 3


def test_a_callers_detector_keeps_its_own_rule_for_crossing_spans(sdk: a.Anonymizer) -> None:
    def crossing(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        return (a.DetectedSpan(3, 8, "k0", field.text[3:8]), a.DetectedSpan(6, 12, "k1", field.text[6:12]))

    def nested(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        return (a.DetectedSpan(3, 12, "k0", field.text[3:12]), a.DetectedSpan(6, 9, "k1", field.text[6:9]))

    policy = a.Detect(entity_labels=["k0", "k1"], builtin_regexes=False)
    data = a.bind([{"id": "r", "note": "id 123456789 end"}], fields=["note"])
    refused = sdk.execute(data.detect(policy, detector=crossing).replace(a.Redact())).field("r", "note")
    assert refused.reason == "overlapping_output_ownership" and refused.coverage == "missing"
    # A caller's detector supplies no candidate lineage, so this check has nothing to read and passes.
    released = sdk.execute(data.detect(policy, detector=nested).replace(a.Redact()))
    assert released.released == {"r": {"note": "id [REDACTED_K0] end"}}
    assert not _not_passed(released.field("r", "note"))


def test_the_check_is_declared_only_where_a_detect_step_supplies_claims() -> None:
    detect = g.Operation("detect", lambda: None, (), ())
    for method in (a.Redact(), _HASH, a.Substitute()):
        stock = ReplacementRoute.stock(method)
        with_detection = stock.workflow(detect, None)
        names = [operation.name for operation in with_detection.steps]
        # It reads directly after the patch verifier, before the advisories.
        assert names[names.index("verify-patches") + 1] == "verify-admitted-covered"
        assert with_detection.requires == ("replacements_applied", ADMITTED_MATCHES_COVERED)
        without = stock.workflow(None, None)  # a frame detected earlier carries no claims to read
        assert "verify-admitted-covered" not in [operation.name for operation in without.steps]
        assert without.requires == ("replacements_applied",)
    annotate = ReplacementRoute.stock(a.Annotate()).workflow(detect, None)
    assert annotate.requires == ("replacements_applied",)
