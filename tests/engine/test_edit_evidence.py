# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure occurrence evidence and shared advisory counts for one exact replacement candidate."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch

import pytest

from anonymizer.config.replace_strategies import Hash, Redact, Substitute
from anonymizer.engine.replace import edit_evidence
from anonymizer.engine.replace.edit_evidence import EditEvidence, OccurrenceEdit, assess_leftovers
from anonymizer.engine.replace.inserted_labels import label_rule
from anonymizer.engine.spans import Span
from anonymizer.engine.value_matching import count_values

COURT = "court_name"
SITE = Span(0, 5)
TOKEN = "[SUBSTITUTE_COURT_NAME_1]"


def _entry(value: str, label: str = COURT) -> dict[str, str]:
    return {"original": "Court", "label": label, "synthetic": value}


def test_decode_one_map_version_and_freeze_the_accepted_occurrences() -> None:
    entries = [_entry("Maya"), {}, _entry("Maya")]
    raw = {"replacements": entries}
    labels = {SITE: [COURT, "building"]}
    sites = [(Span(6, 11), COURT), (SITE, COURT)]
    with (
        patch.object(edit_evidence, "_parse_replacements", wraps=edit_evidence._parse_replacements) as parse,
        patch.object(edit_evidence, "exact_edits", side_effect=AssertionError("redundant reconstruction")),
    ):
        evidence = EditEvidence.from_map("Court Court", sites, raw, observed_labels=labels)
        entries[0]["synthetic"] = "Iris"
        entries.pop()
        labels[SITE].clear()
        assert evidence.edits.apply() == "Maya Maya"
        assert evidence.edits is evidence.exact
        assert evidence.occurrences[0].observed_labels == (COURT, "building")
        assert evidence.occurrences[1].observed_labels == (COURT,)
        assert evidence.application.to_metrics()["applied_span_count"] == 2
        assert parse.call_count == 1
        new = EditEvidence.from_map("Court Court", sites, raw)
        assert new.edits.apply() == "Iris Iris"
        assert parse.call_count == 2
    assert "Court" not in repr(evidence) and "Maya" not in repr(evidence.occurrences)
    with pytest.raises(FrozenInstanceError):
        setattr(evidence.occurrences[0], "patch", "Lena")


def test_reject_mismatched_sources_or_applied_edits() -> None:
    site = OccurrenceEdit(SITE, COURT, "Maya", "proposal")
    evidence = EditEvidence.from_occurrences("Court", [site])
    with pytest.raises(ValueError, match="same source"):
        replace(evidence, exact=EditEvidence.from_occurrences("Other", [site]).edits)
    with pytest.raises(ValueError, match="differs"):
        replace(evidence, occurrences=(replace(site, patch="Iris"),))
    with pytest.raises(ValueError, match="no recorded occurrence"):
        replace(evidence, occurrences=())


@pytest.mark.parametrize(
    "entries,applied,verification,skipped",
    [
        ([_entry("Maya")], "Maya", "Maya", 0),
        ([_entry("Maya", "building")], "Maya", "Court", 0),
        ([_entry("Maya"), _entry("Iris")], "Court", "Iris", 1),
        ([_entry("Maya", "building"), _entry("Iris", "other")], "Court", "Court", 1),
        ([], "Court", "Court", 1),
    ],
)
def test_application_and_exact_pair_verification_keep_their_distinct_rules(
    entries: list[dict[str, str]], applied: str, verification: str, skipped: int
) -> None:
    evidence = EditEvidence.from_map("Court", [(SITE, COURT)], json.dumps({"replacements": entries}))
    assert evidence.edits.apply() == applied
    assert evidence.exact.apply() == verification
    report = evidence.application
    assert (report.targeted_span_count, report.applied_span_count, report.skipped_span_count) == (
        1,
        1 - skipped,
        skipped,
    )
    report.skipped_span_label_counts.clear()
    assert evidence.application.skipped_span_label_counts == ({COURT: 1} if skipped else {})


@pytest.mark.parametrize("span", [Span(0, 0), Span(1, 4), Span(5, 7)])
@pytest.mark.parametrize("missing", [False, True])
def test_standalone_occurrence_input_requires_admitted_geometry_even_for_a_skipped_site(
    span: Span, missing: bool
) -> None:
    with pytest.raises(ValueError):
        EditEvidence.from_occurrences(
            "Court",
            [
                OccurrenceEdit(SITE, COURT, "Maya", "proposal"),
                OccurrenceEdit(span, COURT, None if missing else "Iris", "proposal"),
            ],
        )


@pytest.mark.parametrize(
    "source,template,added,kept",
    [
        ("Court", "{label}", True, True),
        ("Court", "[REDACTED_COURT_NAME]", False, True),
        ("Court and court", "{label}", True, False),
        ("Court and court", "Court {label} {label}", False, False),
    ],
)
def test_one_scan_supports_all_four_advisory_status_pairs(source: str, template: str, added: bool, kept: bool) -> None:
    strategy = Redact(format_template=template)
    rule = label_rule(strategy)
    evidence = EditEvidence.from_map(
        source, [(SITE, COURT)], {"replacements": [_entry(strategy.replace("Court", COURT))]}, basis="redact"
    )
    candidate = evidence.edits.apply()
    guard, revision = object(), object()
    with patch.object(edit_evidence, "count_values", wraps=count_values) as scan:
        checks = assess_leftovers(evidence, candidate, rule, guard_revision=guard, candidate_revision=revision)
        assert checks.added[0] is added and bool(checks.added[1]) != added
        same = assess_leftovers(
            evidence, candidate, rule, guard_revision=guard, candidate_revision=revision, previous=checks
        )
        assert same is checks
        assert same.kept[0] is kept and bool(same.kept[1]) != kept
        assert scan.call_count == 1


def test_hash_skips_only_the_rendered_label_fields_after_offset_shifts() -> None:
    strategy = Hash(key="test-only", format_template="Court {label:>20} {digest:.6} {label}")
    token = strategy.replace("Court", COURT)
    evidence = EditEvidence.from_map(
        "Court Court", [(SITE, COURT), (Span(6, 11), COURT)], {"replacements": [_entry(token)]}, basis="hash"
    )
    checks = assess_leftovers(
        evidence, evidence.edits.apply(), label_rule(strategy), guard_revision=object(), candidate_revision=object()
    )
    assert checks.added == (False, "e0:N2,D2,O2")
    assert checks.kept == (True, "")
    assert checks.counts and tuple(checks.counts[0].output_spans) == (SITE, Span(len(token) + 1, len(token) + 6))


def test_homonyms_keep_their_own_answer_and_shape_through_a_label_change() -> None:
    occurrences = [
        OccurrenceEdit(SITE, "user_name", TOKEN, "by_value"),
        OccurrenceEdit(Span(6, 11), "user_name", "Court Hall", "proposal", producer=("r1", 1, "c2")),
        OccurrenceEdit(Span(12, 17), "user_name", TOKEN, "by_value"),
    ]
    shaping = [COURT, "user_name"]
    evidence = EditEvidence.from_occurrences("Court Court Court", reversed(occurrences), shaping_labels=shaping)
    shaping.clear()
    assert evidence.occurrences[1].producer == ("r1", 1, "c2")
    assert evidence.edits.apply() == f"{TOKEN} Court Hall {TOKEN}"
    checks = assess_leftovers(
        evidence, evidence.edits.apply(), label_rule(Substitute()), guard_revision=object(), candidate_revision=object()
    )
    assert checks.added == (False, "e0:N3,D3,O1")
    assert checks.counts and tuple(checks.counts[0].output_spans) == (Span(len(TOKEN) + 1, len(TOKEN) + 6),)


def test_reuse_requires_the_same_evidence_text_exclusions_and_revisions() -> None:
    def make() -> EditEvidence:
        return EditEvidence.from_occurrences("Court", [OccurrenceEdit(SITE, COURT, TOKEN, "proposal")])

    evidence = make()
    rule = label_rule(Substitute())
    guard, revision = object(), object()
    with patch.object(edit_evidence, "count_values", wraps=count_values) as scan:
        old = assess_leftovers(evidence, TOKEN, rule, guard_revision=guard, candidate_revision=revision)
        assert old.added == (True, "")
        for version, text, policy, g, r, expected in [
            (make(), TOKEN, rule, guard, revision, True),
            (evidence, TOKEN, None, guard, revision, False),
            (evidence, TOKEN[:-2] + "2]", rule, guard, revision, False),
            (evidence, TOKEN, rule, object(), revision, True),
            (evidence, TOKEN, rule, guard, object(), True),
        ]:
            fresh = assess_leftovers(version, text, policy, guard_revision=g, candidate_revision=r, previous=old)
            assert fresh is not old and fresh.added[0] is expected
        assert scan.call_count == 6


def test_an_unassessable_scan_is_shared_without_leaking_the_failure() -> None:
    evidence = EditEvidence.from_occurrences("Court", [])
    guard, revision = object(), object()
    with patch.object(edit_evidence, "count_values", side_effect=ValueError("private")) as scan:
        first = assess_leftovers(evidence, "Court", None, guard_revision=guard, candidate_revision=revision)
        again = assess_leftovers(
            evidence, "Court", None, guard_revision=guard, candidate_revision=revision, previous=first
        )
        assert first.added == again.kept == (None, "check_error")
        assert first.counts is None and "private" not in repr(again)
        assert scan.call_count == 1
