# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent source cues, localized candidate masks and the limits of spelling evidence."""

from __future__ import annotations

from dataclasses import replace

import pytest

from anonymizer.engine.graph_core.span import Span
from anonymizer.engine.rewrite.name_evidence import mask_retained, source_names

_SOURCE = "President\nAmara Davies spoke. See Flores v. Patel, 123 U.S. 456 (2012)."
_CANDIDATE = "Amara spoke. See Flores v. Patel, 123 U.S. 456 (2012)."


def test_names_outside_selected_spans_produce_only_candidate_edits() -> None:
    start = _SOURCE.index("Davies")
    evidence = source_names(_SOURCE, selected=[Span(start, start + 6)])
    matches = evidence.retained(_CANDIDATE)
    assert [_SOURCE[m.source_span.slice] for m in matches] == ["Amara", "Flores", "Patel"]
    assert [_CANDIDATE[m.candidate_span.slice] for m in matches] == ["Amara", "Flores", "Patel"]
    assert "Amara" not in repr(matches)
    masked = mask_retained(_CANDIDATE, matches)
    assert masked == "[***] spoke. See [***] v. [***], 123 U.S. 456 (2012)."
    assert not evidence.retained(masked)


def test_offsets_survive_canonical_equivalence_grapheme_marks_and_reordering() -> None:
    source = "Dr. Zoë B. O’Neill read Lévy v. Márquez."
    candidate = "☕ Le\u0301vy, Zoe\u0308 and O’Neill’s note. Zoë! Levy, zoo, Zoe, ZOË, Zoëa and Zoë\u0303 stay."
    matches = source_names(source).retained(candidate)
    assert [source[m.source_span.slice] for m in matches] == ["Lévy", "Zoë", "O’Neill", "Zoë"]
    assert (
        mask_retained(candidate, matches)
        == "☕ [***], [***] and [***]’s note. [***]! Levy, zoo, Zoe, ZOË, Zoëa and Zoë\u0303 stay."
    )


def test_overlapping_compounds_share_one_mask() -> None:
    source = "Dr. Anne-Marie Lee and Judge Anne Ross read Lee v. Marie."
    candidate = "Anne-Marie, Anne and Lee.  Lee!"
    matches = source_names(source).retained(candidate)
    assert len(matches) == 6
    assert mask_retained(candidate, matches) == "[***], [***] and [***].  [***]!"


@pytest.mark.parametrize(
    "role", ["President", "Governor", "Senator", "Mayor", "Judge", "Justice", "Commissioner", "Secretary"]
)
def test_unabbreviated_roles_do_not_capture_sentence_starts(role: str) -> None:
    text = f"The {role}. The meeting closed. {role}. This date follows."
    assert not source_names(text).retained(text)


@pytest.mark.parametrize(
    "text",
    [
        "Justice Department Officials spoke.",
        "The President\nThe meeting was brief.",
        "U.S. Supreme Court. State v. United States, 123 U.S. 456.",
        "Mr. ANDY DOE was here.",
        "NamedDr. Riley and xDr. Name.",
        "Green University v. Blue College.",
        "Plain headline: Annual General Meeting.",
    ],
)
def test_institutions_articles_codes_and_headlines_are_not_personal_cues(text: str) -> None:
    assert not source_names(text).retained(text)


def test_institutional_prefix_only_suppresses_the_ambiguous_citation_party() -> None:
    source = "Ash University reopened. See Vera v. Ash, 20 F.3d 300. Also Vera v. Dept. of Trade."
    candidate = "Ash, Vera, Dept. of Trade."
    assert mask_retained(candidate, source_names(source).retained(candidate)) == "Ash, [***], Dept. of Trade."
    titled = source_names("Dr. Ash testified. " + source)
    assert mask_retained(candidate, titled.retained(candidate)) == "[***], [***], Dept. of Trade."


def test_same_case_homonym_can_be_masked_but_modal_and_substrings_survive() -> None:
    candidate = "May may resign in May. Maybe Mayfield too."
    matches = source_names("Senator May announced plans.").retained(candidate)
    assert mask_retained(candidate, matches) == "[***] may resign in [***]. Maybe Mayfield too."


def test_preservation_is_ambiguous_and_untrusted_scope_cannot_authorize_edits() -> None:
    with pytest.raises(ValueError, match="preserved"):
        source_names(_SOURCE, preserved=[Span(10, 15)])
    for span in [Span(1, 1), Span(1, len(_SOURCE) + 1)]:
        with pytest.raises(ValueError, match="selected"):
            source_names(_SOURCE, selected=[span])


def test_repair_requires_complete_current_evidence_from_one_evaluation() -> None:
    evidence = source_names(_SOURCE)
    matches = evidence.retained(_CANDIDATE)
    other = evidence.retained(_CANDIDATE)
    displaced = replace(matches[0], candidate_span=Span(0, 1))
    for stale in [
        (),
        matches[:1],
        matches[::-1],
        matches + matches,
        (matches[0], *other[1:]),
        (displaced, *matches[1:]),
    ]:
        with pytest.raises(ValueError):
            mask_retained(_CANDIDATE, stale)
    # Even a change outside all disputed ranges invalidates the evaluation.
    with pytest.raises(ValueError):
        mask_retained(_CANDIDATE[:-1] + "!", matches)


@pytest.mark.parametrize(
    "surname,title", [("GARCÍA", "Circuit Judge"), ("Denali", "Senior District Judge"), ("LEE", "Chief Justice")]
)
def test_formal_judicial_byline_keeps_the_original_case(surname: str, title: str) -> None:
    source = f"Opinion of the court\n   {surname}, {title}.\nThe court heard the case."
    candidate = f"By {surname}, {title}. Also {surname.lower()}."
    matches = source_names(source).retained(candidate)
    assert len(matches) == 1 and source[matches[0].source_span.slice] == surname
    assert mask_retained(candidate, matches) == f"By [***], {title}. Also {surname.lower()}."


@pytest.mark.parametrize(
    "text",
    [
        "The appellant called RIVER, Circuit Judge.",
        "RIVER, Judge.",
        "RIVER, Circuit Judges.",
        "RIVER, District Judge reviewed a motion.",
        "AGENCY, Circuit Judge.",
        "Court, Chief Justice.",
        "LLC, Senior Circuit Judge.",
        "OPINION, Circuit Judge.",
        "X, Circuit Judge.",
        "RIVER, Administrative Office.",
    ],
)
def test_ambiguous_or_nonpersonal_byline_shapes_do_not_trigger(text: str) -> None:
    assert not source_names(text).retained(text)


@pytest.mark.parametrize(
    ("source", "candidate", "expected"),
    [
        ("Full name: Renée H. Dahl\r\n", "RENE\u0301E\u00a0DAHL said so.", "[***]\u00a0[***] said so."),
        ("  Given_name=Mai\nSurname: Arendt\n", "Mai met Arendt.", "[***] met [***]."),
        ("A witness Elio Q. Jensen testified.", "Jensen testified.", "[***] testified."),
        ("Filed by Faulk, Esq. today.", "Dr Faulk agreed.", "Dr [***] agreed."),
        ("Opinion by Zuri, C.J.", "Mr. ZURI ruled.", "Mr. [***] ruled."),
        ("Attested by Blanc, M.D.", "Dr. BLANC signed.", "Dr. [***] signed."),
        ("Dr. Karin Weiß replied.", "Prof. WEISS’s lab.", "Prof. [***]’s lab."),
        ("Judge Ana Ruiz replied.", "Ms. ana ruiz replied.", "Ms. [***] [***] replied."),
        ("Mr. Marc O’Neill replied.", "MARC O’NEILL replied.", "[***] [***] replied."),
        ("Klein v. Costa, 122 F.3d.", "Mr. KLEIN and KLEIN.", "Mr. [***] and KLEIN."),
    ],
)
def test_retained_personal_components_are_tied_to_their_actual_candidate_ranges(
    source: str, candidate: str, expected: str
) -> None:
    evidence = source_names(source)
    matches = evidence.retained(candidate)
    assert all(source[m.source_span.slice] in evidence.values for m in matches)
    assert mask_retained(candidate, matches) == expected
    assert not evidence.retained(expected)
    with pytest.raises(ValueError):
        mask_retained(candidate + "!", matches)


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("Dr. Leda Kim filed.", "LEDA KIM4 and 3LEDA KIM"),
        ("Dr. Leda Kim filed.", "LEDA KIM\u0301 and LEDA, KIM"),
        ("Dr. Leda Kim filed.", "LEDA KIMBERLEY, LEDA and KIM"),
        ("Madison v. Bishop, 123 F.3d.", "MADISON BISHOP"),
        ("Ms. Vera Yu and Mr. Alex Reed", "VERA REED"),
        ("Dr. Will Grant spoke.", "They will grant the request."),
        ("Dr. Ada May spoke.", "It may happen in MAY."),
        ("Project name: Clear Sky\nStreet name: Bay Meadow", "Clear Sky at Bay Meadow"),
        ("Dr. José López arrived.", "Dr. JOSE LOPEZ arrived."),
        ("Mr. Lee asked.", "addr. LEE asked."),
    ],
)
def test_changed_case_requires_corroboration_in_both_source_and_candidate(source: str, candidate: str) -> None:
    assert not source_names(source).retained(candidate)


@pytest.mark.parametrize(
    ("source", "candidate", "expected"),
    [
        ("A nurse Lilo Cruz called.", "Cruz called.", "[***] called."),
        ("The witness, Ève Hill, arrived.", "E\u0300VE HILL arrived.", "[***] [***] arrived."),
        ("The officer Dan Liu of Queens spoke.", "Liu spoke.", "[***] spoke."),
        ("Staff: Tali Morin", "TALI MORIN filed.", "[***] [***] filed."),
        ("Employee name: Rui Magalhães.\r\n", "Rui filed.", "[***] filed."),
        ("Counsel for the defendant: Cain Lee", "Lee filed.", "[***] filed."),
        ("Reviewed by Anja\u00a0Klein.", "ANJA KLEIN replied.", "[***] [***] replied."),
        ("Note\nAna C. Luz\nEnd", "Ana replied.", "[***] replied."),
        ("Marta del Rio attended. Nita Park, Esq. spoke.", "Nita spoke.", "[***] spoke."),
        ("Judge Ferris, J. agreed.", "Judge FERRIS agreed.", "Judge [***] agreed."),
        ("The juror\nNina Q.\nTrent arrived.", "Trent arrived.", "[***] arrived."),
        ("Harbor Inc. v. Pike. Next hearing.", "Inc. filed against Pike.", "Inc. filed against [***]."),
        ("County of Vale v. Soto. Dr. Nell Vale spoke.", "Vale and Soto.", "[***] and [***]."),
        ("Park University. Patient Leo Park arrived.", "Park arrived.", "[***] arrived."),
        ("Dr. Amy Care signed.", "Care signed.", "[***] signed."),
    ],
)
def test_independent_human_roles_and_exact_witnesses(source: str, candidate: str, expected: str) -> None:
    evidence = source_names(source)
    matches = evidence.retained(candidate)
    assert mask_retained(candidate, matches) == expected
    assert not evidence.retained(expected)
    assert all(source[m.source_span.slice] in evidence.values for m in matches)
    with pytest.raises(ValueError, match="Stale"):
        mask_retained(candidate + "!", matches)


@pytest.mark.parametrize(
    "source",
    [
        "Patient Support Services",
        "Customer Help Desk",
        "Contact: Field Office",
        "Witness Travel Program",
        "Professor Research Training",
        "  Professor Research Training  \r\n",
        "Employee Support Center",
        "Applicant Meadow Works, LLC",
        "Customer Silver Gate Bank",
        "City of Ridge v. Director, Office of Records.",
        "County of Stone v. City of Birch.",
        "Company name: Glade Vista",
        "Name: Glade Vista LLC",
        "Staff: Luca\nVega",
        "Signed by WILLIAM BERRY",
    ],
)
def test_office_designations_and_ambiguous_headings_are_not_witnesses(source: str) -> None:
    assert not source_names(source).retained(source)
