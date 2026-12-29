# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in evidence for names in the source that a Rewrite candidate still contains.

Use explicit textual roles and case-caption syntax independently of model questions and replacement
plans. These cues are intentionally narrow. A name can be absent from them, and an institution or
ordinary word can have the same form as a person's name.
"""

from __future__ import annotations

import hashlib
import unicodedata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import regex

from anonymizer.engine.edits import Edit, Edits
from anonymizer.engine.graph_core.span import Span, Spans
from anonymizer.engine.rewrite.email_evidence import addresses, retained_email_parts
from anonymizer.engine.value_matching import MatchMode, matcher

# Capitalized words can contain combining accents, internal capitals, apostrophes and hyphens.
# Keep the source token whole, including surnames such as O'Neil, but leave possessive suffixes out.
_WORD = r"[\p{Lu}\p{Lt}][\p{L}\p{M}]*+(?:[-'’][\p{Lu}\p{Lt}][\p{L}\p{M}]*+)*+(?![\p{L}\p{M}\p{N}_])"
_START = r"(?<![\p{L}\p{M}\p{N}_])"
_ROLES = (
    "Claimant Applicant Witness Juror Patient Employee Customer Client Nurse Doctor Physician Officer "
    "Attorney Counsel Lawyer Plaintiff Defendant Petitioner Respondent Appellant Appellee"
).split()
_PERSON = "|".join(_ROLES)
_SP = r"[\t\p{Zs}]"
_PAIR = rf"({_WORD}){_SP}++(?:\p{{Lu}}\.{_SP}++)?({_WORD})"
_SIGNER = r"(?:signed|submitted|prepared|reviewed|approved|attested|verified|recorded|authored|written)[ \t]+by"
_TITLED = regex.compile(
    _START
    + r"(?i:(?:mr|mrs|ms|mx|dr|prof)\.?|professor|president|governor|senator|mayor|judge|justice|commissioner|secretary)"
    + rf"\s+({_WORD})(?:\s+(?:\p{{Lu}}\.\s+)?({_WORD}))?"
)
# Anchor fields to their own lines. A project name or company name is not a person cue.
_FIELD = regex.compile(
    rf"(?m)^{_SP}*+(?i:(?:first|given|last|family|full|{_PERSON})[ \t_]+name|surname)"
    + rf"{_SP}*+[:=]{_SP}*+({_WORD})(?:{_SP}++(?:\p{{Lu}}\.{_SP}++)?({_WORD}))?\.?{_SP}*+\r?$"
)
# Less specific field labels and untitled roles require both components.
_CONTACT = regex.compile(
    rf"(?m)^{_SP}*+(?i:name|staff|contact(?:[ _]+(?:person|name))?|signed|{_SIGNER}|{_PERSON}|"
    rf"(?:attorney|counsel)[ \t]+for[ \t]+(?:the[ \t]+)?(?:{_PERSON}|defense|prosecution))"
    rf"{_SP}*+[:=]{_SP}*+{_PAIR}\.?{_SP}*+\r?$"
)
_ROLE = regex.compile(_START + rf"(?i:{_PERSON}|{_SIGNER}),?{_SP}++{_PAIR}")
_INITIAL_ROLE = regex.compile(
    _START + rf"(?i:claimant|applicant|witness|juror|patient|employee)\s+({_WORD})\s+\p{{Lu}}\.\s+({_WORD})"
)
# The line itself can be a signature. Require an initial for an otherwise unqualified byline.
_SIGNATURE = regex.compile(rf"(?m)^{_SP}*+({_WORD}){_SP}++\p{{Lu}}\.{_SP}++({_WORD}){_SP}*+\r?$")
_SUFFIX = regex.compile(
    _START + rf"(?:({_WORD}){_SP}++(?:\p{{Lu}}\.{_SP}++)?)?({_WORD}),{_SP}++(?:Esq|J|C\.J|M\.D|Ph\.D)\.(?!\p{{L}})"
)
_HONORIFIC = regex.compile(_START + r"(?i:(?:mr|mrs|ms|mx|dr|prof)\.?|professor|judge|justice)\s++")
_TOKEN = regex.compile(r"[\p{L}\p{M}]++(?:[-'’](?![sS](?!\p{L}))[\p{L}\p{M}]++)*+")
_CASE = regex.compile(_START + rf"({_WORD})\.?\s+(?:v|vs)\.\s+({_WORD})")
# An uppercase token alone is ambiguous. A judicial byline supplies both a line anchor and
# a qualified title.
_BYLINE = regex.compile(
    r"(?m)^[\t\p{Zs}]*("
    + _WORD
    + r"),\s+(?i:(?:(?:chief|senior|associate|presiding|circuit|district|magistrate|bankruptcy|appellate|"
    + r"superior|administrative\s+law)\s+){1,2}(?:judge|justice))(?=[.,:;]|[\t\p{Zs}]*$)"
)
# Avoid treating the first word of an organizational caption or an abbreviated "Dept. of ..."
# as a personal surname. The other party can still be a person.
_INSTITUTION = regex.compile(
    _START
    + rf"({_WORD})\s+(?:University|School|College|Institute|Bank|Hospital|Association|Company|Corporation)"
    + r"(?![\p{L}\p{M}\p{N}_])"
)
# A locality in "County of ..." is part of that party's designation. Limit
# this exclusion to its actual position, so a person can share the spelling.
_JURISDICTION = regex.compile(
    _START + rf"(?:City|Town|Village|County|State|Township|District|Commonwealth|Borough|"
    rf"Dept\.?|Dep['’]t|Department|Board|University|Bank|Office|School|Court)\s+of\s+({_WORD})"
)
_ORGANIZATION = regex.compile(r"(?:\.?\s+of(?![\p{L}\p{M}])|\s+\p{Lu}|\.\s+\p{Lu}\.\s+of)")
_OFFICES = frozenset(
    "Agency Authority Board Borough Commissioner Council County Department Director District Ltd Office Town "
    "Township Trust".split()
)
# A personal role can also introduce a department, service or document heading.
_HEADINGS = frozenset(
    "Administration Assistance Care Center Centre Clinic Contact Desk Division File Form Group Health Help "
    "Hospital Information Management Network Portal Program Records Report Resources Safety Service Services "
    "Sheet Staff Support System Team Training Unit".split()
)
_TITLES = frozenset("Mr Mrs Ms Mx Dr Prof Professor Mayor Senator Governor Judge Secretary".split() + _ROLES)
_OFFICIAL_HEADING = regex.compile(
    rf"(?m)(?<=^{_SP}*+)(?i:professor|president|governor|senator|mayor|judge|justice|commissioner|secretary)"
    rf"{_SP}++{_WORD}{_SP}++(?:Program|Services|Training|Office|Department){_SP}*+\r?$"
)
_CORPORATE_SUFFIX = regex.compile(
    rf",?{_SP}++(?:LLC|LLP|Inc|Ltd|Company|Corporation|University|College|Hospital|Bank)(?![\p{{L}}\p{{M}}])"
)
# Common roles, organizational parties and both ends of "United States" are poor surname cues.
_NON_NAMES = frozenset(
    "Agency Association Attorney Authority Board City Commission Commonwealth Company Corporation Council County "
    "Court Department District General Government Inc Justice Office People President School State States "
    "United University An And As At By For From He Her His In It Its Of On Or She That The Their These They "
    "This Those To We When Where Who With".split()
)
_NON_BYLINES = {w.upper() for w in _NON_NAMES} | set(
    "APPELLANT APPELLEE CIRCUIT CLERK DEFENDANT JUDGE JUDGES LLC LLP LTD INC OPINION ORDER PANEL PLAINTIFF USA".split()
)


@dataclass(frozen=True, slots=True, repr=False)
class _Selection:
    digest: bytes
    spans: tuple[tuple[Span, Span], ...]


@dataclass(frozen=True, slots=True)
class NameMatch:
    """One candidate occurrence and its source witness. Neither text travels with the finding."""

    source_span: Span
    candidate_span: Span
    _selection: _Selection = field(repr=False, compare=False)


def _digest(candidate: str) -> bytes:
    return hashlib.sha256(candidate.encode("utf-8")).digest()


def _key(word: str) -> str:
    return unicodedata.normalize("NFC", word).casefold()


@dataclass(frozen=True, slots=True, repr=False)
class NameEvidence:
    _names: tuple[tuple[str, Span], ...]
    _pairs: tuple[tuple[str, str], ...] = ()
    _addresses: tuple[tuple[str, Span], ...] = ()

    @property
    def values(self) -> tuple[str, ...]:
        return tuple(word for word, _ in self._names)

    def _corroborated(self, candidate: str) -> Iterator[tuple[tuple[Span, Span], ...]]:
        """A changed spelling needs a personal title or the same adjacent source pair.

        A candidate containing a first and last name from unrelated people is
        insufficient. Match whole-word boundaries again before admitting an edit.
        """
        names = {_key(word): span for word, span in self._names}
        pairs = {(_key(first), _key(last)) for first, last in self._pairs}
        titles = {match.end() for match in _HONORIFIC.finditer(candidate)}
        if not titles and not pairs:
            return
        previous: tuple[str, Span] | None = None
        for token in _TOKEN.finditer(candidate):
            key = _key(token[0])
            if key not in names:
                previous = None
                continue
            here = Span(*token.span())
            if here.start in titles:
                yield ((here, names[key]),)
            if previous is not None:
                first, before = previous
                # In ordinary prose two lower-case words can form an unrelated phrase.
                # Require a personal title when both components lost capitalization.
                if (
                    (first, key) in pairs
                    and candidate[before.end : here.start].isspace()
                    and (before.start in titles or not candidate[before.start : here.end].islower())
                ):
                    yield ((before, names[first]), (here, names[key]))
            previous = key, here

    def retained(self, candidate: str) -> tuple[NameMatch, ...]:
        """Check whole names with context for case changes, and email components ignoring case."""
        if not self._names and not self._addresses:
            return ()
        names = dict(self._names)
        groups = tuple(self._corroborated(candidate))
        variants = {candidate[span.slice] for group in groups for span, _ in group}
        found = matcher(MatchMode.NARROW).match((*names, *variants), "", candidate)
        witnesses: dict[Span, Span] = {}
        complete: set[Span] = set()
        for hit in found.values():
            for span in hit.output:
                if hit.value in names:
                    witnesses.setdefault(span, names[hit.value])
                if groups:
                    complete.add(span)
        for group in groups:
            if all(span in complete for span, _ in group):
                for span, source in group:
                    witnesses.setdefault(span, source)
        witnesses.update(retained_email_parts(self._addresses, candidate))
        if not witnesses:
            return ()
        pairs = tuple((witnesses[span], span) for span in sorted(witnesses))
        selection = _Selection(_digest(candidate), pairs)
        return tuple(NameMatch(source, output, selection) for source, output in pairs)


def source_names(
    text: str, *, selected: Sequence[Span] = (), preserved: Sequence[Span] = (), include_email: bool = True
) -> NameEvidence:
    """Extract contextual witnesses from the entire source, including names outside detected ranges.

    Detection may have missed either or both components. A preservation instruction could apply to
    another instance of the same spelling, so this check cannot safely decide it.
    """
    if preserved:
        raise ValueError("Source name checks cannot disambiguate preserved spellings.")
    if any(not isinstance(span, Span) or not span.length or span.end > len(text) for span in selected):
        raise ValueError("Invalid selected source range.")
    # A standalone party can be shorthand for a named institution elsewhere in the field.
    # A title independently identifying a person still provides evidence for that spelling.
    institutions = {hit[1] for hit in _INSTITUTION.finditer(text)}
    jurisdictions = {hit.start(1) for hit in _JURISDICTION.finditer(text)}
    names: dict[str, Span] = {}
    pairs: list[tuple[str, str]] = []
    for cue in (_TITLED, _CASE, _FIELD, _INITIAL_ROLE, _ROLE, _CONTACT, _SIGNATURE, _SUFFIX):
        for match in cue.finditer(text):
            if cue is _TITLED and (match[1] in _NON_NAMES or _OFFICIAL_HEADING.match(text, match.start())):
                continue
            if cue in (_CONTACT, _ROLE, _SIGNATURE) and any(
                word in _NON_NAMES or word in _HEADINGS or word in _OFFICES or word in _TITLES or word.isupper()
                for word in match.groups()
            ):
                continue
            if cue is _ROLE and _CORPORATE_SUFFIX.match(text, match.end()):
                continue
            components = []
            for index, word in enumerate(match.groups(), 1):
                if not word or word in _NON_NAMES or word.isupper():
                    continue
                if cue is _SUFFIX and index == 1 and word in _TITLES:
                    continue
                if cue is _CASE and (
                    word in institutions
                    or word in _OFFICES
                    or match.start(index) in jurisdictions
                    or (index == 1 and text[match.end(1)] == ".")
                    or (index == 2 and _ORGANIZATION.match(text, match.end()))
                ):
                    continue
                names.setdefault(word, Span(*match.span(index)))
                components.append(word)
            if cue is not _CASE and len(components) == 2:
                pairs.append((components[0], components[1]))
    for match in _BYLINE.finditer(text):
        surname = match[1]
        if len(surname) >= 3 and surname.upper() not in _NON_BYLINES:
            names.setdefault(surname, Span(*match.span(1)))
    return NameEvidence(tuple(names.items()), tuple(pairs), tuple(addresses(text)) if include_email else ())


def mask_retained(candidate: str, matches: tuple[NameMatch, ...]) -> str:
    """Mask only a complete set of retained ranges issued together for this exact candidate."""
    if type(matches) is not tuple or not matches or any(type(item) is not NameMatch for item in matches):
        raise ValueError("Expected a complete set of retained names.")
    selection = matches[0]._selection
    if (
        type(selection) is not _Selection
        or selection.digest != _digest(candidate)
        or any(item._selection is not selection for item in matches)
        or selection.spans != tuple((item.source_span, item.candidate_span) for item in matches)
    ):
        raise ValueError("Stale or incomplete source name evidence.")
    ranges = Spans(match.candidate_span for match in matches).merged()
    return Edits(candidate, [Edit(span, "[***]") for span in ranges]).apply()
