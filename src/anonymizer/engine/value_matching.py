# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The rule for whether a replaced value still occurs in a text, and how often, shared by Rewrite and Replace.

Text-matching rules in the package, one place each:

- Value occurrence (this module): ``MatchMode.EXACT`` for the detect step's checks, which add spans or fail a row
  (repeat spans, ``unspanned_value``), and for finding a substitute where Replace inserted it (the display's map
  fallback); ``MatchMode.FOLDED`` for the leftover checks after replacement or rewriting (Replace's
  ``no_detected_value_added`` and ``undetected_value_kept`` advisories; Rewrite's ``replacements_applied``, which
  withholds the text, and ``undetected_value_kept``), for audits (``AnonymizerResult.leftovers()``, the measured
  leak count, the display's map fallback for originals, ``unspanned_pairs``), and for Substitute's check that a
  substitute holds no identifier from another record of the call (``FoldedValues``, with ``word_runs`` for the scope
  rule in ``engine/replace/llm_replace_workflow.py``). ``MatchMode.NARROW`` for locating an augmenter value that
  ``EXACT`` misses by normalization form or kind of space. ``is_attached_occurrence`` for an occurrence of a value with
  a short particle attached (``attached_spans``: the augmenter's further occurrences of a value found exactly).
  ``engine/match_sites.py`` lists every call site and its rule.
- Value identity (``anonymizer.folds.value_key``, casefold with the dotless ı as "i", and collapsed whitespace):
  Session slots, the Hash digest, the labels of detection repeats (``engine/detection/ledger.py``).
  ``MatchMode.CASELESS`` searches under the same fold, as whole words, except that it keeps the dotless ı apart from
  "i": the coverage judge's literal filter.
- Detector-span text (``engine/detection/backend.py``): the detector text and its source span compare under
  ``strip().casefold()``, stricter than ``value_key`` (inner whitespace must match).
- Label identity (``anonymizer.folds.label_key``, stripped and casefolded): label scope, label examples and spans.
- Short codes (``is_short_code``): a value of at most three uppercase characters keeps its case in ``FOLDED``.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum, auto
from typing import NamedTuple, NewType, Protocol, assert_never, cast

import regex

from anonymizer.engine.aho_corasick import Automaton
from anonymizer.engine.schemas import EntitySchema, LocateTier
from anonymizer.engine.spans import Span, Spans


class MatchMode(StrEnum):
    """How ``count_values`` matches a value. ``EXACT``: the value as spelled, whole words; for the detect step's
    checks, which add spans or fail a row, so a common word that folds to a detected name ("may" for ``May``) is left
    alone. ``FOLDED``: case and accents folded (``normalized``, casefold unless ``is_short_code``), whole words; for
    the leftover checks and audits, where a variant spelling is counted, never edited. Rewrite's
    ``replacements_applied`` is the one ``FOLDED`` check a row must pass: when it fails, the text is withheld.

    ``EXACT`` does not normalize: spans are sliced from the same text the value came from, so it compares code
    points, keeps whitespace and compatibility forms as spelled ("Mary Jane" does not match "Mary\\nJane", "Alice"
    does not match fullwidth "Ａlice"), and never matches a word that continues with a combining mark ("Le" in NFD
    "Lê"). The folded audit still counts mixed normalization forms.

    Every mode is a configuration of one pipeline (``_PIPELINES``). In each, a match never starts on, or ends
    before, a mark that survives the mode's normalization or a spacing mark (``_GLUE_CLASS``). A zero-width joiner or a
    variation selector right after a value blocks it only when it joins an emoji or a mark in the source
    (``_end_edge``): "Alice" matches before a joiner, an emoji value inside a joined sequence does not. A zero-width
    non-joiner, an emoji modifier or a Prepend character next to a value never blocks it. ``FOLDED`` also drops
    invisible format characters (``_DropIgnorables``), so "An\u00ada" matches "Ana"; a dropped zero-width space or word
    joiner still separates two words.

    ``CASELESS``: case folded and whitespace collapsed, whole words, nothing else normalized (no NFKD, no mark
    stripping, no ignorable dropping), so "Jose" does not match "José"; short codes keep their case as in ``FOLDED``.
    Its normalization is ``anonymizer.folds.value_key`` up to case (``test_folds`` checks it), except that it keeps
    the dotless ı apart from "i"; it is the literal test for the coverage judge's candidates.

    ``NARROW``: the value with its case, NFC and whitespace runs collapsed on both sides, whole words; nothing else
    folds (no marks stripped, no compatibility forms, no invisible characters dropped). For locating an augmenter value
    that ``EXACT`` misses only by normalization form or by the kind of space ("Lê" in NFD text, U+202F against a
    space). A zero-width space inside a value's spelling is not dropped, so "AnaLee" does not match "Ana\u200bLee".

    ``FOLDED``'s consumers: the Replace verifiers (``no_detected_value_added``, ``undetected_value_kept``) and
    Rewrite's ``rewrite_leftovers``, ``AnonymizerResult.leftovers()``, the measured leak count
    (``measurement/metrics/rewrite.py``), the display's map fallback for originals, ``unspanned_pairs`` in the detect
    step. ``EXACT`` also finds a substitute where Replace inserted it, in the display's map fallback."""

    EXACT = "exact"
    FOLDED = "folded"
    CASELESS = "caseless"
    NARROW = "narrow"


MatchKey = NewType("MatchKey", str)
"""A value's identity under one ``MatchMode`` (``Matcher.key``): what ``count_values`` groups by and
``Leftover.key`` holds. Its text depends on the mode and is not stable across modes or releases."""


@dataclass(frozen=True)
class Leftover:
    """One detected value of a row, as the leftover checks count it (``count_values``).

    ``value`` is the value counted, as first given. ``key`` (a ``MatchKey``) is its identity under the match mode that
    produced this ``Leftover``, and values with equal keys are counted as one. The key keeps case: in ``FOLDED``
    "Alice" and "alice" are separate entries, while "José" and "Jose", or " Alice " and "Alice", share a key. The
    key's text depends on the mode and is not stable across modes or releases; ``leftovers()`` uses ``FOLDED``. ``position`` is the entity a cause names (``e<position>``): the
    value's own detected span; else the first of the spans holding its matches, where a match's holder is the
    containing outermost span that starts last (``Spans.container_of``); else ``None`` (``e-``). ``label`` and
    ``span`` are that entity's, or ``None``. ``in_source`` counts the value's matches in the source,
    ``undetected_spans`` are those no detected span contains, and ``output_spans`` are its matches in the output.
    Holds record text: only ``format_cause`` may reach a check's cause.
    """

    position: int | None
    value: str
    key: MatchKey
    label: str | None
    span: Span | None
    in_source: int
    undetected_spans: Spans
    output_spans: Spans

    @property
    def detected(self) -> int:
        """D: the source matches that a detected span contains."""
        return self.in_source - len(self.undetected_spans)

    @property
    def in_output(self) -> int:
        """O: the value's matches in the output."""
        return len(self.output_spans)

    @property
    def over_bound(self) -> bool:
        """The check fails: the output holds the value more often than the source holds it outside the detected
        spans (O > N - D)."""
        return self.in_output > len(self.undetected_spans)

    @property
    def undetected_kept(self) -> bool:
        """The row is flagged: the output holds a value that the source also holds outside the detected spans."""
        return bool(self.undetected_spans) and bool(self.output_spans)


def count_values(
    source: str,
    entities: Sequence[tuple[Span | None, str]],
    output: str,
    values: Iterable[str] | None = None,
    *,
    mode: MatchMode,
    skip_output: Spans | None = None,
) -> tuple[Leftover, ...]:
    """Count each distinct value (default: the detected spans' source text), keyed by ``matcher(mode).key``, in
    ``source`` and ``output``, ordered by position, values with no position last.

    ``entities`` are the row's detected ``(span, label)`` pairs in position order (sorted by start), each span inside
    ``source``; an entity without a usable span has ``None`` and keeps its position. Every match start counts,
    overlapping matches included, and a match is detected when some detected span contains it. An output match inside
    a span of ``skip_output`` (where Replace wrote a label) is not counted.
    """
    pipeline = _PIPELINES[mode]
    usable = {i: span for i, (span, _) in enumerate(entities) if span is not None}
    detected = Spans(usable.values())
    position_of: dict[Span, int] = {}  # the first entity with each span
    own: dict[MatchKey, int] = {}  # the first entity whose text is each key
    for i, span in usable.items():
        position_of.setdefault(span, i)
        own.setdefault(pipeline.key(source[span.slice]), i)
    if values is None:
        values = [source[span.slice] for span in usable.values()]
    leftovers: list[Leftover] = []
    for key, found in pipeline.match(values, source, output).items():
        position = own.get(key)
        if position is None:
            containers = (detected.container_of(match) for match in found.source)
            position = min((position_of[c] for c in containers if c is not None), default=None)
        span, label = (None, None) if position is None else entities[position]
        leftover = Leftover(
            position=position,
            value=found.value,
            key=key,
            label=label,
            span=span,
            in_source=len(found.source),
            undetected_spans=detected.uncovered(found.source),
            output_spans=found.output
            if not skip_output
            else Spans(s for s in found.output if skip_output.container_of(s) is None),
        )
        leftovers.append(leftover)
    leftovers.sort(key=lambda x: (x.position is None, x.position or 0, x.key))
    return tuple(leftovers)


def occurrences(text: str, key: str) -> Iterator[int]:
    """Every start index of ``key`` in ``text``, in order, overlapping occurrences included ("aa" in "aaaa" starts at 0,
    1 and 2); an empty ``key`` starts at every index from 0 to ``len(text)``."""
    start = text.find(key)
    while start >= 0:
        yield start
        start = text.find(key, start + 1)


# Distinct short keys from which ``exact_spans`` uses one automaton pass instead of one search per key. Measured on 10k
# to 200k character texts: below 256 keys the per-key search was faster at every length and used less memory.
_AUTOMATON_MIN_KEYS = 256
# The longest needle the automaton takes. Its trie holds a node (a dict) per needle character, about 230 bytes each, so
# this caps the trie at ``_AUTOMATON_MAX_NEEDLE`` nodes per key; a longer key is searched on its own, with no memory
# that grows with its length.
_AUTOMATON_MAX_NEEDLE = 64


def exact_spans(text: str, values: Iterable[str]) -> dict[MatchKey, Spans]:
    """Each judged ``MatchMode.EXACT`` key of ``values`` and its matches in ``text``: the source spans of
    ``matcher(MatchMode.EXACT).match(values, text, "")``. A key longer than ``_AUTOMATON_MAX_NEEDLE`` is always searched
    on its own (``_KeyMatcher.spans``, a C-level ``str.find``), and so is every key when fewer than
    ``_AUTOMATON_MIN_KEYS`` short keys remain; otherwise one automaton pass over ``text`` finds the short keys
    (``Automaton``), a Python step per character of ``text`` and a trie node per needle character. Keys the matcher does
    not judge are left out."""
    pipeline = _PIPELINES[MatchMode.EXACT]
    matchers = list(_matchers({pipeline.key(value) for value in values}, pipeline).items())
    view = _View.identity(text)
    short = [(key, m) for key, m in matchers if len(m.needle) <= _AUTOMATON_MAX_NEEDLE]
    if len(short) < _AUTOMATON_MIN_KEYS:
        short = []
    found: dict[MatchKey, list[Span]] = {key: [] for key, _ in short}
    for start, index in Automaton(m.needle for _, m in short).starts(text) if short else ():
        key, key_matcher = short[index]
        if (span := key_matcher.at(view, _ViewIndex(start))) is not None:
            found[key].append(span)
    return {key: Spans(found[key]) if key in found else Spans(m.spans(view)) for key, m in matchers}


@dataclass(frozen=True)
class Found:
    """One key's matches: ``value`` is the key's first given form, ``source`` and ``output`` its matches there."""

    value: str
    source: Spans
    output: Spans


class Matcher(Protocol):
    """A backend for the value-occurrence rule (``matcher`` gives the one for a ``MatchMode``).

    Contract, which every backend keeps and ``test_value_matching`` checks per backend:

    - A backend searches for each value as given: callers pass values and texts unnormalized, never pre-folded.
    - ``key`` is the identity. Values with equal keys are one value, reported once under the first given form;
      ``count_values`` groups by this key. In ``FOLDED`` the key is ``normalized`` and keeps case, so "Alice",
      "alice" and "ALICE" are three values with the same matches.
    - ``judges(value)``: whether the backend can decide where ``value`` occurs. A blank key and a one-character key
      in an unspaced script cannot be judged; ``match`` leaves them out and a caller that must fail closed uses
      ``plain_outside``.
    - ``match`` returns, per judged key, every match as a span of the original ``source`` or ``output`` text,
      overlapping matches included; no span ends right before a character that glues to the one before it.
    """

    def key(self, value: str) -> MatchKey: ...

    def judges(self, value: str) -> bool: ...

    def match(self, given: Iterable[str], source: str, output: str) -> dict[MatchKey, Found]: ...


def matcher(mode: MatchMode) -> Matcher:
    """The backend for ``mode``."""
    return _PIPELINES[mode]


@dataclass(frozen=True)
class Location:
    """Where ``locate`` found a value: the tier that hit and every span it found there, never empty."""

    tier: LocateTier
    spans: Spans


def locate(text: str, value: str) -> Location | None:
    """Every occurrence of an augmenter ``value`` (stripped, non-empty) in ``text``, by the first tier that finds one;
    ``None`` when none does.

    1. ``exact``: ``MatchMode.EXACT``, overlaps included; a one-character value in an unspaced script by plain search,
       kept where both ends are cluster edges.
    2. ``word``: a value of two or more clusters, not in an unspaced script, that starts a word and ends on a cluster
       edge inside it, the rest of the word being one to three clusters and fewer than the value's; the span is the
       whole word ("Ann" in "Anna", not "Jon" in "Jonathan").
    3. ``narrow``: ``MatchMode.NARROW`` (case kept; NFC and whitespace runs folded).

    Every span starts and ends on a cluster edge.
    """
    exact = _exact_spans(text, value)
    if exact:
        return Location(LocateTier.exact, exact)
    word = _word_snap_spans(text, value)
    if word:
        return Location(LocateTier.word, word)
    narrow = Spans(s for f in matcher(MatchMode.NARROW).match([value], text, "").values() for s in f.source)
    return Location(LocateTier.narrow, narrow) if narrow else None


def _exact_spans(text: str, value: str) -> Spans:
    if len(value) == 1 and _unspaced(value):
        return Spans(
            Span(s, s + 1) for s in occurrences(text, value) if _cluster_edge(text, s) and _cluster_edge(text, s + 1)
        )
    return Spans(s for f in matcher(MatchMode.EXACT).match([value], text, "").values() for s in f.source)


def _clusters(text: str, start: int, end: int) -> int:
    """The cluster edges in ``(start, end]``: the number of clusters ``text[start:end]`` holds when ``start`` is an
    edge."""
    return sum(1 for k in range(start + 1, end + 1) if _cluster_edge(text, k))


def _word_snap_spans(text: str, value: str) -> Spans:
    if _unspaced(value[0]) and _unspaced(value[-1]):
        return Spans()
    size = _clusters(value, 0, len(value))
    if size < 2:
        return Spans()
    spans: list[Span] = []
    for start in occurrences(text, value):
        end = start + len(value)
        if start > 0 and _is_word_char(text, start - 1):
            continue
        if not (_cluster_edge(text, start) and _cluster_edge(text, end)):
            continue
        word_end = end
        while word_end < len(text) and not _word_edges(text, start, word_end):
            word_end += 1
        if not (_word_edges(text, start, word_end) and _cluster_edge(text, word_end)):
            continue
        rest = _clusters(text, end, word_end)
        if 1 <= rest <= 3 and rest < size:
            spans.append(Span(start, word_end))
    return Spans(spans)


_MAX_ATTACHED = 3  # the longest attached run, in clusters


def is_attached_occurrence(text: str, start: int, end: int) -> bool:
    """Whether ``text[start:end]``, an occurrence of a value, has a particle attached: a short run of word characters
    directly before it, after it (past any joiners), or both, as the prefix in "ודני" or the suffix in "Aysenin".

    All of these hold:

    - ``start`` and ``end`` are cluster edges, and the occurrence is not a whole word (that is ``MatchMode.EXACT``);
    - each attached run is one to three clusters, fewer clusters than the occurrence, and starts on a cluster edge,
      so "Jon" in "Jonathan" has none;
    - the occurrence holds two or more clusters and does not both start and end in a script written without spaces,
      where a value inside a word is not a separate word.

    The one rule for a value with an attached particle: the augmenter places such occurrences (``attached_spans``),
    and an advisory that flags them reads the same condition."""
    if start >= end or (_unspaced(text[start]) and _unspaced(text[end - 1])):
        return False
    if not (_cluster_edge(text, start) and _cluster_edge(text, end)) or _word_edges(text, start, end):
        return False
    size = _clusters(text, start, end)
    if size < 2:
        return False
    # Each side reads at most ``_MAX_ATTACHED + 1`` clusters: a longer run already fails, so the work per occurrence
    # stays bounded however long the word is.
    left, before = start, 0
    while left > 0 and _is_word_char(text, left - 1):
        if before > _MAX_ATTACHED:
            return False
        left -= 1
        before += _cluster_edge(text, left)
    if left < start and not _cluster_edge(text, left):
        return False
    after = end
    while after < len(text) and text[after] in _JOINERS:
        after += 1
    right, behind = after, _clusters(text, end, after)
    while right < len(text) and _is_word_char(text, right):
        if behind > _MAX_ATTACHED:
            return False
        right += 1
        behind += _cluster_edge(text, right)
    runs = [n for n in (before, behind if right > after else 0) if n]
    return bool(runs) and all(n <= _MAX_ATTACHED and n < size for n in runs)


def attached_spans(text: str, value: str) -> Spans:
    """Every occurrence of ``value`` in ``text`` that has a particle attached (``is_attached_occurrence``), each span
    over the value only, the particle left outside; whole-word occurrences are not included."""
    return Spans(
        Span(start, start + len(value))
        for start in occurrences(text, value)
        if is_attached_occurrence(text, start, start + len(value))
    )


def plain_outside(value: str, text: str, detected: Spans) -> Spans:
    """Every plain occurrence of ``value`` in ``text`` that no span of ``detected`` contains: the fail-closed search
    for a value the matcher does not judge."""
    size = len(value)
    return detected.uncovered(Span(start, start + size) for start in occurrences(text, value)) if value else Spans()


def entity_spans(source: str, entities: Iterable[EntitySchema]) -> list[tuple[Span | None, str]]:
    """``entities`` as ``count_values`` takes them: ``(span, label)`` in position order (sorted by start). An entity
    whose offsets are not a non-empty span of ``source`` holding its value has ``None``: it keeps its position but
    holds nothing."""

    def span_of(entity: EntitySchema) -> Span | None:
        span = entity.span_in(source)
        return span if span is not None and source[span.slice] == entity.value else None

    return [(span_of(e), e.label) for e in sorted(entities, key=lambda e: e.start_position)]


def format_cause(leftovers: Iterable[Leftover]) -> str:
    """``e<position>:N<n>,D<d>,O<o>`` for each leftover, in the given order, joined by ``;``, with ``e-`` for no
    position: positions and counts only, never record text."""
    return ";".join(
        f"e{'-' if x.position is None else x.position}:N{x.in_source},D{x.detected},O{x.in_output}" for x in leftovers
    )


# --- The matching pipeline ------------------------------------------------------------------------------------------
#
# Like ``tokenizers``: normalizer steps over an aligned string (every character keeps the index of the source
# character it came from), a segmentation step that says where a match may start or end, and a matcher. ``EXACT``
# and ``FOLDED`` are two configurations of the same pipeline (``_PIPELINES``), not branches. Each step has a plain
# form for keys (``text``, C-speed where ``unicodedata`` allows) and an aligned form for the texts searched
# (``aligned``); ``test_value_matching`` checks that the two agree. ASCII text skips the aligned forms: there every
# step but ``_CollapseWhitespace`` is the identity and casefolding is ``str.lower`` (``_Pipeline.views``), which
# ``test_ascii_views_agree_with_the_aligned_steps`` checks over every ASCII character, so a step that changes
# ASCII text fails that test until the shortcut accounts for it.

# Each character with the first and last index of the source characters it came from (the same index unless a step
# composes several source characters into one, as ``_Nfc`` does).
_Chars = list[tuple[str, int, int]]

# Three kinds of value that are all ``int`` or ``str`` at runtime and must not be mixed up. ``ty`` rejects one where
# another is expected; arithmetic gives a plain ``int`` back, so a computed index is wrapped where it is meant.
_SourceIndex = NewType("_SourceIndex", int)  # an index into the text a ``_View`` was made from
_ViewIndex = NewType("_ViewIndex", int)  # an index into a ``_View``'s normalized text


class _Step(Protocol):
    """A normalizer step: ``text`` for keys, ``aligned`` for the texts searched (the two agree, which
    ``test_value_matching`` checks)."""

    def text(self, text: str) -> str: ...

    def aligned(self, chars: _Chars) -> _Chars: ...


class _Nfkd:
    """NFKD (the identity on ASCII). Aligned: per character, then every run of combining marks put in canonical order
    with the source indexes carried along, which is what NFKD does to the whole string; inside a reordered run the
    indexes do not increase."""

    @staticmethod
    def text(text: str) -> str:
        return text if text.isascii() else unicodedata.normalize("NFKD", text)

    @staticmethod
    def aligned(chars: _Chars) -> _Chars:
        out = [(d, i, j) for c, i, j in chars for d in (unicodedata.normalize("NFKD", c) if not c.isascii() else c)]
        start = 0
        while start < len(out):
            if not unicodedata.combining(out[start][0]):
                start += 1
                continue
            end = start
            while end < len(out) and unicodedata.combining(out[end][0]):
                end += 1
            out[start:end] = sorted(out[start:end], key=lambda pair: unicodedata.combining(pair[0]))
            start = end
        return out


class _Nfc:
    """NFC (the identity on ASCII), for ``NARROW``. Aligned: per run of a starter and the characters that can compose
    with it (``_COMPOSES_BACK``), composed on its own, which is what NFC does to the whole
    string. A run that NFC leaves unchanged keeps its indexes; otherwise every character it composes
    to spans the whole run, so a span starts on the run's first source character and ends after its last
    mark."""

    @staticmethod
    def text(text: str) -> str:
        return text if text.isascii() else unicodedata.normalize("NFC", text)

    @staticmethod
    def aligned(chars: _Chars) -> _Chars:
        out: _Chars = []
        run: _Chars = []

        def flush() -> None:
            if not run:
                return
            spelled = "".join(c for c, _, _ in run)
            composed = unicodedata.normalize("NFC", spelled)
            if composed == spelled:
                out.extend((c, i, j) for c, (_, i, j) in zip(composed, run, strict=True))
            else:
                first, last = run[0][1], max(j for _, _, j in run)
                out.extend((c, first, last) for c in composed)
            run.clear()

        for char in chars:
            c = char[0]
            if not run or not (unicodedata.combining(c) or _COMPOSES_BACK.match(c)):
                flush()
            run.append(char)
        flush()
        return out


# Characters that can compose with the one before them (NFC_Quick_Check=Maybe): combining marks, Hangul vowel and
# trailing jamo, and the starters that close some Indic two-part vowels.
_COMPOSES_BACK = regex.compile(r"\p{NFC_Quick_Check=Maybe}")


class _DropIgnorables:
    """Drop invisible format characters (Unicode default-ignorable code points, as NFKC_Casefold does: soft hyphen,
    zero-width space, word joiner, bidi marks and isolates, BOM), so "An\u00ada" folds to "Ana". The zero-width joiner
    and non-joiner stay: they decide where a match may end (``_end_edge``) and, in Persian, where a word ends."""

    @staticmethod
    def text(text: str) -> str:
        return text if text.isascii() else _IGNORABLE.sub("", text)

    @staticmethod
    def aligned(chars: _Chars) -> _Chars:
        return [(c, i, j) for c, i, j in chars if c.isascii() or _IGNORABLE.match(c) is None]


_IGNORABLE = regex.compile(r"[\p{Default_Ignorable_Code_Point}--[\u200c\u200d]]", regex.V1)


# The scripts whose nonspacing marks ``FOLDED`` drops: accents on Latin, Greek and Cyrillic letters and the optional
# vowel points of Arabic and Hebrew. A mark after a letter of any other script (a Devanagari vowel sign or virama, a
# Thai vowel or tone mark, a kana voicing mark) is part of the spelling and stays. A mark after a Common or Inherited
# character, or at the start of the text, is dropped, as before.
_STRIPS_MARKS = regex.compile(
    r"[\p{sc=Latin}\p{sc=Greek}\p{sc=Cyrillic}\p{sc=Arabic}\p{sc=Hebrew}\p{sc=Common}\p{sc=Inherited}\p{sc=Unknown}]"
)
# The scripts whose nukta (canonical combining class 7) ``FOLDED`` drops as an accent, so "ज़" folds to "ज".
_DROPS_NUKTA = regex.compile(
    r"[\p{sc=Devanagari}\p{sc=Bengali}\p{sc=Gurmukhi}\p{sc=Gujarati}\p{sc=Oriya}\p{sc=Tamil}\p{sc=Telugu}"
    r"\p{sc=Kannada}\p{sc=Malayalam}]"
)


def _kept(chars: Iterable[str]) -> Iterator[bool]:
    """For each character, whether ``_StripMarks`` keeps it: all but a nonspacing mark (``Mn``) whose base, the last
    character before it that is not a mark, is in ``_STRIPS_MARKS``, and a nukta after a ``_DROPS_NUKTA`` base."""
    strips = True
    base = ""
    for c in chars:
        category = unicodedata.category(c)
        if category == "Mn":
            yield not (strips or (unicodedata.combining(c) == 7 and _DROPS_NUKTA.match(base) is not None))
            continue
        if category[0] != "M" and c not in "\u200c\u200d":  # a joiner leaves the base before it in place
            strips = c.isascii() or _STRIPS_MARKS.match(c) is not None
            base = c
        yield True


class _StripMarks:
    """Drop the nonspacing marks (``Mn``) of Latin, Greek, Cyrillic, Arabic and Hebrew letters (``_STRIPS_MARKS``) and
    the Indic nukta (``_DROPS_NUKTA``): accents and vowel points fold away; the vowel signs, viramas and tone marks of
    other scripts stay."""

    @staticmethod
    def text(text: str) -> str:
        return text if text.isascii() else "".join(c for c, keep in zip(text, _kept(text)) if keep)

    @staticmethod
    def aligned(chars: _Chars) -> _Chars:
        return [char for char, keep in zip(chars, _kept(char[0] for char in chars)) if keep]


class _CollapseWhitespace:
    """Every run of whitespace as one space, taking the index of the character after it; none at the edges."""

    @staticmethod
    def text(text: str) -> str:
        return " ".join(text.split())

    @staticmethod
    def aligned(chars: _Chars) -> _Chars:
        out: _Chars = []
        pending = False
        for c, i, j in chars:
            if c.isspace():
                pending = bool(out)
            else:
                if pending:
                    out.append((" ", i, i))
                    pending = False
                out.append((c, i, j))
        return out


def _casefold(chars: _Chars) -> _Chars:
    """``str.casefold`` per character; an expansion ("ß" to "ss") keeps the one source index."""
    return [(f, i, j) for c, i, j in chars for f in (c.casefold() if not c.isascii() else c.lower())]


# Characters that continue the cluster before them, so a match never starts on one or ends before one: combining
# marks (``\p{M}``, including Myanmar and other spacing marks whose UAX #29 class is Other), the UAX #29 SpacingMark
# class and the zero-width joiner. Other UAX #29 Extend characters (ZWNJ, emoji modifiers, tags) and Prepend characters
# do not glue: a value next to them still matches.
_GLUE_CLASS = r"[\p{M}\p{Grapheme_Cluster_Break=SpacingMark}\u200d]"
_GLUE = regex.compile(_GLUE_CLASS)
_CONTROL = regex.compile(
    r"[\p{Grapheme_Cluster_Break=Control}\p{Grapheme_Cluster_Break=CR}\p{Grapheme_Cluster_Break=LF}]"
)


def _cluster_edge(text: str, k: int) -> bool:
    """The segmentation step, at one position: whether a match may start or end at ``k``. No match starts on, or ends
    before, a ``_GLUE`` character, unless it follows a control (UAX #29 GB4); the end of the text is always an edge."""
    if k >= len(text):
        return True
    if text[k].isascii():  # no ASCII character glues
        return True
    if k > 0 and _CONTROL.match(text, k - 1):
        return True
    return _GLUE.match(text, k) is None


# A zero-width joiner or a text/emoji variation selector (VS15, VS16) right after a match blocks it only when it joins
# the character before it in the source: an emoji (a pictograph, a skin-tone modifier, a regional indicator), a virama
# or a variation selector. After a letter, or a letter with an accent ("Jose\u0301\u200d"), it joins nothing a reader
# sees, so a name stays matched ("Alice\u200d\U0001f469").
_JOINERS = frozenset("\u200d\ufe0e\ufe0f")
_JOIN_HOST = regex.compile(
    r"[\p{Extended_Pictographic}\p{Emoji_Modifier}\p{Regional_Indicator}"
    r"\p{Canonical_Combining_Class=Virama}\p{Variation_Selector}]"
)


def _end_edge(view: _View, k: _ViewIndex) -> bool:
    """Whether a match in ``view`` may end at ``k``: ``_cluster_edge``, except that a ``_JOINERS`` character there blocks
    only after a ``_JOIN_HOST`` character, decided on the source text (``FOLDED`` may have stripped the mark before a
    half-form joiner)."""
    text = view.text
    after: int = k
    if k < len(text) and text[k] in _JOINERS:
        j = view.source_index(k)
        if j > 0 and _JOIN_HOST.match(view.source, j - 1):
            return False
        while after < len(text) and text[after] in _JOINERS:  # past the joiners, the next character decides (a
            after += 1  # keycap's U+20E3 is an enclosing mark, so "1" in "1\ufe0f\u20e3" does not match)
    return _cluster_edge(text, after)


def _word_edges_at_breaks(view: _View, start: _ViewIndex, end: _ViewIndex) -> bool:
    """Whether ``view.text[start:end]`` is a whole word once a dropped zero-width space or word joiner counts as a
    word edge: ``_DropIgnorables`` removes them so a name split by one matches, but where one stood between two words
    it still separates them ("Ana\u200bLee" holds "Ana"). The word joiner is a format character, not a break, in UAX
    #29; ``_BREAKS`` treats it as a separator anyway, which keeps the base behaviour and only adds matches."""
    text = view.text

    def edge(inside: _ViewIndex, neighbour: _ViewIndex) -> bool:
        """No word character at ``neighbour``, or a dropped break in the source between it and ``inside``."""
        if not 0 <= neighbour < len(text) or not _WORD_CHAR.match(text, neighbour):
            return True
        return any(c in _BREAKS for c in view.source_between(inside, neighbour))

    after: int = end
    while after < len(text) and text[after] in _JOINERS:  # as ``_JOINED_WORD``: a word goes on past a joiner
        after += 1
    return edge(start, _ViewIndex(start - 1)) and edge(_ViewIndex(end - 1), _ViewIndex(after))


_BREAKS = frozenset("\u200b\u2060")


@dataclass(frozen=True)
class _View:
    """One normalized form of ``source``: ``text`` and ``origin``, the source index of each of its characters."""

    text: str
    origin: Sequence[_SourceIndex]
    source: str
    breaks: bool = False  # a ``_BREAKS`` character was dropped, so ``_word_edges_at_breaks`` can apply
    # The last source index of each character, where a step composed several into one (``_Nfc``); else ``origin``.
    origin_end: Sequence[_SourceIndex] | None = None

    @classmethod
    def identity(cls, text: str) -> _View:
        """``text`` as its own view: every character at its own index."""
        return cls(text, cast("Sequence[_SourceIndex]", range(len(text))), text)

    @classmethod
    def aligned(cls, chars: _Chars, source: str, breaks: bool) -> _View:
        """The view an aligned step list spells, each character carrying its source index."""
        text = "".join(c for c, _, _ in chars)
        origin = cast("list[_SourceIndex]", [i for _, i, _ in chars])
        ends = cast("list[_SourceIndex]", [j for _, _, j in chars])
        return cls(text, origin, source, breaks, None if ends == origin else ends)

    def candidates(self, needle: str) -> Iterator[_ViewIndex]:
        """Every start of ``needle`` in the view (``occurrences``), before any edge check."""
        return cast("Iterator[_ViewIndex]", occurrences(self.text, needle))

    def source_index(self, k: _ViewIndex) -> _SourceIndex:
        return self.origin[k]

    def source_between(self, i: _ViewIndex, k: _ViewIndex) -> str:
        """The source text strictly between the characters at ``i`` and ``k``, in either order."""
        a, b = sorted((self.origin[i], self.origin[k]))
        return self.source[a + 1 : b]

    def source_span(self, start: _ViewIndex, end: _ViewIndex) -> Span:
        """The source span ``self.text[start:end]`` came from."""
        covered = self.origin[start:end]  # canonical reordering can move marks across sources
        ends = covered if self.origin_end is None else self.origin_end[start:end]
        return Span(min(covered), max(ends) + 1)


class _Views(NamedTuple):
    """A text as a pipeline searches it."""

    cased: _View
    folded: _View  # the cased view again when the pipeline does not fold case


@dataclass(frozen=True)
class _Pipeline:
    """``normalizers`` applied in order to the text and to each value; ``fold_case`` adds a casefolded view, which a
    value matches in unless ``is_short_code``."""

    normalizers: tuple[_Step, ...]
    fold_case: bool

    def normalize(self, text: str) -> str:
        for step in self.normalizers:
            text = step.text(text)
        return text

    def key(self, value: str) -> MatchKey:
        """The identity of ``value`` (``Matcher.key``): the value normalized, less surrounding whitespace."""
        return MatchKey(self.normalize(value).strip())

    def judges(self, value: str) -> bool:
        """Whether ``match`` builds a matcher for ``value``'s key."""
        return bool(_matchers([self.key(value)], self))

    def match(self, given: Iterable[str], source: str, output: str) -> dict[MatchKey, Found]:
        """Each judged key's first given form and its matches in ``source`` and ``output`` (``Matcher``)."""
        first: dict[MatchKey, str] = {}
        for value in given:
            first.setdefault(self.key(value), value)
        matchers = _matchers(first, self)
        if not matchers:
            return {}
        source_views, output_views = self.views(source), self.views(output)
        return {
            key: Found(
                first[key],
                Spans(matcher.spans(matcher.view(source_views))),
                Spans(matcher.spans(matcher.view(output_views))),
            )
            for key, matcher in matchers.items()
        }

    def views(self, text: str) -> _Views:
        """``text`` as this pipeline searches it: normalized, cased and casefolded, each character with its source
        index."""
        if not self.normalizers and not self.fold_case:
            view = _View.identity(text)  # nothing to align
            return _Views(view, view)
        ascii_text = text.isascii()
        if ascii_text:  # every step but whitespace collapsing is the identity, and casefold is lower: no per-char loop
            collapse = any(isinstance(step, _CollapseWhitespace) for step in self.normalizers)
            cased = _collapsed_ascii(text) if collapse else _View.identity(text)
            if not self.fold_case:
                return _Views(cased, cased)
            return _Views(cased, _View(cased.text.lower(), cased.origin, text))
        chars: _Chars = [(c, i, i) for i, c in enumerate(text)]
        for step in self.normalizers:
            chars = step.aligned(chars)
        breaks = any(c in _BREAKS for c in text) and any(isinstance(s, _DropIgnorables) for s in self.normalizers)
        cased = _View.aligned(chars, text, breaks)
        if not self.fold_case:
            return _Views(cased, cased)
        return _Views(cased, _View.aligned(_casefold(chars), text, breaks))


_ASCII_RUN = regex.compile(r"[^\t\n\x0b\x0c\r\x1c-\x1f ]+")  # the ASCII characters ``str.isspace`` rejects


def _collapsed_ascii(text: str) -> _View:
    """``_CollapseWhitespace.aligned`` for ASCII text, run by run: each run of non-space characters keeps its indexes,
    and the space between two runs takes the index of the character after it."""
    parts: list[str] = []
    origin: list[int] = []
    for m in _ASCII_RUN.finditer(text):
        if parts:
            origin.append(m.start())
        parts.append(m.group())
        origin.extend(range(m.start(), m.end()))
    return _View(" ".join(parts), cast("list[_SourceIndex]", origin), text)


def _pipeline(mode: MatchMode) -> _Pipeline:
    """The pipeline for ``mode``; a new ``MatchMode`` fails ``ty`` here until it has one."""
    match mode:
        case MatchMode.EXACT:
            return _Pipeline(normalizers=(), fold_case=False)
        case MatchMode.FOLDED:
            steps = (_Nfkd(), _DropIgnorables(), _StripMarks(), _CollapseWhitespace())
            return _Pipeline(normalizers=steps, fold_case=True)
        case MatchMode.CASELESS:
            return _Pipeline(normalizers=(_CollapseWhitespace(),), fold_case=True)
        case MatchMode.NARROW:
            return _Pipeline(normalizers=(_Nfc(), _CollapseWhitespace()), fold_case=False)
        case _:
            assert_never(mode)


_PIPELINES = {mode: _pipeline(mode) for mode in MatchMode}

# A word character for the whole-word rule: a letter, a mark or a number (the underscore is a boundary, so "Emma"
# matches in "emma_kovacs"). Marks count, so a word goes on through a combining mark (WB4) and "Le" does not end
# inside NFD "Lê".
_WORD = r"(?:(?![\ufe0e\ufe0f])[\p{L}\p{M}\p{N}])"
_WORD_CHAR = regex.compile(_WORD)
_JOINED_WORD = (
    r"[\u200d\ufe0e\ufe0f]*+[\p{L}\p{M}\p{N}]"  # a word that goes on past a joiner or selector ("Alice\ufe0fb")
)


def _is_word_char(text: str, k: int) -> bool:
    c = text[k]
    return c.isalnum() if c.isascii() else _WORD_CHAR.match(text, k) is not None


def _word_edges(text: str, start: int, end: int) -> bool:
    """Whether ``text[start:end]`` is a whole word: ``(?<!_WORD)`` holds at ``start`` and ``(?!_JOINED_WORD)`` at
    ``end``, tested on the neighbouring characters."""
    if start > 0 and _is_word_char(text, start - 1):
        return False
    while end < len(text) and text[end] in _JOINERS:
        end += 1
    return end >= len(text) or not _is_word_char(text, end)


class _Boundary(StrEnum):
    """What must surround a match besides the cluster edges."""

    # No letter, mark or number directly before the match, or after it past any joiners and variation selectors
    # (``_word_edges``); a dropped zero-width space or word joiner also counts as an edge (``_word_edges_at_breaks``).
    WHOLE_WORD = auto()
    SUBSTRING = auto()  # nothing: a key in a script written without spaces matches inside a word


def _boundary(needle: str) -> _Boundary | None:
    """The boundary a needle is matched with; ``None`` for a one-character key in an unspaced script, which gets no
    matcher."""
    if not (_unspaced(needle[0]) and _unspaced(needle[-1])):
        return _Boundary.WHOLE_WORD
    return _Boundary.SUBSTRING if len(needle) >= 2 else None


def _term_ranges(text: str) -> Iterator[tuple[int, int]]:
    """Spans of nonblank terms that the matcher could find in this spelling.

    Retain the original characters for a separate identity check. Use the same word,
    cluster and unspaced-script edges as a literal matcher. A consumer can stop early
    without constructing every pair of boundaries for a many-word alternative.
    """
    view = _View.identity(text)
    words: list[int] = []
    unspaced: list[int] = []
    for i, char in enumerate(text):
        if char.isspace():
            continue
        loose = not char.isascii() and _unspaced(char)
        if _cluster_edge(text, i):
            if _word_edges(text, i, len(text)):
                words.append(i)
            if loose:
                unspaced.append(i)
        end = i + 1
        if not _end_edge(view, _ViewIndex(end)):
            continue
        if loose:
            for start in unspaced:
                if start < i:  # One character in an unspaced script is not judged.
                    yield start, end
        if _word_edges(text, 0, end):
            for start in words:
                if not (loose and _unspaced(text[start])):
                    yield start, end


@dataclass(frozen=True)
class _KeyMatcher:
    """One key as the pipeline matches it."""

    needle: str  # the key as searched: casefolded unless ``cased``
    cased: bool  # searched in the cased view: ``is_short_code``, or a pipeline that does not fold case
    boundary: _Boundary

    def view(self, views: _Views) -> _View:
        return views.cased if self.cased else views.folded

    def spans(self, view: _View) -> Iterator[Span]:
        """Every match in ``view``, overlapping ones included, as a span of the original text (``at`` on each
        candidate)."""
        for start in view.candidates(self.needle):
            if (span := self.at(view, start)) is not None:
                yield span

    def at(self, view: _View, start: _ViewIndex) -> Span | None:
        """The match of the needle found at ``start`` in ``view``, as a span of the original text, or ``None``: a
        candidate is a match when it meets the boundary and starts and ends on cluster edges."""
        text = view.text
        end = _ViewIndex(start + len(self.needle))
        if self.whole_word() and not (
            _word_edges(text, start, end) or (view.breaks and _word_edges_at_breaks(view, start, end))
        ):
            return None
        if _cluster_edge(text, start) and _end_edge(view, end):
            return view.source_span(start, end)
        return None

    def whole_word(self) -> bool:
        """Whether a match needs word edges on both sides."""
        match self.boundary:
            case _Boundary.WHOLE_WORD:
                return True
            case _Boundary.SUBSTRING:
                return False
            case _:
                assert_never(self.boundary)


def _folded_needle(key: MatchKey) -> str:
    """The caseless needle for ``key``, already ``pipeline.key``: the matcher's (``_matchers``) and the index's
    (``FoldedValues``), so the two agree."""
    return key.casefold()


def _matchers(keys: Iterable[MatchKey], pipeline: _Pipeline) -> dict[MatchKey, _KeyMatcher]:
    """One matcher per distinct key, each already ``pipeline.key`` (normalizing is not idempotent: a dropped mark can
    leave marks out of canonical order, so a key is normalized once); a blank key and a one-character unspaced key get
    none. The short-code rule picks the cased view; ``_boundary`` picks the word-edge rule."""
    matchers: dict[MatchKey, _KeyMatcher] = {}
    for key in set(keys) - {""}:
        cased = not pipeline.fold_case or is_short_code(key)
        needle = key if cased else _folded_needle(key)
        boundary = _boundary(needle)
        if boundary is not None:
            matchers[key] = _KeyMatcher(needle, cased, boundary)
    return matchers


def normalized(text: str) -> str:
    """NFKD with accents, vowel points and the Indic nukta dropped (``_StripMarks``) and whitespace collapsed: the
    ``FOLDED`` normalizers."""
    return _PIPELINES[MatchMode.FOLDED].normalize(text)


# Scripts written without spaces between words: Han, Hiragana, Katakana, Thai, Lao, Khmer, Myanmar.
_UNSPACED = (
    (0x0E00, 0x0EFF),
    (0x1000, 0x109F),
    (0x1780, 0x17FF),
    (0x19E0, 0x19FF),
    (0x3040, 0x30FF),
    (0x31F0, 0x31FF),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xA9E0, 0xA9FF),
    (0xAA60, 0xAA7F),
    (0xF900, 0xFAFF),
    (0x20000, 0x323AF),
)


def _unspaced(char: str) -> bool:
    return any(low <= ord(char) <= high for low, high in _UNSPACED)


def is_short_code(value: str) -> bool:
    """A value of at most three characters, all uppercase (an ID, a state code): ``FOLDED`` matches it with its
    case, so "ID" does not match "id"."""
    return len(value) <= 3 and value.isupper()


# --- Word runs and a set of values searched together -----------------------------------------------------------------

_RUN = regex.compile(_WORD + "+")
_HAN = regex.compile(r"\p{Han}+")


def _runs(text: str) -> list[str]:
    return [m.group() for m in _RUN.finditer(text)]


def word_runs(value: str) -> int:
    """How many words ``value`` has under the ``FOLDED`` whole-word rule: the maximal runs of ``_WORD`` characters (a
    letter, mark or number; an underscore, hyphen or apostrophe separates) in its ``FOLDED`` key, with a run of three
    or more Han characters counted as two (a family and a given name written without a space). "Ruiz-Castillo",
    "J. Smith", "山田太郎" and "マイケル・ジョーダン" have two; "太郎" and "マイケル" one."""
    key = _PIPELINES[MatchMode.FOLDED].key(value)
    return sum(2 if len(run) >= 3 and _HAN.fullmatch(run) else 1 for run in _runs(key))


class FoldedValues:
    """A set of values searched together under ``MatchMode.FOLDED``: ``holds(text)`` says whether any of them occurs
    in ``text`` exactly as ``count_values(..., mode=MatchMode.FOLDED)`` would count it.

    A value is indexed by its folded key's word runs, or, when the key holds an unspaced-script character or no word
    character at all ("****"), by the folded key itself. ``holds`` looks up every window of the text's word runs up to
    the longest indexed run tuple, and every substring of the folded text at each length of the second index; each hit is
    confirmed with the ``FOLDED`` matcher. A text with a zero-width space or word joiner (dropped by the fold, but a
    word edge for the matcher) is instead searched by every substring at each length of any value's folded key. The
    cost of ``holds`` grows with the text's length times the square of the longest run tuple, plus the text's length
    times the number of distinct key lengths when it holds such a character, not with the number of values."""

    def __init__(self, values: Iterable[str]) -> None:
        pipeline = _PIPELINES[MatchMode.FOLDED]
        self.values: tuple[str, ...] = tuple(dict.fromkeys(v for v in values if pipeline.judges(v)))
        self._windows: dict[tuple[str, ...], list[str]] = {}
        self._needles: dict[str, list[str]] = {}
        self._keys: dict[str, list[str]] = {}  # every value by its folded key, for a text with a dropped word break
        for value in self.values:
            # The matcher's needle: the key normalized once, since normalizing is not idempotent.
            folded = _folded_needle(pipeline.key(value))
            self._keys.setdefault(folded, []).append(value)
            runs = tuple(_runs(folded))
            if not runs or any(_unspaced(c) for c in folded):
                self._needles.setdefault(folded, []).append(value)
            else:
                self._windows.setdefault(runs, []).append(value)
        self._widest = max(map(len, self._windows), default=0)
        self._lengths = sorted({len(needle) for needle in self._needles})
        self._key_lengths = sorted({len(key) for key in self._keys})

    def __bool__(self) -> bool:
        return bool(self.values)

    def holds(self, text: str) -> bool:
        """Whether some value occurs in ``text`` as a whole word, case and accents folded (``MatchMode.FOLDED``)."""
        return bool(self.held(text))

    def held(self, text: str) -> tuple[str, ...]:
        """The values that occur in ``text`` as whole words, case and accents folded (``MatchMode.FOLDED``), in
        ``values`` order: one fold of ``text`` and one match over the indexed candidates, whatever the number of
        values."""
        if not self.values:
            return ()
        pipeline = _PIPELINES[MatchMode.FOLDED]
        folded = pipeline.views(text).folded.text
        candidates: list[str] = []
        if any(c in _BREAKS for c in text):  # a dropped break is a word edge the folded text no longer shows
            candidates.extend(_substrings(folded, self._keys, self._key_lengths))
        else:
            runs = _runs(folded)
            for start in range(len(runs)):
                for end in range(start + 1, min(start + self._widest, len(runs)) + 1):
                    candidates.extend(self._windows.get(tuple(runs[start:end]), ()))
            candidates.extend(_substrings(folded, self._needles, self._lengths))
        if not candidates:
            return ()
        hits = {key for key, found in pipeline.match(dict.fromkeys(candidates), text, "").items() if found.source}
        named = set(candidates)
        return tuple(value for value in self.values if value in named and pipeline.key(value) in hits)


def _substrings(text: str, index: dict[str, list[str]], lengths: Sequence[int]) -> Iterator[str]:
    """The values ``index`` holds under each substring of ``text`` of one of ``lengths``."""
    for size in lengths:
        for start in range(len(text) - size + 1):
            yield from index.get(text[start : start + size], ())


# --- A candidate searched in texts, outside the spans excluded in each ------------------------------------------------


class TextOccurrences:
    """Texts, each with spans excluded, in which a candidate value is searched under ``MatchMode.FOLDED``, the whole-word
    rule of ``count_values`` and of the ``undetected_value_kept`` advisory: ``outside(candidate)`` says whether the
    candidate occurs in some text where no excluded span of that text contains the match.

    Each text is folded once; each distinct key is matched once and remembered. A candidate the matcher cannot judge (a
    blank key, or one unspaced-script character) occurs nowhere: there is no raw-substring fallback."""

    def __init__(self, texts: Iterable[tuple[str, Iterable[Span]]]) -> None:
        pipeline = _PIPELINES[MatchMode.FOLDED]
        self._texts = tuple((pipeline.views(text), Spans(excluded)) for text, excluded in texts if text)
        self._seen: dict[MatchKey, bool] = {}

    def __bool__(self) -> bool:
        return bool(self._texts)

    def outside(self, candidate: str) -> bool:
        """Whether ``candidate`` occurs, as a whole word with case and accents folded, in some text outside every span
        excluded from that text."""
        if not self._texts:
            return False
        pipeline = _PIPELINES[MatchMode.FOLDED]
        key = pipeline.key(candidate)
        if key not in self._seen:
            matchers = _matchers([key], pipeline)
            found = False
            if key in matchers:
                matcher = matchers[key]
                found = any(excluded.uncovered(matcher.spans(matcher.view(views))) for views, excluded in self._texts)
            self._seen[key] = found
        return self._seen[key]


def occurs_outside(candidate: str, texts: Iterable[tuple[str, Iterable[Span]]]) -> bool:
    """Whether ``candidate`` occurs in one of ``texts`` outside every span excluded from it (``TextOccurrences``): the
    one rule for refusing a substitute that a text already holds, for a Record's own text (its detected spans
    excluded) and for a text no detection covers (nothing excluded)."""
    return TextOccurrences(texts).outside(candidate)
