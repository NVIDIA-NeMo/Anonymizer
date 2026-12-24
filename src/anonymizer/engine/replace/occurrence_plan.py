# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Occurrence-addressed Substitute: carry each mention's assignment to its edit, and check that it landed there.

Bind identities before grouping mentions into slots. ``OccurrencePlan`` selects one request owner
per uncovered slot and tracks answer origins across fields. Record and Session settlement apply
their own fallback rules. The verifier checks rendered edits against each mention and assignment.

The rules a use must meet, named once here and by these names below:

- the by-value rule: only an unbound mention in session scope reads a by-value slot; a by-value use of any other
  mention is refused (``by_value_use``);
- the originals rule: a substitute never folds to a value of its record (its mentions' text, and the values ``listed``
  for it, such as a value collapsed into a longer span that also occurs elsewhere, which the pair fold reads from the by-value view), nor, for a proposal or fallback, to an
  original the Session holds (``original_value``);
- the call-identifier rule: a substitute, other than a placeholder the route minted, never holds as a whole word,
  case and accents folded, a value of the call's identifier set (``LlmReplaceWorkflow``'s ``_call_identifiers``,
  searched by ``FoldedValues``), so no record is given another record's full name or identifier
  (``foreign_identifier``);
- the reserved-substitute rule: a substitute the Session holds for another subject or value is not taken
  (``held_elsewhere``);
- the distinct-substitute rule: two slots of one call do not take one substitute, unless they are one subject and
  value, or two unbound values in record scope, as ``_may_share`` says (``substitute_taken``);
- the adjacent-identifier rule: no identifier is spelled across a placed edit in the output, and no rendered
  first-name/last-name pair is an original the Session holds (``identifier_in_output``). It is a finding of ``check`` on a rendered candidate, not an Unresolved state set by
  ``plan_uses``; ``adjacent_refusals`` is how the record-mode route meets it: when substitutes side by side, or a
  substitute beside kept text, spell a call identifier, the last slot under the match takes a placeholder, and the
  Record is rendered again until no such match is left.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, TypeVar

from anonymizer.engine.detection.views import ViewRange
from anonymizer.engine.edits import Conflicting, Edit, Edits, problems
from anonymizer.engine.graph_core.authoring import Datum, Identity, Mention, Record
from anonymizer.engine.graph_core.session import BY_VALUE, HeldAssignment, SessionView, Slot, SubjectKey, normalize
from anonymizer.engine.replace.substitute_text import _UNICODE_SPACE_TRANSLATION, _label_token, _recase
from anonymizer.engine.spans import Span
from anonymizer.engine.value_matching import FoldedValues, MatchMode, TextOccurrences, count_values
from anonymizer.folds import label_key

Scope = Literal["record", "call", "session"]  # how far an unbound mention's slot reaches
# How an unbound mention's slot is keyed: "value" ignores its label, so one value under two labels is one slot;
# "label" keeps the label, as the pair request does.
Key = Literal["value", "label"]
# fallback: a record's own proposal for a held slot; placeholder: a token the route minted for a refused slot
# The pool can replace a refused proposal or a refused fallback. It has the same guards and its own provenance.
Basis = Literal["proposal", "held", "by_value", "fallback", "pool", "pool_fallback", "placeholder"]
_PROPOSALS = ("proposal", "pool")
_FALLBACKS = ("fallback", "pool_fallback")
_CANDIDATES = (*_PROPOSALS, *_FALLBACKS)
Use = tuple[Slot, str, Basis]  # (slot, value rendered for the mention, basis)
Entry = tuple[Slot, tuple[Mention, ...], str]  # (slot, its mentions in the record, the spelling shown)
Finding = tuple[str, Mention | None]
K = TypeVar("K", bound=Hashable)

SCOPES: frozenset[str] = frozenset({"record", "call", "session"})

# Whether two unbound values of one Record, in record scope, may take one substitute, as the pair request's record mode
# allows ("Jordan met Taylor" may become "Casey met Casey"). This constant is the rule's one place; ``_may_share`` reads
# it. With False, the later value's use is refused (``substitute_taken``) and the record-mode route gives it a
# placeholder. Record-scope values of different Records never meet, whatever this says.
RECORD_VALUES_MAY_SHARE = True


@dataclass(frozen=True)
class Binding:
    """How one mention relates to the caller's identity declarations.

    ``bound``: an identity covers the mention, and ``subject`` is its subject. ``unbound``: no identity touches it,
    and ``scope`` says how far its by-value slot reaches. ``unresolved``: association failed for the given ``reason``.
    A ``record`` on an unresolved mention extends the refusal to its siblings. A plain status and subject
    pair would allow a bound mention with no subject. A ``subject or None`` map would merge unbound with unresolved.
    """

    status: Literal["bound", "unbound", "unresolved"]
    subject: SubjectKey | None = None
    scope: Scope | None = None
    reason: str = ""
    case_copy: bool = False  # an upper-case repeat that shares its source spelling's answer
    record: Record | None = None

    def __post_init__(self) -> None:
        valid = {
            "bound": isinstance(self.subject, SubjectKey) and self.scope is None and not self.reason,
            "unbound": self.subject is None and self.scope in SCOPES and not self.reason,
            "unresolved": self.subject is None and self.scope is None and bool(self.reason),
        }
        if not valid.get(self.status, False):
            raise ValueError(f"Invalid binding: status={self.status!r}, scope={self.scope!r}")


@dataclass(frozen=True)
class ProposalRequest:
    """One record's request for substitutes: one entry per slot, under an alias (``c1``, ``c2``...).

    ``request_id`` and ``attempt`` cross the model call and come back on the response, so an answer to another
    request or an earlier attempt binds nothing. Mentions and positions stay host-side; a mention belongs to at most
    one entry. ``held`` names the entries of slots the Session view already answers: their answer is optional, and
    is used only as the record's fallback when the held substitute is refused there.
    """

    request_id: str
    attempt: int
    target: Datum
    entries: Mapping[str, Entry]
    held: frozenset[str] = frozenset()
    # A partial retry must not make a homonym unique. The full inventory stays on the host.
    echo_entries: Mapping[str, Entry] | None = field(default=None, repr=False, kw_only=True)
    source_order_echoes: bool = field(default=False, kw_only=True)
    # A retry or redraw cannot expand a prior bounded read into the full target.
    windowed: frozenset[str] = field(default=frozenset(), kw_only=True, compare=False)
    # When adjacent owners shared one read, their subsets stay on that exact read.
    shared_view: ViewRange | None = field(default=None, kw_only=True, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "entries", MappingProxyType(dict(self.entries)))
        object.__setattr__(self, "held", frozenset(self.held))
        if self.echo_entries is not None:
            object.__setattr__(self, "echo_entries", MappingProxyType(dict(self.echo_entries)))
        if not self.held <= self.entries.keys():
            raise ValueError(f"Held aliases are not entries: {sorted(self.held - self.entries.keys())!r}")
        seen: set[Mention] = set()
        for alias, (_, mentions, _) in self.entries.items():
            for mention in mentions:
                if mention in seen or mention.datum != self.target:
                    raise ValueError(f"Entry {alias!r} holds a mention of another entry or another target")
                seen.add(mention)

    def subset(self, aliases: Iterable[str], attempt: int) -> ProposalRequest:
        """Ask only for these aliases while resolving echoes against the original request."""
        entries = {alias: self.entries[alias] for alias in aliases}
        return ProposalRequest(
            self.request_id,
            attempt,
            self.target,
            entries,
            self.held.intersection(entries),
            echo_entries=self.echo_entries if self.echo_entries is not None else self.entries,
            source_order_echoes=self.source_order_echoes,
            windowed=self.windowed.intersection(entries),
            shared_view=self.shared_view,
        )

    def lines(self) -> list[dict[str, object]]:
        """The entries as the model sees them: alias, shown spelling, every label of the slot's mentions, and
        ``held: True`` on a held entry."""
        return [
            {
                "id": alias,
                "value": shown,
                "labels": list(dict.fromkeys(m.label for m in mentions)),
                **({"held": True} if alias in self.held else {}),
            }
            for alias, (_, mentions, shown) in self.entries.items()
        ]


def first_label(mentions: Sequence[Mention]) -> str:
    """The label a slot reports for its placeholder and fallback: its first mention's label.

    ``mentions`` is one Record's mentions, in any order, or mentions in target order and then by position. The first
    mention is the earliest by position among the mentions of the first Record given, so a later Record's mention never
    wins by starting earlier in its own text. ``ValueError`` when ``mentions`` is empty.
    """
    if not mentions:
        raise ValueError("A slot has at least one mention")
    record = mentions[0].datum
    return min((m for m in mentions if m.datum == record), key=lambda m: m.span.start).label


def mention_text(mention: Mention) -> str:
    """The mention's text, sliced from its datum."""
    return mention.datum.text[mention.span.slice]


def bind(
    mentions: Iterable[Mention],
    identities: Iterable[Identity],
    scope: Scope,
    *,
    record_of: Callable[[Datum], Record] | None = None,
) -> dict[Mention, Binding]:
    """Each mention's ``Binding``, before any grouping by value.

    Overlapping identities of different subjects are rejected by the graph, so every identity covering a mention has
    one subject.
    """
    if scope not in SCOPES:
        raise ValueError(f"Unsupported scope: {scope!r}")
    declared: dict[Datum, list[Identity]] = {}
    for declaration in identities:
        declared.setdefault(declaration.target, []).append(declaration)
    bindings: dict[Mention, Binding] = {}
    for m in mentions:
        touching = [i for i in declared.get(m.datum, ()) if i.span.overlaps(m.span)]
        covering = next((i for i in touching if i.covers(m)), None)
        if covering is not None:
            bindings[m] = Binding("bound", subject=covering.subject)
        elif touching:
            bindings[m] = Binding("unresolved", reason="straddles_declaration")
        else:
            record = record_of(m.datum) if record_of is not None and scope == "record" else None
            bindings[m] = Binding("unbound", scope=scope, record=record)
    return bindings


def slot_of(mention: Mention, binding: Binding, key: Key = "value") -> Slot | None:
    """The Session slot a mention's use is keyed by, or None for an unresolved mention.

    Bound: ``(subject, label, folded text)``. Unbound: ``(BY_VALUE, "", folded text)`` keyed by value, or with the
    label keyed by label. The group and the Session lookup read this one slot, so they cannot differ.
    """
    value = normalize(mention_text(mention))
    if binding.status == "bound" and binding.subject is not None:
        return (binding.subject, label_key(mention.label), value)
    if binding.status == "unbound":
        return (BY_VALUE, "" if key == "value" else mention.label, value)
    return None


@dataclass(repr=False)
class SessionReads:
    """Assignments read once, in source order, before building any generation requests.

    The membership indexes belong to the original immutable view. A missing read is an
    error during settlement or verification, never a fresh lookup after transport.
    """

    view: SessionView
    assignments: dict[Slot, HeldAssignment | None] = field(default_factory=dict)

    def lookup(self, slot: Slot) -> str | None:
        entry = self.assignments[slot]
        return entry.value if entry else None

    def is_original(self, value: str) -> bool:
        return self.view.is_original(value)

    def assigned_to_other_value(self, value: str, slot: Slot) -> bool:
        return self.view.assigned_to_other_value(value, slot)


def _group_slots(
    target: Datum,
    mentions: Iterable[Mention],
    bindings: Mapping[Mention, Binding],
    key: Key,
) -> dict[Slot, list[Mention]]:
    """One ordered inventory for eligibility, owner selection, transport and settlement."""
    grouped: dict[Slot, list[Mention]] = {}
    for m in sorted((m for m in mentions if m.datum == target), key=lambda m: m.span.start):
        slot = slot_of(m, bindings[m], key)
        if slot is not None:
            grouped.setdefault(slot, []).append(m)
    return grouped


def build_request(
    request_id: str,
    attempt: int,
    target: Datum,
    mentions: Iterable[Mention],
    bindings: Mapping[Mention, Binding],
    *,
    key: Key = "value",
    view: SessionView | SessionReads | None = None,
    include: Collection[Slot] | None = None,
    stable: bool = False,
) -> ProposalRequest:
    """``target``'s request: one entry per slot of its mentions, in order of each slot's first mention.

    The entry shows the slot's earliest spelling excluding upper-case copies. A slot the view already answers
    keeps its entry, marked held.
    """
    grouped = _group_slots(target, mentions, bindings, key)
    return _request(request_id, attempt, target, grouped, bindings, include, stable, view)


def _request(
    request_id: str,
    attempt: int,
    target: Datum,
    grouped: Mapping[Slot, Sequence[Mention]],
    bindings: Mapping[Mention, Binding],
    include: Collection[Slot] | None,
    stable: bool,
    view: SessionView | SessionReads | None = None,
) -> ProposalRequest:
    entries = {}
    held = set()
    for i, (slot, ms) in enumerate(grouped.items(), 1):
        alias = f"c{i}"
        shown = next((m for m in ms if not bindings[m].case_copy), ms[0])
        entries[alias] = (slot, tuple(ms), mention_text(shown))
        if view is not None and any(_held(view, bindings[m], slot) is not None for m in ms):
            held.add(alias)
    if include is not None:
        # Resolve echoes against all homonyms, even those covered without a request.
        selected = {alias: entry for alias, entry in entries.items() if entry[0] in include}
        return ProposalRequest(request_id, attempt, target, selected, echo_entries=entries, source_order_echoes=stable)
    return ProposalRequest(request_id, attempt, target, entries, frozenset(held))


def match_answers(request: ProposalRequest, response: object) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """The substitute answered for each alias, and the problems found as ``(kind, alias)``.

    A response for another request or attempt is ``stale`` and binds nothing. ``replacements`` missing or null is no
    answer; any other non-list, an item that is not a mapping, or an item whose ``synthetic`` is not a non-empty
    string with a non-space character is ``invalid_answer``. An answer whose ``id`` is a non-empty string binds that
    alias; an unknown alias is counted and ignored. An alias answered twice with the same synthetic binds it; with
    different synthetics it is a ``duplicate`` and binds nothing. Any other answer (no id,
    or an empty, null or non-string one) is an echo of ``(original, label)`` when both are strings, and
    ``invalid_answer`` otherwise. An echo binds only when exactly one entry, bound or
    unbound, has a mention with that pair, matched as the pair request's filter does: exactly, or else with U+00A0, U+2009 and
    U+202F read as a space when that gives one pair the response did not also echo exactly. The first echo to reach an
    entry wins; later ones are ``ignored_echo``. Every entry left without an answer is ``missing``, except a held
    entry, whose answer is optional.
    """
    if (
        not isinstance(response, Mapping)
        or response.get("request_id") != request.request_id
        or response.get("attempt") != request.attempt
    ):
        return {}, [("stale", "")]
    found: list[tuple[str, str]] = []
    answers: dict[str, str] = {}
    given: dict[str, set[str]] = {}
    echoes: list[tuple[str, str, str]] = []
    items = response.get("replacements")
    if items is not None and not isinstance(items, list):
        found.append(("invalid_answer", ""))
    for item in items if isinstance(items, list) else ():
        synthetic = item.get("synthetic") if isinstance(item, Mapping) else None
        if not isinstance(item, Mapping) or not isinstance(synthetic, str) or not synthetic.strip():
            found.append(("invalid_answer", ""))
        elif isinstance(alias := item.get("id"), str) and alias:
            if alias not in request.entries:
                found.append(("unknown_alias", alias))
                continue
            given.setdefault(alias, set()).add(synthetic)
            answers.setdefault(alias, synthetic)
        elif isinstance(original := item.get("original"), str) and isinstance(label := item.get("label"), str):
            echoes.append((original, label, synthetic))
        else:
            found.append(("invalid_answer", ""))
    duplicates = {alias for alias, synthetics in given.items() if len(synthetics) > 1}
    for alias in duplicates:
        found.append(("duplicate", alias))
        del answers[alias]
    pairs: dict[tuple[str, str], list[str]] = {}
    inventory = request.echo_entries if request.echo_entries is not None else request.entries
    for alias, (_, mentions, _) in inventory.items():
        for pair in dict.fromkeys((mention_text(m), m.label) for m in mentions):
            pairs.setdefault(pair, []).append(alias)
    echoed = {(original, label) for original, label, _ in echoes}
    folded: dict[tuple[str, str], set[str]] = {}
    if request.source_order_echoes:
        # The stable pair reader accepted equivalent whitespace and case, with the
        # same label. A folded echo still has to identify exactly one alias in the
        # complete inventory, including held homonyms and aliases outside a retry.
        for (spelling, recorded), names in pairs.items():
            folded.setdefault((normalize(spelling), recorded), set()).update(names)
        # Older pair adapters can supply different answers for different spellings of one
        # slot. Prefer the earliest source pair. Repeated echoes of that pair keep their order.
        rank = {pair: i for i, pair in enumerate(pairs)}
        echoes.sort(key=lambda echo: rank.get((echo[0], echo[1]), len(rank)))
    for original, label, synthetic in echoes:
        if request.source_order_echoes:
            aliases = list(folded.get((normalize(original), label), ()))
        else:
            pair = _echo_pair(original, label, pairs, echoed)
            aliases = pairs.get(pair, []) if pair is not None else []
        if len(aliases) != 1 or aliases[0] not in request.entries:
            found.append(("unmatched_echo", ""))
        elif aliases[0] in answers or aliases[0] in duplicates:
            found.append(("ignored_echo", aliases[0]))
        else:
            answers[aliases[0]] = synthetic
    found.extend(
        ("missing", alias)
        for alias in request.entries
        if alias not in answers and alias not in duplicates and alias not in request.held
    )
    return answers, found


def own_text(source: str, mentions: Iterable[Mention]) -> TextOccurrences:
    """A Record's text for the text rule (``own_text``): ``source`` with every detected mention's span excluded, so a
    substitute is refused only where the Record holds it undetected."""
    return TextOccurrences([(source, [m.span for m in mentions])])


def missing_texts(texts: Iterable[str]) -> TextOccurrences:
    """The input texts of the call's Records missing from detector output, for the text rule (``missing_row``): no span
    is excluded, since nothing was detected in them."""
    return TextOccurrences((text, ()) for text in texts)


@dataclass(frozen=True)
class TextRule:
    """The text rule for one Record: a substitute is refused when ``own`` (the Record's text outside its detected spans,
    ``own_text``) holds it, else when ``missing`` (the texts of the call's Records missing from detector output,
    ``missing_texts``) holds it. Each is ``value_matching.TextOccurrences``: the ``FOLDED`` whole-word rule."""

    own: TextOccurrences | None = None
    missing: TextOccurrences | None = None

    def refusal(self, value: str) -> str:
        """``own_text``, ``missing_row`` or "", in that order."""
        if self.own is not None and self.own.outside(value):
            return "own_text"
        if self.missing is not None and self.missing.outside(value):
            return "missing_row"
        return ""


@dataclass(frozen=True)
class WinningAnswer:
    """The matched proposal selected for a group, including the alias in its owner's request."""

    target: Datum
    request_id: str
    attempt: int
    alias: str
    shown: str
    value: str


@dataclass(frozen=True, repr=False)
class ServedSlots:
    """A target's own use inventory. Local aliases never cross the provider boundary."""

    target: Datum
    entries: Mapping[str, Entry]
    origins: Mapping[str, WinningAnswer]


@dataclass(repr=False)
class OccurrencePlan:
    """One inventory per invocation, in graph order and then source-offset order.

    Each use starts out requiring a proposal. A Session removes only the uses
    covered by a safe held value before requests are built. Unbound Record
    slots are local to their Record, all other slots share the call namespace.
    """

    bindings: Mapping[Mention, Binding]
    groups: dict[Datum, dict[Slot, list[Mention]]]
    required: dict[Datum, set[Slot]]
    answers: dict[Datum | None, dict[Slot, WinningAnswer]] = field(default_factory=dict)

    @classmethod
    def prepare(
        cls, targets: Sequence[Datum], mentions: Mapping[Datum, Sequence[Mention]], bindings: Mapping[Mention, Binding]
    ) -> OccurrencePlan:
        groups = {d: _group_slots(d, mentions[d], bindings, "value") for d in targets}
        return cls(bindings, groups, {d: set(slots) for d, slots in groups.items()})

    def _scope(self, mention: Mention) -> Datum | None:
        return _owner(mention, self.bindings[mention])

    def requests(self, *, stable: bool) -> list[ProposalRequest]:
        """Only the first use that needs a proposal issues its slot's request."""
        claimed: set[tuple[Datum | None, Slot]] = set()
        requests = []
        for i, (target, groups) in enumerate(self.groups.items()):
            selected = set()
            for slot, ms in groups.items():
                if slot not in self.required[target]:
                    continue
                group = (self._scope(ms[0]), slot)
                if group not in claimed:
                    selected.add(slot)
                    claimed.add(group)
            if selected:
                requests.append(_request(str(i), 0, target, groups, self.bindings, selected, stable))
        return requests

    def receive(
        self, request: ProposalRequest, answers: Mapping[str, str], retried: Collection[tuple[str, str]] = ()
    ) -> None:
        """Retain complete aliases even if their owner lacked a different answer."""
        for alias, value in answers.items():
            slot, ms, shown = request.entries[alias]
            attempt = 1 if (request.request_id, alias) in retried else request.attempt
            winners = self.answers.setdefault(self._scope(ms[0]), {})
            winners[slot] = WinningAnswer(request.target, request.request_id, attempt, alias, shown, value)

    def complete(self, target: Datum) -> bool:
        return all(
            slot in self.answers.get(self._scope(self.groups[target][slot][0]), {}) for slot in self.required[target]
        )

    def served(self, target: Datum) -> tuple[ServedSlots, Mapping[str, str]]:
        """Project the settled owner answers onto the local aliases of a complete Record target."""
        entries: dict[str, Entry] = {}
        origins: dict[str, WinningAnswer] = {}
        values: dict[str, str] = {}
        for i, (slot, ms) in enumerate(self.groups[target].items(), 1):
            winner = self.answers[self._scope(ms[0])][slot]
            alias = f"c{i}"
            entries[alias] = (slot, tuple(ms), winner.shown)
            origins[alias] = winner
            values[alias] = winner.value
        return ServedSlots(target, entries, origins), values


@dataclass
class Settlement:
    """Evidence for final verification, kept off the wire and out of per-target outputs."""

    answers: dict[Mention, WinningAnswer] = field(default_factory=dict)
    taken: set[Mention] = field(default_factory=set)
    attempts: Mapping[tuple[str, str], int] = field(default_factory=dict)


def plan_uses(
    targets: Sequence[Datum],
    mentions: Iterable[Mention],
    bindings: Mapping[Mention, Binding],
    answered: Iterable[tuple[ProposalRequest | ServedSlots, Mapping[str, str]]],
    *,
    key: Key = "value",
    view: SessionView | SessionReads | None = None,
    call_identifiers: FoldedValues | None = None,
    listed: Mapping[Datum, Iterable[str]] | None = None,
    texts: Mapping[Datum, TextRule] | None = None,
    settlement: Settlement | None = None,
    masked_slots: Callable[[Datum, Mapping[Mention, Use], Mapping[Mention, str]], Collection[Slot]] | None = None,
) -> tuple[dict[Mention, Use], dict[Mention, str], list[tuple[str, str]]]:
    """Each mention's use, each Unresolved mention's reason, and ``later_proposal`` problems.

    The stock route supplies ``ServedSlots`` after excluding targets with missing dependencies.
    Direct callers may pass the raw per-target requests. In that case, records that fail are found: a straddling binding, or a slot the view does not hold and the record's own
    request left unanswered (missing, duplicate or stale; ``bound_answer_missing`` or ``answer_missing``). Their other
    mentions are ``record_failed``, and their proposals are dropped before settling, so they reach no slot and take
    no substitute. Every mention's datum must be in ``targets`` (``ValueError``).

    A slot's assignment is the view's, when it holds the slot and the mention may read it (bound, or unbound with
    Session scope: basis ``held`` or ``by_value``), else the first answer of a surviving record in ``targets`` order
    (``proposal``). That answer is refused later, per use, so when it is refused for a call-wide reason a later
    Record's answer is not tried and the slot is Unresolved in every Record. The value is recased per mention against
    the shown spelling; under a view it stays as assigned when recasing would change its fold.

    Uses are then refused, in this order: only an unbound mention in session scope takes a by-value use (the by-value rule); a value that folds to a
    mention of its record or, for a proposal or fallback, is an original the view holds (``original_value``); a value
    that holds one of ``call_identifiers`` (``foreign_identifier``, the call-identifier rule); a value its Record's
    ``texts`` (``TextRule``) hold: the Record's text outside every detected span (``own_text``), or the text of a Record
    of the call missing from detector output (``missing_row``), the text rule; a value the view assigns to another subject or value (``held_elsewhere``, the reserved-substitute rule); a value an earlier slot of the call
    took (``substitute_taken``, the distinct-substitute rule). A refused held substitute falls back to the record's own answer for the slot
    (basis ``fallback``), refused by the same rules; with no answer, the refusal stands.

    ``listed`` holds each target's values beyond its mentions' text (the by-value view's, as the pair fold reads them);
    the originals rule refuses them too. ``check`` and ``check_answers`` take one Record's ``listed`` the same way.

    Records settle in target order. Without a placeholder renderer, an unresolved Record is
    skipped by ``render``, so its partial uses are returned but reserve nothing. The Record
    route supplies ``masked_slots`` to render each target before settling the next. Only
    proposals surviving both slot-wide and adjacent-identifier masking reserve a value.
    """
    by_target: dict[Datum, list[Mention]] = {}
    for m in mentions:
        by_target.setdefault(m.datum, []).append(m)
    if not by_target.keys() <= set(targets):
        raise ValueError("A mention's datum is not in targets: it would get neither a use nor a reason")
    for ms in by_target.values():
        ms.sort(key=lambda m: m.span.start)
    requests = {request.target: (request, answers) for request, answers in answered}
    own: dict[Datum, dict[Slot, tuple[str, str]]] = {}  # each record's own answer per slot: (synthetic, shown)
    for target in targets:
        request, answers = requests.get(target, (None, {}))
        entries = request.entries.items() if request is not None else ()
        own[target] = {slot: (answers[alias], shown) for alias, (slot, _, shown) in entries if alias in answers}
    unresolved: dict[Mention, str] = {}
    failed: set[Datum] = set()
    for target in targets:
        for m in by_target.get(target, ()):
            binding = bindings[m]
            slot = slot_of(m, binding, key)
            if slot is None:
                unresolved[m] = binding.reason
            elif slot not in own[target] and _held(view, binding, slot) is None:
                unresolved[m] = "bound_answer_missing" if binding.status == "bound" else "answer_missing"
        if any(m in unresolved for m in by_target.get(target, ())):
            failed.add(target)
            unresolved.update({m: "record_failed" for m in by_target[target] if m not in unresolved})
    surviving = [t for t in targets if t not in failed]
    assignments: dict[tuple[Datum | None, Slot], tuple[str, str, Basis]] = {}
    for target in surviving:
        for m in by_target.get(target, ()):
            slot = slot_of(m, bindings[m], key)
            held = None if slot is None else _held(view, bindings[m], slot)
            if slot is not None and held is not None:
                basis: Basis = "by_value" if slot[0] == BY_VALUE else "held"
                assignments.setdefault((_owner(m, bindings[m]), slot), (held, mention_text(m), basis))
    winners: dict[tuple[Datum | None, Slot], WinningAnswer] = {}
    held_groups = set(assignments)
    later: list[tuple[str, str]] = []
    for target in (t for t in surviving if t in requests):
        request, answers = requests[target]
        for alias, (slot, ms, shown) in request.entries.items():
            group = (_owner(ms[0], bindings[ms[0]]), slot)
            if alias not in answers or group in held_groups:
                continue
            if group in assignments:
                later.append(("later_proposal", alias))
            else:
                assignments[group] = (answers[alias], shown, "proposal")
                if settlement is not None:
                    if isinstance(request, ServedSlots):
                        winners[group] = request.origins[alias]
                    else:
                        attempt = settlement.attempts.get((request.request_id, alias), request.attempt)
                        winners[group] = WinningAnswer(
                            target, request.request_id, attempt, alias, shown, answers[alias]
                        )
    uses: dict[Mention, Use] = {}
    taken = _Taken()  # each substitute's slots, with their owners (``_owner``)
    for target in targets:
        if target in failed:
            if masked_slots is not None:
                masked_slots(target, uses, unresolved)
            continue
        record = by_target.get(target, [])
        originals = {normalize(mention_text(m)) for m in record} | {
            normalize(v) for v in (listed or {}).get(target, ())
        }
        added: list[tuple[str, Slot, Datum | None]] = []
        for m in record:
            binding = bindings[m]
            slot = slot_of(m, binding, key)
            if slot is None:  # unreachable: a record with an unresolved binding failed above
                continue
            assigned, shown, basis = assignments[(_owner(m, binding), slot)]
            owner = _owner(m, binding)
            text = (texts or {}).get(target)
            use: Use = (slot, _render_value(assigned, m, shown, view, binding, call_identifiers, text), basis)
            if settlement is not None and basis == "proposal":
                settlement.answers[m] = winners[owner, slot]
                if taken.blocks(normalize(use[1]), slot, owner):
                    settlement.taken.add(m)
            reason = _refusal(binding, use, originals, view, taken, owner, call_identifiers, text)
            if reason and basis != "proposal" and slot in own[target]:
                synthetic, own_shown = own[target][slot]
                use = (slot, _render_value(synthetic, m, own_shown, view, binding, call_identifiers, text), "fallback")
                reason = _refusal(binding, use, originals, view, taken, owner, call_identifiers, text)
            if reason:
                unresolved[m] = reason
                continue
            taken.add(normalize(use[1]), slot, owner)
            added.append((normalize(use[1]), slot, owner))
            uses[m] = use
        if masked_slots is not None:
            masked = masked_slots(target, uses, unresolved)
            for entry in added:
                if entry[1] in masked:
                    taken.withdraw(*entry)
        elif any(m in unresolved for m in record):
            for entry in added:
                taken.withdraw(*entry)
    return uses, unresolved, later


def render(
    source: str, mentions: Sequence[Mention], uses: Mapping[Mention, Use]
) -> tuple[Edits, dict[Mention, Edit]] | None:
    """The record's edits and each mention's edit, or None when a mention has no use: the record is not rendered."""
    if any(m not in uses for m in mentions):
        return None
    by_mention = {m: Edit(m.span, uses[m][1], m.label) for m in mentions}
    return Edits(source, by_mention.values()), by_mention


def composed_names(text: str, mentions: Iterable[Mention]) -> list[str]:
    """``text`` from each ``first_name`` mention's start to the end of a ``last_name`` mention that follows it with
    only whitespace between. This is the call-identifier compose rule proposed for Substitute, applied to graph
    mentions."""
    return [text[first.span.start : last.span.end] for first, last in _name_pairs(text, mentions)]


def check(
    source: str,
    mentions: Sequence[Mention],
    bindings: Mapping[Mention, Binding],
    uses: Mapping[Mention, Use],
    edits_by_mention: Mapping[Mention, Edit],
    candidate: str,
    identifiers: Iterable[str],
    view: SessionView | SessionReads | None = None,
    *,
    earlier: Mapping[Mention, Use] | None = None,
    references: Mapping[Slot, tuple[str, str]] | None = None,
    key: Key = "value",
    call_identifiers: FoldedValues | None = None,
    listed: Iterable[str] = (),
    texts: TextRule | None = None,
) -> list[Finding]:
    """The named problems of one record's plan, edits and candidate; empty when the plan holds.

    Coverage: every mention has an edit on its own span, no edit belongs to another mention, and edits do not
    overlap (``overlapping``, ``out_of_bounds``, ``uncovered``, ``misplaced_edit``, ``extra_edit``).

    Applicability re-verifies, on the plan as given, every rule ``plan_uses`` applies to a use:

    - an Unresolved mention has no edit (``unresolved_edited``), and each edit holds its use's value
      (``edit_mismatch``);
    - each use's slot is its binding's (``slot_mismatch``), and one slot has one assignment: each proposal or fallback
      equals the winning answer in ``references`` (otherwise the first proposal in ``earlier``, else the first non-copy use here) recased to its
      mention (``slot_split``); view reads of one slot agree through ``held_mismatch``;
    - a ``held`` or ``by_value`` use is one the mention may read from the view, of the slot's kind, equal to the view's
      assignment (``held_mismatch``); a slot the mention may read from the view takes no proposal (``held_bypassed``);
      a ``fallback`` replaces a held substitute that is refused here (``fallback_unwarranted``);
    - the refusals hold: the by-value rule (``by_value_use``), the originals rule (``original_value``), the
      call-identifier rule over ``call_identifiers`` (``foreign_identifier``), the text rule over ``texts``
      (``own_text``, ``missing_row``), the reserved-substitute rule (``held_elsewhere``) and the distinct-substitute rule (``substitute_taken``).

    ``earlier`` is the uses of the call's *rendered* Records before this one, an input as ``identifiers`` is, ordered
    by target order and then by position: a slot's reference use is the first proposal for it in that order, so
    another order can flag an unforged plan. The distinct-substitute rule and ``slot_split`` read it, so a forged plan fails on the later Record. ``plan_uses``
    also returns partial uses of unrendered Records; they take no substitute and must be left out of ``earlier``.

    Limits without ``references``: a standalone check cannot verify
    that a proposal is the answer the request received (first answer, ``later_proposal``, same-synthetic duplicates),
    nor that a fallback's value is the Record's own answer (only that the fallback is warranted and that its uses in
    the Record agree), nor which Records failed and had their proposals dropped; a failed Record is never rendered, and
    its uses must not appear in ``earlier``. A view read is compared with the view by fold, so its letter case is not
    verified. Recasing is verified against the slot's reference use, recased to each mention as ``plan_uses`` renders
    it, which holds when the reference carries the assignment as answered: the first use in the Record that supplied
    the shown spelling. When that Record is unrendered and so absent from ``earlier``, the reference is a later
    Record's already-recased use, and a mixed-case substitute ("McDonald" read back from "MCDONALD") can be flagged
    ``slot_split`` on an unforged plan. The route supplies the winning value and shown spelling even when
    the owning target itself did not render. ``check_answers`` makes the
    findings that need the Record's answers.

    Reconstruction: the edits applied equal ``candidate`` (``reconstruction_mismatch``). The adjacent-identifier rule: no value of
    ``identifiers`` matches the candidate, folded, across a placed edit, and no rendered first-name/last-name pair is
    an original the view holds (``identifier_in_output``, once per mention under the match).
    """
    ordered = sorted(mentions, key=lambda m: m.span.start)
    items = sorted(edits_by_mention.items(), key=lambda item: (item[1].span.start, item[1].span.end))
    findings: list[Finding] = [
        ("overlapping" if isinstance(p, Conflicting) else "out_of_bounds", None)
        for p in problems(len(source), (edit.span for _, edit in items))
    ]
    sound = not findings
    originals = {normalize(mention_text(m)) for m in ordered} | {normalize(v) for v in listed}
    taken = _Taken()
    # Earlier proposals take precedence over this record's first non-copy use.
    refs: dict[tuple[tuple[Datum | None, Slot], Basis], tuple[str, str]] = {}
    # The first local use can already have lost casing, including when its owner was another field.
    if references:
        for m in ordered:
            if m in uses:
                slot, _, basis = uses[m]
                if basis in _CANDIDATES and slot in references:
                    refs[((_owner(m, bindings[m]), slot), basis)] = references[slot]
    for m, (slot, value, basis) in (earlier or {}).items():
        taken.add(normalize(value), slot, _owner(m, bindings[m]))
        if basis in _PROPOSALS:
            refs.setdefault(((_owner(m, bindings[m]), slot), basis), (value, mention_text(m)))
    # A copy can precede its source. Never reconstruct the reference by undoing upper-casing (McDonald -> MCDONALD).
    for m in ordered:
        if not bindings[m].case_copy and m in uses:
            slot, value, basis = uses[m]
            refs.setdefault(((_owner(m, bindings[m]), slot), basis), (value, mention_text(m)))
    for m in ordered:
        binding, edit, use = bindings[m], edits_by_mention.get(m), uses.get(m)
        if edit is None:
            findings.append(("uncovered", m))
        elif edit.span != m.span:
            findings.append(("misplaced_edit", m))
        if binding.status == "unresolved" or use is None:
            if edit is not None:
                findings.append(("unresolved_edited", m))
            continue
        slot, value, basis = use
        if edit is not None and edit.replacement != value:
            findings.append(("edit_mismatch", m))
        if slot != slot_of(m, binding, key):
            findings.append(("slot_mismatch", m))
        if _split(refs, (_owner(m, binding), slot), m, use, view, binding, call_identifiers, texts):
            findings.append(("slot_split", m))
        if basis in ("held", "by_value") and not _still_held(view, binding, use):
            findings.append(("held_mismatch", m))
        if basis in _PROPOSALS and _held(view, binding, slot) is not None:
            findings.append(("held_bypassed", m))
        owner = _owner(m, binding)
        if basis in _FALLBACKS and not _fallback_warranted(
            binding, slot, originals, view, taken, owner, call_identifiers, texts
        ):
            findings.append(("fallback_unwarranted", m))
        if reason := _refusal(binding, use, originals, view, taken, owner, call_identifiers, texts):
            findings.append((reason, m))
        taken.add(normalize(value), slot, owner)
    findings.extend(("extra_edit", None) for m in edits_by_mention.keys() - set(ordered))
    if not sound:
        return findings
    edits = Edits(source, (edit for _, edit in items))
    if edits.apply() != candidate:
        findings.append(("reconstruction_mismatch", None))
        return findings
    placed = dict(zip((m for m, _ in items), edits.applied()))
    findings.extend(
        ("identifier_in_output", m) for m in identifier_hits(source, ordered, candidate, placed, identifiers, view)
    )
    return findings


def check_answers(
    mentions: Sequence[Mention],
    bindings: Mapping[Mention, Binding],
    uses: Mapping[Mention, Use],
    answers: Mapping[Slot, tuple[str, str]],
    view: SessionView | SessionReads | None = None,
    call_identifiers: FoldedValues | None = None,
    listed: Iterable[str] = (),
    identifiers: FoldedValues | Iterable[str] = (),
    texts: TextRule | None = None,
    reserved: Collection[Mention] = (),
) -> list[Finding]:
    """The findings of one Record's uses that need its answers, which ``check`` is not given.

    ``answers`` holds the winning substitute and shown spelling for each slot, possibly supplied by another target.
    ``reserved`` identifies answers taken by an earlier incompatible use. Each mention, in
    position order, gets its slot's answer recased to it, which is refused or kept by the rules ``check`` applies (with ``call_identifiers``),
    against the kept uses before it. A slot is refused when any of its mentions is, since a recased answer can hold
    a protected identifier even when the answer as given does not; the record-mode route then gives every mention of the slot one
    placeholder.

    - A ``proposal`` use must be its slot's answer recased to the mention (``answer_mismatch``). This is "which answer
      won" for a record-scope slot, whose only supplier is its Record. Its slot must not be refused
      (``placeholder_missing``).
    - A ``placeholder`` use's slot must be refused (``placeholder_unwarranted``), and the use must be a whole
      placeholder token for the slot's ``first_label`` (``placeholder_label``). The token's number is not checked.

    With ``identifiers``, the Record is then rendered from those answers, each refused slot as its placeholder, and
    ``adjacent_refusals`` refuses the slots the adjacent-identifier rule takes, as the record-mode route does; those
    slots, too, must be placeholders.

    Still not verified: same-synthetic duplicates, which ``match_answers`` merges before the answers exist. A held,
    by-value or fallback use is ``check``'s alone: record mode makes none.
    """
    ordered = sorted(mentions, key=lambda m: m.span.start)
    originals = {normalize(mention_text(m)) for m in ordered} | {normalize(v) for v in listed}
    slots: dict[Slot, list[Mention]] = {}
    for m in ordered:
        if m in uses:
            slots.setdefault(uses[m][0], []).append(m)
    expected: dict[Mention, str] = {}
    refused: set[Slot] = set()
    trial = _Taken()
    for m in ordered:
        if (use := uses.get(m)) is None or (answer := answers.get(use[0])) is None:
            continue
        slot, owner = use[0], _owner(m, bindings[m])
        expected[m] = _render_value(answer[0], m, answer[1], view, bindings[m], call_identifiers, texts)
        refusal = _refusal(
            bindings[m], (slot, expected[m], "proposal"), originals, view, trial, owner, call_identifiers, texts
        )
        if refusal or m in reserved:
            refused.add(slot)
        else:
            trial.add(normalize(expected[m]), slot, owner)
    values = identifiers if isinstance(identifiers, FoldedValues) else FoldedValues(identifiers)
    if values and ordered:
        rendered = {m: uses[m][1] if uses[m][0] in refused else expected[m] for m in ordered if m in expected}

        def stand_in(slot: Slot) -> str:
            return next((uses[m][1] for m in slots[slot] if uses[m][2] == "placeholder"), "[SUBSTITUTE]")

        keys = {m: uses[m][0] for m in rendered}
        adjacent = adjacent_refusals(ordered[0].datum.text, ordered, rendered, keys, values, stand_in, refused)
        refused.update(adjacent)
    findings: list[Finding] = []
    for m in ordered:
        if (use := uses.get(m)) is None:
            continue
        slot, value, basis = use
        if basis == "proposal":
            if value != expected.get(m):
                findings.append(("answer_mismatch", m))
            if slot in refused:
                findings.append(("placeholder_missing", m))
        if basis == "placeholder":
            if slot not in refused:
                findings.append(("placeholder_unwarranted", m))
            token = re.escape(f"[SUBSTITUTE_{_label_token(first_label(slots[slot]))}_") + r"[1-9]\d*\]"
            if not re.fullmatch(token, value):
                findings.append(("placeholder_label", m))
    return findings


def _held(view: SessionView | SessionReads | None, binding: Binding, slot: Slot) -> str | None:
    """The view's assignment for ``slot`` when the mention may read it: bound, or unbound with Session scope."""
    if view is None or not (binding.status == "bound" or binding.scope == "session"):
        return None
    return view.lookup(slot)


def _fallback_warranted(
    binding: Binding,
    slot: Slot,
    originals: set[str],
    view: SessionView | SessionReads | None,
    taken: _Taken,
    owner: Datum | None,
    call_identifiers: FoldedValues | None = None,
    texts: TextRule | None = None,
) -> bool:
    """Whether the mention may read ``slot`` from the view, the view holds it, and its held substitute is refused here,
    so a fallback may replace it."""
    held = _held(view, binding, slot)
    basis: Basis = "by_value" if slot[0] == BY_VALUE else "held"
    return held is not None and bool(
        _refusal(binding, (slot, held, basis), originals, view, taken, owner, call_identifiers, texts)
    )


def _split(
    refs: dict[tuple[tuple[Datum | None, Slot], Basis], tuple[str, str]],
    group: tuple[Datum | None, Slot],
    mention: Mention,
    use: Use,
    view: SessionView | SessionReads | None,
    binding: Binding,
    identifiers: FoldedValues | None,
    texts: TextRule | None,
) -> bool:
    """Whether ``use`` departs from its slot's one assignment. A proposal or fallback must equal the slot's reference
    use recased to this mention, exactly as ``plan_uses`` renders it. A
    held or by-value use is compared with the view itself (``held_mismatch``), which already keeps a slot's view reads
    in agreement."""
    _, value, basis = use
    if basis in ("held", "by_value"):
        return False
    ref_value, ref_text = refs.setdefault((group, basis), (value, mention_text(mention)))
    return value != _render_value(ref_value, mention, ref_text, view, binding, identifiers, texts)


def _still_held(view: SessionView | SessionReads | None, binding: Binding, use: Use) -> bool:
    """Whether the mention may read ``use``'s slot from the view, the basis is the slot's kind, and the view's
    assignment folds to the use's value."""
    slot, value, basis = use
    held = _held(view, binding, slot)
    kind = "by_value" if slot[0] == BY_VALUE else "held"
    return held is not None and basis == kind and normalize(held) == normalize(value)


def _owner(mention: Mention, binding: Binding) -> Datum | None:
    """Who a slot's group belongs to: the record for an unbound mention with record scope, else the call (None)."""
    if binding.status != "unbound" or binding.scope != "record":
        return None
    # Records partition the graph, so the first member is unique even when it failed detection.
    return binding.record.members[0] if binding.record is not None else mention.datum


def _echo_pair(
    original: str, label: str, pairs: Mapping[tuple[str, str], list[str]], echoed: set[tuple[str, str]]
) -> tuple[str, str] | None:
    """The requested pair an echo names: exact, else the one pair equal under the Unicode-space translation, unless
    the response also echoed that pair exactly (as ``_filter_replacement_map_to_input_entities`` does)."""
    if (original, label) in pairs:
        return (original, label)
    spaced = original.translate(_UNICODE_SPACE_TRANSLATION)
    candidates = [p for p in pairs if p[1] == label and p[0].translate(_UNICODE_SPACE_TRANSLATION) == spaced]
    if len(candidates) != 1 or candidates[0] in echoed:
        return None
    return candidates[0]


def render_copy(assigned: str, like: str, shown: str, identifiers: FoldedValues | None, texts: TextRule | None) -> str:
    """Prefer upper case for a repeat only when the new spelling passes the same guards as its source."""
    recased = _recase(assigned, like=like, source=shown)
    if recased == assigned or normalize(recased) != normalize(assigned):
        return assigned
    if identifiers is not None and identifiers.holds(recased):
        return assigned
    return assigned if texts is not None and texts.refusal(recased) else recased


def _render_value(
    assigned: str,
    mention: Mention,
    shown: str,
    view: SessionView | SessionReads | None,
    binding: Binding,
    identifiers: FoldedValues | None,
    texts: TextRule | None,
) -> str:
    if binding.case_copy:
        return render_copy(assigned, mention_text(mention), shown, identifiers, texts)
    recased = _recase(assigned, like=mention_text(mention), source=shown)
    return assigned if view is not None and normalize(recased) != normalize(assigned) else recased


def _refusal(
    binding: Binding,
    use: Use,
    originals: set[str],
    view: SessionView | SessionReads | None,
    taken: _Taken,
    owner: Datum | None,
    call_identifiers: FoldedValues | None = None,
    texts: TextRule | None = None,
) -> str:
    """The first refusal ``use`` meets, in ``plan_uses`` order, or "". ``owner`` is the mention's ``_owner``. A
    ``placeholder`` use is exempt from the call-identifier and text rules, as the pair fold exempts the placeholders it
    mints."""
    slot, value, basis = use
    folded = normalize(value)
    if basis == "by_value" and not (binding.scope == "session" and slot[0] == BY_VALUE):
        return "by_value_use"
    if folded in originals or (view is not None and basis in _CANDIDATES and view.is_original(value)):
        return "original_value"
    if call_identifiers is not None and basis != "placeholder" and call_identifiers.holds(value):
        return "foreign_identifier"
    if texts is not None and basis != "placeholder" and (reason := texts.refusal(value)):
        return reason
    if view is not None and view.assigned_to_other_value(value, slot):
        return "held_elsewhere"
    if taken.blocks(folded, slot, owner):
        return "substitute_taken"
    return ""


class _Taken:
    """The substitutes earlier uses took, indexed for the distinct-substitute rule (``_may_share``): per folded value,
    the count of uses per subject kind, per (kind, value), per (kind, value) of call-owned uses, and per (kind, owner,
    value) of record-owned ones. ``blocks`` asks the rule against every earlier use in constant time."""

    def __init__(self) -> None:
        self._counts: dict[str, Counter[Hashable]] = {}

    def _step(self, folded: str, slot: Slot, owner: Datum | None, by: int) -> None:
        counts = self._counts.setdefault(folded, Counter())
        kind, value = slot[0], slot[2]
        keys: tuple[Hashable, ...] = (("kind", kind), ("value", kind, value))
        keys += (("call", kind, value),) if owner is None else (("own", kind, owner, value),)
        for k in keys:
            counts[k] += by
            if not counts[k]:
                del counts[k]
                self._distinct(counts, k[:-1], -1)
            elif by > 0 and counts[k] == 1:
                self._distinct(counts, k[:-1], 1)
        if not counts:
            del self._counts[folded]

    @staticmethod
    def _distinct(counts: Counter[Hashable], group: tuple[Hashable, ...], by: int) -> None:
        counts[("n", *group)] += by
        if not counts[("n", *group)]:
            del counts[("n", *group)]

    def add(self, folded: str, slot: Slot, owner: Datum | None) -> None:
        self._step(folded, slot, owner, 1)

    def withdraw(self, folded: str, slot: Slot, owner: Datum | None) -> None:
        """Undo one ``add`` of the same use."""
        self._step(folded, slot, owner, -1)

    def blocks(self, folded: str, slot: Slot, owner: Datum | None) -> bool:
        """Whether an earlier use of ``folded`` may not share it with ``slot`` (``_may_share`` false for any)."""
        counts = self._counts.get(folded)
        if not counts:
            return False
        kind, value = slot[0], slot[2]

        def other(group: tuple[Hashable, ...], member: Hashable = value) -> bool:
            """Whether ``group`` holds a member other than ``member``."""
            n = counts.get(("n", *group), 0)
            return n > 1 or (n == 1 and not counts.get((*group, member)))

        if other(("kind",), kind):
            return True
        if owner is None:
            return other(("value", kind))
        if other(("call", kind)):
            return True
        return not RECORD_VALUES_MAY_SHARE and other(("own", kind, owner))


def _may_share(a: Slot, b: Slot, owner_a: Datum | None, owner_b: Datum | None) -> bool:
    """The distinct-substitute rule: two slots may hold one substitute when they are one subject and value (any label), or when both are
    unbound in record scope (owners are their Records): from two Records always, within one Record as
    ``RECORD_VALUES_MAY_SHARE`` says."""
    if a[0] != b[0]:
        return False
    if a[2] == b[2]:
        return True
    if owner_a is None or owner_b is None:
        return False
    return owner_a != owner_b or RECORD_VALUES_MAY_SHARE


def _name_pairs(text: str, mentions: Iterable[Mention]) -> list[tuple[Mention, Mention]]:
    ordered = sorted(mentions, key=lambda m: m.span.start)
    lasts = {m.span.start: m for m in ordered if label_key(m.label) == "last_name"}
    pairs = []
    for first in ordered:
        if label_key(first.label) != "first_name":
            continue
        start = first.span.end
        while start < len(text) and text[start].isspace():
            start += 1
        last = lasts.get(start)
        if start > first.span.end and last is not None:
            pairs.append((first, last))
    return pairs


def values_in(identifiers: FoldedValues, text: str) -> list[str]:
    """The values of ``identifiers`` that occur in ``text`` as a whole word, case and accents folded, in one matching
    pass over all of them; ``identifiers.holds`` screens the text first."""
    if not identifiers.holds(text):
        return []
    found = count_values("", (), text, values=identifiers.values, mode=MatchMode.FOLDED)
    return list(dict.fromkeys(leftover.value for leftover in found if leftover.output_spans))


def identifier_hits(
    source: str,
    ordered: Sequence[Mention],
    candidate: str,
    placed: Mapping[Mention, Edit],
    identifiers: Iterable[str],
    view: SessionView | SessionReads | None,
) -> list[Mention]:
    """The adjacent-identifier rule: the mentions whose placed edit an identifier match in ``candidate`` overlaps, and both mentions of a
    rendered first-name/last-name pair that is an original the view holds."""
    hits: dict[Mention, None] = {}
    values = list(identifiers)
    if values:
        entities = [(m.span, m.label) for m in ordered]
        for leftover in count_values(source, entities, candidate, values=values, mode=MatchMode.FOLDED):
            for match in leftover.output_spans:
                hits.update(dict.fromkeys(m for m, edit in placed.items() if edit.span.overlaps(match)))
    if view is not None:
        for first, last in _name_pairs(source, ordered):
            if first in placed and last in placed:
                if view.is_original(candidate[placed[first].span.start : placed[last].span.end]):
                    hits.update(dict.fromkeys((first, last)))
    return list(hits)


def adjacent_refusals(
    source: str,
    mentions: Sequence[Mention],
    values: Mapping[Mention, str],
    keys: Mapping[Mention, K],
    identifiers: FoldedValues,
    placeholder: Callable[[K], str],
    fixed: Collection[K] = (),
    *,
    view: SessionReads | None = None,
) -> list[K]:
    """The keys the adjacent-identifier rule refuses in one Record, in the order refused.

    ``values`` is each mention's rendered value and ``keys`` the slot (or other key) its value belongs to; ``fixed``
    are keys already given a placeholder, which are never chosen. Each round renders the Record and takes the first
    match, by position in the output, of an ``identifiers`` value (whole word, case and accents folded) that overlaps
    a placed edit of a key not yet refused. The last such edit under the match, by position, gives its key; every
    mention of that key is rendered as ``placeholder(key)`` and the Record is rendered again. A match over kept text
    only, or over refused or ``fixed`` keys only, chooses nothing.

    Each round refuses one key that was not refused before, so the loop ends after at most one round per distinct key
    plus one that finds nothing. Position decides the choice, so the order of answers or Records never does.
    """
    ordered = sorted((m for m in mentions if m in values), key=lambda m: m.span.start)
    current = {m: values[m] for m in ordered}
    refused: list[K] = []
    pairs = _name_pairs(source, ordered) if view is not None else []
    if not (identifiers or pairs) or not ordered:
        return refused
    entities = [(m.span, m.label) for m in ordered]
    for _ in range(len({keys[m] for m in ordered}) + 1):
        edits = Edits(source, (Edit(m.span, current[m], m.label) for m in ordered))
        candidate = edits.apply()
        if not pairs and not identifiers.holds(candidate):
            break
        placed = dict(zip(ordered, edits.applied()))
        matching = values_in(identifiers, candidate)
        spans = sorted(
            (
                span
                for leftover in count_values(source, entities, candidate, values=matching, mode=MatchMode.FOLDED)
                for span in leftover.output_spans
            ),
            key=lambda span: (span.start, -span.end),
        )
        if view is not None:
            for first, last in pairs:
                span = Span(placed[first].span.start, placed[last].span.end)
                if view.is_original(candidate[span.start : span.end]):
                    spans.append(span)
            spans.sort(key=lambda span: (span.start, -span.end))
        choice: K | None = None
        for span in spans:
            under = [
                m for m in ordered if placed[m].span.overlaps(span) and keys[m] not in fixed and keys[m] not in refused
            ]
            if under:
                choice = keys[max(under, key=lambda m: m.span.start)]
                break
        if choice is None:
            break
        refused.append(choice)
        token = placeholder(choice)
        current.update({m: token for m in ordered if keys[m] == choice})
    return refused
