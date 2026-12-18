# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test helper: a long fictional record with exact ground truth for the repeat ledger, generated from a seed.

The text is assembled from sentence templates and a seeded cast, so each mention's offset is known when it is
written; nothing is annotated afterwards. Every value is invented (an ``.example`` domain, 555 numbers). Offsets are
Python string indices (code points).

``build(chars, seed)`` returns a ``LongRecord``:

- ``admitted``: the spans a detection stage hands the repeat step (the first mention of each value, and about a
  quarter of the later ones);
- ``expected``: the spans the record must carry afterwards, each with a ``case``;
- ``negatives``: ranges that must stay unspanned;
- ``union``: a repeat that straddles a kept span, with the union span and label it must become;
- ``two_labels``: the spans of a value admitted under two labels (the label written for it is not asserted);
- ``variants``: an upper-case and a decomposed-accent spelling of admitted values (whether they are spanned depends
  on exact or folded matching, and is not asserted).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

LABEL = {
    "full": "first_name",
    "given": "first_name",
    "sur": "last_name",
    "email": "email",
    "phone": "phone_number",
    "id": "employee_id",
    "org": "company_name",
}
GIVEN = ["Ingrid", "Tavita", "Callum", "Noor", "Emeka", "Sunniva", "Rafael", "Maeve", "Dmitri", "Paloma", "Kwabena",
         "Linnea", "Osvaldo", "Thandiwe", "Gareth", "Yuki", "Bronwen", "Mateus", "Sigrid", "Anselm", "Odalys",
         "Fergus", "Imani", "Leopold", "Marit", "Nikolai", "Ottilie", "Pascal", "Renata", "Soren"]  # fmt: skip
SUR = ["Halvorsen", "Okafor", "Tsering", "Quillfeather", "Marchetti", "Adeyemi", "Varga", "Ostrander", "Kowalczyk",
       "Yamashiro", "Delacroix", "Nwosu", "Thorsby", "Castellano", "Wainwright", "Ibarra", "Haverford", "Zielinski",
       "Pellingham", "Fenwick", "Abernathy", "Kruger", "Solberg", "Montoya", "Achterberg", "Petrosyan", "Hollis",
       "Eastman", "Novak", "Bellweather"]  # fmt: skip
ORGS = ["Brightharbor Logistics", "Calder Vane Partners", "Northmere Analytics", "Tessaly Freight", "Ombra Systems",
        "Quillon Works"]  # fmt: skip
# Slots name one cast member's values ({sur2} another's surname). No template word is a cast token; "may" in lower
# case is there on purpose (a given name May is among the special cases).
TEMPLATES = [
    "{full} joined {org} in the spring and reports to the regional office.",
    "According to the minutes, {sur} raised the question of storage costs a second time.",
    "The committee asked {sur} to circulate the revised schedule before the next session.",
    "A copy of the notice was sent to {email}, and a second copy went by post.",
    "{given} said the figures may change once the audit is complete.",
    "Calls about the matter are taken at {phone} during office hours.",
    "The file is held under reference {id}, opened by {full}.",
    "{sur}'s reply was entered in the record without objection.",
    "Counsel for {org} did not attend; {full} appeared instead.",
    "Later that week {given} wrote to the clerk asking for more time.",
    "The clerk noted that {id} had been cited twice in the earlier order.",
    "Nothing in the correspondence from {email} mentions the earlier agreement.",
    "Mr. {sur} and Ms. {sur2} disagreed about the date of the first shipment.",
    "The panel may return to this point when the remaining exhibits arrive.",
    "No further submissions were received on the question of costs.",
]


@dataclass(frozen=True)
class Spanned:
    start: int
    end: int
    value: str
    label: str | None
    case: str = "base"


@dataclass
class LongRecord:
    text: str = ""
    admitted: list[Spanned] = field(default_factory=list)
    expected: list[Spanned] = field(default_factory=list)
    negatives: list[Spanned] = field(default_factory=list)
    union: Spanned | None = None
    two_labels: list[tuple[int, int]] = field(default_factory=list)
    variants: list[tuple[int, int]] = field(default_factory=list)


def build(chars: int = 25000, seed: int = 7) -> LongRecord:
    rng = random.Random(seed)
    order = list(range(len(GIVEN)))
    rng.shuffle(order)
    cast: list[dict[str, str]] = []
    for n, i in enumerate(order[:24]):
        given, sur = GIVEN[i], SUR[i]
        org = ORGS[n % len(ORGS)]
        cast.append(
            {
                "given": given,
                "sur": sur,
                "full": f"{given} {sur}",
                "org": org,
                "email": f"{given.lower()}.{sur.lower()}@{org.split()[0].lower()}.example",
                "phone": f"415-555-01{n:02d}",
                "id": f"BH-{48213 + 37 * n}",
            }
        )
    out = LongRecord()
    parts: list[str] = []
    mentions: list[Spanned] = []
    pos = 0

    def emit(s: str) -> None:
        nonlocal pos
        parts.append(s)
        pos += len(s)

    def sentence(template: str, a: int, b: int) -> None:
        for piece in re.split(r"(\{\w+\})", template):
            if piece.startswith("{"):
                slot = piece[1:-1]
                who, key = (b, "sur") if slot == "sur2" else (a, slot)
                value = cast[who][key]
                mentions.append(Spanned(pos, pos + len(value), value, LABEL[key]))
                emit(value)
            else:
                emit(piece)

    while pos < chars:
        for _ in range(rng.randint(3, 6)):
            a, b = rng.sample(range(len(cast)), 2)
            sentence(rng.choice(TEMPLATES), a, b)
            emit(" ")
        emit("\n\n")

    seen: set[str] = set()
    for m in mentions:
        if m.value not in seen or rng.random() < 0.25:
            out.admitted.append(m)
        seen.add(m.value)
    out.expected.extend(mentions)

    def neg(text: str, case: str) -> None:
        out.negatives.append(Spanned(pos, pos + len(text), text, None, case))
        emit(text)

    def exp(value: str, label: str | None, case: str, admit: bool = False) -> Spanned:
        e = Spanned(pos, pos + len(value), value, label, case)
        out.expected.append(e)
        if admit:
            out.admitted.append(e)
        emit(value)
        return e

    p = cast[0]
    # A surname inside a longer word, an id inside a longer number: no span.
    emit("The index lists ")
    neg(p["sur"] + "son", "inside_word")
    emit(" and item ")
    neg(p["id"] + "0", "inside_number")
    emit(" as unrelated entries.\n\n")
    # Punctuation at the edge: a span.
    emit("See the note (")
    exp(p["sur"], LABEL["sur"], "edge_punctuation")
    emit(") and the reply to ")
    exp(p["full"], LABEL["full"], "edge_punctuation")
    emit(".\n\n")
    # A common word equal to an admitted name in another case: no span.
    emit("Ms. ")
    exp("May", LABEL["given"], "common_word_name", admit=True)
    emit(" confirmed that delivery ")
    neg("may", "common_word_lower_case")
    emit(" slip to the following month.\n\n")
    # One value admitted under two labels: spanned everywhere; which label is written is not asserted.
    two = "Lindqvist"
    for label in ("first_name", "last_name", "last_name", "last_name"):
        emit("The witness ")
        e = exp(two, None, "two_labels")
        out.admitted.append(Spanned(e.start, e.end, two, label))
        out.two_labels.append((e.start, e.end))
        emit(" was recalled. ")
    for _ in range(2):
        emit("Counsel thanked ")
        e = exp(two, None, "two_labels")
        out.two_labels.append((e.start, e.end))
        emit(" again. ")
    emit("\n\n")
    # Spelling variants of admitted values: upper case, and a decomposed accent.
    emit("MEMORANDUM RE: ")
    out.variants.append((pos, pos + len(p["sur"])))
    emit(p["sur"].upper())
    emit(". Present: ")
    exp("Zo\u00eb Brandvold", LABEL["full"], "accent_composed", admit=True)
    emit(" and, in the annex, ")
    decomposed = "Zoe\u0308 Brandvold"
    out.variants.append((pos, pos + len(decomposed)))
    emit(decomposed)
    emit(".\n\n")
    # A repeat that straddles a kept span becomes their union, labelled by its longest part.
    emit("The lease names ")
    exp("Marisol Okonkwo", LABEL["full"], "union_setup", admit=True)
    emit(" as tenant. It was signed by ")
    u0 = pos
    emit("Marisol ")
    k0 = pos
    emit("Okonkwo-Reyes")
    out.admitted.append(Spanned(k0, pos, "Okonkwo-Reyes", "last_name"))
    out.union = Spanned(u0, pos, "Marisol Okonkwo-Reyes", LABEL["full"], "repeat_union")
    emit(" in March.\n\n")
    out.text = "".join(parts)
    for e in out.expected + out.admitted:
        assert out.text[e.start : e.end] == e.value, e
    return out
