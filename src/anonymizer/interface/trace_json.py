# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Project edits on decoded strings back to their exact source ranges in serialized JSON."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

from anonymizer.engine.edits import Edit, Edits
from anonymizer.engine.spans import Span
from anonymizer.interface.errors import InvalidConfigError

if TYPE_CHECKING:
    from anonymizer.interface.trace_records import Key, Path


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise InvalidConfigError("Duplicate JSON object key in a structured trace.")
    return obj


def _finite(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise InvalidConfigError("Expected finite numbers in structured JSON.")
    return value


@dataclass(frozen=True, repr=False)
class _String:
    """One JSON string token inside a document, possibly itself inside another string."""

    root: Key
    parent: _String | None
    raw: str
    start: int
    text: str

    @cached_property
    def offsets(self) -> Sequence[int]:
        """Boundary of each decoded character in the original token, excluding its quotes."""
        at = self.start
        end = at + len(self.text)
        if "\\" not in self.raw[at:end]:
            return range(at, end + 1)
        offsets = [at]
        for character in self.text:
            if self.raw[at] != "\\":
                at += 1
            elif self.raw[at + 1] != "u":
                at += 2
            else:
                # A JSON escape holds one UTF-16 unit. A surrogate pair decodes as one character.
                at += 12 if ord(character) > 0xFFFF else 6
            offsets.append(at)
        return offsets

    def project(self, edit: Edit) -> Edit:
        token: _String | None = self
        span, value = edit.span, edit.replacement
        while token is not None:
            span = Span(token.offsets[span.start], token.offsets[span.end])
            value = json.dumps(value, ensure_ascii=False)[1:-1]
            token = token.parent
        return Edit(span, value, edit.label)


@dataclass(repr=False)
class Decoded:
    """Only explicitly declared boundaries are opened. Source strings stay on the binding."""

    documents: dict[Key, object] = field(default_factory=dict)
    strings: dict[Key, _String] = field(default_factory=dict)

    def open(self, key: Key, raw: str) -> None:
        """Decode a JSON object or array, including additional enclosing JSON string layers."""
        decoder = json.JSONDecoder(object_pairs_hook=_object, parse_constant=_finite, parse_float=_finite)
        position, path = key
        parent = self.strings.get(key)
        root = parent.root if parent is not None else key
        cursor = 0

        def string(expected: str) -> _String:
            # JSON has no quotes outside string tokens. Follow the decoder's object/array order,
            # consuming keys too, so repeated spellings never need a text search.
            nonlocal cursor
            start = raw.index('"', cursor)
            value, cursor = decoder.raw_decode(raw, start)
            if value != expected:
                raise InvalidConfigError("Invalid structured JSON string placement.")
            value.encode("utf-8")
            return _String(root, parent, raw, start + 1, value)

        def visit(here: Path, node: object) -> None:
            if isinstance(node, dict):
                for name, item in node.items():
                    string(name)
                    visit((*here, name), item)
            elif isinstance(node, list):
                for i, item in enumerate(node):
                    visit((*here, i), item)
            elif isinstance(node, str):
                self.strings[position, here] = string(node)

        try:
            node = decoder.decode(raw)
            while isinstance(node, str):
                parent = string(node)
                raw, cursor = node, 0
                node = decoder.decode(raw)
            if not isinstance(node, (dict, list)):
                raise InvalidConfigError("Expected a JSON object or array at the structured path.")
            visit(path, node)
            self.documents[key] = node
        except (ValueError, RecursionError):
            raise InvalidConfigError("Malformed JSON at a structured trace path.") from None

    def project(
        self,
        key: Key,
        text: str,
        edits: tuple[Edit, ...] | None,
        output: dict[Key, list[Edit]],
    ) -> bool:
        """Only project verified edit ranges onto the raw source. A missing receipt fails closed."""
        token = self.strings.get(key)
        if token is None or token.text == text:
            return True
        if not isinstance(edits, tuple) or any(
            not isinstance(e, Edit) or not isinstance(e.span, Span) or not isinstance(e.replacement, str) for e in edits
        ):
            return False
        try:
            if Edits(token.text, edits).apply() != text:
                return False
            text.encode("utf-8")
        except ValueError:
            return False
        output.setdefault(token.root, []).extend(
            token.project(edit) for edit in edits if token.text[edit.span.slice] != edit.replacement
        )
        return True
