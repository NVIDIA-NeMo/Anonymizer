# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render the baseline-owned part of the ignore file and the two formatter configurations."""

import json
import re
from collections.abc import Mapping, Sequence
from itertools import chain
from typing import Any

from . import InputError

RESOLVER = ".house-tool.sh"
RESOLVER_MARK = b"# house writes this file and reports any change to it."


def owns_resolver(content: bytes, shipped: bytes | None = None) -> bool:
    """Recognize an exact copy or one with the ownership marker on its own line."""
    return content == shipped or RESOLVER_MARK in content.splitlines()


def effective_exclusions(derived: Sequence[str], ruff: Sequence[str]) -> list[str]:
    """Keep the baseline patterns first, followed by Ruff's additional patterns in their existing order."""
    return [*derived, *(pattern for pattern in ruff if pattern not in derived)]


def render_dprint(settings: Mapping[str, Any], excludes: list[str]) -> bytes:
    return (json.dumps(dict(settings) | {"excludes": excludes}, indent=2) + "\n").encode()


def render_rumdl(template: str, excludes: list[str]) -> bytes:
    """Append the exclusion setting to the shipped global table in dprint's array layout."""
    match = re.search(r"^\[global\][^\n]*\n(?:(?!\s*\[)[^\n]+\n)*", template, re.MULTILINE)
    if not match:
        raise InputError("baseline-invalid", "rumdl template requires a global table")
    values = [json.dumps(pattern, ensure_ascii=False) for pattern in excludes]
    setting = "exclude = [" + ", ".join(values) + "]"
    if len(setting) > 120:
        setting = "exclude = [\n" + "".join("    " + value + ",\n" for value in values) + "]"
    return (template[: match.end()] + setting + "\n" + template[match.end() :]).encode()


IGNORE_MARKERS = (
    ("# BEGIN block managed by an internal tool, house", "# END block managed by an internal tool, house"),
    ("# BEGIN managed: house", "# END managed: house"),
)

_IGNORE_DELIMITERS = frozenset(chain.from_iterable(IGNORE_MARKERS))


def _ignore_block_span(lines: Sequence[str]) -> slice | None:
    """Find one complete marker pair in file order, or reject the file before editing."""
    markers = [
        (index, marker) for index, line in enumerate(lines) if (marker := line.rstrip("\r\n")) in _IGNORE_DELIMITERS
    ]
    match markers:
        case []:
            return None
        case [(first, begin), (last, end)] if (begin, end) in IGNORE_MARKERS:
            return slice(first, last + 1)
    raise InputError("ignore-block-malformed", "malformed managed ignore block in .gitignore")


def managed_block(content: bytes | None, entries: bytes) -> bytes:
    """Replace a current or legacy managed ignore block in place, or append a new one."""
    text = (content or b"").decode()
    lines = text.splitlines(keepends=True)
    span = _ignore_block_span(lines)
    newline = "\r\n" if "\r\n" in text else "\n"
    begin, end = IGNORE_MARKERS[0]
    block = newline.join([begin, *entries.decode().splitlines(), end]) + newline
    if span is not None:
        lines[span] = [block]
        return "".join(lines).encode()
    if text and not text.endswith("\n"):
        text += newline
    return (text + block).encode()
