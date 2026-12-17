# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SPDX: every file in scope names the owner and the license in its first lines.

A missing header is inserted; an existing one is never rewritten. Any attribution in a file's
visible text, even a partial or foreign one, is reported for a person to repair. Code a document
shows, such as an embedded script's own SPDX lines, is not the document's attribution. A
repository's ``.copyrightignore`` lists files that carry none: a leading ``/`` anchors a pattern
at the root, ``dir/`` matches a path component, ``a/b/`` everything below that directory, any
other pattern with ``/`` the relative path, and the rest the file name.
"""

import datetime
import os
import re
from collections.abc import Collection, Sequence
from fnmatch import fnmatch
from pathlib import PurePosixPath
from typing import NamedTuple

from . import Finding, InputError
from .markdown import FRONT_MATTER, MARKDOWN, body_start, fenced_indexes, physical_lines

NAME = "spdx"
BOM = "﻿"
CHECKED_LINES = 20
COPYRIGHT_TAG, LICENSE_TAG = "SPDX-FileCopyrightText:", "SPDX-License-Identifier:"
# A shebang on the first line, then a PEP 263 encoding declaration.
ENCODING = re.compile(r"[ \t\f]*#.*?coding[:=][ \t]*[-\w.]+")
# An attribution of any form: an SPDX tag, a copyright sign, or "copyright" followed by a sign, a year, or
# "by". The word alone, as in prose about a copyright hook, is not one.
ATTRIBUTION = re.compile(r"SPDX-|©|\(c\)|\bcopyright\s*(?:\(c\)|©|\d{4}|by\b)", re.IGNORECASE)
LIST_MARKER = re.compile(r"(?P<marker>[-+*]|\d{1,9}[.)])(?P<space> +|$)")
ATX_HEADING = re.compile(r"#{1,6}(?:\s|$)")
# A license expression: the required license, or an AND of identifiers including it for adapted code.
TERM = r"[A-Za-z0-9][A-Za-z0-9.+-]*"
LICENSE = re.compile(re.escape(LICENSE_TAG) + rf"\s*(?P<expression>{TERM}(?:\s+AND\s+{TERM})*)\s*(?:-->|\*/\}})?\s*$")


class Comment(NamedTuple):
    prefix: str
    suffix: str = ""
    spaced: bool = False  # Blank lines set the header apart.

    def header(self, lines: Sequence[str], newline: str) -> str:
        return (newline * 2 if self.spaced else newline).join(
            f"{self.prefix}{line}{self.suffix}" for line in lines
        ) + newline


HASH, HTML = Comment("# "), Comment("<!-- ", " -->", spaced=True)
# Plain text takes ``#``, as requirements files do; MDX rejects HTML comments. Other suffixes get no header.
STYLES = {
    **dict.fromkeys((".py", ".pyi", ".sh", ".toml", ".yaml", ".yml", ".txt"), HASH),
    ".md": HTML,
    ".markdown": HTML,
    ".mdx": Comment("{/* ", " */}", spaced=True),
    ".rst": Comment(".. ", spaced=True),
}


def year() -> int:
    """The year a new header carries: ``HOUSE_TODAY``, an ISO date that makes output reproducible, or today."""
    value = os.environ.get("HOUSE_TODAY")
    if not value:
        return datetime.date.today().year
    try:
        return datetime.date.fromisoformat(value).year
    except ValueError:
        raise InputError("clock", f"HOUSE_TODAY must be an ISO date, such as 2026-06-15: {value!r}") from None


def header_lines(owner: str, license_id: str, years: int | str) -> tuple[str, str]:
    """The copyright and license lines attribution requires, without comment syntax."""
    return (
        f"{COPYRIGHT_TAG} Copyright (c) {years} {owner}. All rights reserved.",
        f"{LICENSE_TAG} {license_id}",
    )


def ignore_patterns(content: bytes | None) -> tuple[str, ...]:
    """The patterns of a ``.copyrightignore``."""
    lines = (content or b"").decode(errors="replace").splitlines()
    return tuple(line.strip() for line in lines if line.strip() and not line.startswith("#"))


def ignored(path: str, patterns: Sequence[str]) -> bool:
    parts = PurePosixPath(path).parts
    for pattern in patterns:
        anchored, pattern = pattern.startswith("/"), pattern.lstrip("/")
        if pattern.endswith("/"):
            directory = pattern.rstrip("/")
            matched = fnmatch(path, pattern + "*") if anchored or "/" in directory else directory in parts
        else:
            matched = fnmatch(path if anchored or "/" in pattern else parts[-1], pattern)
        if matched:
            return True
    return False


def _indented_code(lines: Sequence[str], skip: Collection[int]) -> set[int]:
    """CommonMark indented code lines, for the common case: four columns past the enclosing list
    item's content, not continuing a paragraph. What this misreads stays text, which is reported."""
    code, items, paragraph = set(), [], False
    for index, raw in enumerate(lines):
        if index in skip or not raw.strip():
            paragraph = False
            continue
        line = raw.expandtabs(4)
        indent = len(line) - len(line.lstrip())
        marker = LIST_MARKER.match(line, indent)
        if not paragraph or marker:
            while items and indent < items[-1]:
                items.pop()
        if indent - (items[-1] if items else 0) >= 4:
            if not paragraph:
                code.add(index)
            continue
        if marker:
            spaces = len(marker["space"])
            items.append(marker.start("space") + (spaces if 1 <= spaces <= 4 else 1))
        paragraph = not ATX_HEADING.match(line, indent)
    return code


# Jupytext places a commented YAML document before the first cell in a Python notebook.
JUPYTEXT = re.compile(r"\A# ---[ \t]*\r?\n((?:#(?! ---)[^\n]*\n)+)# ---[ \t]*(?:\r?\n|$)(?:[ \t]*\r?\n)*")


def notebook_prefix(text: str, suffix: str) -> str:
    if suffix == ".py" and (match := JUPYTEXT.match(text)) and "# jupyter:" in match[1].splitlines():
        return match[0]
    return ""


def attribution_lines(text: str, suffix: str) -> tuple[list[str], list[str]]:
    """The checked lines that are not code, and those that can hold the header.

    In Markdown a header line is a YAML comment in the front matter, or a comment starting at
    column 0; fences, and outside MDX indented code, are neither. In reStructuredText indented
    lines are literal blocks, and a header line is an unindented ``..`` comment.
    """
    text = text[len(notebook_prefix(text, suffix)) :]
    if suffix in MARKDOWN:
        lines = physical_lines(text)[:CHECKED_LINES]
        matter = body_start(text)
        code = fenced_indexes(lines, start=matter)
        if suffix != ".mdx":
            code |= _indented_code(lines, code | set(range(matter)))
        prefix, end = STYLES[suffix].prefix.strip(), STYLES[suffix].suffix.strip()
        header = [
            line
            for index, line in enumerate(lines)
            if (0 < index < matter and line.lstrip().startswith("#"))
            or (index >= matter and index not in code and line.startswith(prefix) and line.rstrip().endswith(end))
        ]
        return [line for index, line in enumerate(lines) if index not in code], header
    lines = text.splitlines()[:CHECKED_LINES]
    if suffix == ".rst":
        visible = [line for line in lines if not line[:1].isspace()]
        return visible, [line for line in visible if line.startswith(".. ")]
    return lines, lines


def missing(owner_name: str, license_id: str, header: Sequence[str]) -> list[str]:
    """What the header lacks: ``owner``, ``license``, or ``second-holder`` for a combined license."""
    owner = re.compile(re.escape(COPYRIGHT_TAG) + r".*(?<!\w)" + re.escape(owner_name))
    terms = [found for line in header if (found := _terms(line)) and license_id in found]
    problems = [] if any(owner.search(line) for line in header) else ["owner"]
    if not terms:
        problems.append("license")
    elif all(len(found) > 1 for found in terms):
        # A second license belongs to adapted code, whose original holder is named beside ours.
        if not any(COPYRIGHT_TAG in line and not owner.search(line) for line in header):
            problems.append("second-holder")
    return problems


def _terms(line: str) -> list[str]:
    match = LICENSE.search(line)
    return re.split(r"\s+AND\s+", match["expression"]) if match else []


def insert(text: str, header: Sequence[str], suffix: str) -> str:
    """The header after a shebang and encoding line, or as YAML comments opening Markdown front matter."""
    newline = match[0] if (match := re.search(r"\r?\n", text)) else "\n"
    if suffix in MARKDOWN and FRONT_MATTER.match(text):
        opening, rest = text.split("\n", 1)
        return opening + "\n" + HASH.header(header, newline) + rest
    head = notebook_prefix(text, suffix)
    if not head and suffix not in MARKDOWN:
        lines = text.splitlines(keepends=True)
        kept = 1 if lines[0].startswith("#!") else 0
        kept += 1 if kept < len(lines) and ENCODING.match(lines[kept]) else 0
        head = "".join(lines[:kept])
    body = text[len(head) :]
    if head and not head.endswith("\n"):
        head, body = head + newline, body.removeprefix("\r\n").removeprefix("\n")
    style = STYLES[suffix]
    if not style.spaced:
        return head + style.header(header, newline) + body
    body = body.lstrip("\r\n")
    return head + (newline if head else "") + style.header(header, newline) + (newline + body if body else "")


MESSAGES = {
    "owner": "missing expected SPDX copyright",
    "license": "missing SPDX license",
    "second-holder": "combined SPDX license without another SPDX copyright holder",
    "no-syntax": "missing SPDX header, and no comment syntax for this suffix",
}


def attribute(path: str, data: bytes, owner: str, license_id: str) -> tuple[bytes, list[Finding]]:
    """A file with a header inserted where it has none, or as it is with what its attribution lacks."""
    bom = BOM if data.startswith(BOM.encode()) else ""
    text, suffix = data.decode().removeprefix(bom), PurePosixPath(path).suffix
    if not text.strip():
        return data, []
    visible, header = attribution_lines(text, suffix)
    if not (problems := missing(owner, license_id, header)):
        return data, []
    attributed = any(ATTRIBUTION.search(line) for line in visible)
    if attributed or suffix not in STYLES:
        return data, [Finding(NAME, path, code, MESSAGES[code]) for code in (problems if attributed else ["no-syntax"])]
    return (bom + insert(text, header_lines(owner, license_id, year()), suffix)).encode(), []
