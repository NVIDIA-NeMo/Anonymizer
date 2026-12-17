# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Markdown: its suffixes, fences, front matter, and the template control lines rumdl would rewrite."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from io import StringIO

MARKDOWN = frozenset({".md", ".mdx", ".markdown"})
# Ruff 0.17's fence grammar: any indentation, three or more backticks or tildes, and a language word,
# optionally braced, that leads the info string.
FENCE_OPEN = re.compile(r"^(?P<indent>[ \t]*)(?P<fence>`{3,}|~{3,})[ \t]*\{?(?P<language>\w*)")
# Pandoc's rule: the opening delimiter is followed directly by a non-blank line.
FRONT_MATTER = re.compile(r"\A---[ \t]*\r?\n(?![ \t]*\r?$)(.*?)^---[ \t]*\r?$", re.DOTALL | re.MULTILINE)


def physical_lines(text: str, *, keepends: bool = False) -> list[str]:
    """Split at LF, CRLF, or CR, preserving other separators inside Markdown text."""
    lines = StringIO(text, newline="").readlines()
    return lines if keepends else [line.rstrip("\r\n") for line in lines]


def body_start(text: str) -> int:
    """Index of the first physical line after recognized front matter."""
    match = FRONT_MATTER.match(text)
    return len(physical_lines(match[0], keepends=True)) if match else 0


@dataclass(frozen=True)
class Fence:
    """A fenced code block: the lines it spans, closing line included, and its body less the opening indent."""

    start: int
    stop: int
    language: str
    indent: str
    text: str


def fences(lines: Sequence[str], *, start: int = 0) -> list[Fence]:
    """Each fence in order. A fence closes on a line of at least as many of its own characters, and
    lines inside it never open another; an unclosed fence runs to the end."""
    found, index = [], start
    while index < len(lines):
        opening = FENCE_OPEN.match(lines[index])
        if opening is None:
            index += 1
            continue
        marker = opening["fence"]
        closing = re.compile(rf"[ \t]*{re.escape(marker[0])}{{{len(marker)},}}[ \t]*")
        end = next((i for i in range(index + 1, len(lines)) if closing.fullmatch(lines[i])), len(lines))
        width = len(opening["indent"])
        body = (line[min(width, len(line) - len(line.lstrip(" \t"))) :] for line in lines[index + 1 : end])
        found.append(
            Fence(index, min(end + 1, len(lines)), opening["language"].lower(), opening["indent"], "\n".join(body))
        )
        index = end + 1
    return found


def fenced_indexes(lines: Sequence[str], *, start: int) -> set[int]:
    """Collect the zero-based line indexes inside fences, including their delimiters."""
    indexes: set[int] = set()
    for fence in fences(lines, start=start):
        indexes.update(range(fence.start, fence.stop))
    return indexes


def _template_line(line: str) -> bool:
    """Whether a line opens with a Jinja statement, or with a Jinja comment that closes on it.

    Markdown tools read a template's control lines as text. A ``{#`` alone is also Markdown's own
    syntax, such as a ``{#anchor}`` attribute, so it counts only with a closing ``#}``.
    """
    text = line.lstrip(" \t")
    return text.startswith("{%") or text.startswith("{#") and "#}" in text[2:]


def template_lines(data: bytes) -> list[int]:
    """The 1-based lines outside fences that open with a Jinja statement or comment."""
    text = data.decode()
    lines = physical_lines(text)
    fenced = fenced_indexes(lines, start=body_start(text))
    return [index + 1 for index, line in enumerate(lines) if index not in fenced and _template_line(line)]
