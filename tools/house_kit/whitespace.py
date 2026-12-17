# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whitespace: no trailing whitespace or CRLF and one final newline, over its own scope.

That scope is apart from the SPDX scope; Markdown keeps its two-space hard breaks.
"""

from collections.abc import Collection, Sequence
from fnmatch import fnmatchcase
from pathlib import PurePosixPath

from .markdown import MARKDOWN
from .snapshot import excluded


def listed(path: str, extensions: Collection[str], names: Sequence[str], exclude: Sequence[str]) -> bool:
    """Whether the scope covers ``path``: one of its ``extensions``, or a file name or glob in ``names``."""
    name = PurePosixPath(path)
    chosen = name.suffix in extensions or any(fnmatchcase(name.name, pattern) for pattern in names)
    return chosen and not excluded(path, exclude)


def normalize(path: str, data: bytes) -> bytes:
    markdown = PurePosixPath(path).suffix in MARKDOWN
    lines = []
    for line in data.splitlines(True):
        body = line.rstrip(b"\r\n")
        stripped = body.rstrip()
        hard_break = b"  " if markdown and stripped and body.endswith(b"  ") else b""
        lines.append(stripped + hard_break + (b"\n" if len(body) < len(line) else b""))
    text = b"".join(lines).rstrip(b"\r\n")
    return text + b"\n" if text.strip() else b""
