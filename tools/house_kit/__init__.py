# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The checks a repository can run on its own: file selection, whitespace, SPDX attribution, Markdown
fences, and all-or-nothing writes.

The kit imports only the standard library of Python 3.11 or later and itself, by relative imports, so
its directory can be copied into another repository under any name and run with nothing installed.
What needs YAML or a tool, such as docs-system sources, front matter, and the tool runners, runs in the maintainer checkout.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

# How a finding is resolved; reports and the update skill branch on it.
Remedy = Literal["fix-by-hand", "resign", "regenerate-lock", "propose-upstream"]


class InputError(Exception):
    """Unusable input: a bad option, policy, path, record, or repository state. Exits 125.

    ``code`` is stable for machines; ``paths`` are the repository files it concerns, if any.
    """

    def __init__(self, code: str, message: str, *paths: str) -> None:
        super().__init__(message)
        self.code = code
        self.paths = paths


def toml_table(path: str, document: Mapping[str, object], *keys: str) -> Mapping[str, object] | None:
    """Read an optional table, identifying the first key with an invalid TOML shape."""
    table = document
    for index, key in enumerate(keys):
        if key not in table:
            return None
        value = table[key]
        if not isinstance(value, dict):
            raise InputError("invalid-toml", f"{path}: {'.'.join(keys[: index + 1])} must be a table")
        table = value
    return table


@dataclass(frozen=True)
class Finding:
    claim: str
    path: str  # Empty when the finding concerns no one file.
    code: str
    message: str
    line: int | None = None
    remedy: Remedy = "fix-by-hand"
    allowable: bool = False  # Whether ``# house: allow`` may waive it.
