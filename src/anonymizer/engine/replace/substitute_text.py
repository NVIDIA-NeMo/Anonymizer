# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How a substitute is spelled: recasing it to a mention, and the placeholder token shape.

Shared by ``llm_replace_workflow`` and ``occurrence_plan``, so neither imports the other for these.
"""

from __future__ import annotations

import re
import sys
from functools import cache

_PLACEHOLDER = re.compile(r"\[SUBSTITUTE_(.+)_([1-9]\d*)\]")  # see ``_is_placeholder``

# Compare known space variants without folding other characters, changing
# whitespace counts, or admitting tabs and line breaks.
_UNICODE_SPACE_TRANSLATION = str.maketrans({"\u00a0": " ", "\u2009": " ", "\u202f": " "})


def _recase(synthetic: str, *, like: str, source: str) -> str:
    """``synthetic`` in ``like``'s case where it differs from ``source``'s; a placeholder is always kept as minted."""
    if like == source or _is_placeholder(synthetic):
        return synthetic
    if like.isupper():
        return synthetic.upper()
    if like.islower():
        return synthetic.lower()
    return synthetic.title() if like[:1].isupper() and (synthetic.isupper() or synthetic.islower()) else synthetic


def _token_piece(char: str) -> str:
    """What one label character contributes to a placeholder token: its upper-case form, or ``_`` if not alphanumeric.
    The form can be longer than the character, and need not be alphanumeric (``ǰ`` gives ``J`` and a combining mark)."""
    return char.upper() if char.isalnum() else "_"


def _label_token(label: str) -> str:
    return "".join(map(_token_piece, label)).strip("_") or "VALUE"


@cache
def _token_pieces() -> tuple[frozenset[str], int]:
    """Every string ``_token_piece`` returns, and the longest of them."""
    pieces = frozenset(_token_piece(chr(code)) for code in range(sys.maxunicode + 1))
    return pieces, max(map(len, pieces))


def _is_token(token: str) -> bool:
    """Whether ``token`` is ``_label_token`` of some label: a non-empty concatenation of ``_token_piece`` results that
    neither starts nor ends with ``_``."""
    if not token or token.startswith("_") or token.endswith("_"):
        return False
    if _label_token(token) == token:  # nearly every token: each character is its own piece
        return True
    pieces, longest = _token_pieces()
    reachable = [True] + [False] * len(token)
    for end in range(1, len(token) + 1):
        reachable[end] = any(
            reachable[end - n] and token[end - n : end] in pieces for n in range(1, min(longest, end) + 1)
        )
    return reachable[-1]


def _is_placeholder(value: str) -> bool:
    """Whether ``value`` is a token ``_collision_safe_synthetic`` can mint."""
    match = _PLACEHOLDER.fullmatch(value)
    return match is not None and _is_token(match[1])
