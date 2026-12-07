# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The text folds have one home (``anonymizer.folds``), and moving them there left every Hash token as it was."""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import pytest

import anonymizer
from anonymizer.config.replace_strategies import Hash

_SRC = Path(anonymizer.__file__).parent

# ``.casefold()`` calls allowed outside ``folds.py``, per file: the matching pipeline's casefolded view and needle,
# the coverage judge's tokenizer, the placeholder parser, the detector-span check, and Hash's check for a mis-cased
# ``key`` field name, which folds a field name rather than a value or a label.
_ALLOWED_CASEFOLDS = {
    "config/replace_strategies.py": 1,
    "engine/value_matching.py": 2,
    "engine/evaluation/entity_coverage_judge.py": 1,
    "engine/replace/llm_replace_workflow.py": 4,
    "engine/detection/backend.py": 2,
}


def _casefolds() -> Counter[str]:
    found: Counter[str] = Counter()
    for path in sorted(_SRC.rglob("*.py")):
        name = path.relative_to(_SRC).as_posix()
        if name == "folds.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "casefold":
                found[name] += 1
    return found


def test_no_new_ad_hoc_fold() -> None:
    """A new fold goes in ``anonymizer.folds``; a ``.casefold()`` call anywhere else must be listed above."""
    assert dict(_casefolds()) == _ALLOWED_CASEFOLDS


@pytest.mark.parametrize(
    ("text", "token"),
    [
        ("Alice", "<HASH_FIRST_NAME_7ea90e365a1d>"),
        ("  ALICE \n", "<HASH_FIRST_NAME_7ea90e365a1d>"),
        ("  ACME  Corp ", "<HASH_FIRST_NAME_3123432cf9ca>"),
        ("Straße", "<HASH_FIRST_NAME_daa56ec665b6>"),
    ],
)
def test_hash_tokens_are_pinned(text: str, token: str) -> None:
    assert Hash(key="pinned-key").replace(text=text, label="first_name") == token
